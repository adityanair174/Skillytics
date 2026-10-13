from __future__ import annotations

import threading
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import numpy as np

from .parallel_cameras import run_cameras
from .video_frames import frame_reader


def renumber_tracks_in_camera_order(payloads: Sequence[Dict[str, Any]]) -> None:
    """Give cameras tracked at the same time the track ids one camera after the other gives them.

    The tracker library numbers tracks from one process-wide counter, giving a track its id in the
    frame it matures and reporting it in that frame. One camera after the other, the first camera's
    tracks therefore take consecutive ids from the counter's starting value and the next camera's
    continue from there. At the same time, the cameras draw from the counter in turn, but each still
    draws its own ids in order, so sorting them restores the sequential numbering exactly.
    Detections without an id (-1) keep it.
    """
    per_camera = [
        sorted({row["local_track_id"] for frame in payload["frames"] for row in frame["tracks"]} - {-1})
        for payload in payloads
    ]
    drawn = [track_id for ids in per_camera for track_id in ids]
    if not drawn:
        return
    next_id = min(drawn)
    for payload, ids in zip(payloads, per_camera):
        new_id = {old: next_id + rank for rank, old in enumerate(ids)}
        next_id += len(ids)
        for frame in payload["frames"]:
            for row in frame["tracks"]:
                if row["local_track_id"] != -1:
                    row["local_track_id"] = new_id[row["local_track_id"]]


class VideoDetectorTracker:
    """Per-camera detector + tracker with model and mock modes."""

    def __init__(
        self,
        model_name: str,
        detection_threshold: float,
        class_filter: List[str],
        tracker_activation_threshold: float,
        tracker_high_conf_threshold: float,
        tracker_lost_buffer: int,
        detection_mode: str = "model",
        batch_frames: int = 1,
        gpu_inference: bool = False,
        half_precision: bool = False,
    ):
        self.model_name = model_name
        self.detection_threshold = float(detection_threshold)
        self.class_filter = [c.strip().lower() for c in class_filter if c.strip()]
        self.tracker_activation_threshold = float(tracker_activation_threshold)
        self.tracker_high_conf_threshold = float(tracker_high_conf_threshold)
        self.tracker_lost_buffer = int(tracker_lost_buffer)
        self.detection_mode = detection_mode
        # GPU compute profile: detect several frames per model call with a traced model on CUDA
        # (tracking still runs frame by frame), optionally at half precision. Off by default.
        self.batch_frames = max(1, int(batch_frames))
        self.gpu_inference = bool(gpu_inference)
        self.half_precision = bool(half_precision)
        # One model call at a time, so cameras tracked at the same time can share the model.
        self._predict_lock = threading.Lock()

        self._sv = None
        self._coco_classes = None
        self._class_ids = None
        self._model = None

        if self.detection_mode == "model":
            self._init_model()

    def _init_model(self) -> None:
        import supervision as sv
        from rfdetr import RFDETRBase, RFDETRLarge, RFDETRNano
        from rfdetr.util.coco_classes import COCO_CLASSES

        model_key = self.model_name.lower()
        init_kwargs: Dict[str, Any] = {}
        local_pretrain = self._resolve_local_pretrain_weights(model_key)
        if local_pretrain is not None:
            init_kwargs["pretrain_weights"] = str(local_pretrain)
        if model_key == "rfdetr-nano":
            model = RFDETRNano(**init_kwargs)
        elif model_key == "rfdetr-large":
            model = RFDETRLarge(**init_kwargs)
        elif model_key == "rfdetr-base":
            model = RFDETRBase(**init_kwargs)
        else:
            raise ValueError(f"Unsupported model '{self.model_name}'. Use rfdetr-nano, rfdetr-base, or rfdetr-large")

        # COCO_CLASSES is a dict {int_id: name_str} in newer rfdetr versions
        if isinstance(COCO_CLASSES, dict):
            id_to_name = {k: v.lower() for k, v in COCO_CLASSES.items()}
        else:
            id_to_name = {i: name.lower() for i, name in enumerate(COCO_CLASSES)}

        class_ids: List[int] = []
        for class_name in self.class_filter:
            for cid, cname in id_to_name.items():
                if cname == class_name:
                    class_ids.append(cid)
                    break

        if not class_ids:
            raise ValueError(
                f"No valid COCO classes in class_filter={self.class_filter}. "
                "Use values like 'person' and 'sports ball'."
            )

        if self.gpu_inference:
            import torch

            # Traced for a fixed batch: untraced, the model is driven layer by layer from Python and
            # a cloud machine's few CPU cores, not the GPU, set the speed. Short batches are padded.
            dtype = torch.float16 if self.half_precision else torch.float32
            model.optimize_for_inference(compile=True, batch_size=self.batch_frames, dtype=dtype)
            # TorchScript profiles a trace's first calls before optimising it, and the optimised
            # trace may round differently: warm it up so that every frame of every camera uses the
            # optimised one, whichever camera reaches the model first.
            blank = [torch.zeros(3, 64, 64, device="cuda")] * self.batch_frames
            for _ in range(3):
                model.predict(blank, threshold=self.detection_threshold)

        self._model = model
        self._sv = sv
        self._coco_classes = COCO_CLASSES
        self._class_ids = class_ids

    @staticmethod
    def _resolve_local_pretrain_weights(model_key: str, repo_root: Path | None = None) -> Path | None:
        if repo_root is None:
            repo_root = Path(__file__).resolve().parents[3]
        candidates_by_model = {
            "rfdetr-large": ["rf-detr-large-2026.pth", "rf-detr-large.pth"],
            "rfdetr-base": ["rf-detr-base-2026.pth", "rf-detr-base.pth"],
            "rfdetr-nano": ["rf-detr-nano-2026.pth", "rf-detr-nano.pth"],
        }
        for name in candidates_by_model.get(model_key, []):
            for candidate in (repo_root / "models" / name, repo_root / name):
                if candidate.exists():
                    return candidate
        return None

    def _new_tracker(self):
        from trackers import ByteTrackTracker

        return ByteTrackTracker(
            track_activation_threshold=self.tracker_activation_threshold,
            high_conf_det_threshold=self.tracker_high_conf_threshold,
            lost_track_buffer=self.tracker_lost_buffer,
        )

    @staticmethod
    def _bottom_center(box_xyxy: List[float]) -> List[float]:
        x1, y1, x2, y2 = box_xyxy
        return [float((x1 + x2) / 2.0), float(y2)]

    def _class_name_for_id(self, class_id: int) -> str:
        return str(self._coco_classes[int(class_id)])

    def _predict_detections_model(self, frame_bgr: np.ndarray):
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        with self._predict_lock:
            detections = self._model.predict(frame_rgb, threshold=self.detection_threshold)
        return self._keep_wanted_classes(detections)

    def _predict_detections_model_batch(self, frames_bgr: List[np.ndarray]) -> list:
        """One model call for several frames; each result is what `_predict_detections_model` gives."""
        images = []
        for frame_bgr in frames_bgr:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            if self.gpu_inference:
                import torch

                # Convert on the GPU: the same [0, 1] CHW tensor F.to_tensor builds on the CPU.
                rgb = torch.from_numpy(rgb).to("cuda", non_blocking=True).permute(2, 0, 1).float().div_(255.0)
            images.append(rgb)
        real = len(images)
        if self.gpu_inference:
            # The traced model takes exactly batch_frames images; pad, then drop the padding.
            images += [images[-1]] * (self.batch_frames - real)
        with self._predict_lock:
            batch = self._model.predict(images, threshold=self.detection_threshold)
        if not isinstance(batch, list):
            batch = [batch]
        return [self._keep_wanted_classes(detections) for detections in batch[:real]]

    def _keep_wanted_classes(self, detections):
        if not isinstance(detections, self._sv.Detections):
            detections = self._sv.Detections.from_transformers(detections)

        if detections is None or len(detections) == 0:
            return []

        mask = np.isin(detections.class_id, self._class_ids)
        detections = detections[mask]
        if detections is None or len(detections) == 0:
            return []

        return detections

    def _detections_to_candidate_rows(self, detections) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        if detections is None or len(detections) == 0:
            return rows

        for box, class_id, score in zip(detections.xyxy, detections.class_id, detections.confidence):
            bbox = [float(v) for v in box]
            rows.append(
                {
                    "class_name": self._class_name_for_id(int(class_id)),
                    "score": float(score),
                    "bbox_xyxy": bbox,
                    "bottom_center_px": self._bottom_center(bbox),
                }
            )
        return rows

    def _predict_tracks_model(self, frame_bgr: np.ndarray, tracker) -> List[Dict[str, Any]]:
        return self._track_detections(self._predict_detections_model(frame_bgr), tracker)

    def _track_detections(self, detections, tracker) -> List[Dict[str, Any]]:
        if detections is None or len(detections) == 0:
            return []

        tracked = tracker.update(detections)
        if tracked is None or len(tracked) == 0:
            return []

        results: List[Dict[str, Any]] = []
        tracker_ids = tracked.tracker_id if tracked.tracker_id is not None else [None] * len(tracked)

        for box, class_id, score, track_id in zip(
            tracked.xyxy,
            tracked.class_id,
            tracked.confidence,
            tracker_ids,
        ):
            class_name = self._class_name_for_id(int(class_id))
            bbox = [float(v) for v in box]
            results.append(
                {
                    "local_track_id": int(track_id) if track_id is not None else -1,
                    "class_name": class_name,
                    "score": float(score),
                    "bbox_xyxy": bbox,
                    "bottom_center_px": self._bottom_center(bbox),
                    "field_xy_m": None,
                    "global_player_id": None,
                }
            )

        return results

    def _predict_tracks_mock(
        self,
        frame_index: int,
        width: int,
        height: int,
        camera_id: str,
    ) -> List[Dict[str, Any]]:
        tracks: List[Dict[str, Any]] = []

        x_shift = 18 if camera_id == "right" else 0
        person_x = int(20 + x_shift + (frame_index * 3) % max(40, (width - 70)))
        person_y = int(height * 0.45)
        person_bbox = [person_x, person_y, person_x + 42, person_y + 96]

        ball_x = min(width - 12, person_x + 20 + (frame_index % 8))
        ball_y = min(height - 12, person_y + 75 - (frame_index % 6))
        ball_bbox = [ball_x, ball_y, ball_x + 10, ball_y + 10]

        wanted = set(self.class_filter)
        if "person" in wanted:
            tracks.append(
                {
                    "local_track_id": 1,
                    "class_name": "person",
                    "score": 0.99,
                    "bbox_xyxy": [float(v) for v in person_bbox],
                    "bottom_center_px": self._bottom_center(person_bbox),
                    "field_xy_m": None,
                    "global_player_id": None,
                }
            )

        if "sports ball" in wanted:
            tracks.append(
                {
                    "local_track_id": 2,
                    "class_name": "sports ball",
                    "score": 0.97,
                    "bbox_xyxy": [float(v) for v in ball_bbox],
                    "bottom_center_px": self._bottom_center(ball_bbox),
                    "field_xy_m": None,
                    "global_player_id": None,
                }
            )

        return tracks

    def _predict_detections_mock(
        self,
        frame_index: int,
        width: int,
        height: int,
        camera_id: str,
    ) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for track in self._predict_tracks_mock(frame_index, width, height, camera_id):
            row = dict(track)
            row.pop("local_track_id", None)
            row.pop("global_player_id", None)
            rows.append(row)
        return rows

    def process_video(
        self, video_path: Path, camera_id: str, start_frame: int = 0, end_frame: int | None = None
    ) -> Dict[str, Any]:
        """Detect and track every frame, or frames `start_frame` to `end_frame` (a match chunk).

        Frames keep their index in the whole video; the tracker starts fresh at `start_frame`.
        """
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {video_path}")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        read = frame_reader(cap, video_path, start_frame, end_frame)

        tracker = self._new_tracker() if self.detection_mode == "model" else None

        frames: List[Dict[str, Any]] = []
        frame_index = int(start_frame)

        if self.detection_mode == "model" and self.batch_frames > 1:
            # Detect a batch of frames in one model call, then track them in order: the tracker
            # sees the same detections, one frame at a time, as on the per-frame path.
            done = False
            while not done:
                batch: List[np.ndarray] = []
                while len(batch) < self.batch_frames:
                    ok, frame = read()
                    if not ok:
                        done = True
                        break
                    batch.append(frame)
                if not batch:
                    break
                for detections in self._predict_detections_model_batch(batch):
                    frames.append(
                        {
                            "frame_index": frame_index,
                            "timestamp_s": (frame_index / fps) if fps > 0 else 0.0,
                            "tracks": self._track_detections(detections, tracker),
                        }
                    )
                    frame_index += 1

        while self.detection_mode != "model" or self.batch_frames == 1:
            ok, frame = read()
            if not ok:
                break

            if self.detection_mode == "model":
                tracks = self._predict_tracks_model(frame, tracker)
            elif self.detection_mode == "mock":
                tracks = self._predict_tracks_mock(frame_index, width, height, camera_id)
            else:
                cap.release()
                raise ValueError(f"Unsupported detection_mode: {self.detection_mode}")

            frames.append(
                {
                    "frame_index": frame_index,
                    "timestamp_s": (frame_index / fps) if fps > 0 else 0.0,
                    "tracks": tracks,
                }
            )
            frame_index += 1

        cap.release()

        return {
            "camera_id": camera_id,
            "video_meta": {
                "source_path": str(video_path),
                "fps": fps,
                "width": width,
                "height": height,
                "num_frames": frame_count if frame_count > 0 else frame_index,
            },
            "frames": frames,
        }

    def process_videos(
        self,
        videos: Sequence[Tuple[Path, str]],
        parallel: bool = False,
        start_frame: int = 0,
        end_frame: int | None = None,
    ) -> List[Dict[str, Any]]:
        """`process_video` for each (video, camera id), in order, over the same frame range.

        With `parallel` the cameras run at the same time and share the model (GPU compute profile);
        the payloads are then exactly those of one camera after the other.
        """
        payloads = run_cameras(
            [partial(self.process_video, path, camera_id, start_frame, end_frame) for path, camera_id in videos],
            parallel,
        )
        if parallel and self.detection_mode == "model":
            renumber_tracks_in_camera_order(payloads)
        return payloads

    def process_video_candidates(self, video_path: Path, camera_id: str) -> Dict[str, Any]:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {video_path}")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        frames: List[Dict[str, Any]] = []
        frame_index = 0

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if self.detection_mode == "model":
                detections = self._predict_detections_model(frame)
                rows = self._detections_to_candidate_rows(detections)
            elif self.detection_mode == "mock":
                rows = self._predict_detections_mock(frame_index, width, height, camera_id)
            else:
                cap.release()
                raise ValueError(f"Unsupported detection_mode: {self.detection_mode}")

            frames.append(
                {
                    "frame_index": frame_index,
                    "timestamp_s": (frame_index / fps) if fps > 0 else 0.0,
                    "detections": rows,
                }
            )
            frame_index += 1

        cap.release()

        return {
            "camera_id": camera_id,
            "video_meta": {
                "source_path": str(video_path),
                "fps": fps,
                "width": width,
                "height": height,
                "num_frames": frame_count if frame_count > 0 else frame_index,
            },
            "detector_settings": {
                "model_name": self.model_name,
                "detection_threshold": float(self.detection_threshold),
                "class_filter": list(self.class_filter),
                "detection_mode": self.detection_mode,
            },
            "frames": frames,
        }
