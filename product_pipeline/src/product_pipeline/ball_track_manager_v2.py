from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Protocol, Sequence, Tuple

import cv2
import numpy as np

if TYPE_CHECKING:
    from .ball_proposer import BallProposer
    from .field_of_play import FieldOfPlayMask


def frames_on_static_spots(
    centres_by_frame: Dict[int, Tuple[float, float]],
    static_spots: List[Dict[str, float]],
    radius_px: float,
) -> List[int]:
    """Frames whose reported ball sat on a spot later learned to be static, within its lifetime."""
    dropped = []
    for frame_index, (x, y) in centres_by_frame.items():
        if any(
            spot["first"] <= frame_index <= spot["last"] and float(np.hypot(x - spot["x"], y - spot["y"])) <= radius_px
            for spot in static_spots
        ):
            dropped.append(int(frame_index))
    return sorted(dropped)


def clip_box_xyxy(box_xyxy: np.ndarray, width: int, height: int) -> np.ndarray:
    clipped = np.asarray(box_xyxy, dtype=np.float32).copy()
    clipped[0] = np.clip(clipped[0], 0, max(0, width - 1))
    clipped[1] = np.clip(clipped[1], 0, max(0, height - 1))
    clipped[2] = np.clip(clipped[2], clipped[0] + 1, width)
    clipped[3] = np.clip(clipped[3], clipped[1] + 1, height)
    return clipped


def xyxy_to_xywh(box_xyxy: np.ndarray) -> List[float]:
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    return [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)]


def iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    ax1, ay1, ax2, ay2 = [float(v) for v in a]
    bx1, by1, bx2, by2 = [float(v) for v in b]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


class TrackMode(str, Enum):
    IDLE = "idle"
    VISIBLE = "visible"
    SHORT_OCCLUSION = "short_occlusion"
    REACQUIRE = "reacquire"
    POSSESSION_CANDIDATE = "possession_candidate"


@dataclass(frozen=True)
class BallTrackConfig:
    raw_threshold: float = 0.06
    global_score_min: float = 0.27
    local_score_min: float = 0.18
    reacquire_score_min: float = 0.27

    ball_min_w_px: float = 3.0
    ball_min_h_px: float = 3.0
    ball_max_w_px: float = 55.0
    ball_max_h_px: float = 55.0
    ball_min_area_px2: float = 9.0
    ball_max_area_px2: float = 1300.0
    ball_track_id_offset: int = 100000

    base_roi_x0: float = 0.10
    base_roi_y0: float = 0.00
    base_roi_x1: float = 0.98
    base_roi_y1: float = 0.72

    tile_rows: int = 2
    tile_cols: int = 3
    tile_overlap_x: float = 0.24
    tile_overlap_y: float = 0.22
    global_tile_upscale: float = 2.0
    global_sweep_interval: int = 3
    idle_global_sweep_interval: int = 1
    idle_global_sweep_burst_frames: int = 0
    nms_iou_threshold: float = 0.25
    full_frame_fallback_enabled: bool = False
    full_frame_cold_start_interval: int = 15
    full_frame_reacquire_after_misses: int = 2
    full_frame_tile_rows: int = 2
    full_frame_tile_cols: int = 2
    full_frame_tile_upscale: float = 1.7
    full_frame_score_min: float = 0.30
    fallback_probation_frames: int = 2
    fallback_probation_max_dist_px: float = 36.0
    strict_no_ball_gate_enabled: bool = False
    global_acquire_probation_frames: int = 1
    global_reacquire_probation_frames: int = 1
    candidate_probation_max_frames: int = 6
    candidate_probation_min_total_displacement_px: float = 0.0
    candidate_probation_min_motion_score: float = 0.0
    post_track_loss_broad_search_cooldown_frames: int = 0
    post_track_loss_broad_search_min_hits: int = 2
    post_track_loss_broad_search_score_min: float = 1.01
    post_track_loss_allow_rejoin: bool = True

    local_roi_half_w_px: float = 135.0
    local_roi_half_h_px: float = 105.0
    local_roi_growth_per_miss_w_px: float = 48.0
    local_roi_growth_per_miss_h_px: float = 36.0
    local_roi_max_half_w_px: float = 320.0
    local_roi_max_half_h_px: float = 240.0
    local_roi_upscale: float = 2.6

    min_confirm_hits: int = 2
    min_conf_for_local: float = 0.28
    min_conf_for_prediction: float = 0.30
    min_conf_for_possession: float = 0.24
    max_assoc_dist_px: float = 100.0
    assoc_dist_growth_per_miss_px: float = 20.0
    max_speed_px_per_frame: float = 90.0
    max_size_ratio: float = 3.2
    reacquire_reseed_dist_px: float = 180.0
    reacquire_same_track_bonus: float = 0.18
    reacquire_new_track_penalty: float = 0.20
    reacquire_direction_min_speed_px: float = 6.0
    reacquire_direction_bonus: float = 0.14
    reacquire_opposite_direction_penalty: float = 0.10
    rejoin_max_gap_frames: int = 6
    rejoin_max_dist_px: float = 110.0
    rejoin_max_size_ratio: float = 2.6
    rejoin_direction_min_speed_px: float = 6.0
    rejoin_direction_cos_min: float = 0.15
    rejoin_speed_ratio_max: float = 2.2
    global_reacquire_starts_new_track: bool = True
    max_prediction_gap: int = 1
    max_possession_gap: int = 3
    possession_max_recent_speed_px: float = 14.0
    prediction_score_decay: float = 0.78
    possession_score_decay: float = 0.86

    exit_gate_enabled: bool = False
    exit_edge_margin_px: float = 36.0
    exit_min_outward_speed_px: float = 5.0
    exit_full_frame_cooldown_frames: int = 45
    exit_reset_allow_rejoin: bool = False

    static_invalid_min_hits: int = 10
    static_invalid_max_span_px: float = 5.0
    static_invalid_max_mean_area_px2: float = 105.0
    static_invalid_max_mean_score: float = 0.36
    static_invalid_history: int = 20

    # Optional static-spot memory (disabled by default; enable via experiment config JSON).
    # A confident static object (marker disc, spare ball, bottle) is never lost, so the local
    # search never yields to the broad search that would find the real ball, and the
    # static_invalid gate above exempts it for scoring over its 0.36 ceiling. When enabled, a
    # full-frame survey runs every static_spot_survey_interval frames while a track is held;
    # candidates that stay within static_spot_max_wander_px for static_spot_min_frames become
    # static spots, dropped from every candidate list while a non-static candidate has been seen
    # within static_spot_competitor_window_frames. A ball resting alone is therefore still kept.
    # With static_spot_require_competitor off they are dropped unconditionally, and a ball resting
    # alone for static_spot_min_frames is not followed while it rests. Turn it off together with
    # the field-of-play filter: that filter removes the off-pitch activity which otherwise counts
    # as a competitor, so a static spot would come back whenever nothing else moves on the pitch.
    static_spot_memory_enabled: bool = False
    static_spot_survey_interval: int = 15
    static_spot_cell_px: float = 12.0
    static_spot_min_frames: int = 90
    static_spot_min_hits: int = 4
    static_spot_max_wander_px: float = 6.0
    static_spot_radius_px: float = 10.0
    static_spot_ttl_frames: int = 600
    static_spot_competitor_window_frames: int = 45
    static_spot_require_competitor: bool = True
    # The rule above starts a place over whenever one sighting falls outside static_spot_max_wander_px. A tracker
    # locked on a still object sees it every frame, so one jittery box in static_spot_min_frames starts it over and
    # the object is never learned: on QF-2's right camera a spare ball behind the goal line held the lock for 74% of
    # the match (2026-11-01; 90% of its sightings within 1.8 px of one point, 1% over 10 px away). With
    # static_spot_still_fraction above 0, a stray sighting no longer starts a place over: a place starts over when
    # fewer than this share of its sightings since it was first seen lie within static_spot_max_wander_px of their
    # median, and becomes a spot when it has lasted static_spot_min_frames. 0 keeps the strict rule.
    static_spot_still_fraction: float = 0.0
    # With it, only places whose ground point lies more than this far outside the pitch are learned that way
    # (the tracker needs a still_guard mask built with this margin); on the pitch every sighting in the window must
    # stay put, so a ball resting there (before a kick-off, in a stoppage) is not learned by a looser rule. On QF-1 a
    # ball resting 3.5 m in front of a goal for 58 s would otherwise have become a spot. None: everywhere.
    static_spot_still_off_pitch_m: Optional[float] = None
    # The mostly-still rule judges every sighting within static_spot_cell_px of a place as that place's, so two still
    # objects closer than that share one place and neither is the needed share of its sightings: on QF-2 two spare
    # balls 10 px apart kept the right camera's lock on two windows of three (Colab test 2026-11-28). With
    # static_spot_split_neighbours, off the pitch, a place whose sightings that are not still sit still around a
    # second point hands them to a place of their own instead of starting over. On the pitch nothing changes.
    # Needs static_spot_still_fraction above 0.
    static_spot_split_neighbours: bool = False
    # A spot is only known once it has been static for static_spot_min_frames, but the tracker
    # may have reported it as the ball all along. With static_spot_retroactive_drop the runners
    # drop, after the run, every reported position within static_spot_radius_px of a learned
    # spot during that spot's lifetime (first sighting to last). Without it, releasing a lock
    # early shortens the object's presence below the product static filter's half-clip span,
    # and the frames before the release survive it (paired benchmark night_cam0, 2026-10-11).
    static_spot_retroactive_drop: bool = False

    # Optional field-of-play filter (disabled by default). It needs the camera's calibration, so
    # the caller builds a FieldOfPlayMask and hands it to the manager. On a ground with another
    # pitch behind the fence the broad searches find that game's ball and follow it. When
    # enabled, the broad searches (global, full-frame, static-spot survey) skip tiles lying wholly
    # off the pitch and drop candidates more than field_of_play_margin_m outside it, so a track
    # can only start on the pitch. The local search is not filtered: a ball in the air near the
    # far touchline projects metres beyond it, and an existing track must survive that.
    field_of_play_filter_enabled: bool = False
    field_of_play_margin_m: float = 3.0

    # Optional ball proposer (disabled by default; BALL_PROPOSER_2026_11.md). It needs a trained
    # proposer network, so the caller builds a BallProposer and hands it to the manager. When enabled,
    # the broad searches (global, full-frame and their probation checks; not the static-spot survey,
    # which looks for objects that do not move) run the ball model only on crops of their own tile
    # size around the proposer's top proposer_top_k peaks scoring proposer_min_score or more, plus,
    # with proposer_track_tile, one crop where the camera last had the ball. Once
    # proposer_full_sweep_interval frames have passed since the last ordinary broad search, the next
    # one runs on every tile as before. The local search is unchanged.
    proposer_enabled: bool = False
    proposer_top_k: int = 4
    proposer_min_score: float = 0.05
    proposer_full_sweep_interval: int = 15
    proposer_track_tile: bool = True

    motion_norm: float = 20.0
    acquire_min_motion: float = 2.0
    trace_history: int = 45

    # Optional continuity confirm gate (disabled by default; enable via experiment config JSON).
    continuity_confirm_gate_enabled: bool = False
    continuity_confirm_min_hits: int = 3
    continuity_confirm_min_score: float = 0.85
    continuity_confirm_max_jump_px: float = 90.0
    continuity_confirm_predict_window: int = 2


@dataclass
class RoiDetection:
    bbox_xyxy: np.ndarray
    score: float


class RoiBallDetector(Protocol):
    def detect(
        self,
        frame_bgr: np.ndarray,
        roi_xyxy: np.ndarray,
        upscale: float,
        raw_threshold: float,
    ) -> List[RoiDetection]: ...


# GPU compute profile: broad-search traces at every TILE_BATCH_STEP tiles up to the profile's batch.
# When the ball proposer is enabled, most broad searches evaluate only 2-4 proposal crops, so
# small traces avoid paying the 8-tile trace cost (BALL_PROPOSER_2026_11.md: 2.04x -> ~2.53x).
TILE_BATCH_STEP = 8
PROPOSER_SMALL_TILE_BATCHES = (2, 4)


class RFDETRRoiBallDetector:
    """ROI detector adapter for RF-DETR checkpoints."""

    def __init__(
        self,
        model_name: str,
        pretrain_weights: Optional[str] = None,
        gpu_inference: bool = False,
        half_precision: bool = False,
        batch_size: int = 1,
        engine: str = "torchscript",
        extra_tile_batches: Sequence[int] = (),
    ):
        import supervision as sv
        from rfdetr import RFDETRBase, RFDETRLarge, RFDETRNano

        key = model_name.strip().lower()
        if key == "rfdetr-large":
            cls = RFDETRLarge
        elif key == "rfdetr-base":
            cls = RFDETRBase
        elif key == "rfdetr-nano":
            cls = RFDETRNano
        else:
            raise ValueError(f"Unsupported model name: {model_name}")

        kwargs: Dict[str, Any] = {}
        if pretrain_weights is not None:
            weights_path = Path(pretrain_weights)
            if not weights_path.exists():
                raise FileNotFoundError(f"Model weights not found: {weights_path}")
            kwargs["pretrain_weights"] = str(weights_path)

        self._sv = sv
        self._model = cls(num_classes=1, **kwargs)
        self._on_gpu = bool(gpu_inference)
        self._batch_size = max(1, int(batch_size))
        self._batch_model = None
        self._tile_models: Dict[int, Any] = {}  # broad-search traces by batch size (GPU)
        self._engines: Dict[int, Any] = {}  # TensorRT engines by batch size (gpu-tensorrt)
        # One model call at a time, so cameras tracked at the same time can share the detector.
        self._predict_lock = threading.Lock()
        if gpu_inference:
            import torch

            # GPU compute profile: TorchScript traces of a fixed batch size on CUDA, one for the
            # single local ROI and some for broad-search tiles. A broad search skips the tiles off
            # the pitch (on QF-1 a call had 15, 23 or 28 real tiles of 32), and a trace's time grows
            # with its batch size, so there is a trace for every TILE_BATCH_STEP tiles up to
            # batch_size and a search uses the smallest that holds its tiles (padded up to it).
            extra = {int(s) for s in extra_tile_batches if 1 < int(s) < self._batch_size}
            sizes = sorted({*extra, *range(TILE_BATCH_STEP, self._batch_size, TILE_BATCH_STEP), self._batch_size} - {1})
            if engine == "tensorrt":
                # gpu-tensorrt profile: TensorRT half-precision engines of the same batch sizes in
                # place of the traces (gpu/ball_tensorrt.py); the rfdetr model stays for its input
                # size and postprocess.
                from .gpu.ball_tensorrt import load_ball_engines

                if pretrain_weights is None:
                    raise ValueError("TensorRT ball engines are built from a weights file")
                self._engines = load_ball_engines(self._model, Path(pretrain_weights), [1, *sizes])
                self._tile_models = {size: self._model for size in sizes}
            else:
                dtype = torch.float16 if half_precision else torch.float32
                self._model.optimize_for_inference(compile=True, batch_size=1, dtype=dtype)
                for size in sizes:
                    self._tile_models[size] = cls(num_classes=1, **kwargs)
                    self._tile_models[size].optimize_for_inference(compile=True, batch_size=size, dtype=dtype)
            if sizes:
                self._batch_model = self._tile_models[self._batch_size]
            self._use_device("cuda")
            # TorchScript profiles a trace's first calls before optimising it, and the optimised
            # trace may round differently: warm every trace up so that every search uses the
            # optimised ones, whichever camera reaches the detector first.
            blank = self._model_input(np.zeros((64, 64, 3), np.uint8))
            for _ in range(3):
                self._gpu_predict(self._model, [blank], 0.5)
                for size, model in self._tile_models.items():
                    self._gpu_predict(model, [blank] * size, 0.5)
        elif hasattr(self._model, "optimize_for_inference"):
            try:
                self._model.optimize_for_inference()
            except Exception:
                pass

    def _use_device(self, device: str) -> None:
        import torch

        self._device = device
        # rfdetr's normalisation constants, made once: F.normalize makes them, and waits for the GPU,
        # on every call.
        self._mean = torch.as_tensor(self._model.means, dtype=torch.float32, device=device).view(-1, 1, 1)
        self._std = torch.as_tensor(self._model.stds, dtype=torch.float32, device=device).view(-1, 1, 1)

    def _model_input(self, crop_bgr: np.ndarray):
        """An upscaled BGR crop as the model takes it: RGB pixels, or on the GPU the [0, 1] CHW tensor
        F.to_tensor would build from them."""
        if not self._on_gpu:
            return crop_bgr[:, :, ::-1].copy()
        import torch

        # Upload the BGR pixels and swap the channels on the GPU: the same tensor as uploading a
        # swapped copy, without the copy, which took a fifth of the ball tracker's time on a T4
        # with 4 CPUs (profile, 2026-10-14).
        return (
            torch.from_numpy(crop_bgr).to(self._device, non_blocking=True).flip(2).permute(2, 0, 1).float().div_(255.0)
        )

    def _gpu_predict(self, model, images: List[Any], threshold: float) -> List[Tuple[np.ndarray, np.ndarray]]:
        """rfdetr's `predict` on tensors from `_model_input`, without waiting for the GPU per image.

        `predict` waits for the GPU about seven times per image: its pixel-range check, the
        normalisation's constants and zero-std check, three copies back. Here the same steps run in
        the same order on the same tensors (normalise, resize to the model's resolution, the trace,
        postprocess, the score threshold), so the boxes and scores are the same, with one wait per
        call. The checks are dropped because `_model_input` makes every image. The lock is held
        only while the work is queued, the copy back included, and the wait is for this call's copy
        alone: the other camera's call queues right behind this one and is not waited for.
        Returns each image's boxes (in its own pixels) and scores.
        """
        import torch
        import torchvision.transforms.functional as F

        inner = model.model
        size = (inner.resolution, inner.resolution)
        prepared: Dict[int, Any] = {}
        for image in images:  # a padded batch repeats its last image: prepare it once
            if id(image) not in prepared:
                prepared[id(image)] = F.resize(image.sub(self._mean).div_(self._std), size)
        batch = torch.stack([prepared[id(image)] for image in images])
        target_sizes = torch.tensor([tuple(image.shape[1:]) for image in images]).to(inner.device, non_blocking=True)
        copied = None
        with self._predict_lock, torch.no_grad():
            engine = self._engines.get(len(images))
            if engine is not None:  # gpu-tensorrt: full-precision input, the engine casts inside
                outputs = engine(batch)
            else:
                outputs = inner.inference_model(batch.to(dtype=model._optimized_dtype))
            results = inner.postprocess(
                {"pred_logits": outputs[1], "pred_boxes": outputs[0]}, target_sizes=target_sizes
            )
            scores = torch.stack([result["scores"] for result in results])
            boxes = torch.stack([result["boxes"] for result in results])
            keep = scores > threshold
            # boxes, score, kept: one block, one copy back
            found = torch.cat([boxes.float(), scores.float()[..., None], keep.float()[..., None]], dim=2)
            host = torch.empty(found.shape, dtype=found.dtype, pin_memory=found.is_cuda)
            host.copy_(found, non_blocking=True)
            if found.is_cuda:
                copied = torch.cuda.Event()
                copied.record()
        if copied is not None:
            copied.synchronize()
        found = host.numpy()
        return [(f[k, :4], f[k, 4]) for f, k in zip(found, found[..., 5] > 0.5)]

    def _roi_detections(self, detections, x1: int, y1: int, upscale: float) -> List[RoiDetection]:
        if detections is None:
            return []
        if not isinstance(detections, self._sv.Detections):
            detections = self._sv.Detections.from_transformers(detections)
        return self._roi_boxes(detections.xyxy, detections.confidence, x1, y1, upscale)

    @staticmethod
    def _roi_boxes(xyxy, confidence, x1: int, y1: int, upscale: float) -> List[RoiDetection]:
        """Boxes and scores found in an upscaled crop, as frame detections."""
        if len(xyxy) == 0:
            return []
        xyxy = np.asarray(xyxy, dtype=np.float32)
        xyxy /= float(upscale)
        xyxy[:, [0, 2]] += float(x1)
        xyxy[:, [1, 3]] += float(y1)
        conf = np.asarray(confidence, dtype=np.float32)
        return [RoiDetection(bbox_xyxy=box, score=float(score)) for box, score in zip(xyxy, conf)]

    def detect(
        self,
        frame_bgr: np.ndarray,
        roi_xyxy: np.ndarray,
        upscale: float,
        raw_threshold: float,
    ) -> List[RoiDetection]:
        height, width = frame_bgr.shape[:2]
        roi_xyxy = clip_box_xyxy(roi_xyxy, width, height)
        x1, y1, x2, y2 = [int(v) for v in roi_xyxy]
        crop = frame_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            return []

        crop_up = cv2.resize(crop, None, fx=float(upscale), fy=float(upscale), interpolation=cv2.INTER_CUBIC)
        image = self._model_input(crop_up)
        if self._on_gpu:
            xyxy, confidence = self._gpu_predict(self._model, [image], float(raw_threshold))[0]
            return self._roi_boxes(xyxy, confidence, x1, y1, upscale)
        with self._predict_lock:
            detections = self._model.predict(image, threshold=float(raw_threshold))
        return self._roi_detections(detections, x1, y1, upscale)

    def _tile_model(self, count: int) -> Tuple[Any, int]:
        """The model for `count` broad-search tiles and the batch size it takes."""
        if count <= 1:
            return self._model, 1
        if self._tile_models:
            size = min((s for s in self._tile_models if s >= count), default=max(self._tile_models))
            return self._tile_models[size], size
        if self._batch_model is not None:
            return self._batch_model, self._batch_size
        return self._model, 1

    def detect_batch(
        self,
        frame_bgr: np.ndarray,
        rois_xyxy: List[np.ndarray],
        upscale: float,
        raw_threshold: float,
    ) -> List[List[RoiDetection]]:
        """`detect` for several ROIs of one frame, `batch_size` ROIs per model call (GPU compute profile)."""
        height, width = frame_bgr.shape[:2]
        results: List[List[RoiDetection]] = [[] for _ in rois_xyxy]
        crops, origins, slots = [], [], []
        for slot, roi_xyxy in enumerate(rois_xyxy):
            x1, y1, x2, y2 = [int(v) for v in clip_box_xyxy(roi_xyxy, width, height)]
            crop = frame_bgr[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            crop_up = cv2.resize(crop, None, fx=float(upscale), fy=float(upscale), interpolation=cv2.INTER_CUBIC)
            crops.append(self._model_input(crop_up))
            origins.append((x1, y1))
            slots.append(slot)
        step = self._batch_size if self._batch_model is not None else 1
        for start in range(0, len(crops), step):
            chunk = crops[start : start + step]
            real = len(chunk)
            model, size = self._tile_model(real)
            chunk = chunk + [chunk[-1]] * (size - real)  # a trace takes exactly `size` images
            if self._on_gpu:
                boxes_and_scores = self._gpu_predict(model, chunk, float(raw_threshold))[:real]
                found = [
                    self._roi_boxes(xyxy, conf, x1, y1, upscale)
                    for (xyxy, conf), (x1, y1) in zip(boxes_and_scores, origins[start:])
                ]
            else:
                with self._predict_lock:
                    batch = model.predict(chunk if size > 1 else chunk[0], threshold=float(raw_threshold))
                if not isinstance(batch, list):
                    batch = [batch]
                found = [self._roi_detections(d, x1, y1, upscale) for d, (x1, y1) in zip(batch[:real], origins[start:])]
            for detections, slot in zip(found, slots[start:]):
                results[slot] = detections
        return results


@dataclass
class BallCandidate:
    bbox_xyxy: np.ndarray
    score: float
    center_xy: np.ndarray
    size_wh: np.ndarray
    area_px2: float
    motion_score: float
    source: str
    tile_id: str


@dataclass
class DetectionPoint:
    frame_index: int
    center_xy: np.ndarray
    area_px2: float
    score: float


@dataclass
class BallTrackState:
    track_id: int
    center_xy: np.ndarray
    velocity_xy: np.ndarray
    size_wh: np.ndarray
    confidence: float
    mode: TrackMode
    hits: int = 0
    misses: int = 0
    age: int = 0
    trace_xy: List[Tuple[float, float]] = field(default_factory=list)
    detection_history: List[DetectionPoint] = field(default_factory=list)
    consecutive_high_score_hits: int = 0


@dataclass
class PendingFallbackCandidate:
    candidate: BallCandidate
    frame_index: int
    first_frame_index: int
    first_center_xy: np.ndarray
    first_area_px2: float
    first_score: float
    max_motion_score: float
    hits: int
    from_reacquire: bool
    from_cold_start_full_frame: bool
    search_scope: str
    probation_frames: int


@dataclass
class PendingCommitContext:
    first_frame_index: int
    first_center_xy: np.ndarray
    first_area_px2: float
    first_score: float
    hits: int


@dataclass
class RecoverableTrack:
    state: BallTrackState
    frame_index: int
    reset_counted: bool


@dataclass
class BallTrackObservation:
    track_id: int
    bbox_xyxy: np.ndarray
    score: float
    source: str
    search_mode: str
    search_scope: str
    center_xy: np.ndarray
    size_wh: np.ndarray
    trace_xy: List[Tuple[float, float]]
    confirmed: bool
    mode: TrackMode
    misses: int

    def to_dict(self) -> Dict[str, object]:
        return {
            "track_id": int(self.track_id),
            "bbox_xyxy": np.asarray(self.bbox_xyxy, dtype=np.float32),
            "score": float(self.score),
            "source": self.source,
            "search_mode": self.search_mode,
            "search_scope": self.search_scope,
            "center_xy": [float(self.center_xy[0]), float(self.center_xy[1])],
            "size_wh": [float(self.size_wh[0]), float(self.size_wh[1])],
            "trace_xy": list(self.trace_xy),
            "confirmed": bool(self.confirmed),
            "mode": str(self.mode.value),
            "misses": int(self.misses),
        }


def static_spot_still_guarded(config: BallTrackConfig) -> bool:
    """The mostly-still rule is on and limited to places off the pitch (the tracker then needs a still_guard)."""
    return (
        config.static_spot_memory_enabled
        and float(config.static_spot_still_fraction) > 0.0
        and config.static_spot_still_off_pitch_m is not None
    )


class BallTrackManagerV2:
    """Single-ball online track manager with tiled reacquire and explicit occlusion states."""

    def __init__(
        self,
        detector: RoiBallDetector,
        frame_width: int,
        frame_height: int,
        config: Optional[BallTrackConfig] = None,
        field_of_play: Optional[FieldOfPlayMask] = None,
        batch_tiles: bool = False,
        log_sweeps: bool = False,
        proposer: Optional[BallProposer] = None,
        still_guard: Optional[FieldOfPlayMask] = None,
    ):
        self.detector = detector
        self.frame_width = int(frame_width)
        self.frame_height = int(frame_height)
        self.config = config or BallTrackConfig()
        if self.config.field_of_play_filter_enabled and field_of_play is None:
            raise ValueError("field_of_play_filter_enabled needs a FieldOfPlayMask built from the camera calibration")
        self.field_of_play = field_of_play if self.config.field_of_play_filter_enabled else None
        if self.config.proposer_enabled and proposer is None:
            raise ValueError("proposer_enabled needs a BallProposer (ball_proposer.py) with trained weights")
        self.proposer = proposer if self.config.proposer_enabled else None
        self._last_full_sweep_frame: Optional[int] = None
        self._proposal_tiles_frame: Optional[int] = None  # frame of the proposal crops searched below
        self._proposal_tiles_searched: List[np.ndarray] = []
        if static_spot_still_guarded(self.config) and still_guard is None:
            raise ValueError("static_spot_still_off_pitch_m needs a still_guard FieldOfPlayMask built with that margin")
        self.still_guard = still_guard if static_spot_still_guarded(self.config) else None
        # GPU compute profile: send all tiles of a broad search to the detector in one call. The
        # tiles, thresholds and candidate handling are the same as tile by tile.
        if batch_tiles and not hasattr(detector, "detect_batch"):
            raise ValueError("batch_tiles needs a detector with detect_batch")
        self.batch_tiles = bool(batch_tiles)
        # Opt-in search log for cost studies (BALL_SWEEP_BUDGET_2026_10.md), off by default: one record
        # per detector search, local or broad, with what set it off, the tiles it ran, what it found,
        # whether the tracker took its candidate and the tracker's state at the start of the frame. It
        # only records: with it off nothing is recorded or timed.
        self.sweep_log: Optional[List[Dict[str, object]]] = [] if log_sweeps else None
        self._frame_searches: List[Dict[str, object]] = []
        self._tiles_searched = 0
        self.state: Optional[BallTrackState] = None
        self.pending_fallback: Optional[PendingFallbackCandidate] = None
        self.pending_commit_context: Optional[PendingCommitContext] = None
        self.recoverable_track: Optional[RecoverableTrack] = None
        self.next_track_id = 1
        self.prev_gray: Optional[np.ndarray] = None
        self.frames_since_confirmed_ball = 0
        self.frame_exit_cooldown_until = -1
        self.post_track_loss_broad_search_cooldown_until = -1
        self.current_frame_index = 0
        self.static_cells: List[Dict[str, float]] = []
        self.static_spots: List[Dict[str, float]] = []
        # Every spot ever learned, expired ones included (same dicts, so "last" keeps updating).
        self.static_spot_history: List[Dict[str, float]] = []
        self.stats = {
            "frames_with_detection": 0,
            "frames_with_prediction": 0,
            "frames_without_ball": 0,
            "global_sweeps": 0,
            "idle_global_sweep_skips": 0,
            "local_searches": 0,
            "expanded_local_searches": 0,
            "reacquire_successes": 0,
            "track_resets": 0,
            "raw_track_resets": 0,
            "net_track_resets": 0,
            "track_rejoins": 0,
            "possession_predictions": 0,
            "full_frame_sweeps": 0,
            "full_frame_reacquire_successes": 0,
            "cold_start_full_frame_hits": 0,
            "fallback_frames": 0,
            "candidate_probation_starts": 0,
            "candidate_probation_commits": 0,
            "candidate_probation_rejects": 0,
            "frame_exit_resets": 0,
            "frame_exit_full_frame_blocks": 0,
            "post_track_loss_broad_search_blocks": 0,
            "post_track_loss_high_conf_overrides": 0,
            "continuity_jump_rejects": 0,
            "continuity_score_streak_resets": 0,
            "static_spot_surveys": 0,
            "static_spots_created": 0,
            "static_spots_expired": 0,
            "static_spot_suppressed_candidates": 0,
            "field_of_play_tiles_skipped": 0,
            "field_of_play_candidates_dropped": 0,
            "proposal_searches": 0,
            "proposal_tiles": 0,
            "proposal_full_sweeps": 0,
            "max_local_half_w_px": float(self.config.local_roi_half_w_px),
            "max_local_half_h_px": float(self.config.local_roi_half_h_px),
        }

    def _base_roi_xyxy(self) -> np.ndarray:
        cfg = self.config
        return np.array(
            [
                self.frame_width * cfg.base_roi_x0,
                self.frame_height * cfg.base_roi_y0,
                self.frame_width * cfg.base_roi_x1,
                self.frame_height * cfg.base_roi_y1,
            ],
            dtype=np.float32,
        )

    def _full_frame_roi_xyxy(self) -> np.ndarray:
        return np.array([0.0, 0.0, float(self.frame_width), float(self.frame_height)], dtype=np.float32)

    def _frame_bounds_xyxy(self) -> np.ndarray:
        return np.array([0.0, 0.0, float(self.frame_width), float(self.frame_height)], dtype=np.float32)

    def _build_tiles_for_roi(
        self,
        roi_xyxy: np.ndarray,
        tile_rows: int,
        tile_cols: int,
    ) -> List[Tuple[str, np.ndarray]]:
        x0, y0, x1, y1 = [float(v) for v in roi_xyxy]
        roi_w = x1 - x0
        roi_h = y1 - y0
        tile_w = roi_w / (tile_cols - (tile_cols - 1) * self.config.tile_overlap_x)
        tile_h = roi_h / (tile_rows - (tile_rows - 1) * self.config.tile_overlap_y)
        step_x = tile_w * (1.0 - self.config.tile_overlap_x)
        step_y = tile_h * (1.0 - self.config.tile_overlap_y)

        tiles: List[Tuple[str, np.ndarray]] = []
        for row in range(tile_rows):
            for col in range(tile_cols):
                tx1 = x0 + col * step_x
                ty1 = y0 + row * step_y
                tx2 = min(x1, tx1 + tile_w)
                ty2 = min(y1, ty1 + tile_h)
                tx1 = max(x0, tx2 - tile_w)
                ty1 = max(y0, ty2 - tile_h)
                tiles.append((f"r{row}c{col}", np.array([tx1, ty1, tx2, ty2], dtype=np.float32)))
        return tiles

    def _build_tiles(self) -> List[Tuple[str, np.ndarray]]:
        return self._build_tiles_for_roi(self._base_roi_xyxy(), self.config.tile_rows, self.config.tile_cols)

    def _build_full_frame_tiles(self) -> List[Tuple[str, np.ndarray]]:
        cfg = self.config
        return self._build_tiles_for_roi(
            self._full_frame_roi_xyxy(), cfg.full_frame_tile_rows, cfg.full_frame_tile_cols
        )

    def _local_roi_half_sizes(self, misses: int) -> Tuple[float, float]:
        cfg = self.config
        miss_count = max(0, int(misses))
        half_w = min(
            cfg.local_roi_max_half_w_px, cfg.local_roi_half_w_px + miss_count * cfg.local_roi_growth_per_miss_w_px
        )
        half_h = min(
            cfg.local_roi_max_half_h_px, cfg.local_roi_half_h_px + miss_count * cfg.local_roi_growth_per_miss_h_px
        )
        return float(half_w), float(half_h)

    def _local_search_bounds_xyxy(self, center_xy: np.ndarray) -> np.ndarray:
        base = self._base_roi_xyxy()
        if not self.config.full_frame_fallback_enabled:
            return base
        if base[0] <= center_xy[0] <= base[2] and base[1] <= center_xy[1] <= base[3]:
            return base
        return self._full_frame_roi_xyxy()

    def _local_roi_xyxy(self, center_xy: np.ndarray, misses: int = 0) -> np.ndarray:
        bounds = self._local_search_bounds_xyxy(center_xy)
        half_w, half_h = self._local_roi_half_sizes(misses)
        x1 = max(bounds[0], center_xy[0] - half_w)
        y1 = max(bounds[1], center_xy[1] - half_h)
        x2 = min(bounds[2], center_xy[0] + half_w)
        y2 = min(bounds[3], center_xy[1] + half_h)
        if x2 - x1 < 2:
            x2 = min(bounds[2], x1 + 2)
        if y2 - y1 < 2:
            y2 = min(bounds[3], y1 + 2)
        return np.array([x1, y1, x2, y2], dtype=np.float32)

    def _motion_score(self, frame_bgr: np.ndarray, box_xyxy: np.ndarray) -> float:
        if self.prev_gray is None:
            return 0.0
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        x1, y1, x2, y2 = [int(v) for v in clip_box_xyxy(box_xyxy, self.frame_width, self.frame_height)]
        if x2 <= x1 or y2 <= y1:
            return 0.0
        diff = cv2.absdiff(gray[y1:y2, x1:x2], self.prev_gray[y1:y2, x1:x2])
        return float(diff.mean())

    def _detect_in_roi(
        self,
        frame_bgr: np.ndarray,
        roi_xyxy: np.ndarray,
        upscale: float,
        score_min: float,
        source: str,
        tile_id: str,
    ) -> List[BallCandidate]:
        raw = self.detector.detect(frame_bgr, roi_xyxy, float(upscale), float(self.config.raw_threshold))
        return self._candidates_from_detections(frame_bgr, raw, score_min, source, tile_id)

    def _candidates_from_detections(
        self,
        frame_bgr: np.ndarray,
        raw: List[RoiDetection],
        score_min: float,
        source: str,
        tile_id: str,
    ) -> List[BallCandidate]:
        cfg = self.config
        out: List[BallCandidate] = []
        for det in raw:
            box_xyxy = clip_box_xyxy(det.bbox_xyxy, self.frame_width, self.frame_height)
            score = float(det.score)
            if score < float(score_min):
                continue
            w = float(box_xyxy[2] - box_xyxy[0])
            h = float(box_xyxy[3] - box_xyxy[1])
            area = w * h
            if not (
                cfg.ball_min_w_px <= w <= cfg.ball_max_w_px
                and cfg.ball_min_h_px <= h <= cfg.ball_max_h_px
                and cfg.ball_min_area_px2 <= area <= cfg.ball_max_area_px2
            ):
                continue
            center = np.array([(box_xyxy[0] + box_xyxy[2]) * 0.5, (box_xyxy[1] + box_xyxy[3]) * 0.5], dtype=np.float32)
            out.append(
                BallCandidate(
                    bbox_xyxy=box_xyxy,
                    score=score,
                    center_xy=center,
                    size_wh=np.array([w, h], dtype=np.float32),
                    area_px2=float(area),
                    motion_score=self._motion_score(frame_bgr, box_xyxy),
                    source=source,
                    tile_id=tile_id,
                )
            )
        return out

    def _nms(self, candidates: List[BallCandidate]) -> List[BallCandidate]:
        if not candidates:
            return []
        ranked = sorted(candidates, key=lambda c: (c.score, c.motion_score), reverse=True)
        kept: List[BallCandidate] = []
        for cand in ranked:
            if any(iou_xyxy(cand.bbox_xyxy, prev.bbox_xyxy) > self.config.nms_iou_threshold for prev in kept):
                continue
            kept.append(cand)
        return kept

    def _tiled_candidates(
        self,
        frame_bgr: np.ndarray,
        tiles: List[Tuple[str, np.ndarray]],
        upscale: float,
        score_min: float,
    ) -> List[BallCandidate]:
        all_candidates: List[BallCandidate] = []
        searched: List[Tuple[str, np.ndarray]] = []
        for tile_id, tile_xyxy in tiles:
            if self.field_of_play is not None and not self.field_of_play.overlaps_box(tile_xyxy):
                self.stats["field_of_play_tiles_skipped"] += 1
                continue
            searched.append((tile_id, tile_xyxy))
        if self.sweep_log is not None:
            self._tiles_searched = len(searched)
        if self.batch_tiles and (len(searched) > 1 or (searched and self.proposer is None)):
            raw_by_tile = self.detector.detect_batch(
                frame_bgr, [tile for _, tile in searched], float(upscale), float(self.config.raw_threshold)
            )
            for (tile_id, _), raw in zip(searched, raw_by_tile):
                all_candidates.extend(self._candidates_from_detections(frame_bgr, raw, score_min, "detection", tile_id))
        else:
            for tile_id, tile_xyxy in searched:
                all_candidates.extend(
                    self._detect_in_roi(
                        frame_bgr,
                        tile_xyxy,
                        upscale,
                        score_min,
                        "detection",
                        tile_id,
                    )
                )
        if self.field_of_play is not None:
            # Before NMS, so an off-pitch box cannot suppress an overlapping on-pitch one.
            on_pitch = [c for c in all_candidates if self.field_of_play.contains(*map(float, c.center_xy))]
            self.stats["field_of_play_candidates_dropped"] += len(all_candidates) - len(on_pitch)
            all_candidates = on_pitch
        return self._nms(all_candidates)

    def _global_candidates(self, frame_bgr: np.ndarray, trigger: str = "global") -> List[BallCandidate]:
        self.stats["global_sweeps"] += 1
        started = self._search_started()
        tiles = self._proposal_tiles(trigger, self._base_roi_xyxy(), self._build_tiles()[0][1])
        candidates = self._static_spot_filter(
            self._tiled_candidates(
                frame_bgr,
                self._build_tiles() if tiles is None else tiles,
                self.config.global_tile_upscale,
                self.config.global_score_min,
            )
        )
        self._log_search(trigger, started, candidates, self._tiles_searched, proposals=tiles is not None)
        return candidates

    def _full_frame_candidates(self, frame_bgr: np.ndarray, trigger: str = "full_frame") -> List[BallCandidate]:
        searched_before = self.proposer is not None and self._proposal_tiles_frame == self.current_frame_index
        tiles = self._proposal_tiles(trigger, self._full_frame_roi_xyxy(), self._build_full_frame_tiles()[0][1])
        if tiles == [] and searched_before:
            # Every proposal was searched already this frame (by the global search, at a lower score floor).
            return []
        self.stats["full_frame_sweeps"] += 1
        self.stats["fallback_frames"] += 1
        started = self._search_started()
        candidates = self._static_spot_filter(
            self._tiled_candidates(
                frame_bgr,
                self._build_full_frame_tiles() if tiles is None else tiles,
                self.config.full_frame_tile_upscale,
                self.config.full_frame_score_min,
            )
        )
        self._log_search(trigger, started, candidates, self._tiles_searched, proposals=tiles is not None)
        return candidates

    # --- opt-in ball proposer (config.proposer_enabled) ---

    def _proposal_tiles(
        self, trigger: str, roi_xyxy: np.ndarray, tile_xyxy: np.ndarray
    ) -> Optional[List[Tuple[str, np.ndarray]]]:
        """The crops a broad search runs in place of its tiles, or None for an ordinary search.

        Each crop has the size of the replaced search's tiles, so the ball model sees the scale it
        would have seen. Only proposals inside the replaced search's region count (the global sweep's
        region for a global search, the frame for a full-frame one), a proposal whose crop this frame
        has searched already is not searched again, and with the field-of-play filter a crop wholly
        off the pitch gives its place to the next proposal. With proposer_track_tile the first crop
        is where the camera last had the ball (a candidate on probation, or a held, new or unsure
        track): a ball that has stopped moving is not proposed, but a sweep that found it must find
        it again to confirm it.
        """
        if self.proposer is None:
            return None
        frame_index = self.current_frame_index
        interval = max(1, int(self.config.proposer_full_sweep_interval))
        last = self._last_full_sweep_frame
        if last is None or last == frame_index or frame_index - last >= interval:
            self._last_full_sweep_frame = frame_index
            self.stats["proposal_full_sweeps"] += 1
            return None
        top_k = int(self.config.proposer_top_k)
        # Ask for spare peaks: with the field-of-play filter, crops wholly off the pitch are dropped.
        proposals = self.proposer.propose(
            top_k * (3 if self.field_of_play is not None else 1), float(self.config.proposer_min_score)
        )
        if proposals is None:  # too few frames for the proposer yet
            self._last_full_sweep_frame = frame_index
            self.stats["proposal_full_sweeps"] += 1
            return None
        if self._proposal_tiles_frame != frame_index:
            self._proposal_tiles_frame = frame_index
            self._proposal_tiles_searched = []
        x0, y0, x1, y1 = [float(v) for v in roi_xyxy]
        tw, th = float(tile_xyxy[2] - tile_xyxy[0]), float(tile_xyxy[3] - tile_xyxy[1])
        centres: List[Tuple[str, float, float]] = []
        if self.config.proposer_track_tile:
            if self.pending_fallback is not None:
                last_seen = self.pending_fallback.candidate.center_xy
            elif self.state is not None:
                last_seen = self._predict_center()
            else:
                last_seen = None
            if last_seen is not None:
                centres.append(("track", float(last_seen[0]), float(last_seen[1])))
        centres += [(f"p{rank}", float(p.x_px), float(p.y_px)) for rank, p in enumerate(proposals)]
        tiles: List[Tuple[str, np.ndarray]] = []
        kept_proposals = 0
        for tile_id, x, y in centres:
            if tile_id != "track" and kept_proposals >= top_k:
                break
            if not (x0 <= x <= x1 and y0 <= y <= y1):
                continue
            if any(t[0] <= x <= t[2] and t[1] <= y <= t[3] for t in self._proposal_tiles_searched):
                continue  # inside a crop already searched this frame
            cx1 = min(max(x0, x - tw / 2), x1 - tw)
            cy1 = min(max(y0, y - th / 2), y1 - th)
            tile = np.array([cx1, cy1, cx1 + tw, cy1 + th], dtype=np.float32)
            if self.field_of_play is not None and not self.field_of_play.overlaps_box(tile):
                continue  # off the pitch: the search would skip it, so it does not take a proposal's place
            self._proposal_tiles_searched.append(tile)
            tiles.append((tile_id, tile))
            kept_proposals += tile_id != "track"
        self.stats["proposal_searches"] += 1
        self.stats["proposal_tiles"] += len(tiles)
        return tiles

    # --- opt-in search log (log_sweeps) ---

    def _search_started(self) -> Tuple[float, int]:
        if self.sweep_log is None:
            return 0.0, 0
        return time.perf_counter(), int(self.stats["static_spots_created"])

    def _log_search(
        self,
        trigger: str,
        started: Tuple[float, int],
        candidates: List[BallCandidate],
        tiles: int,
        proposals: bool = False,
    ) -> None:
        if self.sweep_log is None:
            return
        record: Dict[str, object] = {
            "trigger": trigger,
            "tiles": int(tiles),
            "candidates": len(candidates),
            "ms": round((time.perf_counter() - started[0]) * 1000.0, 2),
            "new_static_spots": int(self.stats["static_spots_created"]) - started[1],
        }
        if proposals:
            record["proposals"] = True  # ran on the proposer's crops, not the tile grid
        self._frame_searches.append(record)

    def _log_state(self) -> Dict[str, object]:
        state = self.state
        return {
            "track_id": int(state.track_id + self.config.ball_track_id_offset) if state is not None else None,
            "mode": state.mode.value if state is not None else TrackMode.IDLE.value,
            "hits": int(state.hits) if state is not None else 0,
            "misses": int(state.misses) if state is not None else 0,
            "conf": round(float(state.confidence), 4) if state is not None else None,
            "track_xy": [round(float(v), 1) for v in state.center_xy] if state is not None else None,
            "since_ball": int(self.frames_since_confirmed_ball),
            "pending": self.pending_fallback is not None,
        }

    def _flush_search_log(
        self,
        frame_index: int,
        state_at_start: Dict[str, object],
        picked: Optional[BallCandidate],
        taken: Optional[BallCandidate],
        observation: Optional[BallTrackObservation],
    ) -> None:
        """File this frame's searches. The frame's pick (if any) came from its last search other than
        the survey: each later search in a branch runs only while nothing is selected."""
        assert self.sweep_log is not None
        staged = self.pending_fallback is not None and int(self.pending_fallback.frame_index) == int(frame_index)
        if taken is not None and observation is not None:
            outcome = "ball"
        elif taken is not None:
            outcome = "static_reset"  # taken, then the track was dropped as a static lock
        elif staged:
            outcome = "probation"  # staged, or still on probation: confirmed (or not) next frame
        elif picked is not None:
            outcome = "picked_dropped"
        else:
            outcome = "none"
        last = max((i for i, s in enumerate(self._frame_searches) if s["trigger"] != "survey"), default=None)
        for i, search in enumerate(self._frame_searches):
            record: Dict[str, object] = {"frame": int(frame_index), **search, "outcome": "none"}
            if i == last:
                record["outcome"] = outcome
                chosen = taken if taken is not None else (self.pending_fallback.candidate if staged else picked)
                if chosen is not None and outcome != "none":
                    record["tile"] = chosen.tile_id
                    record["score"] = round(float(chosen.score), 4)
                    record["xy"] = [round(float(v), 1) for v in chosen.center_xy]
                if outcome == "ball":
                    # The track the candidate went to, and whether the frame reports a ball.
                    record["ball_track_id"] = int(observation.track_id)
                    record["confirmed"] = bool(observation.confirmed)
            record.update(state_at_start)
            self.sweep_log.append(record)
        self._frame_searches = []

    # --- static-spot memory (config.static_spot_memory_enabled) ---

    def _static_spot_at(self, x: float, y: float) -> Optional[Dict[str, float]]:
        radius = float(self.config.static_spot_radius_px)
        for spot in self.static_spots:
            if float(np.hypot(x - spot["x"], y - spot["y"])) <= radius:
                return spot
        return None

    def _observe_static_candidates(self, candidates: List[BallCandidate]) -> None:
        """Accumulate where candidates appear; promote spots that never move to static spots."""
        cfg = self.config
        if float(cfg.static_spot_still_fraction) > 0.0:
            self._observe_static_candidates_mostly_still(candidates)
            return
        frame_index = int(self.current_frame_index)
        for candidate in candidates:
            x, y = float(candidate.center_xy[0]), float(candidate.center_xy[1])
            spot = self._static_spot_at(x, y)
            if spot is not None:
                spot["last"] = frame_index
                continue
            cell = next(
                (
                    c
                    for c in self.static_cells
                    if float(np.hypot(x - c["cx"], y - c["cy"])) <= float(cfg.static_spot_cell_px)
                ),
                None,
            )
            if cell is None:
                self.static_cells.append(
                    {
                        "cx": x,
                        "cy": y,
                        "x0": x,
                        "x1": x,
                        "y0": y,
                        "y1": y,
                        "first": frame_index,
                        "last": frame_index,
                        "hits": 1,
                    }
                )
                continue
            x0, x1 = min(cell["x0"], x), max(cell["x1"], x)
            y0, y1 = min(cell["y0"], y), max(cell["y1"], y)
            if max(x1 - x0, y1 - y0) > float(cfg.static_spot_max_wander_px):
                # It moved: start this cell over from the new position.
                cell.update({"cx": x, "cy": y, "x0": x, "x1": x, "y0": y, "y1": y, "first": frame_index, "hits": 0})
                x0, x1, y0, y1 = x, x, y, y
            cell.update({"x0": x0, "x1": x1, "y0": y0, "y1": y1, "last": frame_index, "hits": cell["hits"] + 1})
            if cell["last"] - cell["first"] >= int(cfg.static_spot_min_frames) and cell["hits"] >= int(
                cfg.static_spot_min_hits
            ):
                spot = {"x": (x0 + x1) / 2.0, "y": (y0 + y1) / 2.0, "first": cell["first"], "last": frame_index}
                self.static_spots.append(spot)
                self.static_spot_history.append(spot)
                self.static_cells.remove(cell)
                self.stats["static_spots_created"] += 1

    def _observe_static_candidates_mostly_still(self, candidates: List[BallCandidate]) -> None:
        """static_spot_still_fraction > 0: a place keeps its sightings since it was first seen, starts over when
        fewer than that share of them lie within static_spot_max_wander_px of their median, and becomes a spot
        when it has lasted static_spot_min_frames. A stray sighting alone does not start it over. With
        static_spot_split_neighbours, off the pitch, a second still object inside a place leaves as a place of its
        own instead of starting it over (``_split_still_neighbour``)."""
        cfg = self.config
        frame_index = int(self.current_frame_index)
        split = bool(cfg.static_spot_split_neighbours)
        for candidate in candidates:
            x, y = float(candidate.center_xy[0]), float(candidate.center_xy[1])
            spot = self._static_spot_at(x, y)
            if spot is not None:
                spot["last"] = frame_index
                continue
            cell = next(
                (
                    c
                    for c in self.static_cells
                    if float(np.hypot(x - c["cx"], y - c["cy"])) <= float(cfg.static_spot_cell_px)
                ),
                None,
            )
            if cell is None:
                self.static_cells.append(
                    {
                        "cx": x,
                        "cy": y,
                        "first": frame_index,
                        "last": frame_index,
                        "hits": 1,
                        "seen": [(x, y, frame_index)],
                    }
                )
                continue
            cell["seen"].append((x, y, frame_index))
            cell.update({"last": frame_index, "hits": len(cell["seen"])})
            # Judged now and then (every static_spot_survey_interval frames): a locked object is sighted every frame.
            if frame_index - int(cell.get("checked", cell["first"])) < max(1, int(cfg.static_spot_survey_interval)):
                continue
            cell["checked"] = frame_index
            xy = np.asarray(cell["seen"], dtype=np.float64)
            cx, cy = float(np.median(xy[:, 0])), float(np.median(xy[:, 1]))
            still = np.hypot(xy[:, 0] - cx, xy[:, 1] - cy) <= float(cfg.static_spot_max_wander_px)
            needed = float(cfg.static_spot_still_fraction)
            if self.still_guard is not None and self.still_guard.contains(cx, cy):
                needed = 1.0  # on the pitch: every sighting, as the strict rule
            if float(still.mean()) < needed:
                if not (split and needed < 1.0 and self._split_still_neighbour(cell, xy, still, needed)):
                    # It moved: start this place over from the new position.
                    cell.update(
                        {
                            "cx": x,
                            "cy": y,
                            "first": frame_index,
                            "checked": frame_index,
                            "hits": 1,
                            "seen": [(x, y, frame_index)],
                        }
                    )
                    continue
                xy = np.asarray(cell["seen"], dtype=np.float64)
                cx, cy = float(np.median(xy[:, 0])), float(np.median(xy[:, 1]))
            cell.update({"cx": cx, "cy": cy})
            if frame_index - int(cell["first"]) >= int(cfg.static_spot_min_frames) and len(cell["seen"]) >= int(
                cfg.static_spot_min_hits
            ):
                spot = {"x": cx, "y": cy, "first": cell["first"], "last": frame_index}
                self.static_spots.append(spot)
                self.static_spot_history.append(spot)
                self.static_cells.remove(cell)
                self.stats["static_spots_created"] += 1

    def _split_still_neighbour(self, cell: Dict[str, Any], seen: np.ndarray, still: np.ndarray, needed: float) -> bool:
        """A place off the pitch that is not still enough because a second still object lies within
        static_spot_cell_px of it hands that object's sightings to a place of its own (an existing place within
        static_spot_max_wander_px of them, or a new one), dated from their first sighting, and is then judged
        without them. The sightings not still around the place's median must mostly (and at least
        static_spot_min_hits of them) lie within static_spot_max_wander_px of their own median; scattered ones mean
        the object moved, and the place starts over as before. Sightings keep going to the first place within
        static_spot_cell_px, so the neighbour's place grows by these hand-overs until the first place is learned;
        a moving ball's sightings are never carved into small places that each look still."""
        cfg = self.config
        others = np.flatnonzero(~still)
        if len(others) < int(cfg.static_spot_min_hits):
            return False
        ox, oy = float(np.median(seen[others, 0])), float(np.median(seen[others, 1]))
        wander = float(cfg.static_spot_max_wander_px)
        theirs = others[np.hypot(seen[others, 0] - ox, seen[others, 1] - oy) <= wander]
        if len(theirs) < max(int(cfg.static_spot_min_hits), 0.5 * len(others)):
            return False
        mine = np.setdiff1d(np.arange(len(seen)), theirs)
        if float(still[mine].mean()) < needed:
            return False
        moved = [tuple(row) for row in seen[theirs].tolist()]
        home = next(
            (c for c in self.static_cells if c is not cell and float(np.hypot(c["cx"] - ox, c["cy"] - oy)) <= wander),
            None,
        )
        if home is None:
            self.static_cells.append(
                {
                    "cx": ox,
                    "cy": oy,
                    "first": int(seen[theirs, 2].min()),
                    "last": int(seen[theirs, 2].max()),
                    "checked": int(self.current_frame_index),
                    "hits": len(moved),
                    "seen": moved,
                }
            )
        else:
            home["seen"].extend(moved)
            home.update(
                {
                    "first": min(int(home["first"]), int(seen[theirs, 2].min())),
                    "last": max(int(home["last"]), int(seen[theirs, 2].max())),
                    "hits": len(home["seen"]),
                }
            )
        cell.update(
            {"first": int(seen[mine, 2].min()), "seen": [tuple(row) for row in seen[mine].tolist()], "hits": len(mine)}
        )
        self.stats["static_spot_neighbour_splits"] = int(self.stats.get("static_spot_neighbour_splits", 0)) + 1
        return True

    def _expire_static_state(self, frame_index: int) -> None:
        ttl = int(self.config.static_spot_ttl_frames)
        kept = [spot for spot in self.static_spots if frame_index - spot["last"] <= ttl]
        self.stats["static_spots_expired"] += len(self.static_spots) - len(kept)
        self.static_spots = kept
        self.static_cells = [cell for cell in self.static_cells if frame_index - cell["last"] <= ttl]

    def _has_recent_competitor(self) -> bool:
        """A non-static candidate seen recently. Cells are only the not-yet-static places, so a spot
        promoted from its own cell cannot count as its own competitor."""
        window = int(self.config.static_spot_competitor_window_frames)
        return any(int(self.current_frame_index) - int(cell["last"]) <= window for cell in self.static_cells)

    def _static_spot_filter(self, candidates: List[BallCandidate]) -> List[BallCandidate]:
        if not self.config.static_spot_memory_enabled:
            return candidates
        self._observe_static_candidates(candidates)
        if not self.static_spots or (self.config.static_spot_require_competitor and not self._has_recent_competitor()):
            return candidates
        kept = [c for c in candidates if self._static_spot_at(float(c.center_xy[0]), float(c.center_xy[1])) is None]
        self.stats["static_spot_suppressed_candidates"] += len(candidates) - len(kept)
        return kept

    def _static_spot_survey(self, frame_bgr: np.ndarray, frame_index: int) -> None:
        """While a track is held, look at the whole frame now and then so static locks can be seen."""
        interval = max(1, int(self.config.static_spot_survey_interval))
        if self.state is None or frame_index % interval != 0:
            return
        self.stats["static_spot_surveys"] += 1
        started = self._search_started()
        candidates = self._tiled_candidates(
            frame_bgr,
            self._build_full_frame_tiles(),
            self.config.full_frame_tile_upscale,
            self.config.full_frame_score_min,
        )
        self._observe_static_candidates(candidates)
        self._log_search("survey", started, candidates, self._tiles_searched)

    def _local_candidates(
        self,
        frame_bgr: np.ndarray,
        predicted_center: np.ndarray,
        misses: int,
        trigger: str = "local",
    ) -> Tuple[List[BallCandidate], np.ndarray, Tuple[float, float]]:
        self.stats["local_searches"] += 1
        started = self._search_started()
        half_w, half_h = self._local_roi_half_sizes(misses)
        if half_w > self.config.local_roi_half_w_px or half_h > self.config.local_roi_half_h_px:
            self.stats["expanded_local_searches"] += 1
        self.stats["max_local_half_w_px"] = max(float(self.stats["max_local_half_w_px"]), float(half_w))
        self.stats["max_local_half_h_px"] = max(float(self.stats["max_local_half_h_px"]), float(half_h))

        roi_xyxy = self._local_roi_xyxy(predicted_center, misses)
        candidates = self._detect_in_roi(
            frame_bgr,
            roi_xyxy,
            self.config.local_roi_upscale,
            self.config.local_score_min,
            "detection",
            "local",
        )
        candidates = self._static_spot_filter(self._nms(candidates))
        self._log_search(trigger, started, candidates, 1)
        return candidates, roi_xyxy, (half_w, half_h)

    def _append_trace(self) -> None:
        if self.state is None:
            return
        self.state.trace_xy.append((float(self.state.center_xy[0]), float(self.state.center_xy[1])))
        if len(self.state.trace_xy) > self.config.trace_history:
            self.state.trace_xy = self.state.trace_xy[-self.config.trace_history :]

    def _append_detection_history(self, frame_index: int, candidate: BallCandidate) -> None:
        if self.state is None:
            return
        self.state.detection_history.append(
            DetectionPoint(
                frame_index=int(frame_index),
                center_xy=candidate.center_xy.copy(),
                area_px2=float(candidate.area_px2),
                score=float(candidate.score),
            )
        )
        if len(self.state.detection_history) > self.config.static_invalid_history:
            self.state.detection_history = self.state.detection_history[-self.config.static_invalid_history :]

    def _invalid_static_track(self) -> bool:
        if self.state is None:
            return False
        hist = self.state.detection_history
        if len(hist) < self.config.static_invalid_min_hits:
            return False
        xs = [float(p.center_xy[0]) for p in hist]
        ys = [float(p.center_xy[1]) for p in hist]
        areas = [float(p.area_px2) for p in hist]
        scores = [float(p.score) for p in hist]
        span = float(np.hypot(max(xs) - min(xs), max(ys) - min(ys)))
        mean_area = float(sum(areas) / len(areas))
        mean_score = float(sum(scores) / len(scores))
        return (
            span <= self.config.static_invalid_max_span_px
            and mean_area <= self.config.static_invalid_max_mean_area_px2
            and mean_score <= self.config.static_invalid_max_mean_score
        )

    def _clone_track_state(self, state: BallTrackState) -> BallTrackState:
        return BallTrackState(
            track_id=int(state.track_id),
            center_xy=state.center_xy.copy(),
            velocity_xy=state.velocity_xy.copy(),
            size_wh=state.size_wh.copy(),
            confidence=float(state.confidence),
            mode=state.mode,
            hits=int(state.hits),
            misses=int(state.misses),
            age=int(state.age),
            trace_xy=list(state.trace_xy),
            detection_history=[
                DetectionPoint(
                    frame_index=int(point.frame_index),
                    center_xy=point.center_xy.copy(),
                    area_px2=float(point.area_px2),
                    score=float(point.score),
                )
                for point in state.detection_history
            ],
            consecutive_high_score_hits=int(state.consecutive_high_score_hits),
        )

    def _prune_recoverable_track(self, frame_index: int) -> None:
        if self.recoverable_track is None:
            return
        gap = int(frame_index) - int(self.recoverable_track.frame_index)
        if gap > int(self.config.rejoin_max_gap_frames):
            self.recoverable_track = None

    def _recoverable_track_matches(self, candidate: BallCandidate, frame_index: int) -> bool:
        if self.recoverable_track is None:
            return False
        gap = int(frame_index) - int(self.recoverable_track.frame_index)
        if gap <= 0 or gap > int(self.config.rejoin_max_gap_frames):
            return False
        recoverable = self.recoverable_track.state
        expected_center = recoverable.center_xy + recoverable.velocity_xy * float(gap)
        dist = float(np.linalg.norm(candidate.center_xy - expected_center))
        max_dist = float(self.config.rejoin_max_dist_px) + max(0, gap - 1) * float(
            self.config.assoc_dist_growth_per_miss_px
        )
        if dist > max_dist:
            return False

        prev_area = max(1.0, float(recoverable.size_wh[0] * recoverable.size_wh[1]))
        curr_area = max(1.0, float(candidate.area_px2))
        ratio = max(prev_area, curr_area) / min(prev_area, curr_area)
        if ratio > float(self.config.rejoin_max_size_ratio):
            return False

        observed_motion = candidate.center_xy - recoverable.center_xy
        expected_speed = float(np.linalg.norm(recoverable.velocity_xy))
        if expected_speed >= float(self.config.rejoin_direction_min_speed_px):
            alignment = self._direction_alignment(
                recoverable.velocity_xy,
                observed_motion,
                self.config.rejoin_direction_min_speed_px,
            )
            if alignment is not None and alignment < float(self.config.rejoin_direction_cos_min):
                return False

            expected_disp = max(1e-6, expected_speed * float(gap))
            observed_disp = float(np.linalg.norm(observed_motion))
            if observed_disp > expected_disp * float(self.config.rejoin_speed_ratio_max):
                return False

        return True

    def _reset(self, frame_index: Optional[int] = None, allow_rejoin: bool = True) -> None:
        post_track_loss_cooldown_activated = (
            self.config.strict_no_ball_gate_enabled
            and self.state is not None
            and frame_index is not None
            and self.state.hits >= int(self.config.post_track_loss_broad_search_min_hits)
            and int(self.config.post_track_loss_broad_search_cooldown_frames) > 0
        )
        if post_track_loss_cooldown_activated:
            self.post_track_loss_broad_search_cooldown_until = max(
                int(self.post_track_loss_broad_search_cooldown_until),
                int(frame_index) + int(self.config.post_track_loss_broad_search_cooldown_frames),
            )
            if not self.config.post_track_loss_allow_rejoin:
                allow_rejoin = False
        if allow_rejoin and self.state is not None and frame_index is not None:
            self.recoverable_track = RecoverableTrack(
                state=self._clone_track_state(self.state),
                frame_index=int(frame_index),
                reset_counted=True,
            )
        elif not allow_rejoin:
            self.recoverable_track = None
        self.state = None
        self.pending_fallback = None
        self.pending_commit_context = None
        self.stats["raw_track_resets"] += 1
        self.stats["net_track_resets"] += 1
        self.stats["track_resets"] = int(self.stats["net_track_resets"])

    def _full_frame_reacquire_blocked_by_exit(self, frame_index: int) -> bool:
        if not self.config.exit_gate_enabled:
            return False
        return int(frame_index) <= int(self.frame_exit_cooldown_until)

    def _broad_search_blocked_after_track_loss(
        self, frame_index: int, candidate: Optional[BallCandidate] = None
    ) -> bool:
        if not self.config.strict_no_ball_gate_enabled:
            return False
        if int(frame_index) > int(self.post_track_loss_broad_search_cooldown_until):
            return False
        if candidate is not None and float(candidate.score) >= float(
            self.config.post_track_loss_broad_search_score_min
        ):
            self.stats["post_track_loss_high_conf_overrides"] += 1
            return False
        self.stats["post_track_loss_broad_search_blocks"] += 1
        return True

    def _motion_exits_bounds(
        self,
        center_xy: np.ndarray,
        velocity_xy: np.ndarray,
        bounds_xyxy: np.ndarray,
    ) -> bool:
        margin = max(0.0, float(self.config.exit_edge_margin_px))
        min_speed = max(0.0, float(self.config.exit_min_outward_speed_px))
        x0, y0, x1, y1 = [float(v) for v in bounds_xyxy]
        x, y = [float(v) for v in center_xy]
        vx, vy = [float(v) for v in velocity_xy]

        return (
            (x <= x0 + margin and vx <= -min_speed)
            or (x >= x1 - margin and vx >= min_speed)
            or (y <= y0 + margin and vy <= -min_speed)
            or (y >= y1 - margin and vy >= min_speed)
            or (x < x0 and vx < 0.0)
            or (x > x1 and vx > 0.0)
            or (y < y0 and vy < 0.0)
            or (y > y1 and vy > 0.0)
        )

    def _track_likely_exiting_frame(self, center_xy: Optional[np.ndarray] = None) -> bool:
        if not self.config.exit_gate_enabled or self.state is None:
            return False
        if self.state.hits < self.config.min_confirm_hits:
            return False
        center = self.state.center_xy if center_xy is None else np.asarray(center_xy, dtype=np.float32)
        return self._motion_exits_bounds(center, self.state.velocity_xy, self._frame_bounds_xyxy())

    def _reset_for_frame_exit(self, frame_index: int) -> None:
        self.stats["frame_exit_resets"] += 1
        self.frame_exit_cooldown_until = int(frame_index) + max(0, int(self.config.exit_full_frame_cooldown_frames))
        self._reset(frame_index=frame_index, allow_rejoin=bool(self.config.exit_reset_allow_rejoin))

    def _predict_center(self) -> Optional[np.ndarray]:
        if self.state is None:
            return None
        return self.state.center_xy + self.state.velocity_xy

    def _continuity_gate_active(self) -> bool:
        return bool(self.config.continuity_confirm_gate_enabled)

    def _is_continuity_confirmed(self) -> bool:
        if self.state is None:
            return False
        if not self._continuity_gate_active():
            return self.state.hits >= self.config.min_confirm_hits
        return (
            self.state.hits >= self.config.min_confirm_hits
            and len(self.state.detection_history) >= self.config.min_confirm_hits
        )

    def _track_meets_confirm_threshold(self) -> bool:
        if self.state is None:
            return False
        return self.state.hits >= self.config.min_confirm_hits

    def _predict_center_for_association(self) -> Optional[np.ndarray]:
        if self.state is None:
            return None
        if (
            self._continuity_gate_active()
            and self._is_continuity_confirmed()
            and len(self.state.detection_history) >= 2
        ):
            window = max(2, int(self.config.continuity_confirm_predict_window))
            points = self.state.detection_history[-window:]
            if len(points) >= 2:
                last = points[-1]
                prev = points[-2]
                dt = max(1, int(last.frame_index - prev.frame_index))
                velocity = (last.center_xy - prev.center_xy) / float(dt)
                return last.center_xy + velocity
        return self._predict_center()

    def _update_high_score_streak(self, score: float) -> None:
        if self.state is None or not self._continuity_gate_active():
            return
        if float(score) >= float(self.config.continuity_confirm_min_score):
            self.state.consecutive_high_score_hits += 1
        else:
            if int(self.state.consecutive_high_score_hits) > 0:
                self.stats["continuity_score_streak_resets"] += 1
            self.state.consecutive_high_score_hits = 0

    def _continuity_rejects_candidate(self, candidate: BallCandidate, predicted_center: np.ndarray) -> bool:
        if not self._continuity_gate_active() or not self._is_continuity_confirmed():
            return False
        dist = float(np.linalg.norm(candidate.center_xy - predicted_center))
        if dist > float(self.config.continuity_confirm_max_jump_px):
            self.stats["continuity_jump_rejects"] += 1
            return True
        return False

    def _predicted_bbox(self) -> Optional[np.ndarray]:
        if self.state is None:
            return None
        half = self.state.size_wh * 0.5
        bbox = np.array(
            [
                self.state.center_xy[0] - half[0],
                self.state.center_xy[1] - half[1],
                self.state.center_xy[0] + half[0],
                self.state.center_xy[1] + half[1],
            ],
            dtype=np.float32,
        )
        return clip_box_xyxy(bbox, self.frame_width, self.frame_height)

    def _last_detection_center(self) -> Optional[np.ndarray]:
        if self.state is None or not self.state.detection_history:
            return None
        return self.state.detection_history[-1].center_xy.copy()

    def _recent_speed(self) -> float:
        if self.state is None or len(self.state.detection_history) < 2:
            return 0.0
        points = self.state.detection_history[-4:]
        deltas: List[float] = []
        for left, right in zip(points[:-1], points[1:]):
            dt = max(1, int(right.frame_index - left.frame_index))
            dist = float(np.linalg.norm(right.center_xy - left.center_xy))
            deltas.append(dist / float(dt))
        return float(sum(deltas) / len(deltas)) if deltas else 0.0

    def _size_consistency(self, candidate: BallCandidate) -> float:
        if self.state is None:
            return 1.0
        prev_area = max(1.0, float(self.state.size_wh[0] * self.state.size_wh[1]))
        curr_area = max(1.0, float(candidate.area_px2))
        ratio = max(prev_area, curr_area) / min(prev_area, curr_area)
        if ratio >= self.config.max_size_ratio:
            return -1.0
        return max(0.0, 1.0 - (ratio - 1.0) / max(1e-6, self.config.max_size_ratio - 1.0))

    def _direction_alignment(
        self,
        reference_motion: np.ndarray,
        candidate_motion: np.ndarray,
        min_speed_px: float,
    ) -> Optional[float]:
        ref = np.asarray(reference_motion, dtype=np.float32)
        cand = np.asarray(candidate_motion, dtype=np.float32)
        ref_norm = float(np.linalg.norm(ref))
        cand_norm = float(np.linalg.norm(cand))
        if ref_norm < float(min_speed_px) or cand_norm < 1e-6:
            return None
        cosine = float(np.dot(ref, cand) / max(1e-6, ref_norm * cand_norm))
        return max(-1.0, min(1.0, cosine))

    def _rank_global(self, candidates: List[BallCandidate]) -> Optional[BallCandidate]:
        if not candidates:
            return None
        scored: List[Tuple[float, BallCandidate]] = []
        for cand in candidates:
            motion_norm = min(cand.motion_score / self.config.motion_norm, 1.0)
            if cand.score < self.config.global_score_min and cand.motion_score < self.config.acquire_min_motion:
                continue
            rank = 1.20 * cand.score + 0.25 * motion_norm
            scored.append((rank, cand))
        if not scored:
            return None
        scored.sort(key=lambda item: item[0], reverse=True)
        return scored[0][1]

    def _rank_for_update(
        self,
        candidates: List[BallCandidate],
        predicted_center: np.ndarray,
        misses: int,
        reacquire: bool = False,
    ) -> Optional[BallCandidate]:
        if not candidates:
            return None
        max_dist = self.config.max_assoc_dist_px + misses * self.config.assoc_dist_growth_per_miss_px
        last_detection_center = self._last_detection_center() if reacquire else None
        reference_velocity = self.state.velocity_xy.copy() if reacquire and self.state is not None else None
        ranked: List[Tuple[float, BallCandidate]] = []
        for cand in candidates:
            dist = float(np.linalg.norm(cand.center_xy - predicted_center))
            if self._continuity_rejects_candidate(cand, predicted_center):
                continue
            if dist > max_dist:
                continue
            if dist > self.config.max_speed_px_per_frame * max(1, misses + 1):
                continue
            if reacquire and cand.score < self.config.reacquire_score_min:
                continue
            size_score = self._size_consistency(cand)
            if size_score < 0:
                continue
            closeness = max(0.0, 1.0 - dist / max_dist)
            motion_norm = min(cand.motion_score / self.config.motion_norm, 1.0)
            rank = 1.00 * cand.score + 0.60 * closeness + 0.15 * size_score + 0.12 * motion_norm
            if last_detection_center is not None:
                jump = float(np.linalg.norm(cand.center_xy - last_detection_center))
                reseed_dist = max(1e-6, float(self.config.reacquire_reseed_dist_px))
                if jump <= reseed_dist:
                    continuity = max(0.0, 1.0 - jump / reseed_dist)
                    rank += float(self.config.reacquire_same_track_bonus) * continuity
                else:
                    overshoot = min(1.0, (jump - reseed_dist) / reseed_dist)
                    rank -= float(self.config.reacquire_new_track_penalty) * overshoot
                if reference_velocity is not None:
                    alignment = self._direction_alignment(
                        reference_velocity,
                        cand.center_xy - last_detection_center,
                        self.config.reacquire_direction_min_speed_px,
                    )
                    if alignment is not None:
                        if alignment >= 0.0:
                            rank += float(self.config.reacquire_direction_bonus) * alignment
                        else:
                            rank -= float(self.config.reacquire_opposite_direction_penalty) * abs(alignment)
            ranked.append((rank, cand))
        if not ranked:
            return None
        ranked.sort(key=lambda item: item[0], reverse=True)
        return ranked[0][1]

    def _clear_pending_fallback(self) -> None:
        self.pending_fallback = None

    def _capture_pending_commit_context(self) -> None:
        if self.pending_fallback is None:
            self.pending_commit_context = None
            return
        pending = self.pending_fallback
        self.pending_commit_context = PendingCommitContext(
            first_frame_index=int(pending.first_frame_index),
            first_center_xy=pending.first_center_xy.copy(),
            first_area_px2=float(pending.first_area_px2),
            first_score=float(pending.first_score),
            hits=int(pending.hits),
        )

    def _pending_fallback_matches(self, candidate: BallCandidate, frame_index: int, from_reacquire: bool) -> bool:
        if self.pending_fallback is None:
            return False
        pending = self.pending_fallback
        if int(frame_index) - int(pending.frame_index) != 1:
            return False
        if bool(pending.from_reacquire) != bool(from_reacquire):
            return False
        dist = float(np.linalg.norm(candidate.center_xy - pending.candidate.center_xy))
        if dist > float(self.config.fallback_probation_max_dist_px):
            return False
        prev_area = max(1.0, float(pending.candidate.area_px2))
        curr_area = max(1.0, float(candidate.area_px2))
        ratio = max(prev_area, curr_area) / min(prev_area, curr_area)
        return ratio <= float(self.config.max_size_ratio)

    def _pending_fallback_ready_to_commit(self) -> bool:
        if self.pending_fallback is None:
            return False
        pending = self.pending_fallback
        if int(pending.hits) < max(1, int(pending.probation_frames)):
            return False
        min_disp = max(0.0, float(self.config.candidate_probation_min_total_displacement_px))
        min_motion = max(0.0, float(self.config.candidate_probation_min_motion_score))
        if min_disp <= 0.0 and min_motion <= 0.0:
            return True
        total_disp = float(np.linalg.norm(pending.candidate.center_xy - pending.first_center_xy))
        displacement_ok = min_disp > 0.0 and total_disp >= min_disp
        motion_ok = min_motion > 0.0 and float(pending.max_motion_score) >= min_motion
        return displacement_ok or motion_ok

    def _pending_fallback_expired(self, frame_index: int) -> bool:
        if self.pending_fallback is None:
            return False
        max_frames = max(
            int(self.pending_fallback.probation_frames),
            int(self.config.candidate_probation_max_frames),
        )
        age = int(frame_index) - int(self.pending_fallback.first_frame_index) + 1
        return age >= max_frames

    def _replace_pending_fallback(
        self,
        candidate: BallCandidate,
        frame_index: int,
        from_reacquire: bool,
        from_cold_start_full_frame: bool,
        search_scope: str,
        probation_frames: int,
    ) -> None:
        self.pending_fallback = PendingFallbackCandidate(
            candidate=candidate,
            frame_index=int(frame_index),
            first_frame_index=int(frame_index),
            first_center_xy=candidate.center_xy.copy(),
            first_area_px2=float(candidate.area_px2),
            first_score=float(candidate.score),
            max_motion_score=float(candidate.motion_score),
            hits=1,
            from_reacquire=bool(from_reacquire),
            from_cold_start_full_frame=bool(from_cold_start_full_frame),
            search_scope=str(search_scope),
            probation_frames=max(1, int(probation_frames)),
        )
        self.stats["candidate_probation_starts"] += 1

    def _update_pending_fallback(self, candidate: BallCandidate, frame_index: int) -> None:
        assert self.pending_fallback is not None
        pending = self.pending_fallback
        self.pending_fallback = PendingFallbackCandidate(
            candidate=candidate,
            frame_index=int(frame_index),
            first_frame_index=int(pending.first_frame_index),
            first_center_xy=pending.first_center_xy.copy(),
            first_area_px2=float(pending.first_area_px2),
            first_score=float(pending.first_score),
            max_motion_score=max(float(pending.max_motion_score), float(candidate.motion_score)),
            hits=int(pending.hits) + 1,
            from_reacquire=bool(pending.from_reacquire),
            from_cold_start_full_frame=bool(pending.from_cold_start_full_frame),
            search_scope=str(pending.search_scope),
            probation_frames=int(pending.probation_frames),
        )

    def _stage_or_commit_fallback_candidate(
        self,
        candidate: BallCandidate,
        frame_index: int,
        from_reacquire: bool,
        from_cold_start_full_frame: bool,
        search_scope: str,
        probation_frames: Optional[int] = None,
    ) -> Tuple[Optional[BallCandidate], bool, bool, str]:
        probation_frames = max(
            1,
            int(self.config.fallback_probation_frames if probation_frames is None else probation_frames),
        )
        if probation_frames <= 1:
            self._clear_pending_fallback()
            return candidate, from_reacquire, from_cold_start_full_frame, search_scope

        if self._pending_fallback_matches(candidate, frame_index, from_reacquire):
            self._update_pending_fallback(candidate, frame_index)
            if self._pending_fallback_ready_to_commit():
                committed = self.pending_fallback
                self._capture_pending_commit_context()
                self._clear_pending_fallback()
                self.stats["candidate_probation_commits"] += 1
                return (
                    committed.candidate,
                    bool(committed.from_reacquire),
                    bool(committed.from_cold_start_full_frame),
                    str(committed.search_scope),
                )
            if self._pending_fallback_expired(frame_index):
                self._clear_pending_fallback()
                self.stats["candidate_probation_rejects"] += 1
            return None, from_reacquire, from_cold_start_full_frame, search_scope

        self._replace_pending_fallback(
            candidate,
            frame_index,
            from_reacquire=from_reacquire,
            from_cold_start_full_frame=from_cold_start_full_frame,
            search_scope=search_scope,
            probation_frames=probation_frames,
        )
        return None, from_reacquire, from_cold_start_full_frame, search_scope

    def _match_pending_candidate(
        self,
        candidates: List[BallCandidate],
        frame_index: int,
        from_reacquire: bool,
    ) -> Optional[BallCandidate]:
        matches = [cand for cand in candidates if self._pending_fallback_matches(cand, frame_index, from_reacquire)]
        if not matches:
            return None
        if self.pending_fallback is None:
            return None
        matches.sort(
            key=lambda cand: (
                -float(cand.score),
                float(np.linalg.norm(cand.center_xy - self.pending_fallback.candidate.center_xy)),
            )
        )
        return matches[0]

    def _confirm_pending_fallback(
        self,
        frame_bgr: np.ndarray,
        frame_index: int,
    ) -> Tuple[
        Optional[BallCandidate],
        Optional[bool],
        Optional[bool],
        Optional[str],
        Optional[np.ndarray],
        Optional[Tuple[float, float]],
    ]:
        if self.pending_fallback is None:
            return None, None, None, None, None, None

        pending = self.pending_fallback
        local_candidates, local_roi, local_half = self._local_candidates(
            frame_bgr, pending.candidate.center_xy, 0, trigger="pending_local"
        )
        matched = self._match_pending_candidate(local_candidates, frame_index, pending.from_reacquire)
        if matched is not None:
            self._update_pending_fallback(matched, frame_index)
            if self.pending_fallback is not None:
                self.pending_fallback.search_scope = "local"
            if self._pending_fallback_ready_to_commit():
                committed = self.pending_fallback
                self._capture_pending_commit_context()
                self._clear_pending_fallback()
                self.stats["candidate_probation_commits"] += 1
                return (
                    committed.candidate,
                    bool(committed.from_reacquire),
                    bool(committed.from_cold_start_full_frame),
                    "local",
                    local_roi,
                    local_half,
                )
            if self._pending_fallback_expired(frame_index):
                self._clear_pending_fallback()
                self.stats["candidate_probation_rejects"] += 1
            return None, None, None, None, local_roi, local_half

        if pending.search_scope == "global_tiles_full_frame":
            broad_candidates = self._full_frame_candidates(frame_bgr, trigger="pending_full_frame")
            broad_roi = self._full_frame_roi_xyxy()
            broad_scope = "global_tiles_full_frame"
        else:
            broad_candidates = self._global_candidates(frame_bgr, trigger="pending_global")
            broad_roi = self._base_roi_xyxy()
            broad_scope = "global_tiles_roi"

        matched = self._match_pending_candidate(broad_candidates, frame_index, pending.from_reacquire)
        if matched is not None:
            self._update_pending_fallback(matched, frame_index)
            if self.pending_fallback is not None:
                self.pending_fallback.search_scope = broad_scope
            if self._pending_fallback_ready_to_commit():
                committed = self.pending_fallback
                self._capture_pending_commit_context()
                self._clear_pending_fallback()
                self.stats["candidate_probation_commits"] += 1
                return (
                    committed.candidate,
                    bool(committed.from_reacquire),
                    bool(committed.from_cold_start_full_frame),
                    broad_scope,
                    broad_roi,
                    None,
                )
            if self._pending_fallback_expired(frame_index):
                self._clear_pending_fallback()
                self.stats["candidate_probation_rejects"] += 1
            return None, None, None, None, broad_roi, None

        self._clear_pending_fallback()
        return None, None, None, None, local_roi, local_half

    def _start_track(
        self,
        candidate: BallCandidate,
        frame_index: int,
        mode: TrackMode,
        search_scope: str,
    ) -> BallTrackObservation:
        if self._recoverable_track_matches(candidate, frame_index):
            recoverable = self.recoverable_track
            assert recoverable is not None
            self.state = self._clone_track_state(recoverable.state)
            if recoverable.reset_counted and self.stats["net_track_resets"] > 0:
                self.stats["net_track_resets"] -= 1
                self.stats["track_resets"] = int(self.stats["net_track_resets"])
            self.stats["track_rejoins"] += 1
            self.recoverable_track = None
            self.pending_commit_context = None
            return self._update_track(candidate, frame_index, mode, search_scope)

        self.recoverable_track = None
        pending_context = self.pending_commit_context
        hits = 1
        age = 1
        velocity_xy = np.zeros((2,), dtype=np.float32)
        trace_xy: List[Tuple[float, float]] = []
        detection_history: List[DetectionPoint] = []
        if pending_context is not None and int(pending_context.hits) > 1:
            hits = max(1, int(pending_context.hits))
            age = hits
            dt = max(1, int(frame_index) - int(pending_context.first_frame_index))
            velocity_xy = ((candidate.center_xy - pending_context.first_center_xy) / float(dt)).astype(np.float32)
            if not np.allclose(pending_context.first_center_xy, candidate.center_xy):
                trace_xy.append((float(pending_context.first_center_xy[0]), float(pending_context.first_center_xy[1])))
            if int(pending_context.first_frame_index) != int(frame_index):
                detection_history.append(
                    DetectionPoint(
                        frame_index=int(pending_context.first_frame_index),
                        center_xy=pending_context.first_center_xy.copy(),
                        area_px2=float(pending_context.first_area_px2),
                        score=float(pending_context.first_score),
                    )
                )
        self.state = BallTrackState(
            track_id=self.next_track_id,
            center_xy=candidate.center_xy.copy(),
            velocity_xy=velocity_xy,
            size_wh=candidate.size_wh.copy(),
            confidence=float(candidate.score),
            mode=mode,
            hits=hits,
            misses=0,
            age=age,
            trace_xy=trace_xy,
            detection_history=detection_history,
            consecutive_high_score_hits=0,
        )
        self.next_track_id += 1
        self._append_trace()
        self._append_detection_history(frame_index, candidate)
        if pending_context is not None and self._continuity_gate_active():
            if float(pending_context.first_score) >= float(self.config.continuity_confirm_min_score):
                self.state.consecutive_high_score_hits = int(pending_context.hits)
            else:
                self.state.consecutive_high_score_hits = 0
        else:
            self._update_high_score_streak(float(candidate.score))
        observation = self._build_observation(
            candidate.bbox_xyxy, candidate.score, "detection", candidate.tile_id, search_scope
        )
        self.pending_commit_context = None
        return observation

    def _update_track(
        self,
        candidate: BallCandidate,
        frame_index: int,
        mode: TrackMode,
        search_scope: str,
    ) -> BallTrackObservation:
        assert self.state is not None
        delta = candidate.center_xy - self.state.center_xy
        self.state.velocity_xy = 0.6 * self.state.velocity_xy + 0.4 * delta
        self.state.center_xy = candidate.center_xy.copy()
        self.state.size_wh = 0.75 * self.state.size_wh + 0.25 * candidate.size_wh
        self.state.confidence = 0.55 * self.state.confidence + 0.45 * float(candidate.score)
        self.state.mode = mode
        self.state.hits += 1
        self.state.misses = 0
        self.state.age += 1
        self._append_trace()
        self._append_detection_history(frame_index, candidate)
        self._update_high_score_streak(float(candidate.score))
        return self._build_observation(
            candidate.bbox_xyxy,
            float(candidate.score),
            "detection",
            candidate.tile_id,
            search_scope,
        )

    def _predict_only(
        self,
        mode: TrackMode,
        decay: float,
        search_scope: str,
        frame_index: int,
    ) -> Optional[BallTrackObservation]:
        if self.state is None:
            return None
        self.state.center_xy = self.state.center_xy + self.state.velocity_xy
        bbox = self._predicted_bbox()
        if bbox is None:
            return None
        bounds = self._local_search_bounds_xyxy(self.state.center_xy)
        if not (
            bounds[0] <= self.state.center_xy[0] <= bounds[2] and bounds[1] <= self.state.center_xy[1] <= bounds[3]
        ):
            self._reset(frame_index=frame_index)
            return None
        self.state.mode = mode
        self.state.misses += 1
        self.state.age += 1
        self.state.confidence *= float(decay)
        self._append_trace()
        if mode == TrackMode.POSSESSION_CANDIDATE:
            self.stats["possession_predictions"] += 1
        return self._build_observation(bbox, float(self.state.confidence), "prediction", "predicted", search_scope)

    def _build_observation(
        self,
        bbox_xyxy: np.ndarray,
        score: float,
        source: str,
        search_mode: str,
        search_scope: str,
    ) -> BallTrackObservation:
        assert self.state is not None
        bbox_xyxy = clip_box_xyxy(np.asarray(bbox_xyxy, dtype=np.float32), self.frame_width, self.frame_height)
        return BallTrackObservation(
            track_id=int(self.state.track_id + self.config.ball_track_id_offset),
            bbox_xyxy=bbox_xyxy.astype(np.float32),
            score=float(score),
            source=source,
            search_mode=search_mode,
            search_scope=search_scope,
            center_xy=self.state.center_xy.copy(),
            size_wh=self.state.size_wh.copy(),
            trace_xy=list(self.state.trace_xy),
            confirmed=bool(self._track_meets_confirm_threshold()),
            mode=self.state.mode,
            misses=int(self.state.misses),
        )

    def _should_run_cold_start_full_frame(self) -> bool:
        if not self.config.full_frame_fallback_enabled:
            return False
        interval = max(1, int(self.config.full_frame_cold_start_interval))
        return (
            self.state is None
            and self.frames_since_confirmed_ball >= interval
            and self.frames_since_confirmed_ball % interval == 0
        )

    def _should_run_idle_global_sweep(self) -> bool:
        # Once a broad-search candidate exists, search the next frame as well
        # so the probation hit can be confirmed instead of waiting for the
        # idle cadence and losing a continuously visible ball.
        if self.state is not None:
            return True
        interval = max(1, int(self.config.idle_global_sweep_interval))
        burst_frames = max(0, int(self.config.idle_global_sweep_burst_frames))
        if self.frames_since_confirmed_ball < burst_frames:
            return True
        return self.frames_since_confirmed_ball % interval == 0

    def _broad_candidate_probation_frames(
        self,
        active: bool,
        from_reacquire: bool,
        from_cold_start_full_frame: bool,
    ) -> int:
        if self.config.continuity_confirm_gate_enabled and (from_reacquire or from_cold_start_full_frame):
            return max(1, int(self.config.continuity_confirm_min_hits))
        if from_cold_start_full_frame:
            return max(
                int(self.config.fallback_probation_frames),
                int(self.config.global_acquire_probation_frames)
                if self.config.strict_no_ball_gate_enabled
                else int(self.config.fallback_probation_frames),
            )
        if not self.config.strict_no_ball_gate_enabled:
            return 1
        if from_reacquire or active:
            return max(1, int(self.config.global_reacquire_probation_frames))
        return max(1, int(self.config.global_acquire_probation_frames))

    def _candidate_needs_probation(
        self,
        active: bool,
        from_reacquire: bool,
        from_full_frame: bool,
        from_cold_start_full_frame: bool,
    ) -> bool:
        if from_full_frame:
            return True
        if self.config.continuity_confirm_gate_enabled:
            return bool(from_reacquire)
        if not self.config.strict_no_ball_gate_enabled:
            return False
        if from_cold_start_full_frame:
            return True
        if from_reacquire:
            return True
        return self.state is None or not active

    def step(self, frame_bgr: np.ndarray, frame_index: int) -> Tuple[Optional[BallTrackObservation], Dict[str, object]]:
        self.pending_commit_context = None
        self.current_frame_index = int(frame_index)
        state_at_start = self._log_state() if self.sweep_log is not None else {}
        if self.proposer is not None:
            self.proposer.push(frame_bgr, int(frame_index))
        if self.config.static_spot_memory_enabled:
            self._expire_static_state(int(frame_index))
            self._static_spot_survey(frame_bgr, int(frame_index))
        if self.pending_fallback is not None and int(frame_index) - int(self.pending_fallback.frame_index) > 1:
            self._clear_pending_fallback()
        self._prune_recoverable_track(frame_index)

        debug: Dict[str, object] = {
            "base_roi_xyxy": self._base_roi_xyxy().tolist(),
            "active_search_xyxy": None,
            "active_search_half_size_px": None,
            "search_mode": "global_tiles",
            "search_scope": "global_tiles_roi",
            "global_tile_boxes": [tile.tolist() for _, tile in self._build_tiles()],
            "track_mode": self.state.mode.value if self.state is not None else TrackMode.IDLE.value,
            "fallback_probation_active": False,
        }

        active = self.state is not None and self.state.misses <= self.config.max_possession_gap
        predicted_center = self._predict_center_for_association() if active else None
        predicted_frame_exit = (
            self._track_likely_exiting_frame(predicted_center) if predicted_center is not None else False
        )
        observation: Optional[BallTrackObservation] = None
        selected: Optional[BallCandidate] = None
        selected_from_global_reacquire = False
        selected_from_full_frame = False
        selected_from_cold_start_full_frame = False
        selected_from_pending_commit = False
        selected_search_scope = "global_tiles_roi"
        pending_candidate_was_active = self.pending_fallback is not None

        if self.pending_fallback is not None:
            (
                pending_selected,
                pending_from_reacquire,
                pending_from_cold_start_full_frame,
                pending_search_scope,
                pending_roi,
                pending_half,
            ) = self._confirm_pending_fallback(frame_bgr, frame_index)
            if pending_roi is not None:
                debug["active_search_xyxy"] = pending_roi.tolist()
                debug["active_search_half_size_px"] = (
                    [float(pending_half[0]), float(pending_half[1])] if pending_half is not None else None
                )
                debug["search_mode"] = "local" if pending_search_scope == "local" else "global_tiles"
                debug["search_scope"] = pending_search_scope or debug["search_scope"]
            debug["fallback_probation_active"] = self.pending_fallback is not None
            if pending_selected is not None:
                selected = pending_selected
                selected_from_global_reacquire = bool(pending_from_reacquire)
                selected_from_cold_start_full_frame = bool(pending_from_cold_start_full_frame)
                selected_from_full_frame = bool(pending_from_reacquire) or bool(pending_from_cold_start_full_frame)
                selected_from_pending_commit = True
                selected_search_scope = str(pending_search_scope)

        if selected is None and pending_candidate_was_active:
            debug["fallback_probation_active"] = self.pending_fallback is not None
        elif selected is None and (
            active
            and predicted_center is not None
            and self.state is not None
            and self.state.hits >= self.config.min_confirm_hits
            and self.state.confidence >= self.config.min_conf_for_local
        ):
            local_candidates, local_roi, local_half = self._local_candidates(
                frame_bgr, predicted_center, self.state.misses
            )
            debug["active_search_xyxy"] = local_roi.tolist()
            debug["active_search_half_size_px"] = [float(local_half[0]), float(local_half[1])]
            debug["search_mode"] = "local"
            debug["search_scope"] = "local"
            selected_search_scope = "local"
            selected = self._rank_for_update(local_candidates, predicted_center, self.state.misses, reacquire=False)

            if selected is None and (self.state.misses > 0 or frame_index % self.config.global_sweep_interval == 0):
                global_candidates = self._global_candidates(
                    frame_bgr, trigger="held_lost_global" if self.state.misses > 0 else "held_periodic_global"
                )
                selected = self._rank_for_update(global_candidates, predicted_center, self.state.misses, reacquire=True)
                if selected is not None and self._broad_search_blocked_after_track_loss(frame_index, selected):
                    selected = None
                if selected is not None:
                    selected_from_global_reacquire = True
                    debug["search_mode"] = "global_tiles"
                    debug["search_scope"] = "global_tiles_roi"
                    debug["active_search_xyxy"] = self._base_roi_xyxy().tolist()
                    debug["active_search_half_size_px"] = None
                    self.stats["reacquire_successes"] += 1
                    selected_search_scope = "global_tiles_roi"
            if (
                selected is None
                and self.config.full_frame_fallback_enabled
                and self.state.misses >= self.config.full_frame_reacquire_after_misses
            ):
                if predicted_frame_exit or self._full_frame_reacquire_blocked_by_exit(frame_index):
                    self.stats["frame_exit_full_frame_blocks"] += 1
                else:
                    full_frame_candidates = self._full_frame_candidates(frame_bgr, trigger="held_full_frame")
                    selected = self._rank_for_update(
                        full_frame_candidates, predicted_center, self.state.misses, reacquire=True
                    )
                    if selected is not None and self._broad_search_blocked_after_track_loss(frame_index, selected):
                        selected = None
                    debug["search_mode"] = "global_tiles"
                    debug["search_scope"] = "global_tiles_full_frame"
                    debug["active_search_xyxy"] = self._full_frame_roi_xyxy().tolist()
                    debug["active_search_half_size_px"] = None
                    selected_search_scope = "global_tiles_full_frame"
                    if selected is not None:
                        selected_from_full_frame = True
        elif selected is None:
            if self._should_run_idle_global_sweep():
                # Idle: no track. A weak track is one too new or too unsure for the local search.
                global_candidates = self._global_candidates(
                    frame_bgr, trigger="idle_global" if self.state is None else "weak_track_global"
                )
                debug["active_search_xyxy"] = self._base_roi_xyxy().tolist()
                debug["active_search_half_size_px"] = None
                debug["search_mode"] = "global_tiles"
                debug["search_scope"] = "global_tiles_roi"
                selected = self._rank_global(global_candidates)
                if selected is not None and self._broad_search_blocked_after_track_loss(frame_index, selected):
                    selected = None
                if selected is None and self._should_run_cold_start_full_frame():
                    if self._full_frame_reacquire_blocked_by_exit(frame_index):
                        self.stats["frame_exit_full_frame_blocks"] += 1
                    else:
                        full_frame_candidates = self._full_frame_candidates(frame_bgr, trigger="cold_start_full_frame")
                        selected = self._rank_global(full_frame_candidates)
                        if selected is not None and self._broad_search_blocked_after_track_loss(frame_index, selected):
                            selected = None
                        debug["search_scope"] = "global_tiles_full_frame"
                        debug["active_search_xyxy"] = self._full_frame_roi_xyxy().tolist()
                        selected_search_scope = "global_tiles_full_frame"
                        if selected is not None:
                            selected_from_full_frame = True
                            selected_from_cold_start_full_frame = True
            else:
                self.stats["idle_global_sweep_skips"] += 1
                debug["search_mode"] = "idle_wait"
                debug["search_scope"] = "idle_cadence_wait"

        picked = selected
        selected_from_broad_probation = False
        if selected is not None and not selected_from_pending_commit:
            from_reacquire = selected_from_global_reacquire or (
                selected_from_full_frame and not selected_from_cold_start_full_frame
            )
            selected_from_broad_probation = self._candidate_needs_probation(
                active=active,
                from_reacquire=from_reacquire,
                from_full_frame=selected_from_full_frame,
                from_cold_start_full_frame=selected_from_cold_start_full_frame,
            )
        if selected_from_broad_probation and selected is not None and not selected_from_pending_commit:
            from_reacquire = selected_from_global_reacquire or (
                selected_from_full_frame and not selected_from_cold_start_full_frame
            )
            was_from_full_frame = bool(selected_from_full_frame)
            probation_frames = self._broad_candidate_probation_frames(
                active=active,
                from_reacquire=from_reacquire,
                from_cold_start_full_frame=selected_from_cold_start_full_frame,
            )
            selected, selected_from_global_reacquire, selected_from_cold_start_full_frame, selected_search_scope = (
                self._stage_or_commit_fallback_candidate(
                    selected,
                    frame_index,
                    from_reacquire=from_reacquire,
                    from_cold_start_full_frame=selected_from_cold_start_full_frame,
                    search_scope=selected_search_scope,
                    probation_frames=probation_frames,
                )
            )
            selected_from_full_frame = was_from_full_frame and selected is not None
            if selected is not None:
                if from_reacquire:
                    selected_from_global_reacquire = True
                else:
                    selected_from_global_reacquire = False
            debug["fallback_probation_active"] = self.pending_fallback is not None

        if selected is not None:
            start_new_track = self.state is None or not active
            from_reacquire = selected_from_global_reacquire or (
                selected_from_full_frame and not selected_from_cold_start_full_frame
            )
            if not start_new_track and from_reacquire and self.config.global_reacquire_starts_new_track:
                self._reset(frame_index=frame_index, allow_rejoin=False)
                start_new_track = True
            elif not start_new_track and from_reacquire:
                last_detection_center = self._last_detection_center()
                if last_detection_center is not None:
                    reacquire_jump = float(np.linalg.norm(selected.center_xy - last_detection_center))
                    if reacquire_jump > self.config.reacquire_reseed_dist_px:
                        self._reset(frame_index=frame_index, allow_rejoin=False)
                        start_new_track = True

            target_mode = TrackMode.REACQUIRE if from_reacquire else TrackMode.VISIBLE
            if start_new_track:
                observation = self._start_track(selected, frame_index, target_mode, selected_search_scope)
            else:
                observation = self._update_track(selected, frame_index, target_mode, selected_search_scope)
            self._clear_pending_fallback()

            if selected_from_cold_start_full_frame:
                self.stats["cold_start_full_frame_hits"] += 1
            elif selected_from_full_frame and from_reacquire:
                self.stats["full_frame_reacquire_successes"] += 1

            if self._invalid_static_track():
                self._reset(frame_index=frame_index, allow_rejoin=False)
                observation = None
        elif (
            self.state is not None
            and self._track_meets_confirm_threshold()
            and self.state.confidence >= self.config.min_conf_for_prediction
            and self.state.misses < self.config.max_prediction_gap
        ):
            if predicted_frame_exit:
                self._reset_for_frame_exit(frame_index)
                observation = None
            else:
                observation = self._predict_only(
                    TrackMode.SHORT_OCCLUSION,
                    self.config.prediction_score_decay,
                    str(debug["search_scope"]),
                    frame_index,
                )
        elif (
            self.state is not None
            and self._track_meets_confirm_threshold()
            and self.state.confidence >= self.config.min_conf_for_possession
            and self.state.misses < self.config.max_possession_gap
            and self._recent_speed() <= self.config.possession_max_recent_speed_px
        ):
            if predicted_frame_exit:
                self._reset_for_frame_exit(frame_index)
                observation = None
            else:
                observation = self._predict_only(
                    TrackMode.POSSESSION_CANDIDATE,
                    self.config.possession_score_decay,
                    str(debug["search_scope"]),
                    frame_index,
                )
        elif self.state is not None:
            self._reset(frame_index=frame_index)
            observation = None

        self.prev_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        if observation is None:
            self.stats["frames_without_ball"] += 1
            self.frames_since_confirmed_ball += 1
        elif observation.source == "prediction":
            self.stats["frames_with_prediction"] += 1
            self.frames_since_confirmed_ball = 0 if observation.confirmed else self.frames_since_confirmed_ball + 1
        else:
            self.stats["frames_with_detection"] += 1
            self.frames_since_confirmed_ball = 0 if observation.confirmed else self.frames_since_confirmed_ball + 1

        debug["track_mode"] = self.state.mode.value if self.state is not None else TrackMode.IDLE.value
        debug["fallback_probation_active"] = self.pending_fallback is not None
        if self.sweep_log is not None:
            self._flush_search_log(frame_index, state_at_start, picked, selected, observation)
        return observation, debug
