from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Tuple

import cv2
import numpy as np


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
    nms_iou_threshold: float = 0.25

    local_roi_half_w_px: float = 135.0
    local_roi_half_h_px: float = 105.0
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
    global_reacquire_starts_new_track: bool = True
    max_prediction_gap: int = 1
    max_possession_gap: int = 3
    possession_max_recent_speed_px: float = 14.0
    prediction_score_decay: float = 0.78
    possession_score_decay: float = 0.86

    static_invalid_min_hits: int = 10
    static_invalid_max_span_px: float = 5.0
    static_invalid_max_mean_area_px2: float = 105.0
    static_invalid_max_mean_score: float = 0.36
    static_invalid_history: int = 20

    motion_norm: float = 20.0
    acquire_min_motion: float = 2.0
    trace_history: int = 45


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
    ) -> List[RoiDetection]:
        ...


class RFDETRRoiBallDetector:
    """ROI detector adapter for RF-DETR checkpoints."""

    def __init__(self, model_name: str, pretrain_weights: Optional[str] = None):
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
        if hasattr(self._model, "optimize_for_inference"):
            try:
                self._model.optimize_for_inference()
            except Exception:
                pass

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
        detections = self._model.predict(crop_up[:, :, ::-1].copy(), threshold=float(raw_threshold))
        if detections is None:
            return []
        if not isinstance(detections, self._sv.Detections):
            detections = self._sv.Detections.from_transformers(detections)
        if len(detections) == 0:
            return []

        xyxy = np.asarray(detections.xyxy, dtype=np.float32)
        xyxy /= float(upscale)
        xyxy[:, [0, 2]] += float(x1)
        xyxy[:, [1, 3]] += float(y1)
        conf = np.asarray(detections.confidence, dtype=np.float32)
        return [RoiDetection(bbox_xyxy=box, score=float(score)) for box, score in zip(xyxy, conf)]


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


@dataclass
class BallTrackObservation:
    track_id: int
    bbox_xyxy: np.ndarray
    score: float
    source: str
    search_mode: str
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
            "center_xy": [float(self.center_xy[0]), float(self.center_xy[1])],
            "size_wh": [float(self.size_wh[0]), float(self.size_wh[1])],
            "trace_xy": list(self.trace_xy),
            "confirmed": bool(self.confirmed),
            "mode": str(self.mode.value),
            "misses": int(self.misses),
        }


class BallTrackManagerV2:
    """Single-ball online track manager with tiled reacquire and explicit occlusion states."""

    def __init__(
        self,
        detector: RoiBallDetector,
        frame_width: int,
        frame_height: int,
        config: Optional[BallTrackConfig] = None,
    ):
        self.detector = detector
        self.frame_width = int(frame_width)
        self.frame_height = int(frame_height)
        self.config = config or BallTrackConfig()
        self.state: Optional[BallTrackState] = None
        self.next_track_id = 1
        self.prev_gray: Optional[np.ndarray] = None
        self.stats = {
            "frames_with_detection": 0,
            "frames_with_prediction": 0,
            "frames_without_ball": 0,
            "global_sweeps": 0,
            "local_searches": 0,
            "reacquire_successes": 0,
            "track_resets": 0,
            "possession_predictions": 0,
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

    def _build_tiles(self) -> List[Tuple[str, np.ndarray]]:
        cfg = self.config
        roi = self._base_roi_xyxy()
        x0, y0, x1, y1 = [float(v) for v in roi]
        roi_w = x1 - x0
        roi_h = y1 - y0
        tile_w = roi_w / (cfg.tile_cols - (cfg.tile_cols - 1) * cfg.tile_overlap_x)
        tile_h = roi_h / (cfg.tile_rows - (cfg.tile_rows - 1) * cfg.tile_overlap_y)
        step_x = tile_w * (1.0 - cfg.tile_overlap_x)
        step_y = tile_h * (1.0 - cfg.tile_overlap_y)

        tiles: List[Tuple[str, np.ndarray]] = []
        for row in range(cfg.tile_rows):
            for col in range(cfg.tile_cols):
                tx1 = x0 + col * step_x
                ty1 = y0 + row * step_y
                tx2 = min(x1, tx1 + tile_w)
                ty2 = min(y1, ty1 + tile_h)
                tx1 = max(x0, tx2 - tile_w)
                ty1 = max(y0, ty2 - tile_h)
                tiles.append((f"r{row}c{col}", np.array([tx1, ty1, tx2, ty2], dtype=np.float32)))
        return tiles

    def _local_roi_xyxy(self, center_xy: np.ndarray) -> np.ndarray:
        cfg = self.config
        base = self._base_roi_xyxy()
        x1 = max(base[0], center_xy[0] - cfg.local_roi_half_w_px)
        y1 = max(base[1], center_xy[1] - cfg.local_roi_half_h_px)
        x2 = min(base[2], center_xy[0] + cfg.local_roi_half_w_px)
        y2 = min(base[3], center_xy[1] + cfg.local_roi_half_h_px)
        if x2 - x1 < 2:
            x2 = min(base[2], x1 + 2)
        if y2 - y1 < 2:
            y2 = min(base[3], y1 + 2)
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
        cfg = self.config
        raw = self.detector.detect(frame_bgr, roi_xyxy, float(upscale), float(cfg.raw_threshold))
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

    def _global_candidates(self, frame_bgr: np.ndarray) -> List[BallCandidate]:
        self.stats["global_sweeps"] += 1
        all_candidates: List[BallCandidate] = []
        for tile_id, tile_xyxy in self._build_tiles():
            all_candidates.extend(
                self._detect_in_roi(
                    frame_bgr,
                    tile_xyxy,
                    self.config.global_tile_upscale,
                    self.config.global_score_min,
                    "detection",
                    tile_id,
                )
            )
        return self._nms(all_candidates)

    def _local_candidates(self, frame_bgr: np.ndarray, predicted_center: np.ndarray) -> Tuple[List[BallCandidate], np.ndarray]:
        self.stats["local_searches"] += 1
        roi_xyxy = self._local_roi_xyxy(predicted_center)
        candidates = self._detect_in_roi(
            frame_bgr,
            roi_xyxy,
            self.config.local_roi_upscale,
            self.config.local_score_min,
            "detection",
            "local",
        )
        return self._nms(candidates), roi_xyxy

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

    def _reset(self) -> None:
        self.state = None
        self.stats["track_resets"] += 1

    def _predict_center(self) -> Optional[np.ndarray]:
        if self.state is None:
            return None
        return self.state.center_xy + self.state.velocity_xy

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
        ranked: List[Tuple[float, BallCandidate]] = []
        for cand in candidates:
            dist = float(np.linalg.norm(cand.center_xy - predicted_center))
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
            ranked.append((rank, cand))
        if not ranked:
            return None
        ranked.sort(key=lambda item: item[0], reverse=True)
        return ranked[0][1]

    def _start_track(self, candidate: BallCandidate, frame_index: int, mode: TrackMode) -> BallTrackObservation:
        self.state = BallTrackState(
            track_id=self.next_track_id,
            center_xy=candidate.center_xy.copy(),
            velocity_xy=np.zeros((2,), dtype=np.float32),
            size_wh=candidate.size_wh.copy(),
            confidence=float(candidate.score),
            mode=mode,
            hits=1,
            misses=0,
            age=1,
        )
        self.next_track_id += 1
        self._append_trace()
        self._append_detection_history(frame_index, candidate)
        return self._build_observation(candidate.bbox_xyxy, candidate.score, "detection", candidate.tile_id)

    def _update_track(self, candidate: BallCandidate, frame_index: int, mode: TrackMode) -> BallTrackObservation:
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
        return self._build_observation(candidate.bbox_xyxy, float(candidate.score), "detection", candidate.tile_id)

    def _predict_only(self, mode: TrackMode, decay: float) -> Optional[BallTrackObservation]:
        if self.state is None:
            return None
        self.state.center_xy = self.state.center_xy + self.state.velocity_xy
        bbox = self._predicted_bbox()
        if bbox is None:
            return None
        base = self._base_roi_xyxy()
        if not (base[0] <= self.state.center_xy[0] <= base[2] and base[1] <= self.state.center_xy[1] <= base[3]):
            self._reset()
            return None
        self.state.mode = mode
        self.state.misses += 1
        self.state.age += 1
        self.state.confidence *= float(decay)
        self._append_trace()
        if mode == TrackMode.POSSESSION_CANDIDATE:
            self.stats["possession_predictions"] += 1
        return self._build_observation(bbox, float(self.state.confidence), "prediction", "predicted")

    def _build_observation(self, bbox_xyxy: np.ndarray, score: float, source: str, search_mode: str) -> BallTrackObservation:
        assert self.state is not None
        bbox_xyxy = clip_box_xyxy(np.asarray(bbox_xyxy, dtype=np.float32), self.frame_width, self.frame_height)
        return BallTrackObservation(
            track_id=int(self.state.track_id + self.config.ball_track_id_offset),
            bbox_xyxy=bbox_xyxy.astype(np.float32),
            score=float(score),
            source=source,
            search_mode=search_mode,
            center_xy=self.state.center_xy.copy(),
            size_wh=self.state.size_wh.copy(),
            trace_xy=list(self.state.trace_xy),
            confirmed=bool(self.state.hits >= self.config.min_confirm_hits),
            mode=self.state.mode,
            misses=int(self.state.misses),
        )

    def step(self, frame_bgr: np.ndarray, frame_index: int) -> Tuple[Optional[BallTrackObservation], Dict[str, object]]:
        debug: Dict[str, object] = {
            "base_roi_xyxy": self._base_roi_xyxy().tolist(),
            "active_search_xyxy": None,
            "search_mode": "global_tiles",
            "global_tile_boxes": [tile.tolist() for _, tile in self._build_tiles()],
            "track_mode": self.state.mode.value if self.state is not None else TrackMode.IDLE.value,
        }

        active = self.state is not None and self.state.misses <= self.config.max_possession_gap
        predicted_center = self._predict_center() if active else None
        observation: Optional[BallTrackObservation] = None
        selected: Optional[BallCandidate] = None
        selected_from_global_reacquire = False

        if (
            active
            and predicted_center is not None
            and self.state is not None
            and self.state.hits >= self.config.min_confirm_hits
            and self.state.confidence >= self.config.min_conf_for_local
        ):
            local_candidates, local_roi = self._local_candidates(frame_bgr, predicted_center)
            debug["active_search_xyxy"] = local_roi.tolist()
            debug["search_mode"] = "local"
            selected = self._rank_for_update(local_candidates, predicted_center, self.state.misses, reacquire=False)

            if selected is None and (self.state.misses > 0 or frame_index % self.config.global_sweep_interval == 0):
                global_candidates = self._global_candidates(frame_bgr)
                selected = self._rank_for_update(global_candidates, predicted_center, self.state.misses, reacquire=True)
                if selected is not None:
                    selected_from_global_reacquire = True
                    debug["search_mode"] = "global_tiles"
                    debug["active_search_xyxy"] = self._base_roi_xyxy().tolist()
                    self.stats["reacquire_successes"] += 1
        else:
            global_candidates = self._global_candidates(frame_bgr)
            debug["active_search_xyxy"] = self._base_roi_xyxy().tolist()
            debug["search_mode"] = "global_tiles"
            selected = self._rank_global(global_candidates)

        if selected is not None:
            start_new_track = self.state is None or not active
            if not start_new_track and selected_from_global_reacquire and self.config.global_reacquire_starts_new_track:
                self._reset()
                start_new_track = True
            elif not start_new_track and selected_from_global_reacquire:
                last_detection_center = self._last_detection_center()
                if last_detection_center is not None:
                    reacquire_jump = float(np.linalg.norm(selected.center_xy - last_detection_center))
                    if reacquire_jump > self.config.reacquire_reseed_dist_px:
                        self._reset()
                        start_new_track = True

            target_mode = TrackMode.REACQUIRE if selected_from_global_reacquire else TrackMode.VISIBLE
            if start_new_track:
                observation = self._start_track(selected, frame_index, target_mode)
            else:
                observation = self._update_track(selected, frame_index, target_mode)

            if self._invalid_static_track():
                self._reset()
                observation = None
        elif (
            self.state is not None
            and self.state.hits >= self.config.min_confirm_hits
            and self.state.confidence >= self.config.min_conf_for_prediction
            and self.state.misses < self.config.max_prediction_gap
        ):
            observation = self._predict_only(TrackMode.SHORT_OCCLUSION, self.config.prediction_score_decay)
        elif (
            self.state is not None
            and self.state.hits >= self.config.min_confirm_hits
            and self.state.confidence >= self.config.min_conf_for_possession
            and self.state.misses < self.config.max_possession_gap
            and self._recent_speed() <= self.config.possession_max_recent_speed_px
        ):
            observation = self._predict_only(TrackMode.POSSESSION_CANDIDATE, self.config.possession_score_decay)
        elif self.state is not None:
            self._reset()
            observation = None

        self.prev_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        if observation is None:
            self.stats["frames_without_ball"] += 1
        elif observation.source == "prediction":
            self.stats["frames_with_prediction"] += 1
        else:
            self.stats["frames_with_detection"] += 1

        debug["track_mode"] = self.state.mode.value if self.state is not None else TrackMode.IDLE.value
        return observation, debug
