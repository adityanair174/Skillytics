"""Stage 1 of ball tracker V3: ball candidates per frame, with no tracking state.

Phase 1 backend ("bridge"): the existing ball detector (RF-DETR, `RFDETRRoiBallDetector`) looks at crops
chosen without tracking:

- the motion proposer's best peaks (`BallProposer`), each a global-tile-sized crop at the global tiles'
  upscale (the size the detector already works at in V2's proposer searches);
- crops around the previous frame's best candidates, at V2's local-search size and upscale, so a ball at
  rest (no motion for the proposer) stays covered once found;
- a periodic sweep: V2's global tiles, and V2's full-frame tiles half an interval later.

Every detection that passes V2's size gates, a low score floor and the field-of-play mask (the generous
3-m margin V2 uses) is a candidate; detections of one object seen by overlapping crops are merged by
centre distance and the best `max_candidates` are kept. The chooser is Stage 3 (`solver`), which sees the
whole slice. The crops searched each frame are kept with the candidates: no candidate where nothing was
searched is not evidence of no ball.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ..ball_track_manager_v2 import BallTrackConfig

PROPOSER, CARRY, SWEEP_GLOBAL, SWEEP_FULL = "p", "k", "g", "f"
CANDIDATES_VERSION = "ball_v3_candidates/1.0.0"


@dataclass(frozen=True)
class BallCandidateV3:
    frame_index: int
    x_px: float  # box centre, raw frame pixels
    y_px: float
    w_px: float
    h_px: float
    score: float  # detector score
    motion: float  # mean absolute grey-level change in the box since the previous frame
    source: str  # the crop kind that found it: PROPOSER | CARRY | SWEEP_GLOBAL | SWEEP_FULL

    def row(self) -> List[Any]:
        return [
            round(self.x_px, 2),
            round(self.y_px, 2),
            round(self.w_px, 2),
            round(self.h_px, 2),
            round(self.score, 4),
            round(self.motion, 2),
            self.source,
        ]


@dataclass(frozen=True)
class CandidateSettings:
    max_candidates: int = 8
    proposals: int = 6  # proposer crops per frame
    proposal_min_score: float = 0.05
    carry: int = 2  # crops around the previous frame's best candidates
    carry_min_score: float = 0.15
    sweep_interval: int = 30  # global tiles every this many frames; full-frame tiles half an interval later
    score_floor: float = 0.10  # V2 acts on >= 0.18 (local) / 0.27 (global): keep weaker ones for the solver
    merge_px: float = 16.0  # detections of one object from overlapping crops
    crop_overlap_skip: float = 0.6  # a crop overlapping an already chosen one this much (IoU) is not searched


@dataclass
class FrameCandidates:
    frame_index: int
    candidates: List[BallCandidateV3]
    crops: List[Tuple[float, float, float, float, float, str]]  # x1, y1, x2, y2, upscale, kind
    detect_ms: float = 0.0
    proposer_ms: float = 0.0

    def to_json(self) -> Dict[str, Any]:
        return {
            "f": self.frame_index,
            "c": [c.row() for c in self.candidates],
            "crops": [[round(v, 1) for v in crop[:4]] + [crop[4], crop[5]] for crop in self.crops],
            "ms": round(self.detect_ms, 1),
            "pms": round(self.proposer_ms, 1),
        }


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def tiles_for_roi(roi: Sequence[float], rows: int, cols: int, overlap_x: float, overlap_y: float) -> List[np.ndarray]:
    """V2's tiling (`BallTrackManagerV2._build_tiles_for_roi`)."""
    x0, y0, x1, y1 = [float(v) for v in roi]
    tile_w = (x1 - x0) / (cols - (cols - 1) * overlap_x)
    tile_h = (y1 - y0) / (rows - (rows - 1) * overlap_y)
    step_x, step_y = tile_w * (1.0 - overlap_x), tile_h * (1.0 - overlap_y)
    tiles = []
    for row in range(rows):
        for col in range(cols):
            tx2 = min(x1, x0 + col * step_x + tile_w)
            ty2 = min(y1, y0 + row * step_y + tile_h)
            tiles.append(np.array([max(x0, tx2 - tile_w), max(y0, ty2 - tile_h), tx2, ty2], dtype=np.float32))
    return tiles


class CandidateGenerator:
    """Stage 1, Phase 1 backend. `step(frame, index)` once per frame, in order."""

    def __init__(
        self,
        detector: Any,
        config: BallTrackConfig,
        frame_width: int,
        frame_height: int,
        proposer: Any = None,
        field_of_play: Any = None,
        settings: CandidateSettings = CandidateSettings(),
    ) -> None:
        self.detector, self.config, self.proposer, self.mask = detector, config, proposer, field_of_play
        self.settings = settings
        self.width, self.height = int(frame_width), int(frame_height)
        cfg = config
        base = [
            self.width * cfg.base_roi_x0,
            self.height * cfg.base_roi_y0,
            self.width * cfg.base_roi_x1,
            self.height * cfg.base_roi_y1,
        ]
        self.global_tiles = tiles_for_roi(base, cfg.tile_rows, cfg.tile_cols, cfg.tile_overlap_x, cfg.tile_overlap_y)
        self.full_tiles = tiles_for_roi(
            [0, 0, self.width, self.height],
            cfg.full_frame_tile_rows,
            cfg.full_frame_tile_cols,
            cfg.tile_overlap_x,
            cfg.tile_overlap_y,
        )
        g = self.global_tiles[0]
        self.proposal_half = (float(g[2] - g[0]) / 2.0, float(g[3] - g[1]) / 2.0)
        self.carry_half = (float(cfg.local_roi_half_w_px), float(cfg.local_roi_half_h_px))
        self.previous: List[BallCandidateV3] = []
        self.prev_gray: Optional[np.ndarray] = None
        self.first_frame: Optional[int] = None
        self.last_frame: Optional[int] = None

    # ---- crops --------------------------------------------------------------------------------------
    def _centred(self, x: float, y: float, half: Tuple[float, float]) -> np.ndarray:
        hw, hh = min(half[0], self.width / 2.0), min(half[1], self.height / 2.0)
        x1 = min(max(0.0, x - hw), self.width - 2 * hw)
        y1 = min(max(0.0, y - hh), self.height - 2 * hh)
        return np.array([x1, y1, x1 + 2 * hw, y1 + 2 * hh], dtype=np.float32)

    def _on_pitch(self, x: float, y: float) -> bool:
        return self.mask is None or bool(self.mask.contains(float(x), float(y)))

    def plan_crops(self, frame_index: int, proposals: Optional[list]) -> List[Tuple[np.ndarray, float, str]]:
        cfg, s = self.config, self.settings
        planned: List[Tuple[np.ndarray, float, str]] = []

        def add(box: np.ndarray, upscale: float, kind: str) -> None:
            if any(up == upscale and _iou(box, other) > s.crop_overlap_skip for other, up, _ in planned):
                return
            planned.append((box, float(upscale), kind))

        for cand in self.previous[: s.carry]:
            if cand.score >= s.carry_min_score:
                add(self._centred(cand.x_px, cand.y_px, self.carry_half), cfg.local_roi_upscale, CARRY)
        kept = 0
        for prop in proposals or []:
            if kept >= s.proposals:
                break
            if not self._on_pitch(prop.x_px, prop.y_px):
                continue
            add(self._centred(prop.x_px, prop.y_px, self.proposal_half), cfg.global_tile_upscale, PROPOSER)
            kept += 1
        since = frame_index - (self.first_frame if self.first_frame is not None else frame_index)
        interval = max(1, int(s.sweep_interval))
        if since % interval == 0 or proposals is None:
            for tile in self.global_tiles:
                if self.mask is None or self.mask.overlaps_box(tile):
                    add(tile, cfg.global_tile_upscale, SWEEP_GLOBAL)
        if since % interval == interval // 2:
            for tile in self.full_tiles:
                if self.mask is None or self.mask.overlaps_box(tile):
                    add(tile, cfg.full_frame_tile_upscale, SWEEP_FULL)
        return planned

    # ---- one frame ----------------------------------------------------------------------------------
    def step(self, frame_bgr: np.ndarray, frame_index: int) -> FrameCandidates:
        cfg, s = self.config, self.settings
        if self.last_frame is not None and frame_index != self.last_frame + 1:
            self.previous, self.prev_gray = [], None  # a gap: nothing carries over
        if self.first_frame is None:
            self.first_frame = frame_index
        self.last_frame = frame_index
        t0 = time.perf_counter()
        proposals = None
        if self.proposer is not None:
            self.proposer.push(frame_bgr, frame_index)
            proposals = self.proposer.propose(top_k=s.proposals * 3, min_score=s.proposal_min_score)
        t1 = time.perf_counter()
        planned = self.plan_crops(frame_index, proposals if self.proposer is not None else None)
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        found: List[BallCandidateV3] = []
        for upscale in sorted({up for _, up, _ in planned}):
            group = [(box, kind) for box, up, kind in planned if up == upscale]
            results = self.detector.detect_batch(
                frame_bgr, [box for box, _ in group], float(upscale), float(cfg.raw_threshold)
            )
            for (_, kind), dets in zip(group, results):
                for det in dets:
                    cand = self._candidate(det, kind, frame_index, gray)
                    if cand is not None:
                        found.append(cand)
        t2 = time.perf_counter()
        kept: List[BallCandidateV3] = []
        for cand in sorted(found, key=lambda c: c.score, reverse=True):
            if any(np.hypot(cand.x_px - k.x_px, cand.y_px - k.y_px) <= s.merge_px for k in kept):
                continue
            kept.append(cand)
            if len(kept) >= s.max_candidates:
                break
        self.previous, self.prev_gray = kept, gray
        crops = [(float(b[0]), float(b[1]), float(b[2]), float(b[3]), up, kind) for b, up, kind in planned]
        return FrameCandidates(frame_index, kept, crops, (t2 - t1) * 1000.0, (t1 - t0) * 1000.0)

    def _candidate(self, det: Any, kind: str, frame_index: int, gray: np.ndarray) -> Optional[BallCandidateV3]:
        cfg = self.config
        x1, y1, x2, y2 = [float(v) for v in det.bbox_xyxy]
        x1, x2 = max(0.0, x1), min(float(self.width), x2)
        y1, y2 = max(0.0, y1), min(float(self.height), y2)
        w, h, score = x2 - x1, y2 - y1, float(det.score)
        if score < self.settings.score_floor:
            return None
        if not (
            cfg.ball_min_w_px <= w <= cfg.ball_max_w_px
            and cfg.ball_min_h_px <= h <= cfg.ball_max_h_px
            and cfg.ball_min_area_px2 <= w * h <= cfg.ball_max_area_px2
        ):
            return None
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        if not self._on_pitch(cx, cy):
            return None
        motion = 0.0
        if self.prev_gray is not None:
            a, b, c, d = int(x1), int(y1), max(int(x1) + 1, int(round(x2))), max(int(y1) + 1, int(round(y2)))
            motion = float(cv2.absdiff(gray[b:d, a:c], self.prev_gray[b:d, a:c]).mean())
        return BallCandidateV3(frame_index, cx, cy, w, h, score, motion, kind)


def settings_json(settings: CandidateSettings) -> Dict[str, Any]:
    return asdict(settings)


@dataclass
class CandidateRun:
    """A slice's candidates, as stored (`research/ball_v3_candidates.py` writes it as JSON)."""

    clip_id: str
    fps: float
    width: int
    height: int
    frames: List[Dict[str, Any]] = field(default_factory=list)
