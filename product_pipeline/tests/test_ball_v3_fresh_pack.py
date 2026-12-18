from __future__ import annotations

from pathlib import Path

import pytest
from product_pipeline.research.ball_v3_fresh_pack import (
    POOL_SIZE,
    build,
    clip_seed,
    frame_pools,
    sample_frames,
)

N = 1350
BALL = (100.0, 100.0, 110.0, 110.0)


def _shifted(box, dx):
    return (box[0] + dx, box[1], box[2] + dx, box[3])


def test_frames_fall_in_the_right_pool() -> None:
    v2 = {0: BALL, 2: BALL, 3: BALL}
    v3 = {1: BALL, 2: _shifted(BALL, 20.0), 3: _shifted(BALL, 80.0)}
    pools = frame_pools(v2, v3, 5)
    assert pools == {"v3_only": [1], "v2_only": [0], "far_apart": [3]}


def test_every_clip_gets_45_sparse_and_30_focus_frames_spread_apart() -> None:
    v2 = {f: BALL for f in range(0, 700)}
    v3 = {f: BALL for f in range(300, N)}
    frames, source = sample_frames(v2, v3, N, clip_seed("x_cam0"))
    assert sum(1 for f in frames if source[f] == "sparse") == 45
    assert len(frames) == 75
    focus = sorted(f for f in frames if source[f] != "sparse")
    assert all(b - a >= 5 for a, b in zip(focus, focus[1:]))
    assert sum(1 for f in focus if source[f] == "v3_only") == POOL_SIZE
    assert sum(1 for f in focus if source[f] == "v2_only") == POOL_SIZE
    assert sum(1 for f in focus if source[f] == "top_up") == POOL_SIZE  # no far-apart frames: topped up


def test_a_short_pool_is_topped_up_and_the_draw_is_fixed_by_the_seed() -> None:
    v2 = {f: BALL for f in range(N)}
    v3 = {f: BALL for f in range(N) if f not in (500, 501)}
    frames, source = sample_frames(v2, v3, N, clip_seed("y_cam1"))
    again, _ = sample_frames(v2, v3, N, clip_seed("y_cam1"))
    assert frames == again and len(frames) == 75
    assert sum(1 for f in frames if source[f] == "v2_only") == 1  # 500 and 501 are within 5 frames
    assert sum(1 for f in frames if source[f] == "top_up") == 29
    other, _ = sample_frames(v2, v3, N, clip_seed("z_cam1"))
    assert other != frames


def test_a_build_over_a_labelled_clip_is_refused_before_anything_is_written(tmp_path: Path) -> None:
    """A labelled pack keeps the detections its labels were drawn from: the refusal comes first, so a rebuild
    (even one naming a new clip first) touches no file."""
    out = tmp_path / "pack"
    labelled = out / "gt_labels" / "old_clip_cam0.gt.json"
    labelled.parent.mkdir(parents=True)
    labelled.write_text('{"labelled": true}', encoding="utf-8")
    missing = tmp_path / "missing"  # the build never gets as far as reading its inputs
    with pytest.raises(FileExistsError, match="old_clip_cam0.gt.json"):
        build(missing, missing, missing, out, ["new_clip_cam1", "old_clip_cam0"])
    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*")) == [
        "gt_labels",
        "gt_labels/old_clip_cam0.gt.json",
    ]
    assert labelled.read_text(encoding="utf-8") == '{"labelled": true}'
