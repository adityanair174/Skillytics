import numpy as np

from product_pipeline.merge_player_tracklets_reid import (
    TrackRecord,
    _candidate_pairs,
    _merge_clusters,
)


def _rec(key, camera, frames, emb, field=None):
    frames = set(frames)
    field_xy = {f: field for f in frames} if field is not None else {}
    return TrackRecord(
        key=key,
        clip_id=camera,
        camera=camera,
        frames=frames,
        start_frame=min(frames),
        end_frame=max(frames),
        embedding=np.asarray(emb, dtype=np.float32) if emb is not None else None,
        field_xy_by_frame=field_xy,
        detection_count=len(frames),
    )


def _labels(records, **kw):
    defaults = dict(
        appearance_distance_max=0.5,
        field_distance_max_m=2.5,
        appearance_weight=0.6,
        min_cooccurrence_frames=3,
    )
    defaults.update(kw)
    pairs = _candidate_pairs(records, **defaults)
    return _merge_clusters(records, pairs)


def test_same_camera_disjoint_fragments_merge_but_overlapping_do_not():
    # A and B: same player, same camera, temporally disjoint, same appearance -> merge.
    # C: same camera, overlaps A in time -> must never share a global id with A.
    a = _rec(("cam0", 1), "cam0", [0, 1, 2], [1.0, 0.0])
    b = _rec(("cam0", 2), "cam0", [10, 11, 12], [1.0, 0.0])
    c = _rec(("cam0", 3), "cam0", [1, 2, 3], [1.0, 0.0])
    labels = _labels([a, b, c])
    assert labels[0] == labels[1]  # A,B merged
    assert labels[2] != labels[0]  # C kept separate despite identical appearance


def test_cluster_overlap_tolerance_admits_one_frame_handoff_only():
    left = _rec(("left", 1), "left", range(0, 21), [1.0, 0.0])
    right_old = _rec(("right", 2), "right", range(0, 11), [1.0, 0.0])
    right_new = _rec(("right", 3), "right", range(10, 21), [1.0, 0.0])
    pairs = [(0.01, 0, 1), (0.02, 0, 2)]

    strict = _merge_clusters([left, right_old, right_new], pairs)
    tolerant = _merge_clusters(
        [left, right_old, right_new],
        pairs,
        same_camera_overlap_tolerance_frames=1,
    )

    assert strict[0] == strict[1]
    assert strict[2] != strict[0]
    assert tolerant[0] == tolerant[1] == tolerant[2]


def test_cross_camera_same_field_merges_far_field_does_not():
    # A (cam0) and D (cam1): co-located in field at shared frames -> merge.
    # E (cam1): far in field and different appearance -> stays separate from A.
    a = _rec(("cam0", 1), "cam0", [0, 1, 2], [1.0, 0.0], field=(5.0, 5.0))
    d = _rec(("cam1", 1), "cam1", [0, 1, 2], [1.0, 0.0], field=(5.1, 5.0))
    e = _rec(("cam1", 2), "cam1", [0, 1, 2], [0.0, 1.0], field=(20.0, 20.0))
    labels = _labels([a, d, e])
    assert labels[0] == labels[1]  # A,D merged across cameras
    assert labels[2] != labels[0]  # E not merged (far field + different appearance)


def test_appearance_gate_blocks_same_camera_merge_when_appearance_differs():
    # Same camera, disjoint in time, but different appearance -> should not merge.
    a = _rec(("cam0", 1), "cam0", [0, 1, 2], [1.0, 0.0])
    b = _rec(("cam0", 2), "cam0", [10, 11, 12], [0.0, 1.0])
    labels = _labels([a, b])
    assert labels[0] != labels[1]
