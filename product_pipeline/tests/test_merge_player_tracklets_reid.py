import hashlib

import huggingface_hub
import numpy as np
import product_pipeline.merge_player_tracklets_reid as merge_module
import pytest
from product_pipeline.merge_player_tracklets_reid import (
    TrackRecord,
    _candidate_pairs,
    _merge_clusters,
)


def test_resolve_osnet_checkpoint_accepts_verified_local_alias(tmp_path, monkeypatch):
    checkpoint = tmp_path / "osnet.pth"
    payload = b"verified-osnet-fixture"
    checkpoint.write_bytes(payload)
    monkeypatch.setattr(merge_module, "_OSNET_EXPECTED_SHA256", hashlib.sha256(payload).hexdigest())

    resolved = merge_module.resolve_osnet_checkpoint(
        local_alias=checkpoint,
        allow_download=False,
    )

    assert resolved == checkpoint


def test_resolve_osnet_checkpoint_rejects_wrong_checksum(tmp_path, monkeypatch):
    checkpoint = tmp_path / "osnet.pth"
    checkpoint.write_bytes(b"corrupt")
    monkeypatch.setattr(merge_module, "_OSNET_EXPECTED_SHA256", "0" * 64)

    with pytest.raises(ValueError, match="checksum mismatch"):
        merge_module.resolve_osnet_checkpoint(
            local_alias=checkpoint,
            allow_download=False,
        )


def test_resolve_osnet_checkpoint_preserves_custom_source_override(tmp_path, monkeypatch):
    default_alias = tmp_path / "default.pth"
    default_alias.write_bytes(b"default")
    custom_checkpoint = tmp_path / "custom.pth"
    custom_checkpoint.write_bytes(b"custom")
    calls = []

    def fake_download(repo, weight_file, *, local_files_only=False):
        calls.append((repo, weight_file, local_files_only))
        return str(custom_checkpoint)

    monkeypatch.setattr(merge_module, "_OSNET_LOCAL_ALIAS", default_alias)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)

    resolved = merge_module.resolve_osnet_checkpoint(
        allow_download=False,
        repo="example/custom-osnet",
        weight_file="custom-checkpoint.pth",
    )

    assert resolved == custom_checkpoint
    assert calls == [("example/custom-osnet", "custom-checkpoint.pth", True)]


def _rec(key, camera, frames, emb, field=None):
    frames = set(frames)
    field_xy = (
        {f: field[f] for f in frames}
        if isinstance(field, dict)
        else {f: field for f in frames}
        if field is not None
        else {}
    )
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


def test_cluster_distance_gate_blocks_transitive_cross_camera_false_merge():
    # Two same-camera fragments have matching appearance and do not overlap, so
    # they can merge. Only the first is physically compatible with the long
    # opposite-camera track; the second overlaps it while 24 m away. Without a
    # full proposed-cluster check, the valid near edge transitively merges two
    # simultaneous players.
    left_near = _rec(("left", 1), "left", range(0, 40), [1.0, 0.0], field=(1.0, 1.0))
    left_far = _rec(("left", 2), "left", range(138, 413), [1.0, 0.0], field=(25.0, 1.0))
    right_long = _rec(("right", 3), "right", range(0, 413), [1.0, 0.0], field=(1.0, 1.0))
    records = [left_near, left_far, right_long]
    pairs = [(0.01, 0, 1), (0.02, 0, 2)]

    # The same-camera jump is plausible under the product physics gate; cluster
    # consistency, not an earlier speed rejection, must stop the false union.
    from product_pipeline.associate_global_reid import _filter_physically_feasible_pairs

    pairs, physics_rejections = _filter_physically_feasible_pairs(
        pairs,
        records,
        max_speed_mps=9.0,
        slack_m=2.0,
        fps=30.0,
        max_gap_s=12.0,
    )
    assert physics_rejections == 0

    assert len(set(_merge_clusters(records, pairs))) == 1

    diagnostics = {}
    guarded = _merge_clusters(
        records,
        pairs,
        cross_camera_distance_max_m=9.0,
        cross_camera_min_cooccurrence_frames=3,
        diagnostics=diagnostics,
    )

    assert guarded[0] == guarded[1]
    assert guarded[2] != guarded[0]
    assert diagnostics["cross_camera_distance_rejections"] == 1
    assert diagnostics["max_rejected_cross_camera_median_distance_m"] == 24.0


def test_cluster_distance_gate_preserves_relaxed_keeper_link():
    left_keeper = _rec(("left", 1), "left", range(0, 100), [1.0, 0.0], field=(1.5, 14.0))
    right_keeper = _rec(("right", 2), "right", range(0, 100), [1.0, 0.0], field=(4.5, 17.0))
    diagnostics = {}

    labels = _merge_clusters(
        [left_keeper, right_keeper],
        [(0.1, 0, 1)],
        cross_camera_distance_max_m=2.5,
        cross_camera_min_cooccurrence_frames=3,
        relaxed_cross_camera_distance_max_m=9.0,
        relaxed_cross_camera_member_pairs=[(0, 1)],
        diagnostics=diagnostics,
    )

    assert labels[0] == labels[1]
    assert diagnostics == {}


def test_cluster_distance_gate_rejects_sustained_bad_tail_below_median_ceiling():
    frames = range(80)
    left = _rec(("left", 1), "left", frames, [1.0, 0.0], field=(0.0, 0.0))
    right_field = {frame: (0.2, 0.0) if frame < 60 else (4.0, 0.0) for frame in frames}
    right = _rec(("right", 2), "right", frames, [1.0, 0.0], field=right_field)
    diagnostics = {}

    labels = _merge_clusters(
        [left, right],
        [(0.1, 0, 1)],
        cross_camera_distance_max_m=2.5,
        cross_camera_min_cooccurrence_frames=3,
        cross_camera_tail_bad_fraction_min=0.05,
        cross_camera_tail_min_consecutive_bad_frames=15,
        diagnostics=diagnostics,
    )

    assert labels[0] != labels[1]
    assert diagnostics["cross_camera_distance_rejections"] == 1
    assert diagnostics["cross_camera_tail_rejections"] == 1
    assert diagnostics["cross_camera_tail_only_rejections"] == 1
    assert diagnostics["_cross_camera_tail_violating_member_pairs"] == [(0, 1)]
    assert diagnostics["max_rejected_cross_camera_median_distance_m"] == 0.2
    assert diagnostics["max_rejected_cross_camera_distance_m"] == 4.0
    assert diagnostics["max_rejected_cross_camera_bad_fraction"] == 0.25
    assert diagnostics["max_rejected_cross_camera_bad_run_frames"] == 20


def test_cluster_distance_gate_preserves_scattered_bad_frames_without_long_run():
    frames = range(100)
    left = _rec(("left", 1), "left", frames, [1.0, 0.0], field=(0.0, 0.0))
    right_field = {frame: (4.0, 0.0) if frame % 10 == 0 else (0.2, 0.0) for frame in frames}
    right = _rec(("right", 2), "right", frames, [1.0, 0.0], field=right_field)
    diagnostics = {}

    labels = _merge_clusters(
        [left, right],
        [(0.1, 0, 1)],
        cross_camera_distance_max_m=2.5,
        cross_camera_tail_bad_fraction_min=0.05,
        cross_camera_tail_min_consecutive_bad_frames=15,
        diagnostics=diagnostics,
    )

    assert labels[0] == labels[1]
    assert diagnostics == {}


def test_cluster_distance_tail_gate_blocks_transitive_false_merge():
    right_frames = range(120)
    left_prefix = _rec(("left", 1), "left", range(0, 40), [1.0, 0.0], field=(0.2, 0.0))
    left_tail_field = {frame: (0.2, 0.0) if frame < 100 else (4.0, 0.0) for frame in range(40, 120)}
    left_tail = _rec(
        ("left", 2),
        "left",
        range(40, 120),
        [1.0, 0.0],
        field=left_tail_field,
    )
    right = _rec(("right", 3), "right", right_frames, [1.0, 0.0], field=(0.0, 0.0))
    diagnostics = {}

    labels = _merge_clusters(
        [left_prefix, left_tail, right],
        [(0.01, 0, 1), (0.02, 0, 2)],
        cross_camera_distance_max_m=2.5,
        diagnostics=diagnostics,
    )

    assert labels[0] == labels[1]
    assert labels[2] != labels[0]
    assert diagnostics["cross_camera_tail_only_rejections"] == 1


def test_cluster_distance_tail_gate_requires_minimum_bad_fraction():
    frames = range(400)
    left = _rec(("left", 1), "left", frames, [1.0, 0.0], field=(0.0, 0.0))
    right_field = {frame: (4.0, 0.0) if 300 <= frame < 315 else (0.2, 0.0) for frame in frames}
    right = _rec(("right", 2), "right", frames, [1.0, 0.0], field=right_field)
    diagnostics = {}

    labels = _merge_clusters(
        [left, right],
        [(0.1, 0, 1)],
        cross_camera_distance_max_m=2.5,
        cross_camera_tail_bad_fraction_min=0.05,
        cross_camera_tail_min_consecutive_bad_frames=15,
        diagnostics=diagnostics,
    )

    assert labels[0] == labels[1]
    assert diagnostics == {}


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"cross_camera_min_cooccurrence_frames": 0}, "min_cooccurrence"),
        ({"cross_camera_tail_bad_fraction_min": 0.0}, "bad_fraction"),
        ({"cross_camera_tail_bad_fraction_min": float("nan")}, "bad_fraction"),
        ({"cross_camera_tail_min_consecutive_bad_frames": 0}, "consecutive"),
        ({"cross_camera_distance_max_m": -1.0}, "distance_max"),
    ],
)
def test_cluster_distance_gate_rejects_invalid_settings(kwargs, message):
    with pytest.raises(ValueError, match=message):
        _merge_clusters([], [], **kwargs)


def test_cluster_distance_gate_does_not_relax_midfield_pair():
    left_near = _rec(("left", 1), "left", range(0, 10), [1.0, 0.0], field=(18.0, 10.0))
    left_far = _rec(("left", 2), "left", range(20, 50), [1.0, 0.0], field=(26.0, 10.0))
    right_long = _rec(("right", 3), "right", range(0, 50), [1.0, 0.0], field=(18.0, 10.0))

    labels = _merge_clusters(
        [left_near, left_far, right_long],
        [(0.01, 0, 1), (0.02, 0, 2)],
        cross_camera_distance_max_m=2.5,
        cross_camera_min_cooccurrence_frames=3,
        relaxed_cross_camera_distance_max_m=9.0,
        relaxed_cross_camera_member_pairs=[],
    )

    assert labels[0] == labels[1]
    assert labels[2] != labels[0]


def test_merge_pack_enables_cluster_consistency_by_default(tmp_path, monkeypatch):
    left_near = _rec(("left", 1), "left", range(0, 10), [1.0, 0.0], field=(1.0, 1.0))
    left_far = _rec(("left", 2), "left", range(20, 50), [1.0, 0.0], field=(25.0, 1.0))
    right_long = _rec(("right", 3), "right", range(0, 50), [1.0, 0.0], field=(1.0, 1.0))
    records = [left_near, left_far, right_long]

    monkeypatch.setattr(merge_module, "_load_manifest", lambda _path: {"clips": []})
    monkeypatch.setattr(merge_module, "_merge_featurizer", lambda *args, **kwargs: object())
    monkeypatch.setattr(merge_module, "_build_track_records", lambda *args, **kwargs: records)
    monkeypatch.setattr(
        merge_module,
        "_candidate_pairs",
        lambda *args, **kwargs: [(0.01, 0, 1), (0.02, 0, 2)],
    )
    monkeypatch.setattr(
        merge_module,
        "_write_reassociated",
        lambda *args, **kwargs: {"out_manifest_json": str(tmp_path / "manifest.json")},
    )

    summary = merge_module.merge_pack(
        tmp_path / "source.json",
        out_dir=tmp_path / "merged",
        repo_root=tmp_path,
    )

    assert summary["global_identity_count"] == 2
    assert summary["cluster_consistency_rejected_pair_count"] == 1
    assert summary["cluster_consistency_tail_rejected_pair_count"] == 1
    assert summary["cluster_consistency_tail_only_rejected_candidate_count"] == 0
    assert summary["cluster_consistency_distinct_tail_violating_member_pair_count"] == 1
    assert summary["settings"]["cluster_cross_camera_distance_max_m"] == 2.5
    assert summary["settings"]["cluster_cross_camera_tail_bad_fraction_min"] == 0.05
    assert summary["settings"]["cluster_cross_camera_tail_min_consecutive_bad_frames"] == 15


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
