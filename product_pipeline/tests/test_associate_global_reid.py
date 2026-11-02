from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from product_pipeline.associate_global_reid import (
    DEFAULT_IDENTITY_CONFIG,
    associate_global_tracks_reid,
    merge_identity_config,
)
from product_pipeline.io_models import AlignmentPlan


def test_run_game_cli_can_override_reid_recipe() -> None:
    from product_pipeline.run_game import _resolve_settings, build_parser

    args = build_parser().parse_args(
        [
            "--left-video",
            "left.mp4",
            "--right-video",
            "right.mp4",
            "--calibration-points",
            "calibration.yaml",
            "--field-spec",
            "field.yaml",
            "--output-dir",
            "output",
            "--identity-mode",
            "reid",
            "--identity-split-feature",
            "osnet",
            "--identity-split-change-threshold",
            "0.30",
            "--identity-handoff-overlap-trim",
        ]
    )
    settings = _resolve_settings(args, {"identity": {"split_feature": "torso"}})

    assert settings["identity_mode"] == "reid"
    assert settings["identity"]["split_feature"] == "osnet"
    assert settings["identity"]["split_change_threshold"] == 0.30
    assert settings["identity"]["handoff_overlap_trim_enabled"] is True


def test_run_game_reid_uses_validated_default_recipe() -> None:
    from product_pipeline.run_game import _resolve_settings, build_parser

    args = build_parser().parse_args(
        [
            "--left-video",
            "left.mp4",
            "--right-video",
            "right.mp4",
            "--calibration-points",
            "calibration.yaml",
            "--field-spec",
            "field.yaml",
            "--output-dir",
            "output",
            "--identity-mode",
            "reid",
        ]
    )
    settings = _resolve_settings(args, {})

    assert settings["identity_mode"] == "reid"
    assert settings["identity"]["split_feature"] == "osnet"
    assert settings["identity"]["split_change_threshold"] == 0.20
    assert settings["identity"]["handoff_overlap_trim_enabled"] is True


def test_run_game_feature_override_selects_compatible_threshold() -> None:
    from product_pipeline.run_game import _resolve_settings, build_parser

    args = build_parser().parse_args(
        [
            "--left-video",
            "left.mp4",
            "--right-video",
            "right.mp4",
            "--calibration-points",
            "calibration.yaml",
            "--field-spec",
            "field.yaml",
            "--output-dir",
            "output",
            "--identity-mode",
            "reid",
            "--identity-split-feature",
            "torso",
        ]
    )
    settings = _resolve_settings(
        args,
        {"identity": {"split_feature": "osnet", "split_change_threshold": 0.20}},
    )

    assert settings["identity"]["split_feature"] == "torso"
    assert settings["identity"]["split_change_threshold"] == 0.35


def test_pipeline_default_yaml_uses_validated_reid_recipe() -> None:
    config_path = Path(__file__).resolve().parents[1] / "configs" / "pipeline.default.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    identity = merge_identity_config(config["identity"])

    assert identity["split_feature"] == "osnet"
    assert identity["split_change_threshold"] == 0.20
    assert identity["handoff_overlap_trim_enabled"] is True


RED_BBOX = [10.0, 50.0, 60.0, 170.0]
BLUE_BBOX = [200.0, 50.0, 250.0, 170.0]
RIGHT_RED_BBOX = [100.0, 60.0, 150.0, 180.0]
RED_FIELD = (10.0, 10.0)
BLUE_FIELD = (25.0, 14.0)
RIGHT_RED_FIELD = (10.4, 10.2)


def _track(local_id: int, bbox: list, field_xy: tuple) -> dict:
    return {
        "class_name": "person",
        "local_track_id": int(local_id),
        "bbox_xyxy": list(bbox),
        "field_xy_m": [float(field_xy[0]), float(field_xy[1])],
    }


def _write_video(path: Path, frames: list) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (320, 240))
    assert writer.isOpened()
    for frame in frames:
        writer.write(frame)
    writer.release()


def _frame_with_boxes(boxes: list) -> np.ndarray:
    frame = np.full((240, 320, 3), 30, dtype=np.uint8)
    for bbox, bgr in boxes:
        x1, y1, x2, y2 = [int(v) for v in bbox]
        frame[y1:y2, x1:x2] = bgr
    return frame


def _build_left(tmp_path: Path) -> tuple:
    """Red player as two disjoint fragments (0-9, 20-29) + blue player (0-29)."""
    frames_payload = []
    video_frames = []
    for i in range(30):
        tracks = [_track(1, BLUE_BBOX, BLUE_FIELD)]
        boxes = [(BLUE_BBOX, (200, 60, 20))]
        if i < 10:
            tracks.append(_track(0, RED_BBOX, RED_FIELD))
            boxes.append((RED_BBOX, (20, 20, 220)))
        elif i >= 20:
            tracks.append(_track(5, RED_BBOX, RED_FIELD))
            boxes.append((RED_BBOX, (20, 20, 220)))
        frames_payload.append({"frame_index": i, "tracks": tracks})
        video_frames.append(_frame_with_boxes(boxes))
    video = tmp_path / "left.mp4"
    _write_video(video, video_frames)
    return {"camera_id": "left", "frames": frames_payload}, video


def _build_right(tmp_path: Path) -> tuple:
    """Red player seen continuously by the right camera at the same field spot."""
    frames_payload = []
    video_frames = []
    for i in range(30):
        tracks = [_track(7, RIGHT_RED_BBOX, RIGHT_RED_FIELD)]
        frames_payload.append({"frame_index": i, "tracks": tracks})
        video_frames.append(_frame_with_boxes([(RIGHT_RED_BBOX, (20, 20, 220))]))
    video = tmp_path / "right.mp4"
    _write_video(video, video_frames)
    return {"camera_id": "right", "frames": frames_payload}, video


def _gids_by_source(detections: dict) -> dict:
    """source_local_track_id -> set of assigned global ids."""
    out: dict = {}
    for frame in detections["frames"]:
        for track in frame["tracks"]:
            source = track.get("source_local_track_id", track.get("local_track_id"))
            out.setdefault(int(source), set()).add(track.get("global_player_id"))
    return out


def test_merge_identity_config_defaults_and_overrides() -> None:
    cfg = merge_identity_config({"field_distance_max_m": 9.0, "stride": None})
    assert cfg["field_distance_max_m"] == 9.0
    assert cfg["stride"] == DEFAULT_IDENTITY_CONFIG["stride"]
    assert cfg["merge_feature"] == "osnet"
    assert cfg["split_feature"] == "osnet"
    assert cfg["split_change_threshold"] == 0.20
    assert cfg["cluster_cross_camera_distance_max_m"] == 2.5
    assert cfg["cluster_cross_camera_min_cooccurrence_frames"] == 3
    assert cfg["cluster_cross_camera_tail_bad_fraction_min"] == 0.05
    assert cfg["cluster_cross_camera_tail_min_consecutive_bad_frames"] == 15
    assert cfg["handoff_overlap_trim_enabled"] is True
    assert cfg["handoff_overlap_trim_max_old_tail_frames"] == 15
    assert cfg["handoff_overlap_trim_min_old_history_frames"] == 15
    assert cfg["handoff_overlap_trim_min_new_continuation_frames"] == 15
    assert cfg["handoff_overlap_trim_min_start_close_frames"] == 2
    assert cfg["handoff_overlap_trim_bbox_ioa_min"] == 0.50
    assert cfg["handoff_overlap_trim_field_distance_max_m"] == 1.50

    assert merge_identity_config({"split_feature": "torso"})["split_change_threshold"] == 0.35
    assert merge_identity_config({"split_feature": "cnn"})["split_change_threshold"] == 0.35
    assert (
        merge_identity_config({"split_feature": "torso", "split_change_threshold": 0.27})["split_change_threshold"]
        == 0.27
    )


def test_null_goal_zone_window_in_a_config_file_means_any_gap(tmp_path) -> None:
    """A YAML null must reach the identity stage as None (unbounded), not fall back to the default."""
    assert merge_identity_config({})["goal_zone_link_max_gap_s"] is None  # no window by default
    assert merge_identity_config({"goal_zone_link_max_gap_s": 300.0})["goal_zone_link_max_gap_s"] == 300.0
    windowed = merge_identity_config({"goal_zone_link_max_gap_s": 300.0})
    unbounded = merge_identity_config(dict(windowed, goal_zone_link_max_gap_s=None))
    assert unbounded["goal_zone_link_max_gap_s"] is None
    # associate_global_tracks_reid merges the already-merged settings again; the null must survive that too.
    assert merge_identity_config(unbounded)["goal_zone_link_max_gap_s"] is None

    import product_pipeline.run_game as run_game

    for text, expected in (("300", 300.0), ("null", None)):
        config = tmp_path / f"pipeline_{text}.yaml"
        config.write_text(f"identity:\n  goal_zone_link_max_gap_s: {text}\n")
        args = run_game.build_parser().parse_args(
            ["--left-video", "l.mp4", "--right-video", "r.mp4", "--calibration-points", "c.yaml"]
            + ["--field-spec", "f.yaml", "--output-dir", str(tmp_path / "out"), "--config", str(config)]
        )
        settings = run_game._resolve_settings(args, run_game._load_yaml(config))
        assert settings["identity"]["goal_zone_link_max_gap_s"] == expected


def test_duplicate_fragment_suppression_removes_contained_short_track() -> None:
    from product_pipeline.associate_global_reid import _suppress_duplicate_person_track_fragments

    frames = []
    for frame_index in range(40):
        tracks = [_track(1, [10.0, 20.0, 60.0, 160.0], (8.0, 6.0))]
        if frame_index < 8:
            tracks.append(_track(9, [25.0, 45.0, 59.0, 160.0], (8.2, 6.1)))
        frames.append({"frame_index": frame_index, "tracks": tracks})
    payload = {"frames": frames}

    report = _suppress_duplicate_person_track_fragments(
        payload,
        max_track_frames=30,
        min_long_short_ratio=4.0,
        min_cooccurrence_frames=3,
        min_overlap_ratio=0.5,
        bbox_ioa_min=0.45,
        field_distance_max_m=0.75,
        min_close_ratio=0.4,
    )

    assert report["suppressed_track_count"] == 1
    assert report["suppressed_detection_count"] == 8
    assert report["pairs"][0]["suppressed_local_track_id"] == 9
    assert all(track["local_track_id"] != 9 for frame in payload["frames"] for track in frame["tracks"])


def test_duplicate_fragment_suppression_preserves_two_sustained_crossing_tracks() -> None:
    from product_pipeline.associate_global_reid import _suppress_duplicate_person_track_fragments

    payload = {
        "frames": [
            {
                "frame_index": frame_index,
                "tracks": [
                    _track(1, [10.0, 20.0, 60.0, 160.0], (8.0, 6.0)),
                    _track(2, [25.0, 30.0, 70.0, 160.0], (8.3, 6.2)),
                ],
            }
            for frame_index in range(40)
        ]
    }

    report = _suppress_duplicate_person_track_fragments(
        payload,
        max_track_frames=30,
        min_long_short_ratio=4.0,
        min_cooccurrence_frames=3,
        min_overlap_ratio=0.5,
        bbox_ioa_min=0.45,
        field_distance_max_m=0.75,
        min_close_ratio=0.4,
    )

    assert report["suppressed_track_count"] == 0
    assert all(len(frame["tracks"]) == 2 for frame in payload["frames"])


def _post_split_track(local_id: int, bbox: list, field_xy: tuple) -> dict:
    track = _track(local_id, bbox, field_xy)
    track["source_local_track_id"] = int(local_id)
    return track


def test_handoff_overlap_trim_handles_two_and_six_close_frame_handoffs() -> None:
    from product_pipeline.associate_global_reid import (
        _remap_features_after_split,
        _trim_overlap_handoffs,
    )

    first_bbox = [10.0, 20.0, 60.0, 160.0]
    first_duplicate_bbox = [15.0, 25.0, 58.0, 160.0]
    first_far_bbox = [100.0, 20.0, 150.0, 160.0]
    second_bbox = [200.0, 20.0, 250.0, 160.0]
    second_duplicate_bbox = [205.0, 25.0, 248.0, 160.0]
    frames = []
    for frame_index in range(150):
        tracks = []
        # QF2 R41 -> R40 shape: the old id has 15 tail detections but only
        # the incoming id's first two frames are strongly colocated.
        if 0 <= frame_index <= 29:
            close = frame_index <= 16
            tracks.append(
                _post_split_track(
                    41,
                    first_duplicate_bbox if close else first_far_bbox,
                    (8.3, 6.2) if close else (20.0, 6.0),
                )
            )
        if 15 <= frame_index <= 59:
            tracks.append(_post_split_track(40, first_bbox, (8.0, 6.0)))

        # QF2 R4 -> R62 shape: six close duplicate detections at the handoff.
        if 80 <= frame_index <= 119:
            tracks.append(_post_split_track(4, second_duplicate_bbox, (25.3, 6.2)))
        if 114 <= frame_index <= 149:
            tracks.append(_post_split_track(62, second_bbox, (25.0, 6.0)))
        frames.append({"frame_index": frame_index, "tracks": tracks})
    payload = {"frames": frames}

    report = _trim_overlap_handoffs(
        payload,
        max_old_tail_frames=15,
        min_old_history_frames=15,
        min_new_continuation_frames=15,
        min_start_close_frames=2,
        bbox_ioa_min=0.50,
        field_distance_max_m=1.50,
    )

    assert report["trimmed_handoff_count"] == 2
    assert report["trimmed_detection_count"] == 8
    assert report["reassigned_detection_count"] == 13
    assert report["split_tail_track_count"] == 1
    pairs = {(row["old_local_track_id"], row["new_local_track_id"]): row for row in report["pairs"]}
    assert pairs[(41, 40)]["old_tail_span_frames"] == 15
    assert pairs[(41, 40)]["trimmed_detection_count"] == 2
    assert pairs[(41, 40)]["reassigned_detection_count"] == 13
    assert pairs[(4, 62)]["old_tail_span_frames"] == 6
    assert pairs[(4, 62)]["trimmed_detection_count"] == 6
    assert pairs[(4, 62)]["reassigned_detection_count"] == 0
    assert pairs[(4, 62)]["split_tail_local_track_id"] is None
    assert all(
        not (frame["frame_index"] >= 15 and any(track["local_track_id"] == 41 for track in frame["tracks"]))
        for frame in payload["frames"]
    )

    # The old id diverges after the two proven duplicate rows. Those 13 rows
    # must survive under a fresh id so their overlap with incoming id 40 remains
    # a same-camera cannot-link instead of being silently discarded.
    split_tail_id = pairs[(41, 40)]["split_tail_local_track_id"]
    assert split_tail_id is not None
    retained_divergent_tail = [
        (frame["frame_index"], track)
        for frame in payload["frames"]
        for track in frame["tracks"]
        if track["local_track_id"] == split_tail_id
    ]
    assert [frame_index for frame_index, _track_row in retained_divergent_tail] == list(range(17, 30))
    assert all(track["source_local_track_id"] == 41 for _frame_index, track in retained_divergent_tail)
    assert all(
        not (frame["frame_index"] >= 114 and any(track["local_track_id"] == 4 for track in frame["tracks"]))
        for frame in payload["frames"]
    )

    # Trimming before remap prevents an old-id tail sample from contaminating
    # its post-split merge embedding; the incoming-id sample remains reusable.
    old_feature = np.asarray([1.0, 0.0], dtype=np.float32)
    new_feature = np.asarray([0.0, 1.0], dtype=np.float32)
    remapped = _remap_features_after_split(
        payload,
        {
            41: [(14, old_feature), (15, old_feature), (17, old_feature)],
            40: [(15, new_feature)],
        },
    )
    assert [frame_index for frame_index, _feature in remapped[41]] == [14]
    assert [frame_index for frame_index, _feature in remapped[40]] == [15]
    assert [frame_index for frame_index, _feature in remapped[split_tail_id]] == [17]


def test_handoff_overlap_trim_preserves_genuine_crossing_when_both_continue() -> None:
    from product_pipeline.associate_global_reid import _trim_overlap_handoffs

    frames = []
    for frame_index in range(100):
        tracks = []
        if frame_index <= 79:
            tracks.append(_post_split_track(1, [10.0, 20.0, 60.0, 160.0], (8.2, 6.1)))
        if frame_index >= 20:
            tracks.append(_post_split_track(2, [12.0, 22.0, 62.0, 160.0], (8.0, 6.0)))
        frames.append({"frame_index": frame_index, "tracks": tracks})
    payload = {"frames": frames}

    report = _trim_overlap_handoffs(
        payload,
        max_old_tail_frames=15,
        min_old_history_frames=15,
        min_new_continuation_frames=15,
        min_start_close_frames=2,
        bbox_ioa_min=0.50,
        field_distance_max_m=1.50,
    )

    assert report["trimmed_handoff_count"] == 0
    assert report["trimmed_detection_count"] == 0
    assert report["reassigned_detection_count"] == 0
    assert report["split_tail_track_count"] == 0
    assert sum(track["local_track_id"] == 1 for frame in payload["frames"] for track in frame["tracks"]) == 80


@pytest.mark.parametrize(
    "override",
    [
        {"max_old_tail_frames": 0},
        {"min_start_close_frames": 0},
        {"bbox_ioa_min": float("nan")},
        {"field_distance_max_m": -1.0},
    ],
)
def test_handoff_overlap_trim_rejects_invalid_settings(override) -> None:
    from product_pipeline.associate_global_reid import _trim_overlap_handoffs

    settings = {
        "max_old_tail_frames": 15,
        "min_old_history_frames": 15,
        "min_new_continuation_frames": 15,
        "min_start_close_frames": 2,
        "bbox_ioa_min": 0.50,
        "field_distance_max_m": 1.50,
    }
    settings.update(override)

    with pytest.raises(ValueError):
        _trim_overlap_handoffs({"frames": []}, **settings)


def test_reid_association_merges_fragments_and_cross_camera(tmp_path: Path) -> None:
    left_detections, left_video = _build_left(tmp_path)
    right_detections, right_video = _build_right(tmp_path)
    alignment = AlignmentPlan(left_start_frame=0, right_start_frame=0, aligned_frames=30, right_offset_frames=0)

    result = associate_global_tracks_reid(
        left_detections,
        right_detections,
        alignment,
        left_video=left_video,
        right_video=right_video,
        config={
            "split_feature": "torso",
            "merge_feature": "torso",
            "stride": 1,
            "min_track_frames": 5,
        },
    )

    left_gids = _gids_by_source(left_detections)
    right_gids = _gids_by_source(right_detections)

    # Each source track carries exactly one global id.
    for gids in list(left_gids.values()) + list(right_gids.values()):
        assert len(gids) == 1 and None not in gids

    red_fragment_a = left_gids[0].pop()
    red_fragment_b = left_gids[5].pop()
    blue = left_gids[1].pop()
    right_red = right_gids[7].pop()

    # Same-camera temporal re-id: the two red fragments become one identity,
    # and the right camera's red track joins it across cameras.
    assert red_fragment_a == red_fragment_b == right_red
    assert blue != red_fragment_a

    # Association contract parity with the geometry stage.
    rows = {row["global_player_id"]: row for row in result["global_track_map"]}
    red_row = rows[red_fragment_a]
    assert red_row["camera_support"] == "both"
    assert red_row["left_frames"] == 20
    assert red_row["right_frames"] == 30
    assert red_row["match_count"] >= 10
    assert red_row["median_distance_m"] < 1.0
    assert "|" in str(red_row["left_member_track_ids"])
    blue_row = rows[blue]
    assert blue_row["camera_support"] == "left"

    assert result["timeline"]["frames"], "timeline must be built"
    summary = result["identity_summary"]
    assert summary["mode"] == "reid"
    assert summary["global_identity_count"] == len(rows)
    assert summary["merge_cluster_count"] == 2
    assert summary["handoff_overlap_trim"]["left"]["trimmed_handoff_count"] == 0
    assert summary["handoff_overlap_trim"]["right"]["trimmed_handoff_count"] == 0
    assert summary["cluster_consistency_rejected_pair_count"] == 0
    assert summary["cluster_consistency_tail_rejected_pair_count"] == 0
    assert summary["cluster_consistency_tail_only_rejected_candidate_count"] == 0
    assert summary["cluster_consistency_distinct_tail_violating_member_pair_count"] == 0
    assert summary["max_rejected_cross_camera_median_distance_m"] is None
    assert summary["max_rejected_cross_camera_distance_m"] is None
    assert summary["max_rejected_cross_camera_bad_fraction"] is None
    assert summary["max_rejected_cross_camera_bad_run_frames"] is None
    # Same split/merge feature: one extraction per camera, not two passes per camera.
    assert summary["feature_extraction_passes"] == 2


def test_reid_association_splits_both_cameras_at_once_with_the_same_results(tmp_path: Path) -> None:
    import copy

    left_detections, left_video = _build_left(tmp_path)
    right_detections, right_video = _build_right(tmp_path)
    alignment = AlignmentPlan(left_start_frame=0, right_start_frame=0, aligned_frames=30, right_offset_frames=0)
    config = {"split_feature": "torso", "merge_feature": "torso", "stride": 1, "min_track_frames": 5}
    runs = {}
    for parallel in (False, True):
        left, right = copy.deepcopy(left_detections), copy.deepcopy(right_detections)
        result = associate_global_tracks_reid(
            left,
            right,
            alignment,
            left_video=left_video,
            right_video=right_video,
            config=config,
            parallel_cameras=parallel,
        )
        runs[parallel] = (result, left, right)
    assert runs[True] == runs[False]
    assert runs[True][0]["identity_summary"]["feature_extraction_passes"] == 2


def _store_for(payload: dict, video: Path, frames: range):
    from product_pipeline.gpu.identity_features import compute_feature_store, person_boxes_by_frame
    from product_pipeline.split_player_impure_tracklets import _torso_featurizer

    boxes = person_boxes_by_frame(payload, frames.start, frames.stop)
    return compute_feature_store(video, boxes, frames.start, frames.stop, _torso_featurizer, "torso")


def test_feature_store_gives_the_features_the_video_pass_samples(tmp_path: Path) -> None:
    from product_pipeline.gpu.identity_features import FeatureStore
    from product_pipeline.split_player_impure_tracklets import _collect_features, _torso_featurizer, _track_boxes

    payload, video = _build_left(tmp_path)
    tracks = _track_boxes(payload)
    from_video = _collect_features(tracks, video, stride=3, min_valid_fraction=0.1, featurizer=_torso_featurizer)
    # As match chunks store them: two stretches of the video, saved, loaded and joined.
    halves = [_store_for(payload, video, range(0, 14)), _store_for(payload, video, range(14, 30))]
    for index, half in enumerate(halves):
        half.save(tmp_path / f"half_{index}")
    store = FeatureStore.concatenate([FeatureStore.load(tmp_path / f"half_{index}") for index in range(2)])
    assert len(store) == sum(len(frame["tracks"]) for frame in payload["frames"])
    from_store = store.collect(tracks, stride=3, min_valid_fraction=0.1)
    assert from_store.keys() == from_video.keys()
    for local_id, samples in from_video.items():
        assert [f for f, _ in from_store[local_id]] == [f for f, _ in samples]
        assert all(np.array_equal(a, b) for (_, a), (_, b) in zip(from_store[local_id], samples))
    with pytest.raises(KeyError):
        store.lookup(3, [0.0, 0.0, 1.0, 1.0])


def test_reid_association_reads_chunk_features_without_touching_the_video(tmp_path: Path, monkeypatch) -> None:
    import copy

    import product_pipeline.associate_global_reid as reid_module

    left_detections, left_video = _build_left(tmp_path)
    right_detections, right_video = _build_right(tmp_path)
    alignment = AlignmentPlan(left_start_frame=0, right_start_frame=0, aligned_frames=30, right_offset_frames=0)
    config = {"split_feature": "torso", "merge_feature": "torso", "stride": 1, "min_track_frames": 5}
    stores = {
        "left": _store_for(left_detections, left_video, range(0, 30)),
        "right": _store_for(right_detections, right_video, range(0, 30)),
    }
    runs = {}
    for name, features_from in (("video", None), ("stores", stores)):
        left, right = copy.deepcopy(left_detections), copy.deepcopy(right_detections)
        if features_from is not None:  # no featurizer is built and no video is read
            monkeypatch.setattr(reid_module, "_make_featurizer", lambda *a, **k: pytest.fail("featurizer built"))
            monkeypatch.setattr(reid_module, "_merge_featurizer", lambda *a, **k: pytest.fail("featurizer built"))
            monkeypatch.setattr(reid_module, "_collect_features", lambda *a, **k: pytest.fail("video read"))
        result = associate_global_tracks_reid(
            left,
            right,
            alignment,
            left_video=left_video,
            right_video=right_video,
            config=config,
            features_from=features_from,
        )
        runs[name] = (result, left, right)
    assert runs["stores"][0]["identity_summary"].pop("feature_passes_from_match_chunks") == 2
    assert runs["video"][0]["identity_summary"].pop("feature_passes_from_match_chunks") == 0
    assert runs["stores"] == runs["video"]


def test_reid_association_applies_nondefault_sustained_tail_gate(
    tmp_path: Path,
) -> None:
    left_frames = []
    right_frames = []
    left_video_frames = []
    right_video_frames = []
    for frame_index in range(30):
        left_frames.append(
            {
                "frame_index": frame_index,
                "tracks": [_track(1, RED_BBOX, (0.0, 0.0))],
            }
        )
        right_xy = (0.2, 0.0) if frame_index < 20 else (4.0, 0.0)
        right_frames.append(
            {
                "frame_index": frame_index,
                "tracks": [_track(2, RIGHT_RED_BBOX, right_xy)],
            }
        )
        left_video_frames.append(_frame_with_boxes([(RED_BBOX, (20, 20, 220))]))
        right_video_frames.append(_frame_with_boxes([(RIGHT_RED_BBOX, (20, 20, 220))]))
    left_video = tmp_path / "left_tail.mp4"
    right_video = tmp_path / "right_tail.mp4"
    _write_video(left_video, left_video_frames)
    _write_video(right_video, right_video_frames)
    left_detections = {"camera_id": "left", "frames": left_frames}
    right_detections = {"camera_id": "right", "frames": right_frames}
    alignment = AlignmentPlan(
        left_start_frame=0,
        right_start_frame=0,
        aligned_frames=30,
        right_offset_frames=0,
    )

    result = associate_global_tracks_reid(
        left_detections,
        right_detections,
        alignment,
        left_video=left_video,
        right_video=right_video,
        config={
            "split_enabled": False,
            "merge_feature": "torso",
            "stride": 1,
            "cluster_cross_camera_tail_bad_fraction_min": 0.05,
            "cluster_cross_camera_tail_min_consecutive_bad_frames": 5,
        },
    )

    left_gid = left_detections["frames"][0]["tracks"][0]["global_player_id"]
    right_gid = right_detections["frames"][0]["tracks"][0]["global_player_id"]
    assert left_gid != right_gid
    summary = result["identity_summary"]
    assert summary["cluster_consistency_rejected_pair_count"] == 1
    assert summary["cluster_consistency_tail_rejected_pair_count"] == 1
    assert summary["cluster_consistency_tail_only_rejected_candidate_count"] == 1
    assert summary["cluster_consistency_distinct_tail_violating_member_pair_count"] == 1


def test_load_reused_detections_strips_stale_fields(tmp_path: Path) -> None:
    import json

    from product_pipeline.run_game import _load_reused_detections

    payload = {
        "camera_id": "left",
        "frames": [
            {
                "frame_index": 0,
                "tracks": [
                    {
                        "class_name": "person",
                        "local_track_id": 12,
                        "source_local_track_id": 3,
                        "bbox_xyxy": [0.0, 0.0, 10.0, 10.0],
                        "global_player_id": 9,
                        "team_id": "team_a",
                        "team_assignment_source": "seed",
                        "team_assignment_margin": 0.4,
                        "is_core_player": True,
                        "score": 0.9,
                    }
                ],
            }
        ],
    }
    path = tmp_path / "detections_left_tracks.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    detections = _load_reused_detections(path)
    track = detections["frames"][0]["tracks"][0]
    # Original tracker id restored, stale association/team fields dropped.
    assert track["local_track_id"] == 3
    assert "source_local_track_id" not in track
    for field in ("global_player_id", "team_id", "team_assignment_source", "team_assignment_margin", "is_core_player"):
        assert field not in track
    assert track["score"] == 0.9


def test_physics_filter_rejects_long_gap_same_camera_merge(tmp_path: Path) -> None:
    from product_pipeline.associate_global_reid import _filter_physically_feasible_pairs
    from product_pipeline.merge_player_tracklets_reid import TrackRecord

    def _record(local_id, frames, xy):
        return TrackRecord(
            key=("left", local_id),
            clip_id="left",
            camera="left",
            frames=set(frames),
            start_frame=min(frames),
            end_frame=max(frames),
            embedding=None,
            field_xy_by_frame={f: xy for f in frames},
            detection_count=len(frames),
        )

    a = _record(0, range(0, 10), (10.0, 5.0))
    b = _record(1, range(700, 720), (10.0, 5.0))  # same spot but 23 s later
    kept, rejected = _filter_physically_feasible_pairs(
        [(0.1, 0, 1)], [a, b], max_speed_mps=9.0, slack_m=2.0, fps=30.0, max_gap_s=12.0
    )
    assert kept == []
    assert rejected == 1


def test_goal_zone_link_pairs_bridges_cross_camera_keeper(tmp_path: Path) -> None:
    from product_pipeline.associate_global_reid import _goal_zone_link_pairs
    from product_pipeline.merge_player_tracklets_reid import TrackRecord

    def _record(camera, local_id, frames, xy, embedding):
        return TrackRecord(
            key=(camera, local_id),
            clip_id=camera,
            camera=camera,
            frames=set(frames),
            start_frame=min(frames),
            end_frame=max(frames),
            embedding=embedding,
            field_xy_by_frame={f: xy for f in frames},
            detection_count=len(frames),
        )

    keeper_emb = np.asarray([1.0, 0.0], dtype=np.float32)
    other_emb = np.asarray([0.0, 1.0], dtype=np.float32)
    # Same keeper seen by both cameras at the left goal, positions 4 m apart
    # (beyond the standard 2.5 m gate but within the relaxed 9 m zone gate).
    left_keeper = _record("left", 0, range(0, 100), (1.5, 14.0), keeper_emb)
    right_keeper = _record("right", 7, range(0, 100), (4.5, 17.0), keeper_emb)
    # Different-looking person in the same zone must not link.
    right_other = _record("right", 8, range(0, 100), (2.0, 20.0), other_emb)
    # Midfielder never enters the zone.
    mid = _record("left", 3, range(0, 100), (18.0, 10.0), keeper_emb)

    records = [left_keeper, right_keeper, right_other, mid]
    pairs = _goal_zone_link_pairs(
        records,
        37.25,
        depth_m=6.0,
        min_dwell=0.5,
        appearance_distance_max=0.5,
        relaxed_field_max_m=9.0,
        min_cooccurrence_frames=3,
    )
    linked = {(records[i].key, records[j].key) for _c, i, j in pairs}
    assert (("left", 0), ("right", 7)) in linked
    assert (
        all(records[j].key != ("right", 8) or records[i].key != ("left", 0) for _c, i, j in pairs)
        or (("left", 0), ("right", 8)) not in linked
    )
    assert all(("left", 3) not in (records[i].key, records[j].key) for _c, i, j in pairs)


def test_geometry_strong_pairs_link_cross_view_twins() -> None:
    from product_pipeline.associate_global_reid import _geometry_strong_pairs
    from product_pipeline.merge_player_tracklets_reid import TrackRecord

    def _record(camera, local_id, xy, embedding):
        frames = range(0, 100)
        return TrackRecord(
            key=(camera, local_id),
            clip_id=camera,
            camera=camera,
            frames=set(frames),
            start_frame=0,
            end_frame=99,
            embedding=embedding,
            field_xy_by_frame={f: xy for f in frames},
            detection_count=100,
        )

    view_a = np.asarray([1.0, 0.0, 0.0], dtype=np.float32)
    view_b = np.asarray([0.75, 0.66, 0.0], dtype=np.float32)  # ambivalent, not contradictory
    contradictory = np.asarray([0.0, 0.0, 1.0], dtype=np.float32)

    left_player = _record("left", 0, (12.0, 10.0), view_a)
    right_same = _record("right", 7, (12.5, 10.3), view_b)  # 0.58 m away, mutual best
    right_opponent = _record("right", 8, (14.5, 10.0), contradictory)  # 2.5 m away
    records = [left_player, right_same, right_opponent]

    pairs = _geometry_strong_pairs(
        records,
        min_cooccurrence_frames=50,
        field_distance_max_m=1.0,
        appearance_veto_distance=0.75,
    )
    linked = {(records[i].key, records[j].key) for _c, i, j in pairs}
    assert (("left", 0), ("right", 7)) in linked
    assert len(pairs) == 1

    # Strong appearance contradiction vetoes even perfect geometry.
    right_contradicts = _record("right", 9, (12.4, 10.2), contradictory)
    pairs = _geometry_strong_pairs(
        [left_player, right_contradicts],
        min_cooccurrence_frames=50,
        field_distance_max_m=1.0,
        appearance_veto_distance=0.75,
    )
    assert pairs == []


def test_geometry_strong_pairs_recovers_near_best_sequential_fragments() -> None:
    from product_pipeline.associate_global_reid import _geometry_strong_pairs
    from product_pipeline.merge_player_tracklets_reid import TrackRecord

    embedding = np.asarray([1.0, 0.0], dtype=np.float32)

    def _record(camera, local_id, frames, xy):
        frames = set(frames)
        return TrackRecord(
            key=(camera, local_id),
            clip_id=camera,
            camera=camera,
            frames=frames,
            start_frame=min(frames),
            end_frame=max(frames),
            embedding=embedding,
            field_xy_by_frame={f: xy for f in frames},
            detection_count=len(frames),
        )

    left = _record("left", 1, range(0, 200), (10.0, 8.0))
    right_early = _record("right", 2, range(0, 100), (10.50, 8.0))
    right_late = _record("right", 3, range(100, 200), (10.58, 8.0))
    records = [left, right_early, right_late]

    strict = _geometry_strong_pairs(
        records,
        min_cooccurrence_frames=50,
        field_distance_max_m=1.0,
        appearance_veto_distance=0.75,
    )
    recovered = _geometry_strong_pairs(
        records,
        min_cooccurrence_frames=50,
        field_distance_max_m=1.0,
        appearance_veto_distance=0.75,
        near_best_margin_m=0.15,
    )

    assert len(strict) == 1
    assert {(i, j) for _cost, i, j in recovered} == {(0, 1), (0, 2)}


def test_remap_features_after_split_reuses_samples_on_segment_ids() -> None:
    from product_pipeline.associate_global_reid import _remap_features_after_split

    feature_a = np.asarray([1.0, 0.0], dtype=np.float32)
    feature_b = np.asarray([0.0, 1.0], dtype=np.float32)
    payload = {
        "frames": [
            {
                "frame_index": 3,
                "tracks": [{"class_name": "person", "source_local_track_id": 7, "local_track_id": 20}],
            },
            {
                "frame_index": 9,
                "tracks": [{"class_name": "person", "source_local_track_id": 7, "local_track_id": 21}],
            },
        ]
    }

    remapped = _remap_features_after_split(payload, {7: [(3, feature_a), (9, feature_b)]})

    assert remapped[20] == [(3, feature_a)]
    assert remapped[21] == [(9, feature_b)]


def test_count_unlinked_twins_flags_sustained_colocated_pairs() -> None:
    from product_pipeline.associate_global_reid import _count_unlinked_twins
    from product_pipeline.io_models import AlignmentPlan

    def _detections(camera, gid, xy, n=200):
        return {
            "camera_id": camera,
            "frames": [
                {
                    "frame_index": i,
                    "tracks": [
                        {
                            "class_name": "person",
                            "local_track_id": 1,
                            "global_player_id": gid,
                            "bbox_xyxy": [0, 0, 10, 10],
                            "field_xy_m": list(xy),
                        }
                    ],
                }
                for i in range(n)
            ],
        }

    alignment = AlignmentPlan(left_start_frame=0, right_start_frame=0, aligned_frames=200, right_offset_frames=0)
    # Different gids, same spot, 200 frames -> one twin.
    twins = _count_unlinked_twins(_detections("left", 4, (10.0, 8.0)), _detections("right", 9, (10.4, 8.2)), alignment)
    assert twins == 1
    # Shared gid -> linked, no twin.
    twins = _count_unlinked_twins(_detections("left", 4, (10.0, 8.0)), _detections("right", 4, (10.4, 8.2)), alignment)
    assert twins == 0


def test_count_unlinked_twins_ignores_incidental_repeated_proximity() -> None:
    from product_pipeline.associate_global_reid import _count_unlinked_twins

    left_frames = []
    right_frames = []
    for frame_index in range(200):
        left_frames.append(
            {
                "frame_index": frame_index,
                "tracks": [
                    {
                        "class_name": "person",
                        "global_player_id": 4,
                        "field_xy_m": [10.0, 8.0],
                    }
                ],
            }
        )
        right_frames.append(
            {
                "frame_index": frame_index,
                "tracks": [
                    {
                        "class_name": "person",
                        "global_player_id": 9,
                        "field_xy_m": ([10.4, 8.2] if frame_index % 10 == 0 else [20.0, 18.0]),
                    }
                ],
            }
        )
    alignment = AlignmentPlan(
        left_start_frame=0,
        right_start_frame=0,
        aligned_frames=200,
        right_offset_frames=0,
    )

    twins = _count_unlinked_twins(
        {"frames": left_frames},
        {"frames": right_frames},
        alignment,
        min_frames=15,
        min_close_fraction=0.8,
        min_consecutive_frames=5,
    )

    assert twins == 0


def test_count_unlinked_twins_flags_sustained_partial_lifetime_interval() -> None:
    from product_pipeline.associate_global_reid import _count_unlinked_twins

    left_frames = []
    right_frames = []
    for frame_index in range(400):
        left_frames.append(
            {
                "frame_index": frame_index,
                "tracks": [
                    {
                        "class_name": "person",
                        "global_player_id": 4,
                        "field_xy_m": [10.0, 8.0],
                    }
                ],
            }
        )
        right_frames.append(
            {
                "frame_index": frame_index,
                "tracks": [
                    {
                        "class_name": "person",
                        "global_player_id": 9,
                        "field_xy_m": ([10.4, 8.2] if 100 <= frame_index < 250 else [20.0, 18.0]),
                    }
                ],
            }
        )
    alignment = AlignmentPlan(
        left_start_frame=0,
        right_start_frame=0,
        aligned_frames=400,
        right_offset_frames=0,
    )

    twins = _count_unlinked_twins(
        {"frames": left_frames},
        {"frames": right_frames},
        alignment,
    )

    assert twins == 1


def test_teleport_diagnostic_does_not_splice_raw_camera_positions() -> None:
    from product_pipeline.associate_global_reid import _count_teleport_events
    from product_pipeline.merge_player_tracklets_reid import TrackRecord

    def _record(camera: str, local_id: int, frame: int, xy: tuple[float, float]) -> TrackRecord:
        return TrackRecord(
            key=(camera, local_id),
            clip_id=camera,
            camera=camera,
            frames={frame},
            start_frame=frame,
            end_frame=frame,
            embedding=None,
            field_xy_by_frame={frame: xy},
            detection_count=1,
        )

    # A large left/right calibration disagreement is not a temporal teleport.
    cross_camera = {
        1: {
            "left": [_record("left", 1, 10, (2.0, 2.0))],
            "right": [_record("right", 2, 11, (20.0, 20.0))],
        }
    }
    assert _count_teleport_events(cross_camera) == 0

    # A same-camera fragment boundary with the same jump remains diagnostic.
    same_camera = {
        1: {
            "left": [
                _record("left", 1, 10, (2.0, 2.0)),
                _record("left", 2, 11, (20.0, 20.0)),
            ]
        }
    }
    assert _count_teleport_events(same_camera) == 1


def _random_track_records(seed: int, count: int) -> list:
    """Track records across two cameras: gappy tracks, missing field positions or embeddings, and
    embeddings scattered around a few players so appearance distances straddle the gate."""
    from product_pipeline.merge_player_tracklets_reid import TrackRecord

    rng = np.random.default_rng(seed)
    players = rng.normal(size=(6, 16))
    records = []
    for index in range(count):
        camera = "left" if rng.random() < 0.5 else "right"
        start = int(rng.integers(0, 4000))
        frames = set(range(start, start + int(rng.integers(5, 500))))
        if rng.random() < 0.3:
            frames = {frame for frame in frames if rng.random() < 0.6} or {start}
        field = (
            {}
            if rng.random() < 0.05
            else {
                frame: (float(rng.uniform(0, 37)), float(rng.uniform(0, 27))) for frame in frames if rng.random() < 0.9
            }
        )
        roll = rng.random()
        if roll < 0.05:
            embedding = None
        elif roll < 0.08:
            embedding = np.zeros(16, np.float32)
        else:
            vector = players[int(rng.integers(0, 6))] + rng.normal(scale=float(rng.uniform(0.3, 1.2)), size=16)
            embedding = (vector / np.linalg.norm(vector)).astype(np.float32)
        records.append(
            TrackRecord(
                key=(camera, index),
                clip_id=camera,
                camera=camera,
                frames=frames,
                start_frame=min(frames),
                end_frame=max(frames),
                embedding=embedding,
                field_xy_by_frame=field,
                detection_count=len(frames),
            )
        )
    return records


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("max_gap_s", [12.0, None])
def test_fast_candidate_pairs_equal_candidate_pairs_then_physics_filter(seed: int, max_gap_s) -> None:
    from product_pipeline.associate_global_reid import (
        _feasible_candidate_pairs,
        _filter_physically_feasible_pairs,
    )
    from product_pipeline.merge_player_tracklets_reid import _candidate_pairs

    records = _random_track_records(seed, 320)
    gates = dict(
        appearance_distance_max=0.5, field_distance_max_m=2.5, appearance_weight=0.6, min_cooccurrence_frames=3
    )
    physics = dict(max_speed_mps=9.0, slack_m=2.0, fps=30.0, max_gap_s=max_gap_s)
    expected = _filter_physically_feasible_pairs(_candidate_pairs(records, **gates), records, **physics)
    assert _feasible_candidate_pairs(records, **gates, **physics) == expected
    assert expected[0] and (max_gap_s is None or expected[1])  # the case exercises kept and rejected pairs


@pytest.mark.parametrize("max_gap_s", [2.0, 10.0, 60.0])
def test_bounded_goal_zone_links_are_the_unbounded_links_within_the_gap(max_gap_s: float) -> None:
    from product_pipeline.associate_global_reid import _goal_zone_link_pairs

    records = _random_track_records(7, 260)
    rng = np.random.default_rng(7)
    for record in records:  # most records dwell in one of the two goal zones
        if record.field_xy_by_frame and rng.random() < 0.8:
            x0 = float(rng.uniform(0.5, 5.0)) if rng.random() < 0.5 else float(rng.uniform(32.5, 36.5))
            record.field_xy_by_frame = {
                f: (x0 + float(rng.normal(0, 0.3)), xy[1]) for f, xy in record.field_xy_by_frame.items()
            }
    settings = dict(
        depth_m=6.0, min_dwell=0.5, appearance_distance_max=0.5, relaxed_field_max_m=9.0, min_cooccurrence_frames=3
    )
    unbounded = _goal_zone_link_pairs(records, 37.25, **settings)

    def gap_s(i: int, j: int) -> float:
        a, b = records[i], records[j]
        return max(a.start_frame - b.end_frame, b.start_frame - a.end_frame, 0) / 30.0

    bounded = _goal_zone_link_pairs(records, 37.25, **settings, max_gap_s=max_gap_s, fps=30.0)
    assert bounded == [pair for pair in unbounded if gap_s(pair[1], pair[2]) <= max_gap_s]
    assert unbounded and len(bounded) < len(unbounded)


def _period_record(camera: str, local_id: int, frames: range, embedding: list, detections: int | None = None):
    from product_pipeline.merge_player_tracklets_reid import TrackRecord

    return TrackRecord(
        key=(camera, local_id),
        clip_id=camera,
        camera=camera,
        frames=set(frames),
        start_frame=min(frames),
        end_frame=max(frames),
        embedding=np.asarray(embedding, dtype=np.float32),
        field_xy_by_frame={},
        detection_count=len(frames) if detections is None else detections,
    )


def _relink(records, periods, **overrides):
    from product_pipeline.associate_global_reid import _relink_periods

    settings = dict(appearance_distance_max=0.5, min_detections=50, same_camera_overlap_tolerance_frames=1)
    settings.update(overrides)
    return _relink_periods(records, list(range(1, len(records) + 1)), periods, **settings)


def test_record_periods_count_the_breaks_before_each_record_middle() -> None:
    from product_pipeline.associate_global_reid import _record_periods

    records = [
        _period_record("left", 1, range(0, 300), [1.0, 0.0]),  # middle 149.5 frames = 5 s
        _period_record("left", 2, range(250, 400), [1.0, 0.0]),  # middle 324.5 = 10.8 s: straddles 10 s
        _period_record("left", 3, range(700, 800), [1.0, 0.0]),  # 25 s
    ]
    assert _record_periods(records, (), 30.0) == [0, 0, 0]
    assert _record_periods(records, [20.0, 10.0], 30.0) == [0, 1, 2]


def test_relink_periods_pairs_the_most_similar_first_one_to_one() -> None:
    records = [
        _period_record("left", 1, range(0, 100), [1.0, 0.0, 0.0]),  # A, first half
        _period_record("left", 2, range(0, 100), [0.0, 1.0, 0.0]),  # B, first half
        _period_record("left", 3, range(200, 300), [0.2, 1.0, 0.0]),  # B, second half
        _period_record("left", 4, range(200, 300), [1.0, 0.3, 0.0]),  # A, second half
        _period_record("right", 5, range(200, 300), [0.7, 0.7, 0.0]),  # near both, but both are taken
    ]
    labels, report = _relink(records, [0, 0, 1, 1, 1])

    assert labels == [1, 2, 2, 1, 3]  # numbered in record order, like _merge_clusters
    assert report["paired_identity_count"] == 2


def test_relink_periods_leaves_unlike_small_and_overlapping_identities_apart() -> None:
    records = [
        _period_record("left", 1, range(0, 100), [1.0, 0.0]),
        _period_record("left", 2, range(200, 300), [0.0, 1.0]),  # different appearance
    ]
    assert len(set(_relink(records, [0, 1])[0])) == 2

    records = [
        _period_record("left", 1, range(0, 100), [1.0, 0.0]),
        _period_record("left", 2, range(200, 300), [1.0, 0.0], detections=20),  # too little evidence
    ]
    assert len(set(_relink(records, [0, 1])[0])) == 2

    records = [
        _period_record("left", 1, range(0, 100), [1.0, 0.0]),
        _period_record("left", 2, range(90, 300), [1.0, 0.0]),  # same camera at the same time: 10 frames
    ]
    assert len(set(_relink(records, [0, 1])[0])) == 2


def test_relink_periods_chains_through_every_break() -> None:
    records = [
        _period_record("left", 1, range(0, 100), [1.0, 0.0]),
        _period_record("right", 2, range(200, 300), [0.9, 0.1]),
        _period_record("left", 3, range(400, 500), [1.0, 0.05]),
    ]
    labels, report = _relink(records, [0, 1, 2])
    assert labels == [1, 1, 1]
    assert [pair["period"] for pair in report["pairs"]] == [0, 1]


def test_period_break_cuts_links_then_pairs_the_halves(tmp_path: Path) -> None:
    # The break at 0.5 s (frame 15) separates the second red fragment (frames 20-29) from the first
    # red fragment and the right camera's red track (middle 14.5): the link is cut, then re-paired
    # by appearance unless the fragment has too few detections to be paired.
    for min_detections, rejoined in ((5, True), (1000, False)):
        left_detections, left_video = _build_left(tmp_path)
        right_detections, right_video = _build_right(tmp_path)
        alignment = AlignmentPlan(left_start_frame=0, right_start_frame=0, aligned_frames=30, right_offset_frames=0)
        result = associate_global_tracks_reid(
            left_detections,
            right_detections,
            alignment,
            left_video=left_video,
            right_video=right_video,
            config={
                "split_feature": "torso",
                "merge_feature": "torso",
                "stride": 1,
                "min_track_frames": 5,
                "period_breaks_s": [0.5],
                "period_relink_min_detections": min_detections,
            },
        )
        left_gids = _gids_by_source(left_detections)
        red_a, red_b, blue = left_gids[0].pop(), left_gids[5].pop(), left_gids[1].pop()
        right_red = _gids_by_source(right_detections)[7].pop()
        relink = result["identity_summary"]["period_relink"]

        assert relink["cut_link_count"] >= 1
        assert relink["paired_identity_count"] == int(rejoined)
        assert red_a == right_red and (red_a == red_b) is rejoined
        assert blue not in (red_a, red_b)


def test_no_period_breaks_cut_nothing(tmp_path: Path) -> None:
    left_detections, left_video = _build_left(tmp_path)
    right_detections, right_video = _build_right(tmp_path)
    alignment = AlignmentPlan(left_start_frame=0, right_start_frame=0, aligned_frames=30, right_offset_frames=0)
    result = associate_global_tracks_reid(
        left_detections,
        right_detections,
        alignment,
        left_video=left_video,
        right_video=right_video,
        config={"split_feature": "torso", "merge_feature": "torso", "stride": 1, "min_track_frames": 5},
    )
    assert result["identity_summary"]["period_relink"] == {
        "paired_identity_count": 0,
        "cut_link_count": 0,
        "breaks_s": [],
    }


def test_run_game_cli_passes_period_breaks_to_identity() -> None:
    from product_pipeline.run_game import _resolve_settings, build_parser

    base = ["--left-video", "l.mp4", "--right-video", "r.mp4", "--calibration-points", "c.yaml"]
    base += ["--field-spec", "f.yaml", "--output-dir", "out", "--identity-mode", "reid"]
    parser = build_parser()

    assert _resolve_settings(parser.parse_args(base), {})["identity"]["period_breaks_s"] == ()
    args = parser.parse_args(base + ["--period-breaks", "1450,725"])
    assert _resolve_settings(args, {})["identity"]["period_breaks_s"] == [725.0, 1450.0]
    assert (
        _resolve_settings(parser.parse_args(base + ["--period-breaks", "auto"]), {})["identity"]["period_breaks_s"]
        == "auto"
    )
    for bad in ("12:05", "-3"):
        with pytest.raises(SystemExit):
            parser.parse_args(base + ["--period-breaks", bad])


def _walker(local_id: int, embedding: list, path):
    """A record seen every 3 frames (10 per second) for seconds 0-1199 at path(second) -> (x, y)."""
    from product_pipeline.merge_player_tracklets_reid import TrackRecord

    frames = range(0, 1200 * 30, 3)
    return TrackRecord(
        key=("left", local_id),
        clip_id="left",
        camera="left",
        frames=set(frames),
        start_frame=0,
        end_frame=frames[-1],
        embedding=np.asarray(embedding, dtype=np.float32),
        field_xy_by_frame={f: path(f / 30.0) for f in frames},
        detection_count=len(frames),
    )


def _half_time_match(change_ends: bool) -> list:
    """Two keepers in opposite goal areas and a midfielder; a break from 590 s to 640 s."""

    def keeper(first_half_x: float):
        def path(t: float) -> tuple:
            if t < 590:
                return (first_half_x, 14.0)
            if t < 640:
                return (18.6, 14.0)  # walking to the other end; stands at midfield
            return ((37.25 - first_half_x) if change_ends else first_half_x, 14.0)

        return path

    def midfielder(t: float) -> tuple:
        if 590 <= t < 640:
            return (18.0, 10.0)  # standing during the break
        return (18.0 + 8.0 * np.sin(t / 4.0), 10.0)  # about 2 m/s

    return [
        _walker(1, [1.0, 0.0, 0.0], keeper(2.0)),
        _walker(2, [0.0, 1.0, 0.0], keeper(35.0)),
        _walker(3, [0.0, 0.0, 1.0], midfielder),
    ]


def test_detect_end_change_finds_half_time_and_cuts_in_the_break() -> None:
    from product_pipeline.associate_global_reid import _detect_end_change

    settings = dict(depth_m=6.0, fps=30.0, span_s=240.0, min_score=0.0)
    found = _detect_end_change(_half_time_match(change_ends=True), 37.25, **settings)
    assert found["detected"] and found["swap_score"] > 0.5
    assert 590 <= found["break_s"] <= 640  # the slowest minute near the swap: inside the break

    same_ends = _detect_end_change(_half_time_match(change_ends=False), 37.25, **settings)
    assert not same_ends["detected"] and same_ends["break_s"] is None and same_ends["swap_score"] <= 0.0

    assert not _detect_end_change(_half_time_match(change_ends=True), None, **settings)["detected"]
    too_short = _detect_end_change(_half_time_match(change_ends=True), 37.25, **dict(settings, span_s=700.0))
    assert not too_short["detected"] and too_short["swap_score"] is None


def test_period_breaks_must_be_seconds_or_auto(tmp_path: Path) -> None:
    left_detections, left_video = _build_left(tmp_path)
    right_detections, right_video = _build_right(tmp_path)
    alignment = AlignmentPlan(left_start_frame=0, right_start_frame=0, aligned_frames=30, right_offset_frames=0)
    with pytest.raises(ValueError, match="'auto'"):
        associate_global_tracks_reid(
            left_detections,
            right_detections,
            alignment,
            left_video=left_video,
            right_video=right_video,
            config={"split_feature": "torso", "merge_feature": "torso", "stride": 1, "period_breaks_s": "half-time"},
        )


def _seed_file(players: dict) -> dict:
    return {"schema": "identity_seeds/1", "players": [{"player": p, "tags": tags} for p, tags in players.items()]}


def test_load_identity_seeds_checks_the_file() -> None:
    from product_pipeline.associate_global_reid import load_identity_seeds

    tag = {"camera": "left", "frame_index": 3, "bbox_xyxy": [1.0, 2.0, 30.0, 80.0]}
    assert load_identity_seeds(_seed_file({"p01": [tag]})) == {"p01": [tag]}
    for bad in (
        {"players": []},
        _seed_file({"p01": [dict(tag, camera="middle")]}),
        _seed_file({"p01": [dict(tag, frame_index=-1)]}),
        _seed_file({"p01": [dict(tag, bbox_xyxy=[5.0, 2.0, 4.0, 80.0])]}),
        {"schema": "identity_seeds/1", "players": [{"player": "p01", "tags": []}, {"player": "p01", "tags": []}]},
    ):
        with pytest.raises(ValueError):
            load_identity_seeds(bad)


def test_resolve_seed_tags_finds_the_overlapping_track() -> None:
    from product_pipeline.associate_global_reid import _resolve_seed_tags

    payload = {
        "frames": [
            {
                "frame_index": 7,
                "tracks": [
                    {"class_name": "person", "local_track_id": 4, "bbox_xyxy": [0.0, 0.0, 10.0, 40.0]},
                    {"class_name": "person", "local_track_id": 9, "bbox_xyxy": [50.0, 0.0, 60.0, 40.0]},
                ],
            }
        ]
    }
    seeds = {
        "p01": [{"camera": "left", "frame_index": 7, "bbox_xyxy": [51.0, 1.0, 61.0, 41.0]}],
        "p02": [
            {"camera": "left", "frame_index": 7, "bbox_xyxy": [200.0, 0.0, 210.0, 40.0]},  # no box there
            {"camera": "left", "frame_index": 7, "bbox_xyxy": [0.0, 0.0, 10.0, 40.0]},  # track 4: too short
        ],
    }
    resolved, unresolved = _resolve_seed_tags(
        seeds, {"left": payload, "right": {"frames": []}}, {("left", 9): 0}, iou_min=0.3
    )
    assert resolved == {"p01": [0]} and unresolved == 2


def test_apply_identity_seeds_names_splits_and_joins_clusters() -> None:
    from product_pipeline.associate_global_reid import _apply_identity_seeds

    a, b = [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]
    records = [
        _period_record("left", 1, range(0, 100), a),  # 0: tagged p01; cluster 1
        _period_record("left", 2, range(200, 300), [1.0, 0.1, 0.0]),  # 1: p01-like; cluster 1
        _period_record("left", 3, range(400, 500), [0.0, 0.0, 1.0]),  # 2: looks like nobody; cluster 1
        _period_record("left", 4, range(0, 100), b),  # 3: tagged p02; cluster 2
        _period_record("left", 5, range(600, 700), [0.1, 1.0, 0.0]),  # 4: p02 but merged into cluster 1
        _period_record("right", 6, range(800, 900), [1.0, 0.02, 0.0]),  # 5: p01 in its own cluster 3 -> joined
        _period_record("right", 7, range(810, 900), [1.0, 0.05, 0.0]),  # 6: farther p01 at the same time
        _period_record("right", 8, range(0, 100), [0.0, 0.0, 1.0]),  # 7: a referee
    ]
    labels = [1, 1, 1, 2, 1, 3, 4, 5]
    new, players, report = _apply_identity_seeds(
        records,
        labels,
        {"p01": [0], "p02": [3]},
        record_distance_max=0.2,
        cluster_share_min=0.6,
        member_distance_max=0.35,
        override_margin=0.06,
        together_min=0.5,
        same_camera_overlap_tolerance_frames=1,
    )
    p01 = next(label for label, player in players.items() if player == "p01")
    p02 = next(label for label, player in players.items() if player == "p02")
    assert new[0] == new[1] == new[5] == p01  # named, and joined across clusters
    assert new[3] == new[4] == p02  # moved out of p01's cluster to the closer player
    assert new[2] not in (p01, p02) and new[7] not in (p01, p02)  # unlike anyone: unnamed
    assert new[6] not in (p01, p02)  # the farther of two p01 records at once keeps its own id
    assert report["overlap_unnamed_count"] == 1 and report["named_record_count"] == 5


def _seed_lookalike_records() -> list:
    """p01 tagged; an untagged look-alike's cluster on camera with them; a tagless p01 fragment."""
    return [
        _period_record("left", 1, range(0, 1000), [1.0, 0.0, 0.0]),  # 0: tagged p01; cluster 1
        _period_record("left", 2, range(0, 1000), [1.0, 0.3, 0.0]),  # 1: look-alike, with p01; cluster 2
        _period_record("left", 3, range(2500, 3000), [1.0, 0.32, 0.0]),  # 2: look-alike, p01 not seen; cluster 2
        _period_record("left", 4, range(2000, 2500), [1.0, 0.01, 0.0]),  # 3: p01 merged into cluster 2
        _period_record("left", 5, range(3000, 3500), [1.0, 0.05, 0.0]),  # 4: p01 fragment; cluster 3
        _period_record("left", 6, range(3500, 4000), [1.0, 0.06, 0.0]),  # 5: p01 fragment; cluster 3
    ]


def _apply_lookalike_seeds(together_min: float):
    from product_pipeline.associate_global_reid import _apply_identity_seeds

    return _apply_identity_seeds(
        _seed_lookalike_records(),
        [1, 2, 2, 2, 3, 3],
        {"p01": [0]},
        record_distance_max=0.2,
        cluster_share_min=0.8,
        member_distance_max=0.35,
        override_margin=0.06,
        together_min=together_min,
        same_camera_overlap_tolerance_frames=1,
    )


def test_apply_identity_seeds_leaves_an_untagged_lookalike_seen_with_the_player() -> None:
    new, players, report = _apply_lookalike_seeds(0.5)
    p01 = next(label for label, player in players.items() if player == "p01")
    # cluster 2 is on camera with p01 (all of p01's tagged frames): someone else, so not named whole,
    # and only the member closer to p01 than to the rest of the cluster goes to p01
    assert new[1] == new[2] != p01
    assert new[3] == p01
    assert report["seen_together_unnamed_count"] == 2
    # cluster 3 is never on camera with p01: a fragment, joined whole though nearer its own cluster
    assert new[0] == new[4] == new[5] == p01
    assert report["overlap_unnamed_count"] == 0


def test_apply_identity_seeds_without_the_together_check_takes_the_lookalike() -> None:
    # together_min above any share: no tagless cluster is ever someone else (the rule before)
    new, players, report = _apply_lookalike_seeds(float("inf"))
    p01 = next(label for label, player in players.items() if player == "p01")
    assert new[2] == new[3] == p01  # the look-alike's track out of p01's sight is pulled in
    assert new[1] != p01 and report["overlap_unnamed_count"] == 1  # on camera with p01's tag
    assert report["seen_together_unnamed_count"] == 0


def test_seeds_name_the_tagged_player_end_to_end(tmp_path: Path) -> None:
    left_detections, left_video = _build_left(tmp_path)
    right_detections, right_video = _build_right(tmp_path)
    alignment = AlignmentPlan(left_start_frame=0, right_start_frame=0, aligned_frames=30, right_offset_frames=0)
    result = associate_global_tracks_reid(
        left_detections,
        right_detections,
        alignment,
        left_video=left_video,
        right_video=right_video,
        config={"split_feature": "torso", "merge_feature": "torso", "stride": 1, "min_track_frames": 5},
        seeds={"red": [{"camera": "left", "frame_index": 2, "bbox_xyxy": list(RED_BBOX)}]},
    )
    left_gids = _gids_by_source(left_detections)
    seeds = result["identity_summary"]["identity_seeds"]
    assert seeds["unresolved_tag_count"] == 0 and seeds["tag_count"] == 1
    assert seeds["player_global_ids"]["red"] == left_gids[0].pop() == left_gids[5].pop()
    assert left_gids[1].pop() != seeds["player_global_ids"]["red"]  # the blue player is not named


def test_identity_seeds_need_reid_mode(tmp_path: Path) -> None:
    from product_pipeline.run_game import build_parser, run_pipeline

    seeds = tmp_path / "seeds.json"
    seeds.write_text('{"schema": "identity_seeds/1", "players": []}', encoding="utf-8")
    args = build_parser().parse_args(
        ["--left-video", "l.mp4", "--right-video", "r.mp4", "--calibration-points", "c.yaml"]
        + ["--field-spec", "f.yaml", "--output-dir", str(tmp_path / "out"), "--identity-seeds", str(seeds)]
    )
    with pytest.raises((ValueError, FileNotFoundError)):
        run_pipeline(args)
