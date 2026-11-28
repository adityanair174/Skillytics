import csv
import json
from pathlib import Path

import numpy as np
import pytest
from product_pipeline.distance_metrics import compute_player_metrics_with_quality
from product_pipeline.research.sprint_profile_vs_usual import (
    PLAYER_MAP_SCHEMA,
    compare_with_usual,
    identity_label_rows,
    load_player_map,
    load_run,
    playing_quarters,
    product_agreement,
    sprint_profiles,
)

FPS = 10.0


def _positions(duration_s: float, sprints_at_s: list[float]) -> np.ndarray:
    """A player jogging at 1.5 m/s (turning every 10 s) who sprints at 6.5 m/s for 3 s at each given time."""
    n = int(duration_s * FPS)
    t = np.arange(n) / FPS
    speed = np.full(n, 1.5)
    for start in sprints_at_s:
        speed[(t >= start) & (t < start + 3.0)] = 6.5
    direction = np.where((t // 10).astype(int) % 2 == 0, 1.0, -1.0)
    x = 18.0 + np.cumsum(speed * direction) / FPS
    return np.stack([x, np.full(n, 12.0)], axis=1)


def _write_run(tmp_path: Path, duration_s: float, sprints_at_s: list[float], breaks_s: list[float]) -> Path:
    run = tmp_path / f"run_{int(duration_s)}"
    run.mkdir()
    runner = _positions(duration_s, sprints_at_s)
    walker = _positions(duration_s, [])
    frames = []
    for i in range(len(runner)):
        players = [
            {"global_player_id": gid, "x_m": float(xy[0]), "y_m": float(xy[1] + offset), "camera_support": "both"}
            for gid, xy, offset in ((1, runner[i], 0.0), (2, walker[i], 5.0))
        ]
        frames.append({"aligned_frame_index": i, "players": players})
    (run / "field_map_timeline_polished.json").write_text(json.dumps({"frames": frames}))
    timeline = {
        "frames": [
            {
                "aligned_frame_index": f["aligned_frame_index"],
                "tracks": [
                    {
                        "global_player_id": p["global_player_id"],
                        "field_xy_m": [p["x_m"], p["y_m"]],
                        "camera_id": "both",
                        "score": 1.0,
                    }
                    for p in f["players"]
                ],
            }
            for f in frames
        ]
    }
    rows, _ = compute_player_metrics_with_quality(timeline, [], fps=FPS, min_step_m=0.03, max_speed_mps=11.0)
    for row in rows:
        # Player 1 is a confirmed team-A player; player 2 has no team, so the product never shows them.
        row.update({"is_core_player": True, "team_id": "team_a" if row["global_player_id"] == 1 else None})
    (run / "player_metrics.json").write_text(json.dumps({"players": rows}))
    manifest = {
        "fps": FPS,
        "alignment": {"aligned_frames": len(frames)},
        "settings": {"min_step_m": 0.03, "max_speed_mps": 11.0, "gap_fill_max_frames": 45},
        "identity": {"period_relink": {"breaks_s": breaks_s}},
        "distance_quality": {"calibration_accuracy_validation": {"status": "held_out_validated"}},
    }
    (run / "run_manifest.json").write_text(json.dumps(manifest))
    return run


def test_quarters_split_each_half_around_the_break():
    assert playing_quarters(800, 1.0) == [(0, 200), (200, 400), (400, 600), (600, 800)]
    # A cut at 300 s: quarter 1 is the first half's first half, quarter 4 the second half's second half.
    assert playing_quarters(800, 1.0, [300.0]) == [(0, 150), (150, 300), (300, 550), (550, 800)]


def test_profile_follows_product_policy_and_gates(tmp_path):
    run = load_run(_write_run(tmp_path, 800.0, sprints_at_s=[50.0, 150.0, 450.0], breaks_s=[]), "m1")
    profiles = sprint_profiles(run, resamples=50)

    # Whole-match numbers are the product's own (same function, same frames).
    agreement = product_agreement(run, profiles)
    assert {name: block["max_abs_diff"] for name, block in agreement.items()} == {
        "sustained_top_speed_mps": 0.0,
        "accel_efforts_count": 0.0,
        "distance_m": 0.0,
    }

    runner = profiles["players"]["1"]
    assert runner["values"]["top_speed_mps"] == pytest.approx(6.5, abs=0.1)
    assert runner["counts"] == {"top_speed_mps": True, "accel_rate_per_10min": True, "late_dropoff_ratio": True}
    # Two sprints in the first quarter, none in the last: all high-speed running is early.
    assert runner["quarters"][0]["hsr_share"] > 0.1
    assert runner["quarters"][3]["hsr_share"] == 0.0
    assert runner["values"]["late_dropoff_ratio"] == 0.0
    assert runner["bootstrap_se"]["top_speed_mps"] is not None
    assert set(runner["split_half"]) == {"even", "odd"}

    walker = profiles["players"]["2"]
    assert walker["counts"] == {"top_speed_mps": False, "accel_rate_per_10min": False, "late_dropoff_ratio": False}
    assert "not_confirmed_player" in walker["gate_reasons"]["top_speed_mps"]


def test_clip_has_no_late_match(tmp_path):
    run = load_run(_write_run(tmp_path, 120.0, sprints_at_s=[20.0], breaks_s=[]), "clip")
    runner = sprint_profiles(run, resamples=20)["players"]["1"]
    assert runner["counts"]["top_speed_mps"] is True
    assert "clip_too_short_for_late_match" in runner["gate_reasons"]["late_dropoff_ratio"]


def test_change_is_called_only_beyond_the_noise():
    history = [
        {"match_id": "a", "value": 6.0, "se": 0.1, "counts": True},
        {"match_id": "b", "value": 6.1, "se": 0.1, "counts": True},
        {"match_id": "c", "value": 5.0, "se": 0.1, "counts": True},
        {"match_id": "d", "value": 9.0, "se": 0.1, "counts": False},
    ]
    verdicts = [row["verdict"] for row in compare_with_usual(history)]
    assert verdicts == ["first_match", "within_noise", "below_usual", "not_counted"]


def test_player_map_must_say_how_it_was_made(tmp_path):
    path = tmp_path / "map.json"
    path.write_text(json.dumps({"schema": PLAYER_MAP_SCHEMA, "source": "guess", "players": {"p": {"m1": 1}}}))
    with pytest.raises(ValueError, match="source"):
        load_player_map(path)
    path.write_text(
        json.dumps({"schema": PLAYER_MAP_SCHEMA, "source": "manual", "players": {"p": {"m1": 1}, "q": {"m1": 1}}})
    )
    with pytest.raises(ValueError, match="both"):
        load_player_map(path)


def test_identity_labels_name_rows_through_member_tracks(tmp_path):
    pack = tmp_path / "pack"
    pack.mkdir()
    crops = [
        {"crop_id": "a", "side": "left", "local_track_id": 3},
        {"crop_id": "b", "side": "right", "local_track_id": 9},
        {"crop_id": "c", "side": "left", "local_track_id": 4},
        {"crop_id": "d", "side": "left", "local_track_id": 4},
    ]
    (pack / "pack.json").write_text(json.dumps({"crops": crops}))
    roster = [{"id": "p1", "name": "one", "team": "A"}, {"id": "p2", "name": "two", "team": "A"}]
    labels = {"roster": roster, "crops": {"a": "p1", "b": "p1", "c": "p2", "d": "ref"}}
    (pack / "labels.json").write_text(json.dumps(labels))
    run = tmp_path / "run"
    run.mkdir()
    with (run / "global_track_map.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["global_player_id", "left_member_track_ids", "right_member_track_ids"]
        )
        writer.writeheader()
        writer.writerow({"global_player_id": 7, "left_member_track_ids": "3", "right_member_track_ids": "9"})
        writer.writerow({"global_player_id": 8, "left_member_track_ids": "4", "right_member_track_ids": ""})
    named = identity_label_rows(pack, run)
    assert named["rows"]["7"] == {"dominant_player": "p1", "purity": 1.0, "player_sightings": 2, "other_sightings": 0}
    assert named["rows"]["8"]["other_sightings"] == 1
    assert named["players"]["p1"]["global_player_id"] == 7
