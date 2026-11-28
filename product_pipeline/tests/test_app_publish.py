"""A finished match into the player app: the bundle from a run's outputs, published to the app's store."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest
from product_pipeline.app_bundle import iter_array_items, possession_payload, team_ball_payload
from product_pipeline.app_publish import (
    DirStore,
    app_match_id,
    describe_match,
    list_matches,
    publish_finish,
    publish_run,
    unpublish,
)

from product_pipeline import ground_ingest

FPS = 30
FRAMES = 92
SIZE = (960, 540)
GIDS = (1, 2, 3)
GROUND, MATCH = "prokick", "2026-11-15_19-02-11_a1b2c3"
APP_ID = "prokick-2026-11-15-19-02-11-a1b2c3"


# ---- reading big timelines a frame at a time -----------------------------------------------------
def test_the_streaming_reader_reads_what_json_load_reads(tmp_path: Path) -> None:
    doc = {
        "alignment": {"left_start_frame": 1, "offset": -1.5e-3},
        "frames": [{"i": i, "x": i * 0.1, "name": f'p{i}\n"q"', "ok": i % 2 == 0, "none": None} for i in range(300)],
        "after": {"never": "read"},
    }
    path = tmp_path / "timeline.json"
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    for chunk in (1, 7, 64, 1 << 20):  # values and numbers split across every chunk boundary
        head: dict = {}
        assert list(iter_array_items(path, "frames", head, chunk=chunk)) == doc["frames"]
        assert head == {"alignment": doc["alignment"]}

    rows = tmp_path / "ball.json"
    rows.write_text(json.dumps([1, 22, 333, {"a": [4444]}]), encoding="utf-8")
    assert list(iter_array_items(rows, chunk=3)) == [1, 22, 333, {"a": [4444]}]
    empty = tmp_path / "empty.json"
    empty.write_text('{"frames": []}', encoding="utf-8")
    assert list(iter_array_items(empty, "frames")) == []
    with pytest.raises(KeyError):
        list(iter_array_items(empty, "players"))


# ---- naming ---------------------------------------------------------------------------------------
def test_a_match_is_named_by_its_ground_and_day_never_its_hour() -> None:
    from datetime import datetime, timezone

    assert app_match_id(GROUND, MATCH) == APP_ID
    long_one = app_match_id("a-very-long-ground-name-for-a-very-long-test", MATCH + "_and_more_words")
    assert len(long_one) <= 64 and long_one == app_match_id(
        "a-very-long-ground-name-for-a-very-long-test", MATCH + "_and_more_words"
    )
    assert long_one != app_match_id("a-very-long-ground-name-for-a-very-long-test", MATCH + "_and_more_word")

    published = datetime(2026, 11, 16, 9, 0, tzinfo=timezone.utc)
    words = describe_match(GROUND, MATCH, "Pro Kick", published)
    assert words["title"] == "Sun 15 Nov" and words["when"] == "Sunday 15 November 2026"
    assert "19" not in words["title"] + words["when"]  # no time of day
    assert words["order"] == 20261115190211
    no_clock = describe_match(GROUND, "1970-01-01_00-00-07_ffffff", "Pro Kick", published)
    assert no_clock["when"] == "Monday 16 November 2026"


# ---- a small run --------------------------------------------------------------------------------
def _box(gid: int, frame: int) -> list:
    x0 = 80 + 280 * (gid - 1) + (frame % 10)
    return [float(x0), 200.0, float(x0 + 50), 290.0]


def _video(path: Path, frames: int) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, SIZE)
    for frame in range(frames):
        image = np.full((SIZE[1], SIZE[0], 3), 60, np.uint8)
        for gid in GIDS:
            x0, y0, x1, y1 = (int(v) for v in _box(gid, frame))
            colour = (40, 40, 220) if gid < 3 else (220, 60, 30)  # red, red, blue shirts (BGR)
            cv2.rectangle(image, (x0, y0), (x1, y1), colour, -1)
        writer.write(image)
    writer.release()
    return path


def make_run(root: Path, left_offset: int = 1) -> dict:
    """A 3-s run: three players, one official, the left camera a frame behind (as on QF-1)."""
    out = root / "outputs"
    out.mkdir(parents=True)
    offsets = {"left": left_offset, "right": 0}
    aligned = FRAMES - 2
    (out / "run_manifest.json").write_text(
        json.dumps({"fps": float(FPS), "created_at_utc": "2026-11-15T20:10:00+00:00", "identity": {}}), "utf-8"
    )
    teams = {1: "team_a", 2: "team_a", 3: "team_b"}
    rows = [{"global_player_id": g, "team_id": teams[g], "observed_time_s": 3.0} for g in GIDS]
    rows.append({"global_player_id": 9, "team_id": "non_player", "observed_time_s": 3.0})
    (out / "player_metrics.json").write_text(json.dumps({"players": rows}), "utf-8")
    metrics = {
        "distance": {"status": "directional", "value": 123.4, "unit": "m", "user_message": "About", "reason_codes": []},
        "touches": {
            "status": "withheld",
            "value": None,
            "unit": "count",
            "user_message": "Held back",
            "reason_codes": ["no_gt"],
        },
    }
    report = {
        "schema_version": "post_game_report/0.5.0",
        "gate_policy_version": "post_game_report_gates/0.5.0",
        "match": {"analyzed_duration_s": aligned / FPS, "field": {"length_m": 37.25, "width_m": 27.75}},
        "data_quality": {"status": "directional"},
        "metric_eligibility": {
            "distance": {"status": "directional", "explanation": "estimate"},
            "touches": {"status": "withheld", "explanation": "no ground truth"},
        },
        "report_scope": {"visibility": {"cameras": 2}},
        "coverage_policy": {"gates_pct": {"directional": 50}},
        "players": [
            {
                "global_player_id": g,
                "team_id": teams[g],
                "coverage": {"observed_time_s": 3.0, "coverage_pct": 100.0, "camera_support": "both"},
                "metrics": metrics,
            }
            for g in GIDS
        ],
    }
    (out / "post_game_report.json").write_text(json.dumps(report), "utf-8")
    field = {
        "alignment": {"aligned_frames": aligned},
        "frames": [
            {
                "aligned_frame_index": a,
                "players": [{"global_player_id": g, "x_m": 5.0 * g, "y_m": 10.0} for g in (*GIDS, 9)],
            }
            for a in range(aligned)
        ],
        "config": {"after": "the frames"},
    }
    (out / "field_map_timeline_polished.json").write_text(json.dumps(field, indent=2), "utf-8")
    ball = [{"ball_detected": a % 2 == 0, "ball_xy_m": [18.0, 13.0], "source": "detection"} for a in range(aligned)]
    (out / "ball_timeline.json").write_text(json.dumps(ball), "utf-8")
    tracks = [
        {
            "aligned_frame_index": a,
            "tracks": [
                {
                    "camera_id": camera,
                    "frame_index": a + offsets[camera],
                    "aligned_frame_index": a,
                    "global_player_id": g,
                    "field_role": "on_field_player",
                    "bbox_xyxy": _box(g, a + offsets[camera]),
                    "score": 0.9,
                }
                for camera in ("left", "right")
                for g in GIDS
            ],
        }
        for a in range(aligned)
    ]
    (out / "global_tracks_timeline.json").write_text(json.dumps({"alignment": {}, "frames": tracks}, indent=2), "utf-8")
    for camera in ("left", "right"):
        detections = {
            "camera_id": camera,
            "video_meta": {"fps": float(FPS), "width": SIZE[0], "height": SIZE[1]},
            "frames": [
                {
                    "frame_index": f,
                    "timestamp_s": f / FPS,
                    "tracks": [
                        {"local_track_id": g, "class_name": "person", "bbox_xyxy": _box(g, f), "global_player_id": g}
                        for g in GIDS
                    ],
                }
                for f in range(FRAMES)
            ],
        }
        (out / f"detections_{camera}_tracks.json").write_text(json.dumps(detections, indent=2), "utf-8")
    videos = {camera: _video(root / f"{camera}.mp4", FRAMES) for camera in ("left", "right")}
    (out / "replay").mkdir()
    for camera, video in videos.items():
        shutil.copyfile(video, out / "replay" / f"{camera}.mp4")
    return {"outputs": out, "videos": videos}


class RecordingStore(DirStore):
    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.order: list[str] = []

    def put_file(self, key, source):
        super().put_file(key, source)
        self.order.append(key)

    def put_json(self, key, payload):
        super().put_json(key, payload)
        self.order.append(key)


def test_a_run_is_published_with_its_own_statuses_and_listed_last(tmp_path: Path) -> None:
    run = make_run(tmp_path / "run")
    store = RecordingStore(tmp_path / "store")
    result = publish_run(
        outputs=run["outputs"],
        videos=run["videos"],
        store=store,
        ground_id=GROUND,
        match_id=MATCH,
        venue="Pro Kick",
        work=tmp_path / "work",
        footage=run["outputs"] / "replay",
        run_name=f"{GROUND}_{MATCH}",
        log=lambda line: None,
    )
    assert result["status"] == "published" and result["match"] == APP_ID
    base = f"matches/{APP_ID}/runs/20261115201000/"
    assert result["path"] == base
    # Every file first, the catalog entry last: the app never lists a match that isn't all there.
    assert store.order[-1] == f"catalog/{APP_ID}.json"
    assert all(key.startswith(base) for key in store.order[:-1])

    bundle = json.loads((tmp_path / "store" / base / "match.json").read_text("utf-8"))
    assert (
        bundle["match"]["id"] == APP_ID
        and bundle["match"]["title"] == "Sun 15 Nov"
        and bundle["match"]["venue"] == "Pro Kick"
    )
    assert bundle["source"]["preview_assumptions"] == []  # the cloud assumes nothing
    assert bundle["trust"]["eligibility"]["touches"]["status"] == "withheld"
    player = bundle["players"][0]
    assert player["metrics"]["touches"] == {
        "status": "withheld",
        "value": None,
        "unit": "count",
        "user_message": "Held back",
        "reason_codes": ["no_gt"],
    }
    assert player["metrics"]["distance"]["status"] == "directional" and player["metrics"]["distance"]["value"] == 123.4
    assert bundle["identity"]["run"] == f"{GROUND}_{MATCH}@2026-11-15T20:10:00+00:00"
    assert {p["key"] for p in bundle["players"]} == {"p1", "p2", "p3"}
    assert bundle["match"]["field"]["halfway_x_m"] == 18.625

    tags = json.loads((tmp_path / "store" / base / "tag_moments.json").read_text("utf-8"))
    assert tags["match_id"] == APP_ID and tags["frame"] == list(SIZE)
    replay = json.loads((tmp_path / "store" / base / "replay.json").read_text("utf-8"))
    assert replay["frame"] == list(SIZE) and replay["frame_offsets"] == {"left": [1, 1], "right": [0, 0]}
    assert (tmp_path / "store" / base / "replay" / "left.mp4").stat().st_size > 0
    assert result["replay"]["included"] is True

    entry = list_matches(store)[0]
    assert entry["id"] == APP_ID and entry["path"] == base and entry["order"] == 20261115190211
    assert entry["trust"] == {"overall": "directional", "metrics": {"distance": "directional", "touches": "withheld"}}


def test_footage_that_would_drift_is_left_out_and_the_match_still_published(tmp_path: Path) -> None:
    run = make_run(tmp_path / "run", left_offset=5)
    store = DirStore(tmp_path / "store")
    result = publish_run(
        outputs=run["outputs"],
        videos=run["videos"],
        store=store,
        ground_id=GROUND,
        match_id=MATCH,
        venue="Pro Kick",
        work=tmp_path / "work",
        footage=run["outputs"] / "replay",
        log=lambda line: None,
    )
    assert result["status"] == "published" and result["replay"]["included"] is False
    assert "drift" in result["replay"]["reason"]
    assert not list((tmp_path / "store").rglob("replay.json")) and not list((tmp_path / "store").rglob("*.mp4"))


def test_the_finish_publishes_only_with_consent_and_never_fails_for_it(tmp_path: Path) -> None:
    job = {"job_id": f"{GROUND}_{MATCH}"}

    def no_store(uri):
        raise AssertionError("no store without consent")

    assert publish_finish(job, tmp_path, {}, tmp_path, no_store)["status"] == "skipped"
    job["app"] = {"publish": True, "consent": "", "ground": GROUND, "match_id": MATCH}
    assert publish_finish(job, tmp_path, {}, tmp_path, no_store)["status"] == "skipped"

    def broken_store(uri):
        assert uri == "ssm:/skillytics/app-store"
        raise RuntimeError("R2 said no")

    job["app"]["consent"] = "Pro Kick and the players, 1 Nov 2026"
    result = publish_finish(job, tmp_path, {}, tmp_path, broken_store, log=lambda line: None)
    assert result == {"status": "failed", "error": "RuntimeError: R2 said no"}


def test_a_match_can_be_taken_out_of_the_app(tmp_path: Path) -> None:
    store = DirStore(tmp_path / "store")
    store.put_json(f"catalog/{APP_ID}.json", {"id": APP_ID, "order": 1})
    (tmp_path / "clip.mp4").write_bytes(b"x")
    store.put_file(f"matches/{APP_ID}/runs/1/replay/left.mp4", tmp_path / "clip.mp4")
    assert unpublish(store, APP_ID) == {"match": APP_ID, "was_listed": True, "files_deleted": 0}
    assert list_matches(store) == [] and store.keys(f"matches/{APP_ID}/")
    assert unpublish(store, APP_ID, delete_files=True)["files_deleted"] == 1
    assert store.keys(f"matches/{APP_ID}/") == []
    with pytest.raises(ValueError):
        store.put_json("../outside.json", {})


def test_a_ground_publishes_to_the_app_only_with_consent_written_down() -> None:
    assert ground_ingest.app_settings({"display_name": "Pro Kick"}, "prokick") == {
        "publish": False,
        "consent": None,
        "venue": "Pro Kick",
    }
    with pytest.raises(ground_ingest.IngestError, match="consent"):
        ground_ingest.app_settings({"app": {"publish": True}}, "prokick")
    with pytest.raises(ground_ingest.IngestError, match="true or false"):
        ground_ingest.app_settings({"app": {"publish": "yes", "consent": "x"}}, "prokick")
    agreed = ground_ingest.app_settings({"app": {"publish": True, "consent": "Ground + players, 1 Nov"}}, "prokick")
    assert agreed == {"publish": True, "consent": "Ground + players, 1 Nov", "venue": "prokick"}


def test_the_app_gets_possession_exactly_as_the_report_allows_it() -> None:
    segments = [{"start_s": 0.0, "end_s": 300.0, "call": "team_b"}, {"start_s": 300.0, "end_s": 600.0, "call": None}]
    edge_only = {
        "status": "directional",
        "reason_codes": ["possession_edge_only"],
        "teams": None,
        "edge": {"call": "team_b", "segments": segments},
    }
    assert possession_payload({"team_possession": edge_only}) == {
        "status": "directional",
        "call": "team_b",
        "share": None,
        "segments": segments,  # the same call, 5 minutes at a time
    }
    shared = dict(edge_only, teams={"team_a": {"possession_pct": 58.0}, "team_b": {"possession_pct": 42.0}})
    assert possession_payload({"team_possession": shared})["share"] == {"team_a": 58.0, "team_b": 42.0}
    # Withheld, or a report from before team possession existed: nothing reaches the app.
    assert possession_payload({"team_possession": {"status": "withheld", "edge": None, "teams": None}}) is None
    assert possession_payload({}) is None


def test_the_app_gets_team_touches_exactly_as_the_report_allows_them() -> None:
    held = {"status": "withheld", "reason_codes": ["ball_events_unvalidated"], "teams": None}
    # QF-1's report: team touches opened as an estimate, passing and tackles still withheld.
    qf1 = {
        "touches": {
            "status": "directional",
            "reason_codes": ["team_ball_estimate"],
            "teams": {"team_a": 284, "team_b": 221},
        },
        "passing": held,
        "tackles": held,
    }
    assert team_ball_payload({"team_ball_stats": qf1}) == {
        "touches": {
            "status": "directional",
            "reason_codes": ["team_ball_estimate"],
            "teams": {"team_a": 284, "team_b": 221},
        }
    }
    # QF-2's report: everything withheld (calibration), so nothing reaches the app; nor from a report without the block.
    calibration = {"status": "withheld", "reason_codes": ["calibration_accuracy_unvalidated"], "teams": None}
    assert (
        team_ball_payload({"team_ball_stats": {"touches": calibration, "passing": calibration, "tackles": calibration}})
        is None
    )
    assert team_ball_payload({}) is None
    # A shown status without counts says nothing either.
    assert team_ball_payload({"team_ball_stats": {"touches": {"status": "directional", "teams": None}}}) is None


def test_tackles_reach_the_app_like_passing() -> None:
    from product_pipeline.app_bundle import public_metrics

    held = {"status": "withheld", "reason_codes": ["ball_events_unvalidated"], "won": None, "lost": None}
    assert public_metrics({"tackles": held})["tackles"] == held
