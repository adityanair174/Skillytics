"""Player tags: the app's moments, its tag files, identity seeds and the finish again."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from product_pipeline.associate_global_reid import associate_global_tracks_reid, load_identity_seeds
from product_pipeline.gpu.live_slices import requeue_finish_with_seeds, seeded_finish_job, state_key
from product_pipeline.io_models import AlignmentPlan
from product_pipeline.player_tags import (
    PLAYER_TAGS_SCHEMA,
    build_identity_seeds,
    frames_from_detections,
    load_player_tags,
    main,
    select_tag_moments,
)
from test_associate_global_reid import RED_BBOX, _build_left, _build_right, _gids_by_source


def _person(track: int, box: list, gid: int | None) -> dict:
    return {"class_name": "person", "local_track_id": track, "bbox_xyxy": box, "global_player_id": gid}


def _frames(rows: list) -> dict:
    """rows of (frame_index, t, [person, ...]) -> frames_from_detections' shape."""
    payload = {"frames": [{"frame_index": i, "timestamp_s": t, "tracks": people} for i, t, people in rows]}
    return frames_from_detections(payload)


def _doc(player: str, tags: list, updated: str = "2026-10-31T10:00:00+00:00", match: str = "m1") -> dict:
    return {"schema": PLAYER_TAGS_SCHEMA, "match_id": match, "player": player, "tags": tags, "updated_at_utc": updated}


def _tag(frame: int, box: list, camera: str = "left", t: float | None = None) -> dict:
    return {"camera": camera, "frame_index": frame, "bbox_xyxy": box, **({"t": t} if t is not None else {})}


# ---- moments --------------------------------------------------------------------------------------
def test_frames_from_detections_keeps_person_boxes_and_times() -> None:
    payload = {
        "video_meta": {"fps": 10.0},
        "frames": [
            {
                "frame_index": 3,
                "tracks": [_person(1, [0, 0, 10, 40], 7), {"class_name": "ball", "bbox_xyxy": [1, 1, 2, 2]}],
            },
            {"frame_index": 4, "timestamp_s": 9.5, "tracks": [_person(2, [5, 5, 15, 45], None)]},
        ],
    }
    frames = frames_from_detections(payload)
    assert frames[3] == {"t": 0.3, "people": [{"bbox_xyxy": [0.0, 0.0, 10.0, 40.0], "gid": 7, "track": 1}]}
    assert frames[4]["t"] == 9.5 and frames[4]["people"][0]["gid"] is None
    assert list(frames_from_detections(payload, frames=[4])) == [4]


def test_moments_spread_over_the_match_with_clear_boxes_and_backups() -> None:
    big, small = [400, 300, 440, 420], [600, 300, 630, 380]
    left = _frames(
        [
            (0, 5.0, [_person(1, small, 7), _person(9, [700, 300, 730, 380], 3)]),  # stretch 1
            (1, 8.0, [_person(1, big, 7)]),  # stretch 1, taller: first
            (2, 9.0, [_person(2, small, 7)]),  # stretch 1, another track: the back-up
            (3, 30.0, [_person(1, [5, 300, 45, 420], 7)]),  # stretch 2: cut by the frame edge
            (4, 33.0, [_person(1, big, 7), _person(4, [405, 305, 445, 425], 2)]),  # stretch 2: overlapped
            (5, 95.0, [_person(3, [100, 100, 130, 140], 7)]),  # stretch 5: too small
            (6, 98.0, [_person(3, big, 7)]),  # stretch 5
        ]
    )
    right = _frames([(10, 50.0, [_person(1, big, 7)])])  # stretch 3, the other camera
    slots = select_tag_moments({"left": left, "right": right}, 7, duration_s=100.0, config={"slots": 5, "backups": 1})

    assert [s["slot"] for s in slots] == [0, 2, 4]  # stretches with no clear box have no moments
    first = slots[0]["moments"]
    assert [(m["camera"], m["frame_index"]) for m in first] == [("left", 1), ("left", 2)]
    assert first[0]["id"] == "7-1a" and first[1]["id"] == "7-1b"
    assert slots[1]["moments"][0]["camera"] == "right" and slots[2]["start_s"] == 80.0


def test_a_moment_shows_everyone_in_its_crop_and_marks_the_guess() -> None:
    guess = [900, 500, 940, 620]
    left = _frames(
        [
            (
                0,
                1.0,
                [_person(1, [100, 500, 140, 620], 5), _person(2, guess, 7), _person(3, [1100, 520, 1140, 640], None)],
            ),
        ]
    )
    (slot,) = select_tag_moments({"left": left}, 7, duration_s=10.0)
    (moment,) = slot["moments"]
    x0, y0, x1, y1 = moment["crop_xyxy"]
    assert x1 - x0 == 960 and y1 - y0 == 720  # six box heights tall, 4:3
    assert 0 <= x0 and x1 <= 1920 and 0 <= y0 and y1 <= 1080
    assert moment["people"] == [guess, [1100, 520, 1140, 640]]  # the far-left player is outside the crop
    assert moment["guess"] == 0


def test_moments_prefer_the_identitys_longest_track() -> None:
    """A tag names a whole track: one on a long track names more of the player and gives a
    steadier appearance than a taller box on a short one."""
    tall, clear = [400, 300, 460, 480], [800, 300, 840, 420]
    left = _frames([(0, 1.0, [_person(1, tall, 7)])] + [(i, 1.0 + i, [_person(2, clear, 7)]) for i in range(1, 5)])
    (slot,) = select_tag_moments({"left": left}, 7, duration_s=10.0, config={"slots": 1, "backups": 1})
    assert [m["frame_index"] for m in slot["moments"]] == [1, 0]
    (slot,) = select_tag_moments(
        {"left": left}, 7, duration_s=10.0, config={"slots": 1, "backups": 1, "rank": "height"}
    )
    assert [m["frame_index"] for m in slot["moments"]] == [0, 1]


def test_backups_come_from_the_same_track_only_when_far_apart() -> None:
    box = [400, 300, 440, 420]
    left = _frames([(i, t, [_person(1, box, 7)]) for i, t in enumerate([1.0, 2.0, 30.0, 70.0])])
    (slot,) = select_tag_moments({"left": left}, 7, duration_s=100.0, config={"slots": 1, "backups": 3})
    assert [m["t"] for m in slot["moments"]] == [1.0, 30.0, 70.0]  # 2.0 is the same question again


# ---- tag files and seeds --------------------------------------------------------------------------
def test_load_player_tags_checks_the_file() -> None:
    doc = load_player_tags({**_doc("a", [{**_tag(3, [0, 0, 10, 40], t=1.5), "moment": "7-1a"}]), "not_here": ["7-2a"]})
    assert doc["tags"] == [
        {"camera": "left", "frame_index": 3, "bbox_xyxy": [0, 0, 10, 40], "t": 1.5, "moment": "7-1a"}
    ]
    assert doc["not_here"] == ["7-2a"]
    for bad in (
        {**_doc("a", []), "schema": "player_tags/0"},
        {**_doc("a", []), "player": ""},
        {**_doc("a", []), "match_id": None},
        _doc("a", [_tag(3, [10, 0, 5, 40])]),
        _doc("a", [{**_tag(3, [0, 0, 10, 40]), "camera": "middle"}]),
        _doc("a", [{**_tag(3, [0, 0, 10, 40]), "t": "soon"}]),
    ):
        with pytest.raises(ValueError):
            load_player_tags(bad)


def test_seeds_keep_the_latest_file_and_drop_boxes_two_players_tagged() -> None:
    shared = [100, 100, 140, 220]
    docs = [
        _doc("ana", [_tag(1, [0, 0, 10, 40], t=10.0)], updated="2026-10-31T09:00:00+00:00"),  # older: ignored
        _doc("ana", [_tag(5, shared, t=50.0), _tag(9, [0, 0, 10, 40], t=900.0), _tag(9, [0, 0, 10, 41], t=900.0)]),
        _doc("bo", [_tag(5, [101, 101, 141, 221], t=50.0), _tag(7, [0, 0, 10, 40], "right", t=60.0)]),
        _doc("cy", [_tag(5, shared, "right")]),  # same frame index, other camera: no conflict
    ]
    seeds, report = build_identity_seeds(docs, duration_s=1000.0, min_tags=2)
    assert load_identity_seeds(seeds) == {
        "ana": [{"camera": "left", "frame_index": 9, "bbox_xyxy": [0, 0, 10, 40]}],
        "bo": [{"camera": "right", "frame_index": 7, "bbox_xyxy": [0, 0, 10, 40]}],
        "cy": [{"camera": "right", "frame_index": 5, "bbox_xyxy": shared}],
    }
    assert report["conflicts"] == [{"camera": "left", "frame_index": 5, "players": ["ana", "bo"]}]
    assert report["repeated_tag_count"] == 1 and report["tag_count"] == 3
    assert report["players_below_min_tags"] == ["ana", "bo", "cy"]
    assert report["players_tags_within_half_the_match"] == ["ana", "bo"]  # cy's tag has no time


def test_seeds_need_one_match() -> None:
    docs = [_doc("a", [_tag(1, [0, 0, 10, 40])]), _doc("b", [_tag(2, [0, 0, 10, 40])], match="m2")]
    with pytest.raises(ValueError, match="more than one match"):
        build_identity_seeds(docs)
    seeds, report = build_identity_seeds(docs, match_id="m2")
    assert [row["player"] for row in seeds["players"]] == ["b"] and report["match_id"] == "m2"


def test_seeds_command_reads_a_folder(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    (tmp_path / "tags").mkdir()
    (tmp_path / "tags" / "a.json").write_text(json.dumps(_doc("a", [_tag(1, [0, 0, 10, 40], t=5.0)])))
    out = tmp_path / "seeds.json"
    assert main(["seeds", "--tags", str(tmp_path / "tags"), "--out", str(out), "--duration-s", "100"]) == 0
    assert load_identity_seeds(json.loads(out.read_text())) == {"a": [_tag(1, [0, 0, 10, 40])]}
    assert json.loads(capsys.readouterr().out)["players_below_min_tags"] == ["a"]


# ---- from a tap to a named identity ---------------------------------------------------------------
def test_a_tap_on_a_moment_names_that_player(tmp_path: Path) -> None:
    """The first run's identities give the app its moments; the player taps the box that is them;
    the tags become seeds, and the next run names that player's identity after them."""
    config = {"split_feature": "torso", "merge_feature": "torso", "stride": 1, "min_track_frames": 5}
    alignment = AlignmentPlan(left_start_frame=0, right_start_frame=0, aligned_frames=30, right_offset_frames=0)
    left, left_video = _build_left(tmp_path)
    right, right_video = _build_right(tmp_path)
    associate_global_tracks_reid(left, right, alignment, left_video=left_video, right_video=right_video, config=config)
    red_gid = _gids_by_source(left)[0].pop()

    frames = {"left": frames_from_detections(left)}
    slots = select_tag_moments(
        frames,
        red_gid,
        duration_s=1.0,
        frame_size=(320, 240),
        config={"slots": 1, "min_height_px": 60, "edge_margin_px": 4},
    )
    moment = slots[0]["moments"][0]
    tapped = moment["people"][moment["guess"]]
    assert tapped == RED_BBOX
    doc = _doc(
        "red",
        [{"camera": moment["camera"], "frame_index": moment["frame_index"], "bbox_xyxy": tapped, "t": moment["t"]}],
    )
    seeds, _report = build_identity_seeds([doc])

    left, left_video = _build_left(tmp_path)
    right, right_video = _build_right(tmp_path)
    result = associate_global_tracks_reid(
        left,
        right,
        alignment,
        left_video=left_video,
        right_video=right_video,
        config=config,
        seeds=load_identity_seeds(seeds),
    )
    named = result["identity_summary"]["identity_seeds"]
    assert named["unresolved_tag_count"] == 0
    gids = _gids_by_source(left)
    assert named["player_global_ids"]["red"] == gids[0].pop() == gids[5].pop()


# ---- the finish again -----------------------------------------------------------------------------
class _NoKey(Exception):
    response = {"Error": {"Code": "NoSuchKey"}}


class _S3:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def put_object(self, Bucket, Key, Body, **kwargs):
        self.objects[f"{Bucket}/{Key}"] = bytes(Body)

    def get_object(self, Bucket, Key):
        if f"{Bucket}/{Key}" not in self.objects:
            raise _NoKey()
        return {"Body": io.BytesIO(self.objects[f"{Bucket}/{Key}"])}


FINISH = {
    "job_id": "g_m",
    "kind": "live_finish",
    "match": {"bucket": "b", "base": "matches/g/m"},
    "slices": 3,
    "input": {"left_video_s3_uri": "s3://b/matches/g/m/video/cam0.mp4", "period_breaks_s": "auto"},
    "settings": {"identity_mode": "reid"},
    "output": {"s3_uri": "s3://b/jobs/g_m"},
    "created_at_utc": "2026-10-30T00:00:00+00:00",
}


def test_seeded_finish_job_writes_next_to_the_first() -> None:
    job = seeded_finish_job(FINISH, "s3://b/matches/g/m/identity_seeds/x.json", "x")
    assert job["job_id"] == "g_m_tags_x" and job["output"]["s3_uri"] == "s3://b/jobs/g_m_tags_x"
    assert job["input"] == {**FINISH["input"], "identity_seeds_s3_uri": "s3://b/matches/g/m/identity_seeds/x.json"}
    assert job["settings"] == FINISH["settings"] and job["slices"] == 3
    assert "identity_seeds_s3_uri" not in FINISH["input"]  # the first job is untouched


def test_requeue_sends_the_finish_with_the_seeds_once_the_first_was_queued() -> None:
    s3, sent = _S3(), []
    seeds = {"schema": "identity_seeds/1", "players": []}
    base = "matches/g/m"
    with pytest.raises(ValueError, match="no finish job"):
        requeue_finish_with_seeds(s3, "b", base, seeds)
    s3.put_object(
        Bucket="b",
        Key=state_key(base),
        Body=json.dumps({"finish_job": FINISH, "finish_queue_url": "q-finish"}).encode(),
    )
    with pytest.raises(ValueError, match="never queued"):
        requeue_finish_with_seeds(s3, "b", base, seeds)
    s3.put_object(Bucket="b", Key=f"{base}/live/finish_queued.json", Body=b"{}")

    dry = requeue_finish_with_seeds(s3, "b", base, seeds, label="x")
    assert dry["sent"] is False and f"b/{base}/identity_seeds/x.json" not in s3.objects

    done = requeue_finish_with_seeds(
        s3, "b", base, seeds, lambda job, queue: sent.append((job, queue)) or "m-1", label="x"
    )
    assert done["sent"] is True and done["message_id"] == "m-1"
    assert json.loads(s3.objects[f"b/{base}/identity_seeds/x.json"]) == seeds
    ((job, queue),) = sent
    assert queue == "q-finish" and job["input"]["identity_seeds_s3_uri"] == f"s3://b/{base}/identity_seeds/x.json"


def test_seeds_command_reads_the_tag_store_page_by_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    import boto3

    files = {
        "tags/m1/a.json": _doc("a", [_tag(1, [0, 0, 10, 40])]),
        "tags/m1/b.json": _doc("b", [_tag(2, [0, 0, 10, 40])]),
        "tags/m1/readme.txt": None,
    }
    asked = {}

    class Store:
        def list_objects_v2(self, Bucket, Prefix, ContinuationToken=None):
            keys = sorted(k for k in files if k.startswith(Prefix))
            page = keys[:2] if ContinuationToken is None else keys[2:]
            return {
                "Contents": [{"Key": k} for k in page],
                "IsTruncated": ContinuationToken is None,
                "NextContinuationToken": "next",
            }

        def get_object(self, Bucket, Key):
            return {"Body": io.BytesIO(json.dumps(files[Key]).encode())}

    class Session:
        def __init__(self, profile_name=None):
            asked["profile"] = profile_name

        def client(self, service, endpoint_url=None):
            asked["endpoint"] = endpoint_url
            return Store()

    monkeypatch.setattr(boto3, "Session", Session)
    out = tmp_path / "seeds.json"
    argv = ["seeds", "--tags", "s3://player-tags/tags/m1/", "--endpoint-url", "https://r2.example", "--profile", "r2"]
    assert main([*argv, "--out", str(out)]) == 0
    assert [row["player"] for row in json.loads(out.read_text())["players"]] == ["a", "b"]
    assert asked == {"profile": "r2", "endpoint": "https://r2.example"}
    assert json.loads(capsys.readouterr().out)["players"] == 2
