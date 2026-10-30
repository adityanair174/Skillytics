import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from product_pipeline.research.build_player_identity_label_pack import build_player_identity_label_pack
from product_pipeline.research.evaluate_player_identity_labels import match_crops_to_run, score_identity
from product_pipeline.research.serve_player_identity_labeler import PlayerIdentityLabelStore

BOX_A = [40.0, 60.0, 100.0, 180.0]
BOX_B = [200.0, 60.0, 260.0, 180.0]


def _colour(frame_index: int) -> np.ndarray:
    # Neighbouring frames differ by >= 40 in some channel, so an off-by-one frame read fails the check.
    return np.array([(frame_index * 40) % 250, (frame_index * 90) % 250, 120], dtype=np.int32)


def _write_run(tmp_path: Path, frames: int = 40, fps: float = 10.0):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    videos = {}
    for side in ("left", "right"):
        video = tmp_path / f"{side}.avi"
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), fps, (320, 240))
        for i in range(frames):
            image = np.zeros((240, 320, 3), dtype=np.uint8)
            x1, y1, x2, y2 = [int(v) for v in BOX_A]
            image[y1:y2, x1:x2] = _colour(i)
            writer.write(image)
        writer.release()
        videos[side] = video
        payload = {
            "video_meta": {"fps": fps, "num_frames": frames},
            "frames": [
                {
                    "frame_index": i,
                    "tracks": [
                        {
                            "local_track_id": 1,
                            "class_name": "person",
                            "score": 0.9,
                            "bbox_xyxy": BOX_A,
                            "global_player_id": 7,
                        },
                        {
                            "local_track_id": 2,
                            "class_name": "person",
                            "score": 0.8,
                            "bbox_xyxy": BOX_B,
                            "global_player_id": None,
                        },
                        {"local_track_id": 3, "class_name": "sports ball", "bbox_xyxy": [1, 1, 3, 3]},
                    ],
                }
                for i in range(frames)
            ],
        }
        (run_dir / f"detections_{side}_tracks.json").write_text(json.dumps(payload), encoding="utf-8")
    (run_dir / "player_metrics.json").write_text(
        json.dumps([{"global_player_id": 7, "observed_time_s": 4.0}]), encoding="utf-8"
    )
    return run_dir, videos


def test_pack_cuts_crops_from_the_sampled_frames_and_groups_them_by_id(tmp_path: Path):
    run_dir, videos = _write_run(tmp_path)
    out = tmp_path / "pack"
    pack = build_player_identity_label_pack(run_dir=run_dir, videos=videos, out_dir=out, every_seconds=1.0)

    assert sorted({f["frame_index"] for f in pack["frames"]}) == [0, 10, 20, 30]
    assert len(pack["crops"]) == 16  # 2 people x 4 frames x 2 cameras; the ball is skipped
    assert [g["group_id"] for g in pack["groups"]] == ["g7", "no_id"]
    assert pack["groups"][0]["in_player_metrics"] is True
    assert pack["groups"][0]["observed_time_s"] == 4.0
    for crop in pack["crops"]:
        if crop["global_player_id"] != 7:
            continue
        image = cv2.imread(str(out / crop["image"]))
        x1, y1, x2, y2 = crop["crop_xyxy"]
        h_scale = image.shape[0] / float(y2 - y1)
        cx = int(((BOX_A[0] + BOX_A[2]) / 2 - x1) * h_scale)
        cy = int(((BOX_A[1] + BOX_A[3]) / 2 - y1) * h_scale)
        # The crop comes from the frame it is labelled with, not a neighbour.
        assert np.abs(image[cy, cx].astype(np.int32) - _colour(crop["frame_index"])).max() < 12


def test_pack_refuses_to_rebuild_over_labels(tmp_path: Path):
    run_dir, videos = _write_run(tmp_path)
    out = tmp_path / "pack"
    build_player_identity_label_pack(run_dir=run_dir, videos=videos, out_dir=out, every_seconds=1.0)
    (out / "labels.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError):
        build_player_identity_label_pack(run_dir=run_dir, videos=videos, out_dir=out, every_seconds=1.0)


def test_store_validates_and_saves_with_a_backup(tmp_path: Path):
    run_dir, videos = _write_run(tmp_path)
    out = tmp_path / "pack"
    pack = build_player_identity_label_pack(run_dir=run_dir, videos=videos, out_dir=out, every_seconds=1.0)
    store = PlayerIdentityLabelStore(out)
    a, b = [c["crop_id"] for c in pack["crops"] if c["side"] == "left" and c["frame_index"] == 0]
    roster = [{"id": "p01", "name": "Aditya", "team": "A"}, {"id": "p02", "name": "Ref", "team": ""}]

    result = store.save({"roster": roster, "crops": {a: "p01", b: "ref"}})
    assert result["progress"]["labelled"] == 2
    assert result["progress"]["conflict_crop_ids"] == []
    store.save({"roster": roster, "crops": {a: "p01", b: "p01"}})
    assert json.loads((out / "labels.json").read_text())["crops"][b] == "p01"
    assert json.loads((out / "labels.json.bak").read_text())["crops"][b] == "ref"
    assert list((out / "labels_history").glob("labels_*.json"))
    assert sorted(store.state()["progress"]["conflict_crop_ids"]) == sorted([a, b])

    for bad in (
        {"roster": roster, "crops": {"nope": "p01"}},
        {"roster": roster, "crops": {a: "p09"}},
        {"roster": roster + [{"id": "p01", "name": "again"}], "crops": {}},
        {"roster": [{"id": "p03", "team": "C"}], "crops": {}},
    ):
        with pytest.raises(ValueError):
            store.save(bad)
    assert PlayerIdentityLabelStore(out).labels["crops"][b] == "p01"
    with pytest.raises(FileNotFoundError):
        store.file_path("../run/player_metrics.json")


def _crop(crop_id: str, gid, frame: int = 0, side: str = "left", bbox=(0, 0, 10, 20)):
    return {"crop_id": crop_id, "side": side, "frame_index": frame, "bbox_xyxy": list(bbox), "global_player_id": gid}


def test_score_identity_splits_fragmentation_from_mixing():
    crops, labels = [], {}
    rows = [("p01", 1, 8), ("p01", 2, 2), ("p02", 2, 5), ("p02", None, 1), ("ref", 3, 4)]
    for lab, gid, n in rows:
        for _ in range(n):
            crop_id = f"c{len(crops)}"
            crops.append(_crop(crop_id, gid, frame=len(crops)))
            labels[crop_id] = lab
    pack = {"crops": crops}
    roster = [{"id": "p01", "name": "One", "team": "A"}, {"id": "p02", "name": "Two", "team": "B"}]
    report = score_identity(
        pack, {"roster": roster, "crops": labels}, {c["crop_id"]: c["global_player_id"] for c in crops}, {1, 2, 3}
    )

    s = report["summary"]
    assert s["player_crops"] == 16
    assert s["identity_accuracy"] == pytest.approx(13 / 16, abs=1e-4)
    assert s["player_crops_without_id"] == 1
    assert (s["stat_rows_judged"], s["stat_rows_one_player"], s["stat_rows_mostly_not_players"]) == (3, 1, 1)
    assert s["players_with_one_clean_stat_row"] == 1
    one, two = report["players"]
    assert (one["player"], one["ids"], one["main_id"], one["main_id_share"], one["ids_for_90pct"]) == (
        "p01",
        2,
        1,
        0.8,
        2,
    )
    assert one["main_id_purity"] == 1.0
    assert (two["main_id"], two["main_id_share"], two["main_id_purity"]) == (2, round(5 / 6, 4), round(5 / 7, 4))
    assert two["ids_for_90pct"] is None  # the crop without an id keeps p02 under 90%
    by_id = {r["global_player_id"]: r for r in report["ids"]}
    assert by_id[2]["players"] == {"p02": 5, "p01": 2}
    assert by_id[3]["non_player_crops"] == {"ref": 4}


def test_crops_match_another_runs_boxes_one_to_one_by_iou():
    crops = [
        _crop("a", 1, bbox=(0, 0, 10, 20)),
        _crop("b", 2, bbox=(12, 0, 22, 20)),
        _crop("c", 3, bbox=(50, 0, 60, 20)),
    ]
    boxes = {
        "left": {
            0: [
                {"bbox_xyxy": [1, 0, 11, 20], "global_player_id": 40},
                {"bbox_xyxy": [12, 1, 22, 21], "global_player_id": 41},
            ]
        }
    }
    assert match_crops_to_run(crops, boxes, iou_min=0.5) == {"a": 40, "b": 41, "c": None}
