import json
from pathlib import Path

import cv2
import numpy as np
from product_pipeline.research.serve_ball_hard_mining_labeler import BallLabelStore


def _img(path: Path):
    cv2.imwrite(str(path), np.full((60, 80, 3), 100, dtype=np.uint8))


def _manifest(tmp_path: Path) -> Path:
    frames = []
    for clip, fi, role in [
        ("anchor_jan19_cam0", 10, "core_miss"),
        ("anchor_jan19_cam0", 20, "core_miss"),
        ("anchor_jan19_cam0", 30, "hard_negative"),  # should be ignored by the labeler
    ]:
        img_path = tmp_path / f"{clip}_f{fi:06d}.jpg"
        _img(img_path)
        frames.append({"clip_id": clip, "frame_index": fi, "mining_role": role, "image_path": str(img_path)})
    manifest = tmp_path / "hard_mining_manifest.json"
    manifest.write_text(json.dumps({"frames": frames}), encoding="utf-8")
    return manifest


def test_store_loads_only_core_miss_and_persists_labels(tmp_path: Path):
    store = BallLabelStore(_manifest(tmp_path))
    state = store.state()
    assert state["progress"]["total"] == 2  # hard_negative excluded
    assert state["progress"]["todo"] == 2

    store.save_label(0, bbox_xyxy=[10, 12, 30, 34], status="labeled")
    store.save_label(1, bbox_xyxy=None, status="no_ball")

    state = store.state()
    assert state["progress"]["labeled"] == 1
    assert state["progress"]["no_ball"] == 1
    assert state["frames"][0]["bbox_xyxy"] == [10.0, 12.0, 30.0, 34.0]

    # reload from disk persists
    reloaded = BallLabelStore(_manifest(tmp_path), labels_json=store.labels_json)
    rstate = reloaded.state()
    assert rstate["progress"]["labeled"] == 1
    assert rstate["progress"]["no_ball"] == 1


def test_store_rejects_invalid_box(tmp_path: Path):
    store = BallLabelStore(_manifest(tmp_path))
    for bad in ([10, 10, 10, 20], [10, 10, 5, 20], [1, 2, 3]):
        try:
            store.save_label(0, bbox_xyxy=bad, status="labeled")
            assert False, f"should have rejected {bad}"
        except ValueError:
            pass


def test_hint_reaches_the_page_when_the_manifest_has_one(tmp_path: Path):
    manifest = _manifest(tmp_path)
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["frames"][0]["hint_px"] = [40.0, 30.0]
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    frames = BallLabelStore(manifest).state()["frames"]
    assert frames[0]["hint_px"] == [40.0, 30.0]
    assert frames[1]["hint_px"] is None  # older packs have no hint
