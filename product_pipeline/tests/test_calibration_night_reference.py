"""The dusk bridge: chained clip-to-clip motion recovers the pose of a dark frame the daylight
reference cannot match, skips a bad clip, and writes an entry the gate loads."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml
from product_pipeline.calibration_drift_gate import (
    DriftGateThresholds,
    _map,
    camera_rotation_deg,
    load_ground,
    rotation_homography,
)
from product_pipeline.metric_projection import make_image_point_transform
from product_pipeline.research.calibration_pose_recovery import undistort_image

from product_pipeline import calibration_night_reference as bridge

GROUND = Path(__file__).resolve().parents[1] / "calibration" / "grounds" / "prokick.yaml"
CORNERS = np.array([[200.0, 300.0], [1700.0, 300.0], [960.0, 900.0], [300.0, 1000.0]])


def _rot(x_deg: float, y_deg: float = 0.0) -> np.ndarray:
    a, b = np.radians(x_deg), np.radians(y_deg)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(a), -np.sin(a)], [0.0, np.sin(a), np.cos(a)]])
    ry = np.array([[np.cos(b), 0.0, np.sin(b)], [0.0, 1.0, 0.0], [-np.sin(b), 0.0, np.cos(b)]])
    return ry @ rx


def _dusk(image: np.ndarray, light: float) -> np.ndarray:
    """Darker and flatter as the light goes (gamma plus a gain drop)."""
    scaled = 255.0 * (image.astype(np.float32) / 255.0) ** 1.4 * light
    return np.clip(scaled, 0, 255).astype(np.uint8)


@pytest.fixture(scope="module")
def cam0():
    ground = load_ground(GROUND)
    camera = ground["cameras"]["cam0"]
    P = make_image_point_transform("fisheye", dict(camera["intrinsics"])).P
    primary = undistort_image(cv2.imread(str(camera["reference_frame"])), camera["intrinsics"])
    return camera, P, primary


def _clips(primary, P, steps):
    """Clip k: the camera turned by steps[k] (cumulative, as a mount creeps) in lower light."""
    out = []
    for (x_deg, y_deg), light in steps:
        H = rotation_homography(_rot(x_deg, y_deg), P)
        out.append(_dusk(cv2.warpPerspective(primary, H, primary.shape[1::-1]), light))
    return out


DUSK = [((0.0, 0.0), 1.0), ((0.05, 0.02), 0.7), ((0.1, 0.05), 0.45), ((0.15, 0.06), 0.3), ((0.2, 0.08), 0.18)]


def test_chain_recovers_the_pose_of_the_darkest_clip(cam0):
    camera, P, primary = cam0
    chain = bridge.chain_bridge(primary, _clips(primary, P, DUSK), camera, P, DriftGateThresholds())
    assert all(r["linked"] for r in chain["links"])
    assert chain["links"][0]["from"] == "primary_reference"
    assert [r["from"] for r in chain["links"][1:]] == [0, 1, 2, 3]
    expected = rotation_homography(_rot(0.2, 0.08), P)
    measured = chain["primary_to_clip"][-1]
    assert camera_rotation_deg(measured, P) == pytest.approx(camera_rotation_deg(expected, P), abs=0.01)
    np.testing.assert_allclose(_map(CORNERS, measured), _map(CORNERS, expected), atol=1.0)
    assert bridge.chain_error_px(chain["links"], 4) < 1.0


def test_a_bad_clip_is_skipped_not_fatal(cam0):
    camera, P, primary = cam0
    clips = _clips(primary, P, DUSK)
    clips[2] = np.random.default_rng(3).integers(0, 255, size=primary.shape, dtype=np.uint8)  # someone in front
    chain = bridge.chain_bridge(primary, clips, camera, P, DriftGateThresholds())
    assert chain["links"][2]["linked"] is False and chain["primary_to_clip"][2] is None
    assert chain["links"][3]["from"] == 1  # an unlinked clip is never a source: reach back past it
    expected = rotation_homography(_rot(0.2, 0.08), P)
    np.testing.assert_allclose(_map(CORNERS, chain["primary_to_clip"][-1]), _map(CORNERS, expected), atol=1.0)


def test_bridge_must_start_in_daylight(cam0):
    camera, P, primary = cam0
    clips = _clips(primary, P, DUSK)
    clips[0] = cv2.flip(clips[0], 1)
    with pytest.raises(bridge.BridgeError, match="daylight"):
        bridge.chain_bridge(primary, clips, camera, P, DriftGateThresholds())


def test_chain_error_follows_the_path_that_was_used():
    links = [
        {"clip": 0, "linked": True, "from": "primary_reference", "median_reprojection_px": 0.3},
        {"clip": 1, "linked": True, "from": 0, "median_reprojection_px": 0.4},
        {"clip": 2, "linked": False},
        {"clip": 3, "linked": True, "from": 1, "median_reprojection_px": 1.2},
    ]
    assert bridge.chain_error_px(links, 3) == pytest.approx(np.sqrt(0.09 + 0.16 + 1.44), abs=1e-4)
    assert bridge.chain_error_px(links, 1) == pytest.approx(0.5, abs=1e-4)


def test_clip_background_removes_movers_and_reads_in_order(tmp_path):
    path = tmp_path / "clip.mp4"
    background = np.full((120, 160, 3), 90, dtype=np.uint8)
    cv2.rectangle(background, (20, 20), (60, 60), (200, 200, 200), -1)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (160, 120))
    for i in range(60):
        frame = background.copy()
        cv2.circle(frame, (10 + 2 * i, 90), 6, (0, 0, 255), -1)  # a player running across
        writer.write(frame)
    writer.release()
    median = bridge.clip_background(path, frames=7, stride=5)
    assert median.shape == background.shape
    assert np.abs(median.astype(int) - background.astype(int)).mean() < 4


def test_clip_video_wants_a_spool_match_folder(tmp_path):
    match = tmp_path / "2027-01-10_17-30-00_abc123"
    (match / "cam1").mkdir(parents=True)
    (match / "cam1" / "seg_00001.h264").write_bytes(b"")
    (match / "cam1" / "seg_00000.h264").write_bytes(b"")
    assert bridge.clip_video(match, "cam1").name == "seg_00000.h264"
    with pytest.raises(bridge.BridgeError):
        bridge.clip_video(match, "cam0")
    with pytest.raises(bridge.BridgeError):
        bridge.clip_video(tmp_path / "clip.mp4", "cam0")


def test_build_reference_writes_an_entry_the_gate_loads(tmp_path, monkeypatch):
    ground = load_ground(GROUND)
    raw = {cam: cv2.imread(str(ground["cameras"][cam]["reference_frame"])) for cam in ("cam0", "cam1")}
    lights = {"17-30": 1.0, "17-35": 0.6, "17-40": 0.35}
    clips = [tmp_path / f"2027-01-10_{t}-00_abc" for t in reversed(list(lights))]  # given out of order
    monkeypatch.setattr(bridge, "clip_video", lambda clip, cam: (Path(clip).name, cam))
    monkeypatch.setattr(bridge, "clip_background", lambda key: _dusk(raw[key[1]], lights[key[0][11:16]]))
    out = tmp_path / "out"
    report = bridge.build_reference(GROUND, clips, out)

    assert [Path(c).name[11:16] for c in report["clips"]] == ["17-30", "17-35", "17-40"]  # time order
    block = yaml.safe_load((out / "extra_reference.yaml").read_text())[0]
    assert block["name"] == "floodlights" and block["preprocess"] == "clahe"
    for cam in ("cam0", "cam1"):
        info = report["cameras"][cam]
        assert info["linked"] == 3
        np.testing.assert_allclose(np.asarray(info["primary_to_reference_rotation"]), np.eye(3), atol=1e-4)
        assert (out / info["reference_frame"]).is_file()
        assert (out / f"floodlights_{cam}_grid_overlay.jpg").is_file()

    entry = yaml.safe_load(GROUND.read_text())
    block["frames"] = {cam: str(out / Path(p).name) for cam, p in block["frames"].items()}
    entry["extra_references"] = [block]
    (tmp_path / "ground.yaml").write_text(yaml.safe_dump(entry))
    loaded = load_ground(tmp_path / "ground.yaml")
    assert [r["name"] for r in loaded["cameras"]["cam1"]["references"]] == ["primary", "floodlights"]


def test_build_reference_needs_two_clips(tmp_path):
    with pytest.raises(bridge.BridgeError, match="two clips"):
        bridge.build_reference(GROUND, [tmp_path / "one"], tmp_path / "out")
