"""Extra (other-lighting) references in the drift gate: the primary decides first, the others are
carried back to the primary pose by their stored rotation, and bad entries are refused."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml
from product_pipeline.calibration_drift_gate import (
    CORRECTED,
    NOT_VERIFIED,
    PRIMARY_REFERENCE,
    UNCHANGED,
    DriftGateThresholds,
    camera_rotation_deg,
    check_window,
    check_window_references,
    homography_rotation,
    load_ground,
    prepare_references,
    preprocess_image,
    rotation_homography,
)
from product_pipeline.research.calibration_pose_recovery import _make_detector, undistort_image

from product_pipeline import calibration_drift_gate as gate

PIPELINE = Path(__file__).resolve().parents[1]
GROUND = PIPELINE / "calibration" / "grounds" / "prokick.yaml"


def _rot_x(degrees: float) -> np.ndarray:
    t = np.radians(degrees)
    return np.array([[1.0, 0.0, 0.0], [0.0, np.cos(t), -np.sin(t)], [0.0, np.sin(t), np.cos(t)]])


def _rot_y(degrees: float) -> np.ndarray:
    t = np.radians(degrees)
    return np.array([[np.cos(t), 0.0, np.sin(t)], [0.0, 1.0, 0.0], [-np.sin(t), 0.0, np.cos(t)]])


def _ground_with_extra(tmp_path: Path, frames: dict, rotations: dict, **extra) -> Path:
    entry = yaml.safe_load(GROUND.read_text())
    entry["extra_references"] = [
        {
            "name": "floodlights",
            "lighting": "floodlights",
            "preprocess": "clahe",
            "frames": {cam: str(path) for cam, path in frames.items()},
            "primary_to_reference_rotation": {cam: np.asarray(R).tolist() for cam, R in rotations.items()},
            **extra,
        }
    ]
    path = tmp_path / "ground.yaml"
    path.write_text(yaml.safe_dump(entry))
    return path


@pytest.fixture(scope="module")
def cam0():
    ground = load_ground(GROUND)
    camera = ground["cameras"]["cam0"]
    detector, _ = _make_detector("sift")
    P = gate.make_image_point_transform("fisheye", dict(camera["intrinsics"])).P
    primary = prepare_references(camera, detector)[0]
    flipped = cv2.flip(primary["image"], 1)  # a view the primary reference cannot match
    return camera, P, detector, primary, flipped


def _extra(flipped: np.ndarray, detector, H_primary_to_extra: np.ndarray, preprocess: str = "none") -> dict:
    image = preprocess_image(flipped, preprocess)
    return {
        "name": "floodlights",
        "lighting": "floodlights",
        "preprocess": preprocess,
        "image": image,
        "features": gate._detect_features(image, detector, None),
        "primary_to_reference": H_primary_to_extra,
    }


def test_ground_without_extra_references_has_only_the_primary():
    for camera in load_ground(GROUND)["cameras"].values():
        assert [r["name"] for r in camera["references"]] == [PRIMARY_REFERENCE]
        assert camera["references"][0]["primary_to_reference"] is None
        assert camera["references"][0]["frame"] == camera["reference_frame"]


def test_extra_reference_loads_with_its_rotation(tmp_path):
    frames = {cam: load_ground(GROUND)["cameras"][cam]["reference_frame"] for cam in ("cam0", "cam1")}
    R = _rot_x(0.3) @ _rot_y(-0.2)
    ground = load_ground(_ground_with_extra(tmp_path, frames, {"cam0": R, "cam1": R.T}))
    for cam, expected in (("cam0", R), ("cam1", R.T)):
        camera = ground["cameras"][cam]
        names = [r["name"] for r in camera["references"]]
        assert names == [PRIMARY_REFERENCE, "floodlights"]
        P = gate.make_image_point_transform("fisheye", dict(camera["intrinsics"])).P
        H = camera["references"][1]["primary_to_reference"]
        np.testing.assert_allclose(H, rotation_homography(expected, P), atol=1e-9)
        np.testing.assert_allclose(homography_rotation(H, P), expected, atol=1e-9)


@pytest.mark.parametrize(
    "rotations, extra, message",
    [
        ({"cam0": np.eye(3) * 1.01, "cam1": np.eye(3)}, {}, "rotation matrix"),
        ({"cam0": np.diag([1.0, 1.0, -1.0]), "cam1": np.eye(3)}, {}, "rotation matrix"),
        ({"cam0": np.eye(3), "cam1": np.eye(3)}, {"preprocess": "sharpen"}, "unknown preprocess"),
        ({"cam0": np.eye(3), "cam1": np.eye(3)}, {"name": PRIMARY_REFERENCE}, "unique name"),
    ],
    ids=["scaled", "reflection", "bad_preprocess", "name_clash"],
)
def test_bad_extra_reference_is_refused(tmp_path, rotations, extra, message):
    frames = {cam: load_ground(GROUND)["cameras"][cam]["reference_frame"] for cam in ("cam0", "cam1")}
    with pytest.raises(ValueError, match=message):
        load_ground(_ground_with_extra(tmp_path, frames, rotations, **extra))


def test_preprocess_keeps_the_image_shape():
    image = np.random.default_rng(1).integers(0, 60, size=(90, 160, 3), dtype=np.uint8)  # a dark scene
    out = preprocess_image(image, "clahe")
    assert out.shape == image.shape and out.dtype == np.uint8
    assert out.std() > image.std()  # contrast stretched
    assert preprocess_image(image, "none") is image
    with pytest.raises(ValueError):
        preprocess_image(image, "sharpen")


def test_primary_decides_first_and_exactly_as_before(cam0):
    camera, P, detector, primary, flipped = cam0
    target = cv2.warpPerspective(primary["image"], rotation_homography(_rot_x(0.2), P), primary["image"].shape[1::-1])
    alone = check_window(primary["image"], primary["features"], target, camera, P, DriftGateThresholds())
    both = check_window_references(
        target, [primary, _extra(flipped, detector, np.eye(3))], camera, P, DriftGateThresholds()
    )
    assert both.pop("reference") == PRIMARY_REFERENCE
    assert "references_not_verified" not in both
    assert both == alone


def test_window_the_primary_cannot_verify_is_carried_back_through_the_extra(cam0):
    camera, P, detector, primary, flipped = cam0
    R_primary_to_extra = _rot_x(0.5)  # what the dusk bridge measured
    R_extra_to_window = _rot_y(0.15)  # the camera crept during the night game
    extra = _extra(flipped, detector, rotation_homography(R_primary_to_extra, P), preprocess="clahe")
    window = cv2.warpPerspective(flipped, rotation_homography(R_extra_to_window, P), flipped.shape[1::-1])
    result = check_window_references(window, [primary, extra], camera, P, DriftGateThresholds())
    assert result["reference"] == "floodlights"
    assert set(result["references_not_verified"]) == {PRIMARY_REFERENCE}
    expected = rotation_homography(R_extra_to_window @ R_primary_to_extra, P)
    measured = np.asarray(result["reference_to_target"])
    # Carried back to the primary pose: the total turn, not the night-only one.
    assert camera_rotation_deg(measured, P) == pytest.approx(camera_rotation_deg(expected, P), abs=0.01)
    corners = np.array([[200.0, 300.0], [1700.0, 300.0], [960.0, 900.0]])
    np.testing.assert_allclose(gate._map(corners, measured), gate._map(corners, expected), atol=1.0)
    shift = gate.covered_area_shift(expected, camera["H_ref"], camera["support_ref"])
    assert result["status"] == (CORRECTED if np.percentile(shift, 90) > 0.25 else UNCHANGED)


def test_window_nothing_verifies_names_every_reference(cam0):
    camera, P, detector, primary, flipped = cam0
    noise = np.random.default_rng(2).integers(0, 255, size=primary["image"].shape, dtype=np.uint8)
    result = check_window_references(
        noise, [primary, _extra(flipped, detector, np.eye(3))], camera, P, DriftGateThresholds()
    )
    assert result["status"] == NOT_VERIFIED
    assert set(result["references_not_verified"]) == {PRIMARY_REFERENCE, "floodlights"}
    assert "reference" not in result


def test_run_gate_uses_the_extra_reference_for_night_windows(tmp_path, monkeypatch):
    ground = load_ground(GROUND)
    raw = {cam: cv2.imread(str(ground["cameras"][cam]["reference_frame"])) for cam in ("cam0", "cam1")}
    night = {cam: cv2.flip(image, 1) for cam, image in raw.items()}  # stands in for a floodlit frame
    frames = {}
    for cam, image in night.items():
        frames[cam] = tmp_path / f"night_{cam}.png"
        cv2.imwrite(str(frames[cam]), image)
    R = _rot_x(0.4)
    path = _ground_with_extra(tmp_path, frames, {"cam0": R, "cam1": R})

    def windows(video, window_s):
        cam = Path(video).name
        yield 0.0, raw[cam]  # a daylight window: the primary verifies it, unchanged
        yield 120.0, night[cam]  # a night window: only the floodlit reference matches it

    monkeypatch.setattr(gate, "window_backgrounds", windows)
    result = gate.run_gate(path, {"cam0": Path("cam0"), "cam1": Path("cam1")})
    assert result["gate_version"] == gate.GATE_VERSION
    assert [r["name"] for r in result["references"]] == [PRIMARY_REFERENCE, "floodlights"]
    for cam in ("cam0", "cam1"):
        info = result["cameras"][cam]
        assert info["windows_by_reference"] == {PRIMARY_REFERENCE: 1, "floodlights": 1}
        day, night_window = info["windows"]
        assert day["status"] == UNCHANGED and day["reference"] == PRIMARY_REFERENCE
        assert night_window["reference"] == "floodlights"
        P = gate.make_image_point_transform("fisheye", dict(ground["cameras"][cam]["intrinsics"])).P
        # The night window reports the stored 0.4 degree turn from the primary pose.
        assert night_window["camera_rotation_deg"] == pytest.approx(0.4, abs=0.01)
        assert camera_rotation_deg(np.asarray(night_window["reference_to_target"]), P) == pytest.approx(0.4, abs=0.01)


def test_missing_reference_frame_is_a_clear_error(tmp_path):
    R = np.eye(3)
    path = _ground_with_extra(
        tmp_path, {"cam0": tmp_path / "gone.png", "cam1": tmp_path / "gone.png"}, {"cam0": R, "cam1": R}
    )
    camera = load_ground(path)["cameras"]["cam0"]
    with pytest.raises(FileNotFoundError, match="floodlights"):
        prepare_references(camera, _make_detector("sift")[0])


def test_undistort_matches_the_gate_space():
    # prepare_references undistorts exactly as the gate always has (guards the primary path).
    camera = load_ground(GROUND)["cameras"]["cam1"]
    primary = prepare_references(camera, _make_detector("sift")[0])[0]
    expected = undistort_image(cv2.imread(str(camera["reference_frame"])), camera["intrinsics"])
    assert np.array_equal(primary["image"], expected)
