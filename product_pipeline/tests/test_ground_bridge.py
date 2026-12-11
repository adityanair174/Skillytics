"""The Pi's dusk-bridge recorder: clips on a schedule, floodlights cap, never the upload spool."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

GROUND_DIR = Path(__file__).resolve().parents[2] / "deploy" / "ground"
if str(GROUND_DIR) not in sys.path:
    sys.path.insert(0, str(GROUND_DIR))
bridge = importlib.import_module("skillytics_ground.bridge")


class FakeClock:
    def __init__(self):
        self.now = 1000.0
        self.sleeps = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(round(seconds, 3))
        self.now += seconds


class FakeRecorder:
    def __init__(self, clock, interrupt_on_clip=None):
        self.clock = clock
        self.recording = False
        self.calls = []
        self.interrupt_on_clip = interrupt_on_clip

    def start(self, floodlights):
        self.calls.append(("start", floodlights, self.clock()))
        self.recording = True
        n = sum(1 for c in self.calls if c[0] == "start")
        if n == self.interrupt_on_clip:
            raise KeyboardInterrupt
        return {"match_id": f"clip{n}", "exposure_us": 2000 * n, "gain": 1.0 * n, "dark": n == 3}

    def stop(self):
        self.calls.append(("stop", self.clock()))
        self.recording = False


def test_clips_start_on_schedule_with_the_floodlights_cap():
    clock = FakeClock()
    recorder = FakeRecorder(clock)
    lines = []
    done = bridge.record_bridge(
        recorder, clips=3, every_s=300.0, clip_s=25.0, sleep=clock.sleep, clock=clock, out=lines.append
    )
    starts = [c for c in recorder.calls if c[0] == "start"]
    assert [c[1] for c in starts] == [True, True, True]  # 10 ms cap on every clip
    assert [c[2] - 1000.0 for c in starts] == [0.0, 300.0, 600.0]
    assert clock.sleeps == [25.0, 275.0, 25.0, 275.0, 25.0]
    assert [d["match_id"] for d in done] == ["clip1", "clip2", "clip3"]
    assert "dark" in lines[2] and "dark" not in lines[0]
    assert recorder.recording is False


def test_ctrl_c_stops_the_clip_in_progress():
    clock = FakeClock()
    recorder = FakeRecorder(clock, interrupt_on_clip=2)
    lines = []
    done = bridge.record_bridge(
        recorder, clips=5, every_s=300.0, clip_s=25.0, sleep=clock.sleep, clock=clock, out=lines.append
    )
    assert len(done) == 1
    assert recorder.calls[-1][0] == "stop" and recorder.recording is False
    assert lines[-1] == "stopped after 1 clip(s)"


@pytest.mark.parametrize(
    "spool, env",
    [
        ("~/skillytics/spool", {}),
        ("/home/pi/skillytics/spool", {}),
        ("/srv/upload", {"SKILLYTICS_SPOOL": "/srv/upload"}),
    ],
)
def test_the_upload_spool_is_refused(spool, env):
    with pytest.raises(SystemExit, match="uplink"):
        bridge.refuse_upload_spool(Path(spool), env)


def test_a_test_spool_is_fine(tmp_path):
    bridge.refuse_upload_spool(tmp_path / "bridge-spool", {"SKILLYTICS_SPOOL": "/srv/upload"})


def test_main_refuses_before_touching_the_cameras(tmp_path):
    with pytest.raises(SystemExit, match="uplink"):
        bridge.main(
            ["--ground", "prokick", "--spool", str(tmp_path / "s")], env={"SKILLYTICS_SPOOL": str(tmp_path / "s")}
        )
    assert not (tmp_path / "s").exists()
