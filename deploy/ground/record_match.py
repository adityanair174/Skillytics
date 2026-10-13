#!/usr/bin/env python3
"""Dual-camera match recorder for the Pi 5, writing 60-second segments the uplink sends to S3
while the match is still being recorded.

This is dual_record_highres.py (Desktop copy, June 2026) with the output changed. The camera
settings, the AE/AWB lock and the shutter cap are unchanged. Every change is marked [UPLINK]:

- each camera records through SegmentedOutput into <spool>/<match_id>/cam0|cam1/ instead of
  one .h264 file in ~/Videos
- match.json is written at the start and match_complete.json at the stop (the uplink needs both)
- no MP4 conversion and no deletion after stopping: the cloud rebuilds each camera's MP4 from the
  segments exactly as this script used to (same bytes, tagged with the measured frame rate), and
  the segments stay on the card. For a local MP4 see deploy/ground/README.md.

    python3 record_match.py --ground prokick              # [r] start, [s] stop, [q] quit
    python3 record_match.py --ground prokick --session practice
"""

import argparse  # [UPLINK]
import os
import sys
import termios
import threading
import time
import tty

from picamera2 import Picamera2, Preview
from picamera2.encoders import H264Encoder
from skillytics_ground import spool  # [UPLINK]
from skillytics_ground.segments import SegmentedOutput  # [UPLINK]

# -----------------------------
# Settings
# -----------------------------
# Full IMX708 sensor (12MP, 16:9) so the far ball is ~14px instead of ~6px.
# Flip back to (1920, 1080) any time to compare.
RESOLUTION = (4608, 2592)

# Full-res IMX708 tops out ~14-15 fps, so 30 fps is no longer possible.
# 15 is plenty for ball detection. FRAME_US is derived from this now.
TARGET_FPS = 15
FRAME_US = int(round(1_000_000 / TARGET_FPS))  # ~66666 us at 15 fps

WARMUP_SEC = 3.0  # full-res AE/AWB takes a touch longer to settle
TS_LOG_N = 300

# Motion-blur control. A fast ball smears with a long exposure, so cap the shutter and
# let gain carry the brightness. CHOOSE BY ENVIRONMENT:
#   - OUTDOOR DAYLIGHT (the real use case): 2000-4000 us. Bright, no flicker -> ideal.
#   - INDOOR / NIGHT FLOODLIGHTS: use a MULTIPLE OF 10000 us (10ms) on 50Hz mains
#     (8333 us on 60Hz) to avoid flicker banding -> 10000 is the safe minimum, and it
#     also lets in 2.5x more light than 4000 so it won't go dark/noisy indoors.
# Set to None to disable the cap entirely (lets AE/AWB pick the exposure).
MAX_SHUTTER_US = 4000  # daylight default; raise to 10000 for indoor/floodlit testing
MAX_GAIN = 16.0  # clamp gain compensation so night doesn't go ultra-noisy

# Record at high bitrate so H.264 compression doesn't erase the tiny ball.
# Higher = crisper ball but more CPU/storage AND MORE TO UPLOAD (see README: the uplink keeps
# up during the match only if the connection is faster than both cameras together).
BITRATE = 30_000_000  # 30 Mbps per camera (requested; see README for what the encoder delivers)

# [UPLINK] Where matches are written (the uplink reads the same folder) and segment length.
SPOOL_DIR = os.environ.get("SKILLYTICS_SPOOL", "/home/pi/skillytics/spool")
SEGMENT_SECONDS = 60.0

# If you want to hard lock values (optional):
FORCE_EXPOSURE_US = None  # e.g. 12000
FORCE_GAIN = None  # e.g. 6.0
FORCE_COLOUR_GAINS = None  # e.g. (1.8, 1.6)  # (R, B)

# [UPLINK] Set from the command line in main().
GROUND_ID = os.environ.get("SKILLYTICS_GROUND_ID", "")
SESSION_TYPE = "match"

# Global state
picam0 = None
picam1 = None
recording = False
match = None  # [UPLINK] spool.MatchDir of the match being recorded
out0 = None  # [UPLINK]
out1 = None  # [UPLINK]
encoder0 = None  # [UPLINK] kept to read each encoder's first sensor timestamp
encoder1 = None  # [UPLINK]
lock_controls_used = {}  # [UPLINK]

# Timestamp logs + per-camera delivered-frame counters (uncapped, for drop detection)
ts0 = []
ts1 = []
count0 = [0]
count1 = [0]
rec_start_wall = [0.0]


def getch():
    """Read a single character without Enter."""
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch = sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
    return ch


def _make_callback(ts_list, counter):
    # counts EVERY delivered frame (uncapped) and logs the first TS_LOG_N timestamps
    def cb(request):
        counter[0] += 1
        if len(ts_list) < TS_LOG_N:
            md = request.get_metadata()
            if "SensorTimestamp" in md:
                ts_list.append(int(md["SensorTimestamp"]))

    return cb


def _safe_int(x, default):
    try:
        return int(x)
    except Exception:
        return default


def _safe_float(x, default):
    try:
        return float(x)
    except Exception:
        return default


def start_recording():
    global picam0, picam1, recording
    global ts0, ts1, count0, count1
    global match, out0, out1, encoder0, encoder1, lock_controls_used  # [UPLINK]

    if recording:
        print("[WARN] Already recording.")
        return

    ts0, ts1 = [], []
    count0[0] = 0
    count1[0] = 0

    print(f"[REC] Starting dual-camera recording {RESOLUTION[0]}x{RESOLUTION[1]} @ ~{TARGET_FPS} FPS...")

    try:
        picam0 = Picamera2(0)
        picam1 = Picamera2(1)

        config0 = picam0.create_video_configuration(
            main={"size": RESOLUTION, "format": "YUV420"}, controls={"FrameDurationLimits": (FRAME_US, FRAME_US)}
        )
        config1 = picam1.create_video_configuration(
            main={"size": RESOLUTION, "format": "YUV420"}, controls={"FrameDurationLimits": (FRAME_US, FRAME_US)}
        )

        picam0.configure(config0)
        picam1.configure(config1)

        # Start cameras so AE/AWB can settle
        picam0.start()
        picam1.start()

        # Log timestamps for sync stats + count delivered frames
        picam0.post_callback = _make_callback(ts0, count0)
        picam1.post_callback = _make_callback(ts1, count1)

        # QTGL preview (cam0 only)
        try:
            picam0.start_preview(Preview.QTGL)
            print("[OK] Preview started (QTGL).")
        except Exception as e:
            print(f"[WARN] Could not start preview: {e}")

        print(f"[..] Warming up AE/AWB for {WARMUP_SEC:.1f}s...")
        time.sleep(WARMUP_SEC)

        # Read settled metadata
        md0 = picam0.capture_metadata()
        md1 = picam1.capture_metadata()

        exp0 = md0.get("ExposureTime")
        exp1 = md1.get("ExposureTime")
        gain0 = md0.get("AnalogueGain")
        gain1 = md1.get("AnalogueGain")
        cg0 = md0.get("ColourGains")
        cg1 = md1.get("ColourGains")

        print(f"Cam0 settled: Exp={exp0}us Gain={gain0} ColourGains={cg0}")
        print(f"Cam1 settled: Exp={exp1}us Gain={gain1} ColourGains={cg1}")

        # Choose common lock values (AE/AWB still adapt to the venue, THEN we freeze them)
        if FORCE_EXPOSURE_US is not None:
            exp_common = int(FORCE_EXPOSURE_US)
        else:
            exp_common = _safe_int(min(exp0, exp1) if exp0 and exp1 else 10000, 10000)

        if FORCE_GAIN is not None:
            gain_common = float(FORCE_GAIN)
        else:
            gain_common = _safe_float((gain0 + gain1) / 2.0 if gain0 and gain1 else 4.0, 4.0)

        if FORCE_COLOUR_GAINS is not None:
            cg_common = tuple(FORCE_COLOUR_GAINS)
        else:
            if cg0 and cg1 and len(cg0) == 2 and len(cg1) == 2:
                r_common = _safe_float((cg0[0] + cg1[0]) / 2.0, 1.6)
                b_common = _safe_float((cg0[1] + cg1[1]) / 2.0, 1.5)
                cg_common = (r_common, b_common)
            else:
                cg_common = (1.6, 1.5)

        # Keep exposure within the frame duration...
        exp_common = min(exp_common, FRAME_US)

        # ...AND cap it for a sharp ball, raising gain to keep the SAME brightness
        # (brightness ~ exposure * gain). This shifts blur -> noise, which is the
        # right trade for a fast small object. Skipped if FORCE_EXPOSURE_US is set.
        if MAX_SHUTTER_US is not None and FORCE_EXPOSURE_US is None and exp_common > MAX_SHUTTER_US:
            brightness = exp_common * gain_common
            exp_common = MAX_SHUTTER_US
            if FORCE_GAIN is None:
                gain_common = max(1.0, min(brightness / exp_common, MAX_GAIN))
            print(f"Shutter capped to {exp_common}us for sharpness; gain -> {gain_common:.2f}")

        lock_controls = {
            "AeEnable": False,
            "AwbEnable": False,
            "ExposureTime": int(exp_common),
            "AnalogueGain": float(gain_common),
            "ColourGains": cg_common,
        }

        picam0.set_controls(lock_controls)
        picam1.set_controls(lock_controls)
        print(f"[LOCK] AE/AWB locked on BOTH cams: {lock_controls}")
        lock_controls_used = dict(lock_controls, ColourGains=list(cg_common))  # [UPLINK]

        # Underexposure guard: if gain maxed out, the shutter cap is starving the image
        # of light (dim/indoor). Outdoors in daylight this won't trigger.
        if FORCE_GAIN is None and MAX_SHUTTER_US is not None and gain_common >= MAX_GAIN - 0.01:
            print(
                f"[WARN] Gain hit the {MAX_GAIN} ceiling at {int(exp_common)}us shutter "
                f"=> image will be UNDEREXPOSED (dark/noisy)."
            )
            print(
                "       Fine outdoors in daylight. For this dim/indoor/floodlit scene, set "
                "MAX_SHUTTER_US = 10000 (10ms, 50Hz flicker-safe) and re-record."
            )

        encoder0 = H264Encoder(bitrate=BITRATE)  # explicit high bitrate
        encoder1 = H264Encoder(bitrate=BITRATE)

        # [UPLINK] Create the match folder + match.json, and one segmented output per camera.
        camera_settings = {
            "resolution": list(RESOLUTION),
            "target_fps": TARGET_FPS,
            "bitrate": BITRATE,
            "codec": "h264",
            "max_shutter_us": MAX_SHUTTER_US,
        }
        match = spool.start_match(
            SPOOL_DIR,
            ground_id=GROUND_ID,
            cameras={"cam0": dict(camera_settings, index=0), "cam1": dict(camera_settings, index=1)},
            session_type=SESSION_TYPE,
            extra={"lock_controls": lock_controls_used, "recorder": "record_match.py"},
        )
        out0 = SegmentedOutput(match.camera_dir("cam0"), "cam0", SEGMENT_SECONDS, encoder=encoder0)
        out1 = SegmentedOutput(match.camera_dir("cam1"), "cam1", SEGMENT_SECONDS, encoder=encoder1)
        print(f"[OUT] {match.path} (segments of {SEGMENT_SECONDS:.0f} s; the uplink sends each one as it closes)")

        # Start both recordings as close together as possible
        start_evt = threading.Event()

        def _start_cam(picam, encoder, output):
            start_evt.wait()
            picam.start_recording(encoder, output)  # [UPLINK] a SegmentedOutput, not FileOutput(path)

        t0 = threading.Thread(target=_start_cam, args=(picam0, encoder0, out0), daemon=True)
        t1 = threading.Thread(target=_start_cam, args=(picam1, encoder1, out1), daemon=True)
        t0.start()
        t1.start()
        count0[0] = 0  # [UPLINK] count delivered frames from the start of recording, not of warm-up
        count1[0] = 0
        start_evt.set()

        rec_start_wall[0] = time.time()
        recording = True
        print("[OK] Recording started (AE/AWB locked). Press [s] to stop.")

    except Exception as e:
        print(f"[ERR] Failed to start recording: {e}")
        recording = False
        try:
            if picam0:
                picam0.close()
            if picam1:
                picam1.close()
        except Exception:
            pass


def stop_recording():
    global picam0, picam1, recording
    global ts0, ts1

    if not recording:
        print("[WARN] Not recording.")
        return

    print("[..] Stopping recording...")
    rec_duration = max(time.time() - rec_start_wall[0], 1e-6)

    # Stop both as close together as possible
    stop_evt = threading.Event()

    def _stop_cam(picam):
        stop_evt.wait()
        picam.stop_recording()  # [UPLINK] also closes the last segment and writes its sidecar

    t0 = threading.Thread(target=_stop_cam, args=(picam0,), daemon=True)
    t1 = threading.Thread(target=_stop_cam, args=(picam1,), daemon=True)
    t0.start()
    t1.start()
    stop_evt.set()
    t0.join()
    t1.join()

    try:
        picam0.stop_preview()
    except Exception:
        pass

    try:
        picam0.stop()
        picam1.stop()
    except Exception:
        pass

    # Sync stats
    if len(ts0) > 5 and len(ts1) > 5:
        offset_ms = (ts1[0] - ts0[0]) / 1e6
        drift_ms = ((ts1[-1] - ts1[0]) - (ts0[-1] - ts0[0])) / 1e6
        print(f"[SYNC] Approx start offset: {offset_ms:.2f} ms (positive => cam1 later)")
        print(f"[SYNC] Approx drift over {min(len(ts0), len(ts1))} frames: {drift_ms:.2f} ms")
    else:
        print("[SYNC] Not enough timestamps to estimate offset/drift.")

    # [UPLINK] Exact start offset of the recorded streams (first encoded frame of each camera).
    first0 = getattr(encoder0, "firsttimestamp", None)
    first1 = getattr(encoder1, "firsttimestamp", None)
    if first0 is not None and first1 is not None:
        print(f"[SYNC] Recorded streams start {(first1 - first0) / 1000:.2f} ms apart (positive => cam1 later)")

    # Delivered-frame report (did the sensor hit the target fps?)
    fps0 = count0[0] / rec_duration
    fps1 = count1[0] / rec_duration
    print(
        f"[RATE] Duration {rec_duration:.1f}s | cam0 delivered {count0[0]} (~{fps0:.1f} fps), "
        f"cam1 delivered {count1[0]} (~{fps1:.1f} fps)"
    )

    # [UPLINK] Dropped-frame check without ffprobe: frames delivered vs frames written to segments.
    summary = {}
    for cam, out, delivered, fps in (("cam0", out0, count0[0], fps0), ("cam1", out1, count1[0], fps1)):
        written = out.writer.frames_written
        skipped = out.writer.dropped_before_first_keyframe
        drop = delivered - written - skipped
        pct = (drop / delivered * 100.0) if delivered else 0.0
        tag = "OK" if pct < 2 else "WARN"
        print(f"[DROP/{tag}] {cam}: wrote {written} / delivered {delivered} => dropped {drop} ({pct:.1f}%)")
        if pct >= 2:
            print("           ^ lower BITRATE or TARGET_FPS, or record to NVMe, to fix.")
        if out.failed:
            print(f"[ERR] {cam}: writing stopped early: {out.writer.error}")
        summary[cam] = {
            "delivered_frames": delivered,
            "written_frames": written,
            "measured_fps": round(fps, 3),
        }

    # [UPLINK] No MP4 conversion and no deletion: mark the match complete for the uplink.
    complete = spool.finish_match(match, extra={"duration_s": round(rec_duration, 3), "cameras": summary})
    print(f"[OK] Match {match.match_id} complete: {complete['segments']} segments. The uplink announces it")
    print("     to the cloud once every segment is uploaded (`python3 -m skillytics_ground.uplink status`).")

    recording = False
    try:
        picam0.close()
        picam1.close()
    except Exception:
        pass


def main():
    global GROUND_ID, SESSION_TYPE, SPOOL_DIR, SEGMENT_SECONDS  # [UPLINK]

    # [UPLINK] Which ground and what kind of session, so the cloud picks the right calibration.
    parser = argparse.ArgumentParser(description="Dual-camera match recorder (segments for the uplink)")
    parser.add_argument("--ground", default=GROUND_ID, help="ground id, e.g. prokick (or SKILLYTICS_GROUND_ID)")
    parser.add_argument("--session", choices=spool.SESSION_TYPES, default="match")
    parser.add_argument("--spool", default=SPOOL_DIR)
    parser.add_argument("--segment-seconds", type=float, default=SEGMENT_SECONDS)
    args = parser.parse_args()
    if not args.ground:
        parser.error("--ground is required (or set SKILLYTICS_GROUND_ID)")
    GROUND_ID = spool.validate_id(args.ground, "ground")
    SESSION_TYPE, SPOOL_DIR, SEGMENT_SECONDS = args.session, args.spool, args.segment_seconds

    print(
        f"=== Dual Camera Recorder (Picamera2 {RESOLUTION[0]}x{RESOLUTION[1]} @ ~{TARGET_FPS} FPS, "
        f"AE/AWB LOCKED, shutter-capped) -> {SPOOL_DIR} [{GROUND_ID}, {SESSION_TYPE}] ==="
    )
    print("Press [r] to start, [s] to stop, [q] to quit")

    while True:
        key = getch()
        if key == "r":
            start_recording()
        elif key == "s":
            stop_recording()
        elif key == "q":
            if recording:
                print("[WARN] Recording in progress. Press [s] to stop first.")
            else:
                print("[..] Exiting.")
                break
        else:
            print(f"[?] Unknown key: {key}")


if __name__ == "__main__":
    main()
