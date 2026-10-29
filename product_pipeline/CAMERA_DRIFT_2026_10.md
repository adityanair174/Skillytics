# Camera drift: measured per format, and how to pair frames by time (2026-10-24)

## Measured on footage we have (Mac, no cloud)

The MP4s were remuxed at a constant rate, so their timestamps are synthetic and show no drops.
Drift was measured from the pictures instead (`research/camera_drift_probe.py`): motion in the
view both cameras share, cross-correlated in 60-s windows. Encoder keyframes (every 30 frames, at the
same frame numbers in both cameras) are masked, because left in they line the cameras up by frame
number. Check: injected drops on QF-1 (right −3 at 600 s, left −1 at 1000 s) are recovered exactly.
Evidence: `evidence/benchmarks/camera-drift-2026-10/` (summary.json, drift.png, shared_view_pairs.jpg).

| Recording | Format | Frames L/R | Windows OK | Offset k | Drift start→end | Max excursion |
|---|---|---|---|---|---|---|
| Jul-05 2025 Game 1 | 1080p30 | 34252/34251 | 37/37 | −2 | +0.04 | 0.04 |
| Jul-05 2025 Game 2 | 1080p30 | 32552/32552 | 35/35 | −1 | +0.01 | 0.01 |
| Jul-05 2025 QF-1 | 1080p30 | 43969/43968 | 47/47 | −1 | +0.03 | 0.05 |
| Jul-05 2025 QF-2 | 1080p30 | 42481/42481 | 46/46 | −1 | +0.15 | 0.30 |
| Jan-19 2026 Games 1–5 | 1080p30 | equal ±2 | 33–42 of 46–53 | −0.5 to −1.6 | ≤0.38 | ≤0.67 |
| Jun-27 2026 test | 12 MP ~10 fps | 6719/6720 | 0/21 | — | not measurable | — |

- **1080p30: no drift.** In 9 matches (18–27 min each) no window moves a whole frame from the start
  and stays there. One constant offset is right for these recordings.
- **The offset is not 0.** QF-1 is −1 (right started a frame late; it has one frame fewer at the
  end, so both stopped together), Game 1 −2. Past runs used `--right-offset-frames 0`. The Jan
  offsets sit between integers (the sensors are not phase-locked), so either integer pairing is up
  to about half a frame off.
- **12 MP: unmeasured.** The June clip is one player on an empty pitch; the probe finds no shared
  motion it trusts and says so. Bounds only: end counts differ by 1; the recorder logged 6–8%
  encoder drops per camera. The ground format test's sidecars (per-frame `pts_us`, PR #20's
  `camera_alignment`) will measure every format exactly.
- PR #20's drift figure is `|dropped_left − dropped_right|` at each camera's median interval: it
  misses a sensor-clock rate difference (100 ppm = 3 frames per 30,000 frames with no drop).

## Options

| | (a) frame-time map | (b) fill drops at decode | (c) constant-rate re-encode at ingest |
|---|---|---|---|
| What | pair each left frame with the right frame nearest in sensor time | repeat a frame per missing slot so frame index = time slot | re-encode with duplicated frames for gaps |
| Touches | alignment plan, geometry + ReID association, ball fusion, keeper labels, review overlay, run_game flag, ingest writes `frame_times.json` | every frame reader: detect/track, ball, ReID featurizer, overlay, app footage, slice planning | ingest only; everything downstream unchanged |
| Per-camera stages | untouched | detector runs on duplicates (+drop %), trackers see a freeze then a jump | as (b), plus generation loss on small balls |
| Cost | a nearest-neighbour search per match | +drop % GPU time | M5, 4 threads: 12 MP 44 ms/frame (veryfast) to 152 ms (medium); cloud vCPUs ~4× slower on 12-MP decode → ~2.3 h per camera per 60-min 12-MP@15 match |
| Live slices | unchanged (slices are per camera; only the finish pairs cameras) | slice ranges must use filled indices | per segment, ~2.3 cores per camera at 12 MP |

**Recommendation: (a).** Exact given the sidecars, format-independent, no compute, and it leaves
the validated per-camera stages alone. Its limit: time within the left camera is still index/fps
(measured fps already averages the drops; a single drop gives a one-frame speed blip). A later step
can carry the left camera's frame times into the timeline if a format with many drops is chosen.

## Prototype (behind `run_game --frame-times`, off by default)

- `frame_alignment.py`: load/validate frame times, `build_frame_map` (left camera is the clock;
  pairing summary: shift from the start offset, pair errors, right frames used twice/unused).
- `AlignmentPlan` gains optional `right_frames`/`right_aligned` and `right_frame(i)`,
  `aligned_index(camera, frame)`; without a map it behaves and serialises exactly as before.
- Consumers switched to the plan's accessors: `associate_global` (2 loops), `associate_global_reid`
  (positions, merge records), `fuse_ball_timelines(right_frame_map=...)`, keeper labels, review overlay.
- `ground_ingest.assemble` writes `frame_times.json` from the sidecars' `pts_us`.

The cloud path (opt-in per ground, `publish-ground --pair-frames-by frame_times`; default `offset`
until the recording-format test picks a format): the uplink's S3 manifest has no `pts_us`, so
`ground_ingest.process_manifest` fetches every segment sidecar, writes
`matches/<ground>/<match>/video/frame_times.json` and adds `frame_times_s3_uri` to the job input;
job_worker and the live finish pass `--frame-times` (live slices are per camera and need none).
A match falls back to the offset, with a warning in `ingest_status.json`, when a segment has no
encoder timestamps, a sidecar is missing, or a camera's times do not count its video's frames or
do not increase (run_game would only find either after tracking). Paired by time, the drift warning is dropped.

Not done (follow-up): the app's right-camera footage should be timed by the same map (re-encoded
anyway in `app_replay.encode_piece`).

With no dropped frames a run with `--frame-times` writes the same results as one without
(`test_frame_alignment.py`): the review videos and analytics images are byte-identical, and the JSON
outputs differ only in the `pairing` summary the embedded `alignment` header gains.
