# Live split processing at the Pi's recording format: 12 MP at 15 fps (2026-10-17)

The live estimate (`deploy/gpu/README.md`, "Live": about 43 min after the whistle on 10 T4s) is in
QF-1 terms, 1080p at 30 fps. The Pi now records 4608 x 2592 at 15 fps (`deploy/ground/record_match.py`;
the June high-res test delivered 9.96). This re-estimates it for that format, from the code, the
measured T4 costs and measurements on the MacBook. **No T4 has run 12-MP footage: every 12-MP number
here is an estimate. No behaviour changed.** *Since 2026-10-18 one 12-MP slice has run on a T4 with
4 vCPUs: "Measured on a T4" at the end replaces the slice estimate (27.8-41.9 min) and the
after-whistle times (50 / 56 as LivePlan is, 38 / 41 with 2.4-min slices on 10 T4s).*

## In short

- **With LivePlan as it is, the 60-min target holds only if a T4 machine's CPUs keep up with 12-MP
  frames; with the slice length set in seconds it holds on 10 T4s either way.** 12 MP at 15 fps as it
  is: 47 / 52 min after the whistle (median / P95) if the 4 vCPUs keep up, 58 / 65 if they do not, on
  8, 10 or 12 T4s alike. With 2.5-min slices: 36 / 39 to 48 / 54 on 10 T4s, 39 / 42 to 60 / 65 on 8.
  At 10 fps: 45 / 52 to 56 / 64 as it is, 32 / 34 to 38 / 41 with 2.5-min slices (8 T4s: up to
  44 / 48).
- **Why.** LivePlan counts frames, so a 4,440-frame slice is 4.9 min of match at 15 fps (7.4 at 10),
  and a 12-MP frame costs about 1.25 to 1.65 times a 1080p frame on a T4 with 4 vCPUs: one slice
  takes 27-38 min, or 36-50, instead of 21-31. The last full slice, queued around the whistle, sets
  the time, and with slices arriving half as often more T4s do not help.
- **What grows at 12 MP.** Nothing downscales the frames. The models cost the same per call, but
  decoding (6 times, on the CPU: a T4's video decoder stops at 4096 px wide), the ball tracker's tile
  upscales and uploads (5.8 times), whole-frame colour conversions (6 times) and the app's footage
  (1.7 times) grow. The frame rate barely changes the work per frame: on QF-1 the ball tracker
  searched 2% more per frame at 15 fps and 2% less at 10.
- **T4-hours of work per 60-min match**: 6.9-9.1 at 15 fps as it is ($4.0-5.3 at the on-demand
  g4dn.xlarge $0.579/h), 8.7-11.5 with 2.5-min slices ($5.0-6.7); at 10 fps 4.7-6.2 and 7.2-9.4
  ($2.7-3.6, $4.2-5.4); 10.9 in QF-1 terms ($6.3).
- **Unknowns that could move it:** the T4 machine's CPU at 12 MP (one 12-MP slice on one T4 would
  settle it), ball tracking quality at 12 MP and 15 fps (unvalidated), and an uplink that must
  sustain about 32 Mbit/s at 15 fps.
- **Side finding:** the README's QF-1 estimate leaves out the app's footage, which every slice
  encodes; with it (and the warm-up's measured cost), 8 T4s give 55.5 / 61.0, not 52.5 / 58.4.

## What LivePlan's frame counts become

LivePlan (`gpu/live_slices.py`) and the warm-ups (`gpu/match_chunks.py`) count frames; the Pi cuts
60-s segments.

| | 30 fps (QF-1) | 15 fps | 10 fps |
|---|---|---|---|
| 60-s segment | 1,800 frames | 900 | 600 |
| Slice, 4,440 frames | 2.5 min of match | 4.9 min | 7.4 min |
| Tail slice, 1,200 frames | 40 s | 80 s | 2.0 min |
| Tail window, 6,240 frames | 3.5 min | 6.9 min | 10.4 min |
| Ball warm-up, 960 frames | 32 s | 64 s | 96 s |
| Slices in a 60-min match | 24 | 12 | 8 |
| Upload, both cameras | 14.2 Mbit/s | 30 Mbit/s | 20 Mbit/s |

The upload row assumes the encoder delivers what it did in June: 30 Mbit/s asked per camera, budgeted
as if at 30 fps, so 15 Mbit/s each at 15 fps (`deploy/ground/README.md`, section 2).

## What the GPU path does with a 12-MP frame (from the code)

Nothing makes the frames smaller: the ingest and the slice job join the Pi's segments and remux them
with `ffmpeg -c copy` (`ground_ingest.tag_mp4`), and every stage reads 4608 x 2592 frames from
`cv2.VideoCapture`. Each model resizes its input to its own size on the GPU, so a model call costs
what it costs at 1080p; whatever handles the pixels before that grows with them, about 5.8 times.
CPU times are this MacBook's, one thread (`bench_cpu.py`).

| Stage | At 1080p | At 12 MP |
|---|---|---|
| **Decode** (OpenCV/FFmpeg, CPU), in every stage: player pass 4,560 frames, identity 4,440, ball 5,400, app footage about 5,400 | 5.4 ms per frame | 32.7 ms (x6.0). A T4's NVDEC decodes H.264 up to 4096 x 4096 and level 5.1; the Pi writes 4608 px wide at level 6.0 |
| **Player detector** (RF-DETR Large, 704 x 704): the whole frame to RGB on the CPU, uploaded as 8-bit, to floats and resized on the GPU | 6.2 MB uploaded per frame | 35.8 MB uploaded, 143 MB of floats |
| **Ball, broad searches** (RF-DETR Base, 560 x 560): the grids are fractions of the frame (global sweep 4 x 8 over x 10-98%, y 0-72%; full-frame search and static-spot survey 4 x 4), so the same tiles (QF-1: 28 and 23 of 32 after the pitch filter, 15 of 16), each cropped, upscaled on the CPU (cubic), uploaded, resized on the GPU | global tile 534 x 464 after the 2x upscale, 28 ms per 32-tile sweep; full-frame 994 x 549 | 1,284 x 1,116, 159 ms per sweep; 2,387 x 1,319, 208 ms per 16 tiles (x5.7-6.1); 4.3 against 0.75 MB uploaded per global tile |
| **Ball, local search**: a window fixed in pixels (270 x 210, growing to 640 x 480 on misses, x2.6) | 1.1 ms | the same, but 2.4 times less of the pitch each way |
| **Ball, motion score**: the whole frame to grey once per frame and again for every candidate scored (about 1.2 per frame on QF-1) | 0.48 ms each | 2.8 ms (x5.9) |
| **Identity features** (OSNet, GPU): every frame decoded again, each person box cropped and resized to 256 x 128 on the CPU | | decode dominates the growth |
| **App footage** (`app_replay.encode_piece`, after tracking, same job): decode, scale to 1,280 wide, x264 medium | 32 ms of CPU per frame (all threads) | 55 ms (x1.7) |

What 12 MP buys under today's code: in broad searches, the ball reaches the model at the same size as
at 1080p. The recorder wants the far ball at about 14 px instead of 6, but a 12-MP global tile is
shrunk about 2.3 times into 560 x 560 where a 1080p one is grown about 1.05 times, so both arrive at
about 12-14 px, the 12-MP one sharper. Only the local search, fixed in pixels, sees it 2.4 times
larger. Seeing more of it in broad searches would take about 5.8 times the tiles, and model time, per
sweep; nothing here costs that.

The tracker's thresholds are 1080p pixels at 30 frames a second (a ball of 3-55 px and at most
1,300 px2, a 100-px association distance, 90 px per frame); at 12 MP and 15 fps a ball moves 4.8
times more pixels per frame. Its frame-count rules (the 900-frame static-spot rule, the 90-frame
lost-track buffer) last twice as long in seconds at 15 fps. How well it tracks there is not measured.
The one check, the June high-res A/B (older config and weights, three cam1 clips at about 10 fps,
`HIGHRES_BALL_TRACKER_VALIDATION.md`): at native 12 MP the ball was found in 87 of 127 labelled frames
but placed within IoU 0.25 in 6 of 76 boxed ones, with 10 false sightings out of frame; the same
footage downscaled to 1080p gave 86, 20 and 3.

## How often the ball tracker searches (measured on the MacBook)

Ball tracking is most of a slice, and its time is the model calls, set by how often the tracker
falls back to its broad searches. `search_rate.py` feeds the production tracker every 2nd or 3rd
frame (15 or 10 fps from 30) and prices every search at the T4's trace times. QF-1, frames
9960-10800 (28 s of play, the minute of `BALL_SWEEP_BUDGET_2026_10.md` after its static spot is
learned); each run starts 8 s earlier with that spot known, as a slice's own frames start after its
warm-up:

| T4 model time per frame | 30 fps | 15 fps | 10 fps |
|---|---|---|---|
| Left camera | 45.5 ms | 45.8 | 44.2 |
| Right camera | 42.8 | 44.2 | 42.2 |
| **Both (per frame pair)** | **88.3** | **90.0 (+2%)** | **86.4 (-2%)** |
| Broad searches per frame, left / right | 0.19 / 0.21 | 0.20 / 0.22 | 0.18 / 0.21 |
| Frames showing a ball, left / right | 96% / 96% | 99% / 96% | 99% / 98% |

The 30-fps runs made exactly the searches of the sweep-budget runs on these frames (45.5 and 42.8 ms).
Per frame, the frame rate does not change the work; per second of match it halves at 15 fps.

Resolution, June cam1, frames 3800-4400 (60 s at 9.96 fps; production config without the pitch
filter, which needs a calibration this footage lacks; cold start):

| | Downscaled to 1080p | Native 12 MP |
|---|---|---|
| T4 model time per frame | 91.2 ms | 47.3 |
| Broad searches per frame | 0.39 | 0.20 |
| Frames showing a ball | 89% | 96% |

Here the tracker held a track on more frames at 12 MP; on the June A/B clips (older config) it made
15% more broad searches at 12 MP. Without labels for this minute either could be a ball or something
else, so the estimate takes the search rate as at 1080p (low) or 15% higher (high).

## A 12-MP slice on a T4

Per slice of 4,440 frames, both cameras, a T4 with 4 vCPUs (minutes):

| | QF-1, 1080p 30 fps | 12 MP, low | 12 MP, high |
|---|---|---|---|
| Ball tracking (5,400 frames with the warm-up) | 13.3-23.0 | x1.15: 15.3-26.4 | x1.52: 20.3-34.9 |
| Player detection and tracking (4,560) | 2.5 | x1.6: 4.0 | x2.0: 5.0 |
| Identity features (4,440) | 3.5 | x1.3: 4.6 | x1.8: 6.3 |
| App footage (not in QF-1's chunks) | 1.7 | 2.5 | 3.6 |
| Segment fetch | 0.2 | 0.4 | 0.5 |
| **Slice** | **21.2-30.9** | **26.8-37.9** | **35.7-50.3** |
| Per frame, against 1080p | 1 | x1.23-1.26 | x1.63-1.68 |

- **Low: the GPU sets the pace.** Ball tracking adds the 12-MP tiles' uploads and GPU conversions,
  28.5 ms per frame pair against 5.6 at 1080p: +23 ms on 152 (x1.15). Player detection adds the
  whole-frame upload and conversions: 53 ms per frame pair against 33 (x1.6). Identity features add
  the decode (x1.3).
- **High: the CPU holds it back, and 15% more broad searches.** The ball tracker's CPU work per frame
  pair grows from about 45 to about 195 ms of this MacBook's time (decode 65, tile upscales 99, grey
  12, upload copies 9, the rest 10), 30-75% of what a T4 machine's CPUs can do while the GPU works,
  so the camera threads start waiting on each other: x1.32, times 1.15 for the searches. Player
  detection x2.0 and identity x1.8 once decoding runs short of CPU.
- **App footage**: 545 s of this MacBook's CPU per 12-MP slice (302 at 1080p), on 2.5 threads of
  0.7-1.0 its speed.

## After the whistle

`live_after_whistle.py --warmup-cost 2.2`, 60-min matches; median / P95 minutes after the final
whistle, and the T4-hours of work per match (slices and the finish):

| Format and LivePlan | | 12 T4s | 10 T4s | 8 T4s | T4-hours |
|---|---|---|---|---|---|
| 1080p 30 fps (README: 20-30 min, warm-ups at cost 1) | | 41.2 / 44.9 | 42.8 / 47.7 | 52.5 / 58.4 | 10.4 |
| 1080p 30 fps, with footage | | 42.2 / 45.8 | 45.1 / 50.3 | 55.5 / **61.0** | 10.9 |
| 12 MP 15 fps, slices of 4,440 frames (as now) | low | 46.9 / 52.4 | 46.9 / 52.4 | 46.9 / 52.4 | 6.9 |
| | high | 58.0 / **64.5** | 58.0 / **64.5** | **61.6 / 69.4** | 9.1 |
| 12 MP 15 fps, slices of 2.5 min (2,280 frames) | low | 35.8 / 38.8 | 35.8 / 38.8 | 38.5 / 42.2 | 8.7 |
| | high | 42.9 / 46.5 | 48.4 / 53.5 | 59.9 / **64.7** | 11.5 |
| 12 MP 10 fps, slices of 4,440 frames (as now) | low | 45.2 / 51.6 | 45.2 / 51.6 | 45.2 / 51.6 | 4.7 |
| | high | 55.9 / **63.6** | 55.9 / **63.6** | 55.9 / **63.6** | 6.2 |
| 12 MP 10 fps, slices of 2.5 min (1,440 frames) | low | 31.8 / 34.4 | 31.8 / 34.4 | 32.1 / 34.4 | 7.2 |
| | high | 37.4 / 40.5 | 37.6 / 40.6 | 43.9 / 47.8 | 9.4 |

Over 60 in bold. With LivePlan as it is, the last full slice sets the time and the number of T4s
hardly matters. With 2.5-min slices the time falls by 10-18 min on 10-12 T4s, for 1.8-3.2 more
T4-hours (twice the warm-ups), and 8 T4s become too few in the high case. A tracker on 1080p frames
(downscaled when read, see below) would take 23.3-32.9 min per slice in the low case: 42.5 / 47.5 as
it is, 33.0 / 35.8 with 2.5-min slices at 15 fps, on 8-12 T4s.

## Should LivePlan count seconds?

Yes, for the slice, the tail and the tail window; not for the warm-ups or the 120-frame alignment.

- A slice length is about minutes of match: how long the last full slice runs after the whistle,
  and how many slices run at once. In frames, a new recording format moves both without anyone
  choosing it: at 15 fps today's 4,440 frames hold twice the match, and at 12 MP one slice takes
  27-50 min instead of 21-31. Kept at 2.5 min, the time after the whistle drops 10-18 min on 10-12
  T4s.
- The warm-ups (960 and 120 frames) and the alignment (120) cover frame-count rules in the trackers:
  the 900-frame static-spot rule and its 30-frame surveys, the 90-frame lost-track buffer, 8-frame
  player batches. While those rules count frames, the warm-ups must too.
- How: the ingest has the fps from the first segment's sidecar (`measured_fps`, already used to tag
  the MP4s). `new_state` could turn seconds into whole 120-frame steps when it creates the match's
  state; `state.json` keeps frames, so slice jobs and the finish stay as they are. It moves slice
  boundaries, so it is a behaviour change, not made here.
- `live_after_whistle.py --plan-in-seconds` models it: LivePlan's 30-fps durations (148 s, 40 s,
  208 s) at the given fps.

## Every assumption

1. **The reference slice.** QF-1's 4,440-frame chunks on T4s with 4 vCPUs: ball tracking 18-31 min,
   player detection and tracking 2.5, identity features 3.5 (`MATCH_CHUNKS_2026_10_13.md`). The
   2026-10-15 ball changes took 26% off ball tracking on 60 s of QF-1 (205 to 152 ms per frame pair,
   `GPU_COMPUTE_PROFILE_2026_10_13.md`): ball 13.3-23.0 min. The spread is play (equal chunks differ
   1.7 times); the estimator draws it per slice.
2. **The same tracker, deciding the same way per frame**: today's grids, thresholds and models. A
   model call costs the same at 12 MP: same tiles, inputs resized to 560 x 560 and 704 x 704.
3. **Search rates** from the MacBook (standard profile, MPS), priced at the T4's measured trace times
   (61/118/178/236 ms for 8/16/24/32 tiles, 10 ms for one crop). On this minute the MacBook makes the
   T4's searches (459 against 467 global sweeps, 56 against 56 surveys, 53 against 53 full-frame
   searches, `BALL_SWEEP_BUDGET_2026_10.md`). The frame-rate result is 28 s of play on two cameras;
   it is applied to the warm-up frames too.
4. **GPU pixel work at 12 MP**, computed, not measured: uploads from pageable host memory at 6 GB/s
   (PCIe 3.0 x16 on a g4dn), queued with the model calls on the default stream both cameras share;
   the GPU's own conversions (channel flip, to float, normalise, resize) at about 220 GB/s of memory
   traffic.
5. **The CPU.** A g4dn.xlarge's 4 vCPUs are 2 Cascade Lake cores with hyperthreads. Per thread, 0.7-1.0
   times this MacBook (M5, Low Power Mode on): a 1080p frame read costs the T4 machine's main thread
   about 2.5 ms (2% of 120 ms, the 2026-10-14 profile) and 2.8 ms here. Together, 1.5-2.5 threads of
   it: the camera threads busy-wait on the GPU (CUDA's default) and take some.
6. **The app's footage** is encoded by each slice job after tracking (`process_live_slice`); QF-1's
   chunks did not, so it is added, to the 1080p reference too.
7. **Warm-up frames** cost 2.2 times a slice's own (the QF-1 cold start, `BALL_SWEEP_BUDGET_2026_10.md`),
   normalised so 4,440 frames still take the slice's time. Only short slices feel it.
8. **Upload:** every segment lands 1 min after it closes, which needs a sustained upload above both
   cameras' bitrate plus 5%: about 32 Mbit/s at 15 fps, 21 at 10. Slower, and the backlog lands
   after the whistle (`deploy/ground/README.md`, section 2: on 20 Mbit/s, about +30 min at 15 fps).
9. **The finish** takes 15 min, as at 1080p and 30 fps; not scaled down for the fewer frames.
10. **Workers** are up at kickoff and take slices oldest first, without failures. Matches last
    57.5-62.5 min, uniformly (56.3-63.7 at 10 fps with 7.4-min slices, so that the slice grid's phase
    against the whistle is sampled evenly).
11. **T4-hours** are work only; workers idling while the match is played cost extra unless they scale
    with the queue.

## Not measured, and what would settle it

- **A 12-MP slice on a T4.** Every factor in the slice table is an estimate. One 12-MP slice on one T4
  with 4 vCPUs would settle the cost per frame, the CPU contention and the GPU memory together: about
  an hour of T4 time on Modal (`deploy/gpu/cloud_tests/slice_runtime.py`, with the June 12-MP footage).
  Not run: it spends money and needs your OK.
- **GPU memory at 12 MP**: estimated +1 GB for the ball (a 28-tile sweep holds about 0.5 GB of float
  tiles per camera) and up to +2.6 GB during player detection (8 frames of 143 MB per camera), over
  the 10.1 GB measured at 1080p. A T4 has about 15 GB usable.
- **Ball tracking quality at 12 MP and 15 fps** (thresholds in 1080p pixels at 30 fps; the June A/B
  above). Running the tracker on 1080p frames keeps it where it was tuned and removes the ball's pixel
  growth (ball x1.0-1.05 instead of x1.15-1.52; decode stays at 12 MP), for about 6 ms of CPU per frame:
  a halving with INTER_AREA (1.5 ms), then linear to 1080p. A plain INTER_AREA from 4608 wide takes
  119 ms. It changes tracker decisions, so it needs the ball benchmark of record.
- **What the Pi delivers**: two-camera 12-MP software encoding at 15 fps on the Pi 5 is untested since
  June (9.96 fps then).
- **The finish at 15 or 10 fps**, with half or a third of the frames: probably under 15 min.

## Reproduce

Scripts in `scripts/experiments/2026-10-live-12mp-costing/`; outputs were local, not in git. The QF-era
calibration is the one copied into `output/ball_sweep_budget_2026_10/qf1_9000_10800/` by
`BALL_SWEEP_BUDGET_2026_10.md`, the static spots the ones its 30-fps runs learned.

```bash
X=scripts/experiments/2026-10-live-12mp-costing
H="$HOME/Desktop/Footy-videos-Adi/Hi-Res"; Q="$HOME/Desktop/Footy-videos-Adi/Game Data/Pro Kick - Tournament/QF-1"
O=output/ball_sweep_budget_2026_10/qf1_9000_10800
export DYLD_LIBRARY_PATH=/opt/homebrew/opt/expat/lib PYTORCH_ENABLE_MPS_FALLBACK=1

# CPU costs, 12 MP against 1080p (about 3 min)
.vision/bin/python $X/bench_cpu.py "$H/cam0_2026-06-27_15-19-33.mp4" 3000 "$Q/cam0_2025-07-05_16-52-17.mp4" 9000 bench_cpu.json

# search rates at 30, 15 and 10 fps (20-70 min each on the MacBook)
CAL=(--calibration-points $O/calibration_qf_era_camera_model.yaml --camera-intrinsics $O/camera_intrinsics_qf_era.json
     --field-spec product_pipeline/calibration/field_37_25x27_75.yaml --weights models/ball-rfdetr-base-phase2i.pth)
for s in 1 2 3; do
  .vision/bin/python $X/search_rate.py --video "$Q/cam0_2025-07-05_16-52-17.mp4" --camera left --start 9720 \
    --source-frames 1080 --measure-from 9960 --stride $s --seed-spots 1010.9154663085938,217.22277069091797 \
    "${CAL[@]}" --out qf1w_left_s$s.json
  .vision/bin/python $X/search_rate.py --video "$Q/cam1_2025-07-05_16-52-17.mp4" --camera right --start 9720 \
    --source-frames 1080 --measure-from 9960 --stride $s --seed-spots 1713.4463500976562,296.6995086669922 \
    "${CAL[@]}" --out qf1w_right_s$s.json
done

# 12 MP against 1080p, June cam1 (45-70 min each)
.vision/bin/python $X/search_rate.py --video "$H/cam1_2026-06-27_15-19-33.mp4" --camera left --start 3800 \
  --source-frames 600 --weights models/ball-rfdetr-base-phase2i.pth --out june_cam1_12mp.json
.vision/bin/python $X/search_rate.py --video "$H/cam1_2026-06-27_15-19-33.mp4" --camera left --start 3800 \
  --source-frames 600 --downscale 1920x1080 --weights models/ball-rfdetr-base-phase2i.pth --out june_cam1_1080p.json

# after the whistle: each row of the table (add --plan-in-seconds for 2.5-min slices)
.vision/bin/python deploy/gpu/live_after_whistle.py --fps 15 --slice-min 26.8,37.9 --warmup-cost 2.2 --gpus 12,10,8
.vision/bin/python deploy/gpu/live_after_whistle.py --fps 15 --slice-min 35.7,50.3 --warmup-cost 2.2 --gpus 12,10,8
.vision/bin/python deploy/gpu/live_after_whistle.py --fps 30 --slice-min 21.2,30.9 --warmup-cost 2.2 --gpus 12,10,8
```

## Measured on a T4 (2026-10-18)

One live slice, 4,440 frames plus its warm-ups (ball 960, players 120), both cameras at once, on a
Modal T4 hard-capped to 4 CPUs like a g4dn.xlarge (`cpu=(4, 4)`; the sandbox shows 4 CPUs, their
model hidden): `match_chunks.run_live_slice` on the gpu profile with the production ball config, as
a slice job runs it, then the app's footage (`app_replay.encode_piece`, one camera after the other).
The pitch filter is off with a placeholder calibration (none exists for the June footage; off in
every run here, so they compare), so global sweeps search 32 tiles, not QF-1's 28. Two sets, each in
one container:

- **QF-1, chunk 2 of 10** (frames 7,920-13,319, slice 8,880-13,320, 30 fps): the 1080p original and
  an upscale to 4608 x 2592 encoded like the Pi's stream (constrained baseline, level 6.0, 1 Mbit a
  frame, a keyframe every 30). Same frames, same machine: what the resolution costs on a real match
  (14 player boxes a frame per camera).
- **June 12 MP** (the Pi's own encode at 9.96 fps; frames 1,200-6,599, slice 2,160-6,600), fetched
  as nine 600-frame segments and joined and remuxed as a slice job does. A one-player drill (1.3
  boxes a frame), so its identity work is light.

Per slice, minutes (ms per frame pair):

| | QF-1 1080p | QF-1 at 12 MP | Measured | Estimated |
|---|---|---|---|---|
| Ball tracking (5,400 frames) | 22.7 (252) | 26.8 (298) | x1.18 | x1.15-1.52 |
| Player detection and tracking (4,560) | 2.6 (34) | 5.2 (68) | x2.03 | x1.6-2.0 |
| Identity features (4,440) | 3.4 (47) | 3.8 (51) | x1.10 | x1.3-1.8 |
| App footage, both cameras (4,440) | 1.5 (20) | 2.8 (37) | x1.89 | 1.7 and 2.5-3.6 min |
| **Slice, without the fetch** | **30.2** | **38.7** | **x1.28** | x1.23-1.26 (low), x1.63-1.68 (high) |
| CPU cores busy of 4: whole slice / ball / players | 1.5 / 1.5 / 2.2 | 2.2 / 2.0 / 3.0 | | |
| GPU busy (NVML): whole slice / ball | 87% / 94% | 77% / 86% | | |
| GPU memory, peak allocated | 10.79 GB | 10.79 GB | +0 | +1 to +3.6 GB over 10.1 |

The June 12-MP slice took 42.0 min: ball 31.6 (351 ms), players 5.0 (65), identity 2.7 (36), footage
2.6. Read down to 1080p in every reader (INTER_AREA to half size, then linear), the same slice took
37.6 min without footage against 39.3: ball 29.5 (328 ms), players 4.3 (56), identity 3.7 (50).

- **The low case holds: the GPU still sets the pace, and 4 vCPUs keep up.** In ball tracking the GPU
  is busy 86% of the time at 12 MP (94% at 1080p) with 2 of the 4 cores busy; the high case's CPU
  contention did not happen. Player detection is the busiest stage on the CPU (3 cores).
- **Decoding is x10.7, not x6.** Both cameras' 12-MP frames read flat out: 23.5 ms a frame per
  camera with 3.8 cores busy (1080p: 2.2 ms). A slice decodes four times (players, identity, ball,
  footage), about 8 min of the whole machine per slice, mostly hidden behind GPU work.
- **Ball: the pixel work costs x1.29 per search.** Priced at the T4's trace times (above), the 12-MP
  run's searches came to 1,162 s of model time against 1,269 s at 1080p (8% fewer: the upscaled
  frames are smoother), yet it took 18% longer: 1.39 s of wall per second of priced model time
  against 1.07. June's real 12-MP frames give the same 1.39. At equal searches ball tracking is x1.29.
- **Players double** (x2.03, GPU busy unchanged at 73-74%): the whole-frame conversion and upload.
  **Identity hardly grows** (x1.10): its decode overlaps the feature work.
- **Reading the frames at 1080p saves little (4%), not the 23.3-32.9 min per slice estimated above.**
  On these 4 CPUs the resize costs 11.7 ms a frame per camera (reading both cameras: 35.0 ms a frame
  against 23.3), about what it saves, and the stages turn CPU-bound (identity: 3.2 cores busy, the GPU
  19%). Per priced search ball tracking is slower than at 12 MP (1.60 s of wall per model second
  against 1.39); it took less only because the tracker searched 19% less on the 1080p frames.
- **GPU memory does not grow.** The peak, 10.79 GB allocated, is in ball tracking at both
  resolutions (detection 3.38 GB at both). The caching allocator reserves 14.5-15.4 GB in both runs
  and nvidia-smi saw 13,977 MiB (14.7 GB) in use at 12 MP, of a T4's 15,360 MiB (16.1 GB).
- **QF-1's 1080p reference holds on today's code:** this chunk's ball tracking took 28.5 min before
  the 2026-10-15 speed-ups (with the pitch filter); x0.74 predicts 21.1, and 22.7 was measured without
  the filter. Players 2.6 (2.5), identity 3.4 (3.5), footage 1.5 (1.7 estimated).
- **The tracker decides differently at 12 MP:** the upscaled QF-1 shows a ball on 84% of the slice's
  frames against 67% at 1080p. Unlabelled, so better or worse is not known.

### A 12-MP slice, from the measurements

The measured factors on QF-1's 1080p reference ("A 12-MP slice on a T4": ball 13.3-23.0 min,
players 2.5, identity 3.5), the measured 12-MP footage and the estimated fetch:

| Per slice of 4,440 frames | Minutes |
|---|---|
| Ball tracking, x1.18 (as measured) to x1.29 (equal searches) | 15.7-29.7 |
| Player detection and tracking, x2.03 | 5.1 |
| Identity features, x1.10 | 3.8 |
| App footage | 2.8 |
| Segment fetch (S3 not measured; joining and remuxing took 4-16 s here) | 0.4-0.5 |
| **Slice** | **27.8-41.9** |

The estimate was 26.8-37.9 (low) to 35.7-50.3 (high). The June 12-MP slice, 42.0 min with a fetch
of seconds, sits at the top of the range; its ball tracker searched more on the drill.

### After the whistle, from the measurements

`live_after_whistle.py --fps 15 --slice-min 27.8,41.9 --warmup-cost 2.2` (`--plan-in-seconds` for the
short slices; the script cuts them at 2,160 frames, 2.4 min, which the table above calls 2,280);
60-min matches, median / P95 minutes after the final whistle:

| 12 MP 15 fps | 12 T4s | 10 T4s | 8 T4s | T4-hours |
|---|---|---|---|---|
| Slices of 4,440 frames (as now), measured | 49.8 / 56.1 | 49.8 / 56.1 | 49.8 / 56.2 | 7.4 |
| estimated | 46.9 / 52.4 to 58.0 / 64.5 | 46.9 / 52.4 to 58.0 / 64.5 | 46.9 / 52.4 to 61.6 / 69.4 | 6.9-9.1 |
| Slices of 2.4 min (2,160 frames), measured | 37.7 / 41.2 | 37.8 / 41.3 | 43.6 / 48.1 | 9.4 |
| estimated | 35.8 / 38.8 to 42.9 / 46.5 | 35.8 / 38.8 to 48.4 / 53.5 | 38.5 / 42.2 to 59.9 / 64.7 | 8.7-11.5 |

**At the Pi's 12 MP and 15 fps the 60-min target holds on 8-12 T4s: 50 / 56 with LivePlan as it
is, 38 / 41 on 10 T4s with 2.4-min slices (44 / 48 on 8).** Shorter slices save 12 min for 2.0 more
T4-hours a match ($4.3 against $5.4 at the on-demand g4dn.xlarge $0.579/h).

Not covered: 12-MP play at 15 fps (QF-1 is 30 fps, June 9.96; per frame the rate changed the ball
work by 2%, above); the upscaled QF-1 is smoother than the Pi's frames and June is a drill, which is
why the ball factor is a range; a g4dn.xlarge's own CPUs (Modal's are hidden); ball tracking quality
at 12 MP. Spend: about 2.7 T4-hours on Modal (one container was preempted after its 12-MP slice and
restarted; the rerun was stopped and only the missing step run), plus 3 min of CPUs to make the
QF-1 inputs.

Reproduce (Modal CLI and the `skillytics-bench` volume as in `deploy/gpu/cloud_tests/README.md`;
results under `/live_12mp/run1/` on the volume):

```bash
X=scripts/experiments/2026-10-live-12mp-costing; H="$HOME/Desktop/Footy-videos-Adi/Hi-Res"
git ls-files -co --exclude-standard product_pipeline scripts requirements.txt ruff.toml \
  | grep -v __pycache__ | tar -czf code_live12mp.tar.gz -T -
modal volume put skillytics-bench code_live12mp.tar.gz /code_live12mp.tar.gz
# June frames 1200-6599 (frame 1200 is a keyframe at 120.469832 s on cam0, 120.494026 s on cam1)
ffmpeg -ss 120.469832 -i "$H/cam0_2026-06-27_15-19-33.mp4" -frames:v 5400 -c copy -bsf:v h264_mp4toannexb -f h264 cam0_f1200.h264
ffmpeg -ss 120.494026 -i "$H/cam1_2026-06-27_15-19-33.mp4" -frames:v 5400 -c copy -bsf:v h264_mp4toannexb -f h264 cam1_f1200.h264
mkdir -p june; for c in cam0 cam1; do
  ffmpeg -r 10 -i ${c}_f1200.h264 -c copy -f segment -segment_format h264 \
    -segment_frames 600,1200,1800,2400,3000,3600,4200,4800 june/${c}_f1200_s%02d.h264
done
modal volume put skillytics-bench june /live_12mp_inputs/june
modal run --detach $X/t4_slice.py --sets qf1    # makes the QF-1 inputs on CPUs first
modal run --detach $X/t4_slice.py --sets june
.vision/bin/python deploy/gpu/live_after_whistle.py --fps 15 --slice-min 27.8,41.9 --warmup-cost 2.2 --gpus 12,10,8
.vision/bin/python deploy/gpu/live_after_whistle.py --fps 15 --slice-min 27.8,41.9 --warmup-cost 2.2 --gpus 12,10,8 --plan-in-seconds
```
