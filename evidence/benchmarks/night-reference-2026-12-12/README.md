# Night reference for the drift gate (2026-12-12)

Question: some January 2027 pilot games are under floodlights. Can the per-game pose check
(`calibration_drift_gate`) verify them, and if not, what does it take?

Footage (local, not in git):

| Clip | Path | Light | Length |
|---|---|---|---|
| 2 Jan 2026 practice | `~/Desktop/Footy-videos-Adi/Game Data/Practice/2nd-Jan-2026/cam{0-left,1-right}.mp4` | daylight | 43 min |
| 2 Jan 2026 night game | `~/Desktop/Footy-videos-Adi/Game Data/Night Game/cam{0,1}_2026-01-02_20-15-25-00{1,2}.mp4` | floodlit | 49 min |
| 10 Oct 2026 practice (current Pro Kick pose) | `~/Desktop/Latest-practice/cam{0,1}_2026-06-27_20-39-12.mp4` | daylight | 33 min |

The 2 Jan pair is the same ground and day with nearly the same camera aim. Its metres use the
January old-pose calibration (`calibration_oldpose_rebuilt_fisheye_checkerboard.yaml`), so they
are approximate. The `jan2_cam0_day_vs_night.jpg` strip shows the two lights.

## 1. Before the change (session scratchpad runs, real gate code, default thresholds, 2-min windows)

| Reference -> footage | cam0 | cam1 |
|---|---|---|
| Daylight -> day practice | 22/22 verified, 1075-2373 inliers | 22/22, 799-1961 |
| **Daylight -> night game** | **0/25** (`too_few_matches`) | **0/25** |
| Daylight -> night, CLAHE on both | 0/13 | 0/13 |
| Floodlit -> night game | 25/25, 236-340 | 20/25 (150-190; fails 30-38 min) -> camera `not_verified` |
| Floodlit -> night game, CLAHE on both | (passed without) | 25/25, 468-1127 |

## 2. After the change (`run_validation.py` -> `summary.json`)

**A. Night path through the new gate.** Ground = 2 Jan day frame as primary + 2 Jan night frame as
an extra `floodlights` reference with CLAHE. No bridge exists for this pair, so its rotation is
entered as identity: this checks that night windows verify, not where they land in metres.

| Footage | cam0 | cam1 |
|---|---|---|
| Night game | 25/25, all via `floodlights` (inliers min 572, median 766) | 25/25, all via `floodlights` (min 468, median 708) |
| Day practice | 22/22, all via `primary` (min 1075, median 2373) | 22/22, all via `primary` (min 799, median 1961) |

**B. Chained vs direct.** The bridge links clip to clip (CLAHE, gate thresholds). On footage where
the last clip can also be matched directly, the two poses compared at the calibration's support
points (the gate's own spread measure):

| Footage (clips 2 min apart) | Links | cam0 p90 / max | cam1 p90 / max |
|---|---|---|---|
| 10 Oct practice, Marking-3 calibration (real metres) | 17 | 0.052 / 0.068 m | 0.072 / 0.096 m |
| 2 Jan night game, night frame as start | 25 | 0.044 / 0.058 m | 0.013 / 0.015 m |

Well inside the gate's 0.25 m reuse tolerance. `chain_vs_direct_oct10_cam{0,1}.jpg` draws both
grids on the last window (red direct, green chained). The light was steady in both; the bridge's
accuracy across real dusk light is still to be measured on the first real bridge.

**C. Daylight games unchanged.** Old (main, 9d98ced) and new gate CLI on the 10 Oct practice with
`grounds/prokick.yaml`: reports identical apart from the new fields (`reference`,
`windows_by_reference`, `references`, `gate_version`); `game_calibration.yaml` differs only in
`gate_version`. Both: cam0 `corrected` (spread p90 0.238 m, max shift 0.440 m), cam1 `corrected`
(0.187 m, 0.279 m), 17 windows each. Command (run once per worktree):

```bash
PYTHONPATH=product_pipeline/src python -m product_pipeline.calibration_drift_gate --ground product_pipeline/calibration/grounds/prokick.yaml --left-video ~/Desktop/Latest-practice/cam0_2026-06-27_20-39-12.mp4 --right-video ~/Desktop/Latest-practice/cam1_2026-06-27_20-39-12.mp4 --output-dir <out>
```

**D. Raw spool segments read.** A 25 s raw `.h264` elementary stream (the Pi's segment format, made
from the 10 Oct practice with `ffmpeg -c copy -bsf:v h264_mp4toannexb -f h264`) reads with
`clip_background` in 3.4 s.

## Reproduce

```bash
DYLD_LIBRARY_PATH=/opt/homebrew/opt/expat/lib PYTHONPATH=product_pipeline/src .vision/bin/python evidence/benchmarks/night-reference-2026-12-12/run_validation.py
```

About 10 minutes on an M-series Mac. Reference PNGs for the 2 Jan test ground are written to
`work/` (git-ignored).

## Not covered

- Pro Kick's own floodlit reference: needs the dusk bridge recorded at the ground.
- A game that starts in daylight and ends under lights: the recorder locks exposure at kick-off.
- Player and ball detection quality at night (a separate question from the pose check).
