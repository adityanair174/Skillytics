# Recording format test at the ground

Decides which format the Pi should record. Planned 2026-10-18; see `docs/STATUS_2026_10_19.md` for why.
The phone checklist used on the day is `recording-format-test-checklist.html` in this folder (published
as a private claude.ai page; the file here is its source).

## The question

Which format shows the ball best for the upload the ground really has, with everything else equal?
Upload speed is the limit, so all three formats record at about 10 Mbit/s per camera.

| Block | `RESOLUTION` | `TARGET_FPS` | `BITRATE` | Why |
|---|---|---|---|---|
| A | (1920, 1080) | 30 | 10_000_000 | Control: every model and benchmark is 1080p at 30 fps |
| B | (2304, 1296) | 30 | 10_000_000 | The sensor's own 30-fps mode: less noise at night, slightly bigger ball |
| C | (4608, 2592) | 10 | 30_000_000 | Full sensor. picamera2's software encoder budgets as if 30 fps, so 30 M gives about 10 Mbit/s |

Change only these three settings in the recorder between blocks (`dual_record_highres.py` on the Pi,
or `deploy/ground/record_match.py`). Keep `MAX_SHUTTER_US` the same all session: 4000 in daylight,
10000 under floodlights (50 Hz mains).

## At home first (about 15 minutes)

Record 1 minute in each format and note the recorder's delivered-frame report. A and B should hold
about 30 fps with under 1% of frames dropped; C about 10 fps. If B cannot hold 30 fps, stop and
rethink before the ground day.

## At the ground (about 70 minutes, 6+ players and one person to place the ball)

- Mounts untouched all session; the same ball throughout; the touchline as it normally is, with
  nothing moved between blocks; at the usual match time (floodlit if matches are).
- A 5-minute upload speed test on the ground's internet. Two cameras at 10 Mbit/s need about 25 Mbit/s
  to keep up live.
- At the start of every block, show the block name (A1, B1, ...) to each camera for 3 seconds.

**Round 1, in the order A, B, C (about 10 minutes each)**

1. Ball placements (about 2.5 minutes): the ball still for 10 seconds at each spot, nobody within 2 m,
   spot number shown first. S1 far-left corner, S2 middle of the far touchline, S3 far-right corner,
   S4 left penalty spot, S5 centre spot, S6 right penalty spot, S7 middle of the near touchline,
   S8 a cluttered spot on the far edge (turf meets dirt, or by the boards).
2. Drills (about 3 minutes, the same every block): 2 ground passes along the far touchline, 2 lofted
   passes across the pitch, 3 hard shots at each goal, 1 dribble through 3-4 players near the far
   touchline.
3. Play: 5 minutes of a normal small-sided game.

**Round 2, in the order C, B, A** (reversed so changes in the light even out): drills, then 5 minutes
of play. About 15 minutes per format in all. Note each block's start time and anything odd.

**Bring back**: all video files (about 7 GB), the recorder's fps logs, the upload result and the
checklist's copied log.

## Analysis (on the Mac, no cloud cost)

- Ball placements: how often the ball model sees the ball at each spot, per format. No labels needed.
- Drills and play: the tracker on each format, and on B and C shrunk to 1080p; about 50 automatically
  labelled frames per camera per format confirmed by hand (about an hour). Found, false sightings and
  centre distance per camera (`feature/ball-sweep-budget` adds the centre-distance metric).
- Delivered fps, dropped frames, file sizes and Pi temperature from the logs; GPU cost per format from
  the T4 measurements in `product_pipeline/LIVE_12MP_COSTING_2026_10_17.md`.

## Decision rule (fixed before the test)

1. The winner finds the ball most often with the fewest false sightings, per camera, during play.
2. If close, detection at the far placement spots breaks the tie.
3. It must hold its frame rate with under 1% of frames dropped and fit the ground's upload.
4. Still tied: a 30-fps format wins, because passes, shots and possession need the frames. C costs the
   least GPU time (about 0.43 times 1080p at 30 fps per match; B about 1.1 times), but 10 fps is a real
   cost of its own.
