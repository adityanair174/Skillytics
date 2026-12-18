# The ground rig: from the Pi's SD card to S3 while the match is played

Last updated 2026-11-27. Status: running on the Pro Kick Pi since 2026-11-27 (uplink heartbeat in
S3, a 2-minute 1080p30 test held 30.0 fps on both cameras); no real match uploaded from the Pi yet.
Start and stop from a phone: section 8.

The Pi records each camera as 60-second segments. A small service on the Pi (the **uplink**)
sends every segment to S3 as soon as it closes, so by the final whistle almost everything is
already in the cloud. When recording stops and the last segments are up, the uplink uploads a
manifest; S3 announces it, the cloud checks every segment, rebuilds each camera's MP4 and queues
the standard pipeline job.

```
Pi at the ground                                       AWS, ap-south-1
record_match.py ─► SD card: spool/<match>/cam0|cam1/seg_*.h264
                         │ uplink (systemd service; retries until it gets through)
                         ▼
                   S3 ingest/<ground>/<match>/cam0/seg_00000.h264 ...   (during the match)
                   S3 ingest/<ground>/<match>/manifest.json             (last: "match complete")
                         │ S3 event ─► SQS skillytics-ground-ingest
                         ▼
                   product-ground-ingest: check SHA-256s, join, tag MP4 at the measured fps,
                   sync the cameras ─► S3 matches/<ground>/<match>/video/cam0.mp4, cam1.mp4
                         │ SQS skillytics-pipeline-jobs
                         ▼
                   job_worker ─► run_game (GPU image) ─► S3 jobs/<ground>_<match>/outputs/
```

Why segments and not a live stream: a live stream (RTMP/SRT) drops or blurs frames when the
connection struggles, and loses whatever is sent while it is down. Segments are store-and-forward:
the SD card is the buffer, nothing is lost when the network drops, every byte is checked end to
end, and the cloud gets the same full-quality video the Pi recorded, about a minute behind live.

What the cloud rebuilds is the same file as before: joining the segments and tagging them with
`ffmpeg -fflags +genpts -r <fps> -c copy` gives a byte-identical MP4 to the one the recorder used
to make from a single .h264 file (checked on a real match, below). The frame rate now comes from
the sensor timestamps of the frames actually written, which also fixes a small error in the old
tag: it counted the 3-second warm-up frames as recorded frames.

## 1. Getting internet (and power) at the ground

**The catch:** the Pi's Wi-Fi does one job at a time. When it finds no known network it becomes
a hotspot, and a hotspot has no internet, so nothing uploads. Uploading during the match needs
an internet path the Pi can use while recording.

**Best, wherever the ground can provide it: an Ethernet cable that also carries power (PoE).**
Run it from a PoE+ switch or injector on the venue's broadband router to the pole:

- One cable brings internet and power. There is no battery to charge or go flat mid-match, and
  the Pi can stay on between matches, so uploads finish by themselves and the clock stays right.
- Uploads go over the cable, so the Pi's Wi-Fi stays free to run its hotspot for the operator's
  phone. The hotspot problem disappears.
- Fibre broadband is usually faster than mobile, and fibre plans often upload as fast as they
  download. Even the high-res settings in section 2 can keep up.

What it takes:

- **At the ground end:** a **PoE+** (802.3at, 30 W per port) switch or injector on the venue's
  router. Plain PoE (802.3af, about 13 W) leaves little headroom for a Pi 5 encoding two cameras.
- **At the Pi:** a Pi 5 PoE+ HAT, or a PoE+ splitter with a USB-C 5 V output. Pi 5 HATs are
  third-party for now, for example Waveshare's PoE HAT (G) or (H): 802.3af/at, 5 V 5 A out, and
  the (H) clears the official Active Cooler. The official Raspberry Pi PoE+ HAT fits the Pi 4 and
  3B+, not the Pi 5. Check the HAT clears your cooler and both camera cables.
- **The cable run:** outdoor-rated (UV-resistant) Cat6, at most 100 m from switch to Pi. Fit a
  surge protector where the cable comes down the pole (a 15 m pole is a lightning target) and use
  a weatherproof enclosure with a cable gland.
- **Software:** none. Raspberry Pi OS uses the cable by itself, and the uplink uses whichever
  connection reaches the internet. Do check that the Pi still starts its hotspot with the cable
  plugged in. If your fallback script tests for internet rather than for a known Wi-Fi network,
  it will not, and the operator then reaches the Pi over the venue's network instead.

If the ground's cable carries power but no internet, the Pi still needs one of these for the upload:

| Option | Good | Watch out for |
|---|---|---|
| **A. A pocket 4G/5G router (or a phone hotspot), saved as a known network on the Pi** | No change to the Pi. The operator's phone joins the same router to reach the Pi. | Switch the router on **before** the Pi boots, or the Pi falls back to its own hotspot. Keep the router near the pole (or on the mount) and powered. |
| **B. A USB 4G/5G modem on the Pi** | The Pi keeps its own hotspot for the operator. A modem up the pole gets a better signal than one at ground level. | Draws more from the battery. Needs ModemManager set up once. |
| **C. The venue's Wi-Fi** | Fast and cheap per GB. | Depends on the venue. The Pi's Wi-Fi is then busy, so it has no hotspot. |

Recommended: **Ethernet with PoE+ wherever the ground offers it**, pilot included. Cameras are
fixed per ground, so one cable install serves every match there. Otherwise use **A** with a 5G
router on an unlimited data plan. A 60-min match at today's 1080p settings is about 6.4 GB, which
rules out capped daily 4G plans.

On battery, also fit the Pi 5's **RTC battery**. Without it the clock is wrong after a power-off
until the Pi reaches the internet, and S3 refuses requests from a clock more than 15 minutes off.
The uplink says so in its log and keeps retrying until the clock is fixed. A PoE-powered Pi stays
on and keeps its clock set over the cable.

## 2. How fast the upload has to be

The uplink keeps up during the match only if the upload speed beats **both cameras' bitrate
added together** (plus about 5% overhead). If it is slower, the backlog grows during the match
and goes up after the final whistle:

    minutes after the whistle ≈ match minutes × (recording Mbit/s ÷ upload Mbit/s − 1)

Otherwise it is just the last segment: under a minute.

| Recording (two cameras) | Total | Per 60-min match | Upload 10 Mbit/s | 20 Mbit/s | 50 Mbit/s |
|---|---|---|---|---|---|
| 1080p30, as the Jan 2026 matches (7.1 Mbit/s each) | 14.2 Mbit/s | 6.4 GB | about +27 min | under 1 min | under 30 s |
| 12 MP at ~10 fps, as the June high-res test delivered (10 Mbit/s each) | 20 Mbit/s | 9.0 GB | about +62 min | no headroom | under 30 s |
| 12 MP at 15 fps at the 30 Mbit/s asked for | 60 Mbit/s | 27 GB | about +5 h | about +2 h | about +13 min |

For scale: Opensignal measured 5G upload speeds in India averaging about 19-23 Mbit/s (Airtel,
2025), and about 9 Mbit/s across all networks including 4G. So **1080p over decent 5G keeps up
with some headroom, and 4G does not**. On a wired line, check the plan's *upload* speed:
50 Mbit/s keeps up with the first two rows, and the 60 Mbit/s row needs about 65 Mbit/s or more.
Averages hide the ground you are at. The uplink logs the real speed of every segment
(`journalctl -u skillytics-uplink`), and that is the number to trust.

The high-res numbers hide a surprise. On the Pi 5, picamera2's `H264Encoder` is a software encoder
that budgets bits per frame as if the camera ran at 30 fps unless you pass `framerate=`. The June
recording asked for 30 Mbit/s and got 10 Mbit/s at its ~10 fps (30 × 10/30). Passing
`framerate=TARGET_FPS` would make it really 30 Mbit/s, three times as much to upload. Decide that
on purpose.

## 3. Set up the Pi (once)

From the repo on the Mac, copy this folder to the Pi:

```bash
rsync -av deploy/ground/ pi@raspberrypi.local:~/skillytics-ground/
```

Then on the Pi:

```bash
cd ~/skillytics-ground
python3 -m venv --system-site-packages venv   # sees the picamera2 that came with Raspberry Pi OS
venv/bin/pip install boto3
sudo mkdir -p /etc/skillytics
sudo cp uplink.env.example /etc/skillytics/uplink.env
sudo nano /etc/skillytics/uplink.env           # bucket and ground id from step 6
mkdir -p ~/.aws && nano ~/.aws/credentials && chmod 600 ~/.aws/credentials
sudo cp systemd/skillytics-uplink.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now skillytics-uplink
```

`~/.aws/credentials` holds the rig's upload-only key (step 6):

```
[skillytics-rig]
aws_access_key_id = ...
aws_secret_access_key = ...
```

The service starts at boot and runs whenever the Pi is on, at the lowest CPU and disk priority so
it never takes time from the encoders. It never deletes anything.

## 4. Record

**Either** use `record_match.py` (defaults to `1920x1080 @ 30 fps`, `10 Mbit/s` per camera to match
Pro Kick's Marking-3 calibration; pass `--floodlights` for 50 Hz night games):

```bash
cd ~/skillytics-ground && venv/bin/python record_match.py --ground prokick              # [r] start, [s] stop (daylight)
cd ~/skillytics-ground && venv/bin/python record_match.py --ground prokick --floodlights
cd ~/skillytics-ground && venv/bin/python record_match.py --ground prokick --session practice
```

**Or** change your own recorder in four places (keep the file in `~/skillytics-ground`, or put
that folder on `PYTHONPATH`):

```python
from skillytics_ground import spool
from skillytics_ground.segments import SegmentedOutput

# 1. On start, instead of building cam0_<time>.h264 paths:
match = spool.start_match(
    "/home/pi/skillytics/spool",
    ground_id="prokick",
    session_type="match",
    cameras={"cam0": {"target_fps": TARGET_FPS}, "cam1": {"target_fps": TARGET_FPS}},
)

# 2. Record through segmented outputs instead of FileOutput(path). Pass the encoder: it carries
#    the sensor clock that lets the cloud sync the two cameras exactly.
out0 = SegmentedOutput(match.camera_dir("cam0"), "cam0", 60, encoder=encoder0)
out1 = SegmentedOutput(match.camera_dir("cam1"), "cam1", 60, encoder=encoder1)
picam0.start_recording(encoder0, out0)
picam1.start_recording(encoder1, out1)

# 3. On stop, after both stop_recording() calls:
spool.finish_match(match)

# 4. Delete the ffmpeg MP4 conversion and the os.remove() of the .h264 files.
```

Keep the encoder's default keyframe every 30 frames (`iperiod`): segments can only start on a
keyframe. `session_type` is `match` or `practice`; it decides how the cloud runs the pipeline.

## 5. At the ground

- On a pocket router (option A): switch the router on, then the Pi. On Ethernet there is nothing
  to do.
- Check the uplink: `systemctl status skillytics-uplink`, or
  `set -a; . /etc/skillytics/uplink.env; set +a; ~/skillytics-ground/venv/bin/python -m skillytics_ground.uplink status`
  (what is uploaded, the backlog, the last measured speed, free space).
- From anywhere, the rig's heartbeat is at `s3://<bucket>/rigs/<ground>/status.json`
  (updated every minute while it is online; kept outside `ingest/`, whose every `.json` starts
  processing).
- **No internet at all?** Nothing is lost. The uplink sends everything the next time the Pi joins
  a known network (for example back home). Or copy `spool/<match>` off the card and build the
  videos on the Mac:
  `PYTHONPATH=product_pipeline/src .vision/bin/python -m product_pipeline.ground_ingest assemble <match folder> --out <dir>`
  (it prints the `right_offset_frames` to use with `run_game`).
- **Battery died mid-match?** After the Pi is back on:
  `python -m skillytics_ground.uplink finalize <match_id>` closes the cut-off segment and marks the
  match complete, so it uploads like any other.
- **Clearing the card** is by hand: `status` marks matches as announced; delete their folders once
  the cloud has processed them.

## 6. The cloud side (once)

1. Create the bucket, the two queues, the S3 events, the dead-letter alarms and the rig's
   upload-only user (review [aws/ground-uplink.cloudformation.yaml](aws/ground-uplink.cloudformation.yaml)
   first). `AlarmEmail` is optional: it gets an email when a job or event lands in a dead-letter
   queue (confirm the subscription AWS sends first). The two alarms cost about $0.10 a month each.

   ```bash
   aws cloudformation deploy --region ap-south-1 --stack-name skillytics-ground-uplink \
     --template-file deploy/ground/aws/ground-uplink.cloudformation.yaml \
     --parameter-overrides BucketName=skillytics-data-<account id>-aps1 GroundId=prokick AlarmEmail=<you@example.com> \
     --capabilities CAPABILITY_NAMED_IAM
   aws cloudformation describe-stacks --region ap-south-1 --stack-name skillytics-ground-uplink --query "Stacks[0].Outputs"
   ```

2. Make the rig's key; it goes into the Pi's `~/.aws/credentials`:

   ```bash
   aws iam create-access-key --user-name skillytics-rig-prokick
   ```

   It can only add files under `ingest/prokick/`, and its heartbeat `rigs/prokick/status.json`: no
   reading, listing or deleting, so a stolen Pi exposes no footage. Another ground = deploy the template again with a new `GroundId` and stack
   name (or add a user with the same policy).

3. Publish the ground's calibration from its registry entry. The repo stays the source of truth;
   S3 gets a copy with each file's SHA-256 and the commit it came from:

   ```bash
   PYTHONPATH=product_pipeline/src .vision/bin/python -m product_pipeline.ground_ingest publish-ground \
     product_pipeline/calibration/grounds/prokick.yaml --bucket <bucket> \
     --field-spec product_pipeline/calibration/field_37_25x27_75.yaml \
     --settings-json '{"compute_profile": "gpu", "identity_mode": "reid", "ball_weights": "/models/ball-rfdetr-base-phase2i.pth"}' \
     --processing live
   ```

   The calibration's own `undistort_mode` and `fisheye_balance` are added for you (Pro Kick's
   Marking-3 calibration is fisheye). Republish after every recalibration. `--processing live`
   tracks each match in slices on several GPUs while it is recorded
   ([../gpu/README.md](../gpu/README.md), "Live"); without it a match runs as one job once its
   manifest lands. Matches from the ground draw no review videos (the app draws its own
   overlays); add `"videos": "all"` to the settings to get them. `--pair-frames-by frame_times`
   pairs the cameras' frames by sensor time instead of one start offset for the whole match
   ([../../product_pipeline/CAMERA_DRIFT_2026_10.md](../../product_pipeline/CAMERA_DRIFT_2026_10.md));
   it stays off (`offset`) until the recording-format test picks a format.

4. Run the two workers on the cloud machine (the GPU image has ffmpeg; give the machine's role
   the `skillytics-cloud-worker` policy):

   ```bash
   product-ground-ingest run --queue-url <GroundIngestQueueUrl> --pipeline-queue-url <PipelineJobsQueueUrl>
   product-worker --queue-url <PipelineJobsQueueUrl> --region ap-south-1 --visibility-timeout-seconds 43200
   ```

   For a live ground, run one ingest consumer (it keeps each match's slice plan) and 8-10 GPU
   workers for a 60-min match (about 10 slices are in flight and more barely help;
   [../gpu/README.md](../gpu/README.md), "Live"), with `--visibility-timeout-seconds 900`. Give the
   ingest `--finish-queue-url <FinishJobsQueueUrl>` and serve that queue with one worker on a CPU
   machine with the memory (an r7i.xlarge, 32 GiB; the finish runs no model):

   ```bash
   product-ground-ingest run --queue-url <GroundIngestQueueUrl> --pipeline-queue-url <PipelineJobsQueueUrl> \
     --finish-queue-url <FinishJobsQueueUrl>
   product-worker --queue-url <FinishJobsQueueUrl> --region ap-south-1 --visibility-timeout-seconds 900
   ```

   The ingest joins a match's whole videos on threads of their own (`--join-workers`, default 2),
   so a join (minutes for a full match) does not hold up other grounds' segment events. Each join
   needs free disk for about two of a camera's recordings. Run one consumer per ingest queue: its
   threads share each match's state through in-process locks, which a second process would not see.

What the cloud does with a match:

- **Checks:** every segment's SHA-256 and size against the manifest. A mismatch fails the match
  with a reason in `matches/<ground>/<match>/ingest_status.json`, never a video with a hole.
- **Syncs:** the cameras from the Pi's sensor clock (`right_offset_frames`, the sign
  `associate_global` uses). Dropped frames are counted per camera in the status file. A ground
  published with `--pair-frames-by frame_times` also gets each frame's sensor time from the segment
  sidecars, in `matches/<ground>/<match>/video/frame_times.json`, and the job (or the live finish)
  runs `run_game --frame-times` with it. If any segment lacks encoder timestamps, or a camera's
  times do not count its video's frames or do not increase, the match is paired by the offset and
  the status says why.
- **Queues:** `practice` sessions run in one step. A `match` runs the identity-discovery pass
  (`skip_team_detection`), because a team-coloured run still needs a person to pick seeds (root
  README, "Running a match").
- **Live grounds:** every segment's sidecar event records the segment and queues the slices both
  cameras now cover; the manifest queues the rest as 40-s slices and joins the whole videos; the
  last slice to finish queues the finish. The plan is in `matches/<ground>/<match>/live/state.json`.
- **The finish** goes to `skillytics-finish-jobs` when the ingest has `--finish-queue-url` (the
  queue is recorded in `live/state.json`, so the last slice's worker sends it there too); it fails
  over to `skillytics-finish-jobs-dlq`, with its own alarm, after 3 attempts.
- **A slice that fails on every attempt** (3, the queue's `maxReceiveCount`) goes to
  `skillytics-pipeline-jobs-dlq`, and the finish, which waits for every slice, is never queued.
  The worker's `failed.json` reaches the ingest, which marks the slice failed in `state.json` and
  the match `"stalled": true` in `ingest_status.json`, with the slice, its attempts and the error
  (`failed_slices`). The dead-letter alarm fires too, also for a worker that died without writing
  anything. Fix the cause, then redrive the dead-letter queue (SQS console, "Start DLQ redrive"):
  the slice runs again, the stall clears and the finish is queued.
- **A finish whose send fails** (an SQS error as the last slice queues it) is retried: the try is
  marked failed in `live/finish_send/attempt_NN.json` and the slice job fails, so SQS hands it back;
  the slice is already done (`done.json`), so the retry only sends the finish. `live/finish_queued.json`
  is written once the send has gone through. A caller that finds a send in flight waits for it, and
  takes it over after 5 minutes (its machine stopped mid-send).
- **Does not repeat itself:** a manifest event delivered twice does not queue the match twice.
  Run a match again by hand with
  `product-ground-ingest dispatch s3://<bucket>/ingest/<ground>/<match>/manifest.json --pipeline-queue-url <q> --rerun`.

## 7. What is tested, and what is not yet

Tested on the Mac:

- `product_pipeline/tests/test_ground_upload.py` (27 tests). These cover segment splitting,
  sidecars and timestamps, the picamera2 output, and uploading during recording with the manifest
  last. They also cover a lost connection, missing and altered segments, `finalize`, S3 event
  parsing, the sync sign against `build_alignment_plan`, `publish-ground` with Pro Kick's real
  calibration, and checksum refusal. An end-to-end test runs a real H.264 stream from Pi-style
  segments through to a valid worker job, with byte-identical MP4s. Others check that the heartbeat
  stays out of `ingest/`, that a held join does not hold up another ground's segment, and that a
  manifest delivered twice is joined and queued once. Two more run a match in which one camera loses
  five frames through a ground that pairs frames by sensor time: the job gets `frame_times.json` and
  pairs the frames after the loss correctly, or, when a segment has no encoder timestamps, its
  sidecar is missing, its times repeat or the video is short, falls back to the offset with a warning.
- `product_pipeline/tests/test_ground_uplink_template.py` (3 tests) reads the template: which keys
  reach the ingest (not the heartbeat), which old copies expire (not segments, videos or ground
  profiles), and an alarm on every dead-letter queue.
- **Real footage:** both cameras of the 2026-01-19 18:59 Pro Kick match went through. That is
  2 × 27 min, 48,987 frames each. Each camera was cut into 28 segments of 60 s by `SegmentWriter`,
  then rebuilt by `ground_ingest`. The MP4s are byte-identical to the old recorder's remux
  (cam0 MD5 43be17a2…, cam1 497bb66e…). The measured rate was 30.000 fps and the offset 0.
  Rebuilding both cameras took 9 s on the MacBook.
- The full product-pipeline suite: 671 passed (2026-10-24).

Not yet tested:

- **On the Pi with the cameras.** That covers picamera2 calling the output, the encoder's real
  keyframes and timestamps, and CPU and SD card load with the uplink running. **First thing to
  do:** record 2-3 minutes at home on Wi-Fi with the uplink running, then run
  `uplink status` and look at the segments in S3.
- **Against real S3/SQS.** The template has not been deployed. Its references were checked
  offline, not by AWS.
- **Upload speed at the ground.**

Live processing (`--processing live`) is tested on the Mac the same way, end to end with real
H.264 segments (`product_pipeline/tests/test_live_slices.py`), and not yet against real S3 and
SQS. Without it the cloud runs a match as one job on one GPU (about 9-10 h for 60 min).

## 8. Start and stop from a phone (record.skillytics.pro)

The ground owner and the team captains start and stop recordings from a web page on their phone,
from anywhere, with the same email sign-in as the player app. Nobody needs the Pi's Wi-Fi or a
terminal.

```
phone ──► https://record.skillytics.pro ──► Cloudflare Access (email + one-time PIN; only the
                                            emails on the policy: the owner and the captains)
          ──► Cloudflare tunnel (cloudflared on the Pi) ──► 127.0.0.1:8090 skillytics-recorder
          ──► record_match.py start_recording() / stop_recording() ──► spool ──► uplink ──► S3
```

- **The page:** one big Start or Stop button, a Floodlights switch (on by default from 17:00 to
  07:00 on the phone's clock), the running time, both cameras' frame rate, upload progress, free
  space, and who started and stopped what. Stop asks for a second tap.
- **Same recorder:** the service calls `record_match.py`'s own functions, so a match started from
  the page records and uploads exactly like one started from the keyboard. The page and the
  command line can't record at the same time: the second one finds the cameras busy and says so.
- **Two locks:** Cloudflare Access lets in only the emails on the application's policy. The Pi then
  checks Access's signed token on every request itself: signature against the team's keys,
  issuer, audience, expiry and an email, like `player-app/edge/access.ts`. A request that skipped
  Access is refused even if the tunnel or the policy is set up wrong. The server listens on
  127.0.0.1 only, and buttons work only from the page itself (a custom header that other sites
  can't send).
- **A forgotten Stop:** a recording ends by itself after 120 minutes (`SKILLYTICS_MAX_RECORDING_MIN`
  in `recorder.env`; 0 = no limit). The page shows the stop time and warns 10 minutes before. The
  activity log says the time limit stopped it. Without the limit it would record until the disk
  fills (about 20 hours), upload all of it and come back as one very long match.
- **Spare balls:** the page reminds whoever starts to move spare balls away from the pitch and the
  touchlines. A still ball by the pitch can hold the ball tracker for most of a match (QF-2's right
  camera, Nov 2026).
- **Cut off by a power cut:** the page lists the recording and offers **Finish it**
  (`uplink finalize`), which closes it so it uploads.
- **No internet at the ground:** the page can't be reached. Record as before through the Pi's own
  hotspot (`record_match.py`, section 4); the uplink sends it when the Pi is next online.
- **Restarting `skillytics-recorder` stops a recording in progress** (cleanly: the last segment
  is closed and the match is marked complete). Don't restart it during a match.
- **Who did what** is in `<spool>/.control_activity.jsonl` and the journal
  (`journalctl -u skillytics-recorder`).

### Set it up (once per ground)

1. **The page's address and who may use it (Cloudflare dashboard, Zero Trust).**
   - *Networks → Tunnels → Create a tunnel → Cloudflared*, name it after the ground (e.g.
     `prokick-pi`). Copy the token from the install command it shows (the long string after
     `service install`). It is a secret: it goes only onto the Pi (step 3).
   - In that tunnel, add a public hostname: subdomain `record`, domain `skillytics.pro`, service
     `HTTP`, URL `localhost:8090`.
   - *Access → Applications → Add an application → Self-hosted*: name `Skillytics camera`,
     domain `record.skillytics.pro`, login with **One-time PIN** (as the player app). Add a policy
     *Allow*, *Include → Emails*: the ground owner and the team captains. Each new captain is added
     here.
   - Copy the application's **AUD tag** (its overview page). It is not secret.
2. **The Pi's settings.** Copy `recorder.env.example` to `/etc/skillytics/recorder.env` and put the
   AUD tag in `SKILLYTICS_CONTROL_AUD`. The team domain is the player app's
   (`nameless-brook-47cf.cloudflareaccess.com`). Then install the service:

   ```bash
   sudo cp systemd/skillytics-recorder.service /etc/systemd/system/
   sudo systemctl daemon-reload && sudo systemctl enable --now skillytics-recorder
   ```

3. **The tunnel on the Pi.** Install `cloudflared` from Cloudflare's package repository (the
   tunnel's install page shows the commands for Debian arm64), then register it with the token:
   `sudo cloudflared service install <token>`. It starts at boot and keeps the tunnel open
   whenever the Pi has internet. It needs no open ports or port forwarding.
4. **Check:** `https://record.skillytics.pro` asks for an email, an email on the policy gets the
   page, and any other email is refused.

### Test it on the Pi without the tunnel

Run a second copy on another port that records to a test folder (the uplink never looks there)
and needs no sign-in, then forward the port to a laptop:

```bash
cd ~/skillytics-ground && set -a && . /etc/skillytics/uplink.env && set +a && venv/bin/python -m skillytics_ground.control serve --no-auth --port 8091 --spool ~/skillytics/test-spool
```

```bash
ssh -N -L 8091:127.0.0.1:8091 pi@pi.local
```

and open `http://localhost:8091`. Never put `--no-auth` behind the tunnel.

### What is tested

- `product_pipeline/tests/test_ground_control.py` (63 tests). The sign-in check runs against a real
  2048-bit RSA key made in the test: valid tokens, and tokens with the wrong audience, issuer,
  key, claims, algorithm or expiry, plus key rotation and no internet. The tests also cover start
  and stop with who did what, a failed start or stop, frame-rate and dark-picture warnings, upload
  progress, uplink health, the time limit, finishing a cut-off recording, a restart, the page's settings reaching
  `record_match.py`, and the HTTP API's refusals.
- **On the Pro Kick Pi (2026-11-27), with `--no-auth`, the test folder, and the page driven from a
  browser:** Start recorded 26.4 s through the real cameras at 30.0 fps on both, 792/793 frames
  written. The floodlights switch set the 10 ms shutter (gain 7.5 indoors, so no dark warning),
  and Stop closed the match with `match_complete.json`. Nothing reached the real spool or S3.
- **Through the tunnel and Access (2026-11-27 20:43, test folder):** a phone signed in with a
  one-time PIN, then started and stopped a 41.6 s recording (floodlights, 30.0 fps on both
  cameras, 1249/1250 and 1250/1250 frames written). The journal logged the signed-in email for
  both. Behind the tunnel, the Pi refused a request with no sign-in (401), a forged token (403) and
  a bare `Cf-Access-Authenticated-User-Email` header (401); from the internet the address
  redirects to the Access login.
- **Not yet tested:** a real match recorded from the page and uploaded (the 5-minute game).

## 9. Night games: record the dusk bridge (once per ground, one evening)

The cloud checks every game's camera pose against an empty-pitch reference frame before it trusts
the calibration (`product_pipeline/calibration/GROUND_REGISTRY_AND_DRIFT_GATE.md`). A daylight
frame cannot check a floodlit game: on Pro Kick footage from 2 Jan 2026 not one night window
matched it, so every night game would have all its numbers withheld. A floodlit reference frame
works, but it has to be tied to the daylight calibration, and the two frames cannot be matched to
each other directly. The bridge does that: a short clip every 5 minutes from daylight into full
floodlight, with nobody touching the cameras or the pole.

`skillytics_ground/bridge.py` records the clips into a **test** spool. The uplink never sees it,
so nothing is uploaded, processed or published to the app. It refuses the uplink's spool.

1. Pick an evening with the floodlights on. Start about **30 minutes before sunset**. Keep the
   pitch as empty as you can; people walking through one clip is fine (that clip is skipped).
2. On the Pi (over SSH), stop the phone page's service so nobody starts a match meanwhile:

   ```bash
   sudo systemctl stop skillytics-recorder
   cd ~/skillytics-ground && venv/bin/python -m skillytics_ground.bridge --ground prokick --spool ~/skillytics/bridge-spool
   sudo systemctl start skillytics-recorder
   ```

   It records 25 s every 5 minutes, 18 times (90 minutes), with the floodlights shutter cap. Each
   line shows the exposure and gain, which rise as it gets dark. Stop with Ctrl-C once the lights
   have been fully on, with the sky dark, for two clips. The last clip becomes the night reference.
3. Copy the folder to the Mac, then build the reference there:

   ```bash
   rsync -av pi@pi.local:~/skillytics/bridge-spool/ ~/bridge-prokick/
   ```

   ```bash
   PYTHONPATH=product_pipeline/src python -m product_pipeline.calibration_night_reference --ground product_pipeline/calibration/grounds/prokick.yaml --clips ~/bridge-prokick/2* --output-dir output/night_reference_prokick
   ```

4. Look at `floodlights_cam{0,1}_grid_overlay.jpg`: the green grid is the validated calibration
   carried onto the floodlit frame and must sit on the painted lines. Then follow the comment at the
   top of `extra_reference.yaml` to add the night reference to `grounds/prokick.yaml`.

Repeat the bridge if a camera is re-mounted or re-aimed, or if the floodlights change.
