# One-T4 AWS pilot (2026-10-30)

The first run of the pipeline on AWS. It processes the full QF-1 match (24.4 min, both halves) through
the production live path on one T4 (the account's whole GPU quota: 4 vCPUs). QF-1 is cut into the
Pi's 60-s segments and sent by the rig's own uplink, so it tests S3 events, the ingest, live slices,
the finish job, the worker image and the permissions, and produces the full-match outputs that the
identity labelling needs. Branch `release/aws-pilot` = #21 + #26 + #27 + #29 (692 tests pass).

Since 2026-10-31 the machines start themselves: see [Machines that start themselves](#machines-that-start-themselves-2026-10-31).
They pull a worker image built once per code version instead of building it at boot: see
[The worker image](#the-worker-image-built-once-per-code-version-2026-10-31).

| Step | Who | What | Cost |
|---|---|---|---|
| `1_setup.sh` | Aditya | Creates or updates the CloudFormation stack (bucket, queues, alarms, policies), the machines' role, code, models, `autostop.sh` and `user_data.sh` to S3, the ground profiles: `prokick`, the real rig (Marking-3 calibration, from the tracked registry entry), and `prokick-qf`, the QF-era replays (both settings include `"period_breaks_s": "auto"`: the finish finds half-time from the footage), and the `skillytics-compute` stack (the machines that start themselves); builds the worker image for this code (CodeBuild to ECR) and turns the scaler on | ~$0.40/month for the four alarms, ~$0.55/month for the images; ~$0.05-0.20 per image build; machines only with uploads |
| `2_launch.sh` | Aditya | Manual fallback: starts one g4dn.xlarge; it pulls the image (or builds it, ~15 min, if there is none for this code) and runs the ingest and one GPU worker (`2_launch.sh worker`: a second T4 for slices). The ingest machine is refused while the scaler is on | ~$0.58/hour on demand each; switches itself off once every slice of `MATCH` is done (or after 9 h) |
| `2_launch.sh finish` | Aditya | Manual fallback: starts the finish machine, an r7i.xlarge (4 vCPUs, 32 GiB, no GPU): one worker on the finish queue. Start it when the last slices are running; it needs ~3-4 min to pull the image (~15 to build it without one) | ~$0.27/hour on demand; switches itself off when the finish has succeeded (or failed for the last time) |
| `make_spool.py`, `3_upload.sh` | Claude | Cuts QF-1 into Pi segments (no re-encode, right camera 1 frame later as measured), uploads them with the uplink | S3 storage, cents |
| `status.sh` | anyone | The scaler, whether the image for the code last uploaded is built, both groups and their machines, the queues, then `MATCH`: ingest status, slices queued and done, the finish | — |
| `4_teardown.sh` | Aditya | Pauses the scaler, sets both groups to 0 and terminates every machine (the groups' and the hand-started ones) | charges stop |
| `profile_finish.py`, `compare_outputs.py` | Claude | Run a match's finish on the Mac with its memory recorded per stage; compare two output folders file by file | — |

**The real rig.** The Pi uploads under `prokick` by itself (`SKILLYTICS_GROUND_ID` in its `uplink.env`), at
1920x1080 and 30 fps (`deploy/ground/record_match.py`'s default). The scripts here default to the QF-era
replay ground, so name both for a real match: `GROUND_ID=prokick MATCH=<match id> bash deploy/aws/pilot/status.sh`
(and the same for a `2_launch.sh` fallback). The ingest refuses a match recorded more than 10% from 30 fps:
no slice is queued, and `status.sh` shows it FAILED with the reason once the manifest lands.

**The ball proposer (off by default).** `BALL_PROPOSER=prokick-qf bash deploy/aws/pilot/1_setup.sh` publishes the
named grounds (comma separated) with the proposer on: the broad ball searches look where a small motion model points
(`product_pipeline/BALL_PROPOSER_2026_11.md`). It needs `models/ball-proposer-v2.pt` (backed up with the other
weights, `models/README.md`). Running `1_setup.sh` again without it switches it off. Try it on the QF replays
and measure a whole match on a T4 before naming `prokick`.

Infrastructure steps are run by hand: the agent's permission rules do not let it create AWS
infrastructure. Expected: about 5-6 h of T4 time (QF-1 took 6.1 GPU-h on Modal with review videos,
which production now skips), about $3.50-4 on demand.

Pilot inputs live outside git in `output/aws_pilot/` (the QF-era calibration copied from PR #18, a
pilot-only ground entry, the spool).

## Results (2026-10-29/30 UTC)

| | |
|---|---|
| Upload of QF-1 (2.58 GB, 50 segments + manifest) from the Mac | 6.6 min, ~50 Mbit/s |
| Ingest | queued 15 slices (9 of 2.5 min, 6 tail) and joined the whole videos within a minute of the upload |
| A full slice on one T4 | 22-31 min (slice 1: ball 21.7, identity features 3.4, detection 2.6, app footage 2.6, fetch 0.1 min) |
| All 15 slices | 18:53 machine start -> 23:01 UTC, one T4 until 21:35 then two (quota raised to 8 vCPUs) |
| Finish job on a g4dn.xlarge | **failed**: out of memory (16 GB), both machines thrashed (33-39 GB of disk reads per 5 min) and stopped answering |
| Finish job on the MacBook (26 GB) | succeeded: peak memory footprint 15.6 GB (max RSS 5.5 GB), run_game 18 min; 679 global player ids, 224 player-metric rows |
| GPU machine time | 5.7 h + 3.4 h = 9.1 h, about $5.30 on demand (plus ~$0.20 disk and IPv4); ~3.1 h of it was the stuck finish and ~0.7 h the FFmpeg failures |

Found by this run:

1. **FFmpeg 4.4 in the GPU image** has no `-fps_mode`: every slice failed at its app-footage step after
   tracking. Fixed (`app_replay._passthrough`, #21 5531036) and hot-fixed into the running worker.
2. **The finish needs about 16 GB at peak** for a 24-min match, more than a g4dn.xlarge has once the OS,
   Docker and page cache take their share. It must run on a bigger-memory machine (a CPU instance with
   32 GB is enough: the finish barely uses the GPU) or use less memory, before the next run.
   Fixed both ways (2026-10-30, below): the finish now peaks at 6.4 GB for QF-1, with byte-identical
   outputs, and runs from its own queue on an r7i.xlarge.
3. **A stuck worker loses its job to another**: under memory pressure the worker's visibility
   heartbeat stopped, so a second machine took the same finish after 15 min and got stuck too.
   Fixed: a worker that cannot extend its message stops the job a minute before the message would
   become visible again (below).

The machines switched themselves off (auto-stop watcher) two minutes after the finish job's status
turned SUCCEEDED; their logs are in `s3://<bucket>/deploy/pilot-logs/` (since 2026-10-31 in a folder
per UTC date).

## Finish memory (2026-10-30)

Measured on the Mac (M-series, 24 GB) with `profile_finish.py`: QF-1's 15 slices and inputs copied
from S3, then exactly what `process_live_finish` runs between fetching them and uploading the
outputs (`merge_chunks`, then `run_game --reuse-detections-from`, here with the standard profile).
Memory is the process's physical footprint (what it keeps in RAM or the memory compressor: about
what Linux must keep resident), sampled every 0.2 s per stage. Reports and logs:
[evidence/benchmarks/finish-memory-2026-10-30/](../../../evidence/benchmarks/finish-memory-2026-10-30/).

| QF-1 (24.4 min, 43,969 frames) | `release/aws-pilot` | this change |
|---|---|---|
| Peak | **16.21 GB**, writing `global_tracks_timeline.json` | **6.42 GB**, smoothing the minimap's timeline |
| Joining the slices (`merge_chunks`) | 6.19 GB | 3.63 GB |
| Identity stage | 8.65 GB | 5.96 GB |
| Held when the outputs start being written | 9.33 GB | 5.49 GB |
| Writing the outputs | 16.21 GB | 5.49 GB (nothing added) |
| Time: join + run_game | 30 + 318 s | 27 + 316 s |

Where it went (held at the end of run_game, objects shared between variables counted once): the
identity features 2.37 GB, the global timeline 1.28 GB, each camera's detections 1.16 and 1.07 GB,
the field map 0.51 GB, four timelines derived from it that were no longer needed (render 0.45,
the metrics' track view 0.44, the bridged render 0.42, the debug view 0.39), the polished field map
0.38 GB and the ball 0.23 GB. On top of that, each output was written with `json.dumps(indent=2)`,
which builds every piece of the text in a list before joining them: four to five times the file's
size (writing the 1.4 GB global timeline took the process from 10.8 to 16.2 GB).

What changed, none of it changing a result:

- **Outputs are written as they are encoded** (`report_export._write_json`): the same encoder,
  so the same bytes, a megabyte at a time. The field positions file is written as it is derived
  from the global timeline, one frame at a time, instead of as a second copy of it.
- **The identity features stay memory-mapped** (`FeatureStore`): a saved store is already in frame
  order, and reordering it to the same order copied every vector into memory (2.37 GB). The
  identity stage reads about a third of them from the file now.
- **Four derived timelines are dropped once used** (`run_game.run_pipeline`): the debug view is
  only ever counted, so it is counted when made; the metrics' view, the bridged and the smoothed
  render timelines are freed after their last use instead of at the end of the run.

Checked on QF-1: of the 30 output files, 28 are byte-identical to `release/aws-pilot`'s; in
`run_manifest.json` and `post_game_report.json` only `created_at_utc`, the timings and the code's
location (the baseline ran from a copy of the branch, so its config path and git revision differ)
differ. The joined bundle (15 files, the identity `.npy` tables included) is byte-identical.

**A 60-min match:** the same finish on QF-1's first 4 and 8 slices (the last marked final) peaks at
2.43 GB (9.9 min of match) and 5.25 GB (19.7 min): about 0.28 GB per minute of match, close to
linear, so **about 16 GB** for 60 min (it would have been about 40 GB before), plus the page cache
for the memory-mapped features (they are 6-7 GB on disk for 60 min; those pages can be dropped),
Docker and the OS. Hence the r7i.xlarge (32 GiB, $0.273/hour on demand in ap-south-1) for the
finish: about twice what a 60-min finish needs. A g4dn.xlarge or r7i.large (16 GiB) would not be
enough for 60 min; a g4dn.2xlarge (32 GiB, $0.828/hour) would, but it takes all 8 of the account's
GPU vCPUs and its GPU would sit idle. The CPU machines' quota is separate (64 vCPUs). Run time on the
Mac grows slightly faster than the match (12.4-13.0 s of run_game per minute of match), so about
13 min of run_game for 60 min on the Mac; an r7i's slower cores will take longer. Not yet timed on
AWS. The earlier 18-min run_game on the Mac (Results above) ran short of memory: 5.3 min here.

**The separate finish queue.** The stack has `skillytics-finish-jobs` (visibility 900 s, 3 attempts,
then `skillytics-finish-jobs-dlq` with its own alarm). The ingest runs with `--finish-queue-url` and
records the queue in the match's `live/state.json`, so whichever finds every slice done (the last
slice's worker, or the ingest) sends the finish there. The finish job runs with the standard
profile: it runs no model, as the slices carry the identity features (match_chunks stores one for
every person box under ReID) and the ball tracks, so it needs no GPU. The GPU machines switch off
once the finish is queued; the finish machine once it has succeeded or failed for the last time.

**A worker that cannot extend its message** (the pilot's finish thrashing for memory) retries every
15 s and, a minute before the message would become visible again, stops its job: it records no
failure and does not delete the message, clears the job's work directory and logs `ABANDONED`.
SQS then hands the job to another worker, and the two never run it at once.

## Machines that start themselves (2026-10-31)

Nobody runs `2_launch.sh` for a match any more. The stack `skillytics-compute`
([template](../autoscale/compute.cloudformation.yaml), [scaler](../autoscale/scaler/scaler.py)) has two Auto
Scaling groups and a Lambda that starts their machines. Nothing in it names a match or a ground, so it
serves every ground that uploads to the bucket.

| Part | What it is |
|---|---|
| `skillytics-slice-workers` | g4dn.xlarge (one T4), on demand, 0 to `MAX_SLICE_WORKERS` (10). Boots `user_data.sh` in mode `slice`: one GPU `job_worker` on the jobs queue |
| `skillytics-match` | r7i.xlarge (32 GiB, no GPU), on demand, 0 or 1. Mode `match`: the ingest and a CPU `job_worker` on the finish queue. One at most, because the ingest must be the only writer of each match's state. It is up from the first upload, so the finish never waits for a machine to be launched and built (QF-2's finish waited ~30 min) |
| `skillytics-scaler` | Lambda, run every minute by the EventBridge rule of the same name. It reads the three queues and the GPU quota and raises each group's count. It never lowers one |
| `skillytics-gpu` (ECR) and `skillytics-gpu-image` (CodeBuild) | The worker image, built once per code version by `1_setup.sh`; every machine pulls it ([below](#the-worker-image-built-once-per-code-version-2026-10-31)) |

The scaler's whole rule:

```
cap            = min(MAX_SLICE_WORKERS, GPU quota vCPUs // 4)     # quota 8 -> 2 T4s, 48 -> 10 (MAX_SLICE_WORKERS)
slice workers  = min(cap, jobs waiting + jobs running + ceil(ingest events waiting / 5))
match machine  = 1 if any of the three queues has a message waiting or running
```

- **Ingest events waiting** are the uploads the ingest has not read. They pile up at about two a minute
  (one per camera per 60-s segment) while the match machine boots. So the T4s start with the first upload
  and get ready while the match machine does, not later when the first slices exist. About five events
  make a slice (2 cameras x ~2.5 one-minute segments in 4,440 frames), so they count as slices, rounded
  up: one event starts one T4, and a whole match uploaded at once (a replay, or a rig catching up after
  its connection came back) starts T4s for its slices. Counting one T4 per event started 10 T4s for a
  5-slice match on 2026-11-24 (about $2 instead of $1). While the ingest runs it reads each event within
  seconds.
- **The quota is read live** (Service Quotas, `L-DB2E81BA`): once the appeal raises it, more T4s start
  with no redeploy, up to 10. If it cannot be read, the scaler uses the group's maximum, and launches
  over the quota fail and are retried by the group (shown in `status.sh`).

**Machines leave by themselves.** Every machine is protected from scale-in, so a group never ends a busy
machine. Each one runs [`autostop.sh`](autostop.sh), which takes it out of its group with one fewer
wanted (`terminate-instance-in-auto-scaling-group --should-decrement-desired-capacity`), so nothing
replaces it:

| Machine | Leaves when |
|---|---|
| Slice worker | Its `job_worker --exit-when-idle-seconds 600` exits after 10 min with no slice. Docker restarts the container only on a failure, not on this clean exit |
| Match machine | All three queues read 0 waiting and 0 running for 15 checks in a row (one a minute). The slices still running count, so the match machine is there when the last slice queues the finish |
| Either | It has been up 9 h less 10 min. The `shutdown` at 9 h stays as the last resort |
| Either | Its boot fails (`user_data.sh` traps the error): it leaves at once with its boot log, so a broken boot cannot hold a T4 for 9 h |

Logs go to `s3://<bucket>/deploy/pilot-logs/<UTC date>/<host>-{worker,ingest,autostop,boot}`.
`1_setup.sh` suspends `AZRebalance` on both groups, so a group never ends a running machine to
balance zones. A stack update never changes a group's count (the template sets none) and never
replaces running machines.

### The worker image, built once per code version (2026-10-31)

Until now every machine built the Docker image at boot (`docker build`: pull
`pytorch:2.8.0-cuda12.8` from Docker Hub, apt, pip), about 15 min. With 10 T4s and results due 60 min
after the whistle, that took most of the 12-17 min to spare. Now `1_setup.sh` has CodeBuild build it
once per code version and push it to ECR, and the machines pull it:

| Piece | What it does |
|---|---|
| Tag | `code-` + the first 16 hex characters of the sha256 of `code.tar.gz`. `git archive` gives the same bytes for the same commit, and the tarball now holds only `product_pipeline` and `deploy/gpu` (what the image is built from), so edits elsewhere in `deploy/` keep the image |
| `1_setup.sh` step 6 | After the compute stack, before the scaler is turned on: skips if the tag is in ECR, else starts `skillytics-gpu-image` with that tag and waits (the build stops if the tarball in S3 is another one). A failed build is a warning: the machines then build at boot as before |
| The build (CodeBuild, build.general1.medium, privileged) | Unpacks `code.tar.gz` from S3. Docker Hub limits anonymous pulls per address, and CodeBuild shares its addresses with other accounts, so the first build copies the Dockerfile's base image into the repository (`skillytics-gpu:base-2.8.0-cuda12.8-cudnn9-runtime`; the Dockerfile's `ARG BASE_IMAGE` keeps Docker Hub as the default for local builds) and every build starts from that copy. `--cache-from latest` keeps the apt and pip layers, so a change of code rebuilds only its own layers. Pushes `code-<hash>` and `latest`. Log: `/aws/codebuild/skillytics-gpu-image` (14 days) |
| The boot (`user_data.sh`) | Hashes the `code.tar.gz` it downloaded and pulls `skillytics-gpu:<that tag>`. If there is no such image (or no repository, or no permission) it runs `docker build` as before. A machine never runs an image of other code than the code in S3. Hand-started machines (`2_launch.sh`) do the same |
| Repository `skillytics-gpu` | Keeps the 5 newest `code-` images and the base copy; emptied if the stack is deleted (images are rebuilt from the code). Not the older `skillytics-worker` and `skillytics-api` repositories (Feb 2026, no stack owns them), which this leaves alone |
| Permissions | The build's role (`skillytics-image-build`) reads `deploy/code.tar.gz` and pushes to `skillytics-gpu` only. An inline policy `skillytics-pull-image` on `skillytics-gpu-worker` lets the machines pull from it only |

**Expected boot** (the scaler raises a count -> the worker running): **~3-4 min**, down from ~15-17:
EC2 and the deep-learning AMI ~1-1.5 min, code and models seconds, the pull of ~5 GB (compressed)
from ECR in the same region ~2-3 min (the gp3 disk's 125 MB/s bounds unpacking). Not yet measured: every
machine now leaves its boot log, each step timed, in `deploy/pilot-logs/<UTC date>/<host>-boot.log`.

**Cost (ap-south-1, on demand, AWS price list 31 Oct 2026):**

| | |
|---|---|
| Image build, build.general1.medium at $0.01/min | first build (base copy and full build) ~15-20 min, ~$0.20; a change to the requirements ~10 min, ~$0.10; a change of code ~5 min, ~$0.05; no change, no build |
| ECR storage at $0.10/GB-month | ~5-6 GB of distinct layers (the base is 4.29 GB compressed; versions share layers): ~$0.55/month |
| Pulls from ECR to the machines | free (same region) |
| Saved per match | ~11-12 min of each machine: ~$0.11 per g4dn.xlarge ($0.579/h), ~$0.05 for the r7i.xlarge ($0.273/h); ~$1.20 a match on 10 T4s, ~$0.27 on 2 |

### Deploy (Aditya)

```bash
bash deploy/aws/pilot/1_setup.sh
```

Steps 1-4 are as before (step 3's tarball now holds `product_pipeline` and `deploy/gpu` only). Step 5
runs `cloudformation package` (zips the scaler to `s3://<bucket>/deploy/cfn/`) and deploys
`skillytics-compute` (~3 min, `CAPABILITY_NAMED_IAM`: the scaler's and the image build's roles, plus
inline policies `skillytics-leave-group` and `skillytics-pull-image` on `skillytics-gpu-worker`), then
suspends AZRebalance. Step 6 builds the worker image for this code and waits: ~15-20 min the first
time, ~5 after a change of code, nothing if the image is there. It then turns the scaler on and prints
the queue depths. Above 0 in a queue starts machines within a minute. On 31 Oct all three read 0.

Checked offline before the PR: `cfn-lint` (only the expected warning that `Code: scaler/` needs
`package`), `aws cloudformation validate-template` (read-only), the zones (g4dn.xlarge and r7i.xlarge
are in all three ap-south-1 zones, each with a default subnet), the quota (8 vCPUs) and the tests in
[test_cloud_autoscale.py](../../../product_pipeline/tests/test_cloud_autoscale.py). Nothing was
created on AWS.

### Test (Aditya; costs money, on demand)

1. **Free, the scaler alone:**

   ```bash
   aws lambda invoke --function-name skillytics-scaler --payload '{"dry_run": true}' --cli-binary-format raw-in-base64-out /dev/stdout
   ```

   It prints the queues, the quota (48.0 since November 2026), each group's count and target. With
   nothing queued it starts nothing.
2. **A short real match, about $1.00 (and ~$0.20 for the first image build in `1_setup.sh`):** cut 5 min of QF-2 (`ffmpeg -t 300 -c copy` on both videos),
   then run `make_spool.py ... --ground prokick-qf --match-id <new id>` and `3_upload.sh` with `MATCH=<new id>`
   (the scripts' default ground, `prokick-qf`: the QF-era calibration; never `GROUND_ID=prokick` here). Expected:
   within 1-2 min of the first segment, both groups want 1-2 machines (`status.sh`). ~3-4 min later the
   match machine's ingest queues the slices and the T4s take them (each boot log in
   `deploy/pilot-logs/` gives the measured boot). The last slice queues the finish,
   which runs on the already-built match machine. The T4s leave 10 min after their last slice; the
   match machine leaves 15 min after the finish. At the end both groups want 0 and `status.sh` lists
   no machine. Cost: 2 T4s for ~40 min at $0.579/hour and the r7i.xlarge for ~50 min at
   $0.273/hour, about $1.00.
3. **Switch off at any time:** `bash deploy/aws/pilot/4_teardown.sh` (pauses the scaler, ends every
   machine; the queued work stays). `1_setup.sh` turns the scaler back on. Deleting the
   `skillytics-compute` stack removes the automation and touches no data.

### Cost (ap-south-1, on demand)

| | |
|---|---|
| With no match | ~$0: 43,200 Lambda runs and ~130,000 queue reads a month are inside the free tiers; the scaler's error alarm is ~$0.10/month |
| Per match, compared with doing it by hand | The match machine runs from the first upload until 15 min after the finish, not only for the finish: about +$0.60 for a QF-2-sized match. Each T4 idles 10 min before it leaves: about +$0.10 per T4. QF-2's $2.66 would be about $3.40 |

### Limits

- **The image is built when `1_setup.sh` runs**, not when code changes otherwise. Code uploaded some
  other way (a new `code.tar.gz` without step 6) has no image, so machines build it at boot (~15 min)
  until `1_setup.sh` runs again.
- **A boot that keeps failing** (say, a package mirror down while machines build) leaves at once, but
  while slices wait the scaler starts another machine a minute later. Each attempt costs ~3-4 min of a
  machine with the image, ~15 without. The logs in
  `deploy/pilot-logs/` show it; `4_teardown.sh` stops it.
- **A whole-match job** (a ground published without `--processing live`) also goes to the jobs queue and
  runs on a T4. Only live grounds have been run in the cloud.
- **Manual machines alongside:** `2_launch.sh worker` and `finish` add machines to the same queues and
  watch `MATCH` as before. `2_launch.sh` (the ingest machine) refuses while the scaler is on (`FORCE=1`
  overrides), because two ingests would both write each match's state.
