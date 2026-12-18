---
title: Infra Change Log
page_type: log
status: canonical
updated: 2026-12-18
summary: Append-only log of major backend, storage, queue, worker, deployment, and operational changes.
source_paths:
  - product_pipeline/PRODUCT_DECISIONS.md
  - product_pipeline/src/product_pipeline/api_service.py
  - product_pipeline/src/product_pipeline/job_worker.py
  - product_pipeline/README.md
artifact_paths:

---

# Infra Change Log

## What This Page Answers

This page answers what major infrastructure and operational truths changed, when they changed, and where the evidence lives.

## [2026-12-18] ball-v3-on-pilot | Both pilot grounds are published with ball tracker V3; the finish never gets it

- change_type: `infra`
- summary: `1_setup.sh` adds `"ball_tracker": "v3"` and `"ball_proposer": "/models/ball-proposer-v2.pt"` to the profile of each ground named in `BALL_TRACKER_V3`. The default is `$RIG_GROUND_ID,prokick-qf`: `prokick` (the real rig) and `prokick-qf` (the QF replays).
  - The script refuses a ground named in both `BALL_TRACKER_V3` and `BALL_PROPOSER`, and refuses when the proposer weights are missing from `$MODELS`.
  - `job_worker` maps `ball_tracker` to `run_game --ball-tracker`. `live_slices.BALL_PASS_SETTINGS` keeps it out of the finish job and tag refinishes.
  - Takes effect when `1_setup.sh` is re-run from main after the merge (new code hash, new worker image).
  - Back to V2: `BALL_TRACKER_V3=none bash deploy/aws/pilot/1_setup.sh`.
  - Not yet run on AWS. V3's slice time there is unmeasured; on Colab its ball passes took x1.76 V2's AWS time (not like for like).
- affected_areas: [[wiki/core/api-and-worker-flow]]
- decision_refs: [[wiki/audit/decisions/ADR-0012-ball-tracker-v3-on-the-pilot-grounds]]
- evidence: [1_setup.sh](../../deploy/aws/pilot/1_setup.sh), [WHOLE_MATCH_CHECK.md](../../evidence/benchmarks/ball-v3-2026-12/WHOLE_MATCH_CHECK.md), [tests](../../product_pipeline/tests/test_ball_stuck_retry.py)

## [2026-12-12] stuck-retry-on-pilot | The stuck-camera ball retry is on by default for both pilot grounds

- change_type: `infra`
- summary: `1_setup.sh`'s `BALL_STUCK_RETRY` default changes from `none` to `$RIG_GROUND_ID,prokick-qf`, so a plain re-run publishes `prokick` (the real rig) and `prokick-qf` (the QF replays) with `"ball_stuck_retry": "on"` for their slices; the finish still never gets it. Switched on because the whole-match check passed all four pre-set rules on QF-2 (12/12 stuck slices kept the retry, 0 failed, the report's stuck-camera check cleared, right-camera kept ball frames x2.95). Cost: a slice with a stuck camera takes about 9 more T4-minutes (2-5 for a 40-s tail slice, about $1 for QF-2); slices without one cost nothing extra. Takes effect when `1_setup.sh` is re-run from main. Off again with `BALL_STUCK_RETRY=none bash deploy/aws/pilot/1_setup.sh`. Not yet run on AWS.
- affected_areas: [[wiki/core/api-and-worker-flow]]
- decision_refs: none
- evidence: [BALL_STUCK_RETRY_2026_12.md](../../product_pipeline/BALL_STUCK_RETRY_2026_12.md), [whole match](../../evidence/benchmarks/stuck-retry-qf2-whole-match-2026-12-12/summary.json), [1_setup.sh](../../deploy/aws/pilot/1_setup.sh)

## [2026-12-12] stuck-retry-setting | A ground can switch on the stuck-camera ball retry for its slices; the finish never gets it

- change_type: `infra`
- summary: `1_setup.sh` adds `"ball_stuck_retry": "on"` to the profile of each ground named in `BALL_STUCK_RETRY` (comma separated; default `none`, so a plain re-run publishes every ground with the retry off, as before). `job_worker` maps the setting to `run_game --ball-stuck-retry`, and `live_slices.BALL_PASS_SETTINGS` keeps it out of the finish job (and so out of tag refinishes, which copy the finish job). A slice with the retry on can take about 10 more T4-minutes per stuck camera (4 for a 40-s tail slice); the worker already extends its queue message while a slice runs, so a longer slice is not handed to a second machine. Takes effect when `1_setup.sh` republishes the profiles and rebuilds the image. Checked offline: tests. Not run on AWS.
- affected_areas: [[wiki/core/api-and-worker-flow]]
- decision_refs: none
- evidence: [BALL_STUCK_RETRY_2026_12.md](../../product_pipeline/BALL_STUCK_RETRY_2026_12.md), [1_setup.sh](../../deploy/aws/pilot/1_setup.sh), [tests](../../product_pipeline/tests/test_ball_stuck_retry.py)

## [2026-11-24] scaler-upload-events | The scaler starts T4s for the slices in waiting uploads, not one per upload

- change_type: `infra`
- summary: `skillytics-scaler` counted each upload event the ingest had not read as one slice worker. A whole recorded match uploaded at once (the 5-minute QF-2 proposer test, 11 events in 90 s, 5 slices) started 10 T4s; five booted, found nothing and idled 10 min, about $2 for a $1 test. A rig that loses its connection and catches up would do the same. Now `slice workers = min(cap, jobs waiting + running + ceil(ingest events / 5))`: about five events make a 4,440-frame slice (2 cameras x ~2.5 one-minute segments). One event still starts one T4 as the first upload lands, so a live match starts as before. Takes effect when `1_setup.sh` redeploys the `skillytics-compute` stack. Checked offline: tests. Not run on AWS.
- affected_areas: [[wiki/core/api-and-worker-flow]]
- decision_refs: none
- evidence: [scaler](../../deploy/aws/autoscale/scaler/scaler.py), [pilot README](../../deploy/aws/pilot/README.md), [tests](../../product_pipeline/tests/test_cloud_autoscale.py)

## [2026-11-24] ball-proposer-worker | The worker passes a ground's ball proposer to run_game; the finish drops it

- change_type: `infra`
- summary: `job_worker` maps a job's `ball_proposer` setting to `run_game --ball-proposer` (next to `ball_config`), so a ground published with `BALL_PROPOSER=<ground>` (`1_setup.sh`) runs its live slices with the proposer: the image holds the config in `/app/configs`, and every machine copies `s3://<bucket>/deploy/models/` (now with `ball-proposer-v2.pt` when `models/` has it) to `/models`. The live finish drops `ball_config` and `ball_proposer` with `ball_weights`, as it runs no ball model. No ground has it on; nothing changes until one is named. Checked offline: tests, and a real QF-1 clip on the Mac (off: identical to main; on: about half the CPU time, same detections). Not run on AWS.
- affected_areas: [[wiki/core/api-and-worker-flow]]
- decision_refs: none
- evidence: [job_worker.py](../../product_pipeline/src/product_pipeline/job_worker.py), [live_slices.py](../../product_pipeline/src/product_pipeline/gpu/live_slices.py), [setup](../../deploy/aws/pilot/1_setup.sh), [tests](../../product_pipeline/tests/test_cloud_autoscale.py)

## [2026-10-31] worker-image-ecr | The worker image is built once per code version; machines pull it instead of building at boot

- change_type: `infra`
- summary: Every cloud machine used to run `docker build` at boot (~15 min: the pytorch 2.8 CUDA base from Docker Hub, apt, pip), which on 10 T4s took most of the 12-17 min spare in the 60-min target. The `skillytics-compute` stack now also holds (1) an ECR repository `skillytics-gpu` (mutable tags, keeps the 5 newest `code-` images and the base copy, emptied on stack delete; the older `skillytics-worker` and `skillytics-api` repositories, from Feb 2026 and owned by no stack, are left alone); (2) a CodeBuild project `skillytics-gpu-image` (build.general1.medium, privileged, no source, inline buildspec, one build at a time, 60-min timeout, log group 14 days) with its own role `skillytics-image-build`, which may read `deploy/code.tar.gz` and push to that repository only; (3) an inline policy `skillytics-pull-image` on `skillytics-gpu-worker` to pull from it only. The tag is `code-` + the first 16 hex of the sha256 of `code.tar.gz` (byte-stable for a commit), which `1_setup.sh` now builds from `product_pipeline` and `deploy/gpu` only. `1_setup.sh` step 6, after the stack and before the scaler is turned on, skips if the tag exists, else starts the build with that tag (the build stops if S3 holds another tarball) and waits; a failure is a warning. The build copies the Dockerfile's base into the repository once (Docker Hub limits anonymous pulls per address and CodeBuild shares addresses) and builds from that copy with `--cache-from latest`; the Dockerfile's base is now `ARG BASE_IMAGE` with the same default. `user_data.sh` hashes the tarball it downloaded and pulls that tag, else builds as before, so a machine never runs other code than the code in S3 and a missing image only slows the boot; a failed fallback build is still a failed boot. The boot log is now timed per step and every machine leaves it in `deploy/pilot-logs/`; `status.sh` says whether the image for the code last uploaded exists. Expected boot ~3-4 min instead of ~15-17, not yet measured. Cost (ap-south-1, on demand): $0.01/build-minute, ~$0.20 first build, ~$0.05 per code change; ECR ~$0.55/month; saves ~$0.11 per g4dn.xlarge boot (~$1.20 a match on 10 T4s). Checked offline: tests, cfn-lint, shellcheck, `validate-template` (read-only). Not deployed and not run on AWS.
- affected_areas: [[wiki/core/api-and-worker-flow]]
- decision_refs: [[wiki/audit/decisions/ADR-0002-thin-s3-api-sqs-worker-backend]]
- evidence: [compute template](../../deploy/aws/autoscale/compute.cloudformation.yaml), [boot script](../../deploy/aws/pilot/user_data.sh), [setup](../../deploy/aws/pilot/1_setup.sh), [Dockerfile](../../deploy/gpu/Dockerfile), [pilot README](../../deploy/aws/pilot/README.md), [tests](../../product_pipeline/tests/test_cloud_autoscale.py)

## [2026-10-31] cloud-autoscale | Machines start themselves for any match: two Auto Scaling groups and a scaler

- change_type: `infra`
- summary: Track B of the Pro Kick pilot plan: nobody runs `2_launch.sh` for a match. A new stack, `skillytics-compute`, sits beside `skillytics-ground` and changes nothing in it. (1) Two Auto Scaling groups, on demand only. `skillytics-slice-workers` runs g4dn.xlarge, 0 to `MaxSliceWorkers` (10), booting `user_data.sh` in mode `slice` (a GPU `job_worker` on the jobs queue). `skillytics-match` runs one r7i.xlarge at most, booting mode `match` (the ingest and a CPU `job_worker` on the finish queue); one at most keeps the ingest the single writer of each match's state, and it is up from the first upload, so the finish never waits for a launch. Launch templates fetch `deploy/user_data.sh` from S3, which `1_setup.sh` now uploads; they set no desired count, have no update policy and protect every machine from scale-in. `1_setup.sh` suspends AZRebalance on both groups. (2) `skillytics-scaler`, a Lambda run every minute by an EventBridge rule. Slice workers = min(the group's max, GPU quota vCPUs // 4, slices waiting + running + ingest events waiting); match machine = 1 if any queue has a message waiting or running. It reads the quota live (`L-DB2E81BA`, 8 vCPUs today = 2 T4s), so a raised quota needs no redeploy. It only raises counts. Its role may read `skillytics-*` queue attributes, describe groups, read the quota and set the count of the two groups only. An alarm on its errors posts to `skillytics-dead-letters`. (3) Machines leave by themselves through `autostop.sh`, with `terminate-instance-in-auto-scaling-group --should-decrement-desired-capacity`, which an inline policy `skillytics-leave-group` on `skillytics-gpu-worker` allows for the two groups only; shutdown is the fallback. A slice worker leaves when `job_worker --exit-when-idle-seconds 600` (new, default off) has exited after 10 min without a message, its container restarting only on failure. The match machine leaves after all three queues read 0 waiting and 0 running for 15 checks in a row. Either leaves after 9 h less 10 min, or at once if its boot fails, with the boot log. Manual modes are unchanged, except that logs now go to `deploy/pilot-logs/<UTC date>/`. (4) Scripts: `1_setup.sh` packages and deploys the stack and turns the scaler on; `4_teardown.sh` pauses it (disables the rule), sets both groups to 0 and terminates their machines; `status.sh` shows the scaler, groups, last scaling activity and queue depths; `2_launch.sh` refuses the ingest machine while the scaler is on (`FORCE=1`). Standing cost about $0; per match about +$0.60 for the r7i running the whole match, and +$0.10 per T4 for its idle 10 min. Machines still build the image at boot (~15 min); building it once is a follow-up. Checked offline: tests, cfn-lint, `validate-template` (read-only), zones and default subnets, quota. Not deployed and not run on AWS.
- affected_areas: [[wiki/core/api-and-worker-flow]]
- decision_refs: [[wiki/audit/decisions/ADR-0002-thin-s3-api-sqs-worker-backend]]
- evidence: [compute template](../../deploy/aws/autoscale/compute.cloudformation.yaml), [scaler](../../deploy/aws/autoscale/scaler/scaler.py), [boot script](../../deploy/aws/pilot/user_data.sh), [autostop](../../deploy/aws/pilot/autostop.sh), [worker](../../product_pipeline/src/product_pipeline/job_worker.py), [pilot README](../../deploy/aws/pilot/README.md), [tests](../../product_pipeline/tests/test_cloud_autoscale.py)

## [2026-10-30] auto-team-seeds | A ground can turn on automatic team identification for its match jobs

- change_type: `infra`
- summary: A ground profile's settings can hold `"team_seeds": "auto"`. The ingest then no longer adds `skip_team_detection` to that ground's match jobs (other match grounds keep skipping it, since nobody picks seed players there), and `job_worker` passes the setting to `run_game --team-seeds auto`, which splits the two kits without a seed file (product log, auto-team-seeds). The pilot's `prokick-qf` profile sets it in `1_setup.sh`, next to `"period_breaks_s": "auto"`; it reaches the cloud once `1_setup.sh` is run again. The job message schema is unchanged and no permissions change. Checked offline with tests; not run on AWS.
- affected_areas: [[wiki/core/api-and-worker-flow]]
- decision_refs: none
- evidence: [ingest](../../product_pipeline/src/product_pipeline/ground_ingest.py), [worker](../../product_pipeline/src/product_pipeline/job_worker.py), [pilot setup](../../deploy/aws/pilot/1_setup.sh), [tests](../../product_pipeline/tests/test_team_detection.py)
## [2026-10-31] finish-corrected-pose | The live finish projects with the corrected pose when a moved camera qualifies; its status says which

- change_type: `infra`
- summary: Cloud jobs inherit the corrected-pose projection from `run_game` (product log, corrected-pose-apply): the whole-match job and the live finish both project with the gate's corrected game calibration when a moved camera qualifies under `corrected_pose_inheritance/1.0.0`. Nothing changes in the slices, the queues, the worker image or the inputs. Slices still project the ball with the given calibration (the game pose is the medoid over the whole match, known only at the end), and the finish needs nothing from them for the projection, because its `run_game` re-projects every ball detection from the saved pixel point (`projection_input_px`) with its own homography and projects players from detections; the only slice-time residue is the 3 m pitch mask built from the given pose (QF-2 `cam1`, corrected 0.57 m: 0.43% of right-camera ball frames in the strip where the masks differ, all at least 2.71 m off the pitch and already dropped by fusion's 0.75 m clamp limit). Giving slices the pose instead was rejected: it breaks "one pose per game", adds a slice input and a gate per slice. The finish's `job_status.json` gains `detail.calibration_projection` (`given` or `corrected`) next to `calibration_pose_check`. No extra cost: the gate already ran in the finish; applying its calibration is one more solve. Not deployed; no AWS resource changed.
- affected_areas: [[wiki/core/canonical-two-camera-pipeline]], [[wiki/core/calibration]]
- decision_refs: [[wiki/audit/decisions/ADR-0008-per-game-pose-check-and-corrected-pose-inheritance]]
- evidence: [live_slices.py](../../product_pipeline/src/product_pipeline/gpu/live_slices.py), [test_live_slices.py](../../product_pipeline/tests/test_live_slices.py), [gate doc](../../product_pipeline/calibration/GROUND_REGISTRY_AND_DRIFT_GATE.md)

## [2026-10-31] worker-image-calibration-paths | Calibration evidence and ground entries resolve in the worker image; the live finish runs the per-run pose check

- change_type: `infra`
- summary: The worker image (`deploy/gpu/Dockerfile`, built from `product_pipeline/`) puts the code at `/app/src`, so the repo root the code computes (`parents[3]`) is `/` there, and every path a calibration cites as `product_pipeline/calibration/...` pointed at `/product_pipeline/...`, which does not exist. The held-out evidence images therefore never decoded in the cloud: rebuilt in that layout from main, `calibration_qf_era_heldout.yaml` reads `in_sample_only` with `visual_evidence_not_a_readable_image`, so no cloud run could read `held_out_validated` (the pilot ground switched in PR #42 included). `calibration_evidence.resolve_repo_path` now falls back to the image's own copy of `product_pipeline/` (only for the default root), used by the evidence check and the drift gate, so evidence images, ground entries (`calibration/grounds/`) and reference frames resolve; in the same rebuilt layout the Marking-3 calibration binds to `app/calibration/grounds/prokick.yaml`, passes its pose check on the Marking-3 clip and reads `held_out_validated`. No Dockerfile change. Every cloud job (the whole-match job and the live finish) runs `run_game`, which now runs the per-run pose check (product log, per-run-pose-check); a live finish's `job_status.json` shows its status (`calibration_pose_check`) and time (`timings_s.of_which_pose_check`). It adds to the finish only the gate's own time: 35 s on QF-1 (24.4 min) on the Mac, about 10% of its `run_game`; estimated 1-2 min on the r7i.xlarge finish machine for a 24-min match and 2.5-5 min for 60 min (not measured on AWS). Not deployed; no AWS resource changed.
- affected_areas: [[wiki/core/api-and-worker-flow]]
- decision_refs: [[wiki/audit/decisions/ADR-0008-per-game-pose-check-and-corrected-pose-inheritance]]
- evidence: [evidence paths](../../product_pipeline/src/product_pipeline/calibration_evidence.py), [pose check](../../product_pipeline/src/product_pipeline/calibration_pose_check.py), [live finish](../../product_pipeline/src/product_pipeline/gpu/live_slices.py), [tests](../../product_pipeline/tests/test_calibration_pose_check.py), [gate doc](../../product_pipeline/calibration/GROUND_REGISTRY_AND_DRIFT_GATE.md)

## [2026-10-30] finish-queue | Live finishes get their own queue and a CPU machine; a worker that cannot extend its message gives the job up

- change_type: `infra`
- summary: Found by the first AWS run (QF-1): the finish ran out of memory on the T4 machine, its worker stopped extending the message, and a second machine started the same finish 15 min later. (1) The template adds `skillytics-finish-jobs` (visibility 900 s, 3 attempts) with `skillytics-finish-jobs-dlq` and its alarm, and lets the worker policy receive from and send to it; output `FinishJobsQueueUrl`. (2) `product-ground-ingest run/dispatch --finish-queue-url` records the queue in the match's `live/state.json` with the finish job, so whichever finds every slice done (the last slice's worker or the ingest) sends the finish there; without it the finish goes to the jobs queue as before. The finish job runs with the standard profile: the slices carry the identity features and ball tracks, so it runs no model and needs no GPU. (3) `job_worker` extends a running job's message every third of its visibility timeout and retries a failed extension every 15 s; if it still has not extended it a minute before the message would become visible again, it stops the job (an exception raised in the job's thread), deletes nothing, records no failure, clears the job's work directory and logs `ABANDONED`, so two workers never run one job at once. The ingest keeps extending its own messages as before. (4) The pilot scripts: `1_setup.sh` updates the stack (`cloudformation deploy`) and uploads `autostop.sh`, now in git; `2_launch.sh finish` starts an r7i.xlarge (4 vCPUs, 32 GiB, $0.273/hour on demand in ap-south-1; standard-instance quota 64 vCPUs, separate from the 8 GPU vCPUs) with one worker on the finish queue; T4 machines switch off once the finish is queued, the finish machine once the finish has succeeded or failed for the last time. A finish needs about 16 GB for a 60-min match (product log, finish-memory). Checked offline and on the Mac with fakes; not deployed.
- affected_areas: [[wiki/core/api-and-worker-flow]]
- decision_refs: [[wiki/audit/decisions/ADR-0002-thin-s3-api-sqs-worker-backend]]
- evidence: [template](../../deploy/ground/aws/ground-uplink.cloudformation.yaml), [worker](../../product_pipeline/src/product_pipeline/job_worker.py), [live slices](../../product_pipeline/src/product_pipeline/gpu/live_slices.py), [ingest](../../product_pipeline/src/product_pipeline/ground_ingest.py), [pilot scripts](../../deploy/aws/pilot/README.md), [tests](../../product_pipeline/tests/test_live_slices.py), [template tests](../../product_pipeline/tests/test_ground_uplink_template.py)

## [2026-10-24] cloud-frame-times | The ingest can hand jobs each frame's sensor time (opt-in per ground)

- change_type: `infra`
- summary: A ground profile has `pair_frames_by` (`offset` by default, `frame_times` with `publish-ground --pair-frames-by frame_times`). For a `frame_times` ground the ingest reads every segment sidecar under `ingest/<ground>/<match>/` (one GET per segment, about 120 for a 60-min match on two cameras; nothing when the manifest already shows a segment without encoder timestamps), writes `matches/<ground>/<match>/video/frame_times.json` and adds `frame_times_s3_uri` to the job message. The worker and the live finish download it next to the videos and run `run_game --frame-times`. The job message schema only gains an optional field; jobs without it run as before. No new permissions: the ingest already reads `ingest/` and writes `matches/`. Not run on AWS.
- affected_areas: [[wiki/core/api-and-worker-flow]]
- decision_refs: none
- evidence: [ingest](../../product_pipeline/src/product_pipeline/ground_ingest.py), [worker](../../product_pipeline/src/product_pipeline/job_worker.py), [tests](../../product_pipeline/tests/test_ground_upload.py), [ground README](../../deploy/ground/README.md)

## [2026-10-24] dead-letter-alarms-and-state-expiry | Dead-letter alarms, slice-failure events, and the rig heartbeat out of ingest/

- change_type: `infra`
- summary: Review findings on PRs #20/#21, template only, not deployed. (1) A CloudWatch alarm on each dead-letter queue (`ApproximateNumberOfMessagesVisible` > 0 over 5 min, missing data not breaching) posts to a new SNS topic, `skillytics-dead-letters`, with an optional email (`AlarmEmail` parameter): a live slice there stalls its match, an ingest event there may mean slices or a manifest were never queued. About $0.10 a month per alarm. (2) A second S3 event rule sends `matches/.../failed.json` to the ingest queue, which marks a match stalled once a slice has failed on every attempt; the worker reads the jobs queue's redrive policy (`sqs:GetQueueAttributes`, already allowed). (3) The rig's heartbeat moved from `ingest/<ground>/_rig/status.json`, where S3 sent the ingest an event for it every minute, to `rigs/<ground>/status.json` (`SKILLYTICS_STATUS_PREFIX`); the rig's policy may write that one key. (4) Versioning kept every overwrite forever: old copies of `rigs/` objects now expire after 1 day, and old copies of objects under `matches/` smaller than 1 MiB (`state.json`, `ingest_status.json`, slice records) after 7 days. Segments and manifests (`ingest/`), videos, ground profiles and every current copy are kept as before. The template was checked offline (`test_ground_uplink_template.py`), not by AWS; the user has paused cloud spend.
- affected_areas: [[wiki/core/api-and-worker-flow]]
- decision_refs: [[wiki/audit/decisions/ADR-0002-thin-s3-api-sqs-worker-backend]]
- evidence: [template](../../deploy/ground/aws/ground-uplink.cloudformation.yaml), [uplink](../../deploy/ground/skillytics_ground/uplink.py), [worker](../../product_pipeline/src/product_pipeline/job_worker.py), [template tests](../../product_pipeline/tests/test_ground_uplink_template.py), [ground guide](../../deploy/ground/README.md)

## [2026-10-24] uplink-sidecar-integrity | The uploaded sidecar describes the bytes actually uploaded

- change_type: `infra`
- summary: Review finding on PR #20. When a segment changed on the card after recording, the uplink uploaded it as it was but sent the capture-time sidecar, so live slices (which check segments against the sidecar) would refuse that segment on every retry and the match would never finish. The sidecar sent to S3 now carries the uploaded size and SHA-256, keeps the capture-time ones as `capture_sha256` / `capture_bytes`, says `integrity`, and carries the match's `session_type` so live processing knows it before the manifest. The copy on the card is unchanged.
- affected_areas: [[wiki/core/api-and-worker-flow]]
- decision_refs: none
- evidence: [uplink](../../deploy/ground/skillytics_ground/uplink.py), [tests](../../product_pipeline/tests/test_ground_upload.py)

## [2026-10-14] ground-events-for-live-slices | Segment uploads reach the ingest, for live processing

- change_type: `infra`
- summary: The data bucket's S3 event rule now sends every `.json` under `ingest/` to the ground ingest queue (segment sidecars as well as manifests); the ingest records segments for grounds published with `--processing live` and ignores other files (the rig's heartbeat). The worker policy already allowed what live slices need (reading segments, listing slice results, extending message visibility, queueing the finish). Live GPU workers run with `--visibility-timeout-seconds 900`, kept alive by `job_worker` while a job runs. Not deployed.
- affected_areas: [[wiki/core/api-and-worker-flow]]
- decision_refs: [[wiki/audit/decisions/ADR-0002-thin-s3-api-sqs-worker-backend]]
- evidence: [template](../../deploy/ground/aws/ground-uplink.cloudformation.yaml), [ground guide](../../deploy/ground/README.md), [GPU guide](../../deploy/gpu/README.md)

## [2026-10-13] ground-uplink | The ground rig uploads each match to S3 while it is recorded

- change_type: `infra`
- summary: New `deploy/ground/`, the Raspberry Pi side of getting video to the cloud. `skillytics_ground.segments.SegmentedOutput` is a drop-in for picamera2's `FileOutput`. It writes each camera as 60-s segments split at keyframes, which join back to the exact single-file bytes, and each closed segment gets a sidecar with its SHA-256 and every frame's sensor timestamp. The uplink (`python -m skillytics_ground.uplink`, systemd unit `skillytics-uplink`, lowest CPU and disk priority) uploads each closed segment as soon as it exists, retries through lost connections, never deletes from the card, and uploads a match manifest last. Its arrival is the "match complete" signal. `record_match.py` is the June dual-camera recorder with only its output changed. `deploy/ground/aws/ground-uplink.cloudformation.yaml` defines the S3 bucket (private, encrypted, versioned, nothing expires), the S3 event to the `skillytics-ground-ingest` queue, the `skillytics-pipeline-jobs` queue with dead-letter queues, an upload-only IAM user per ground's rig (no read, list or delete) and the cloud worker policy. It is not deployed yet. The README covers connectivity: Ethernet with PoE+ where the ground offers it, otherwise a 5G router saved as a known network, because the Pi's own hotspot has no internet. It also covers upload sizing: the upload must beat both cameras' bitrate together, about 14 Mbit/s at 1080p30. Not yet run on the Pi or against AWS.
- affected_areas: [[wiki/core/api-and-worker-flow]], [[wiki/audit/product-change-log]]
- decision_refs: [[wiki/audit/decisions/ADR-0002-thin-s3-api-sqs-worker-backend]]
- evidence: [ground rig](../../deploy/ground/README.md), [uplink](../../deploy/ground/skillytics_ground/uplink.py), [segments](../../deploy/ground/skillytics_ground/segments.py), [AWS template](../../deploy/ground/aws/ground-uplink.cloudformation.yaml), [tests](../../product_pipeline/tests/test_ground_upload.py)

## [2026-10-13] gpu-image-moves-to-deploy | The GPU worker image moves to deploy/gpu/Dockerfile

- change_type: `infra`
- summary: `product_pipeline/Dockerfile.gpu` is now `deploy/gpu/Dockerfile`, next to the GPU deployment README and the Modal measurement scripts (`deploy/gpu/cloud_tests/`, formerly `product_pipeline/scripts/modal_gpu/`). Build from the repo root with `docker build -f deploy/gpu/Dockerfile -t skillytics-gpu product_pipeline`; the build context and the image's contents are unchanged. The CPU worker image stays at `product_pipeline/Dockerfile`.
- affected_areas: [[wiki/core/api-and-worker-flow]], [[wiki/audit/product-change-log]]
- decision_refs: none
- evidence: [GPU image](../../deploy/gpu/Dockerfile), [GPU deployment](../../deploy/gpu/README.md), [cloud tests](../../deploy/gpu/cloud_tests/README.md)

## [2026-10-13] gpu-worker-image | A GPU worker image and a compute-profile job setting

- change_type: `infra`
- summary: `deploy/gpu/Dockerfile` builds the worker on PyTorch 2.8 + CUDA 12.8 and runs `run_game --compute-profile gpu` by default (batched, traced, half-precision detectors and the ReID model on the GPU; `--compute-profile standard` still works on the same image). cv2 is pinned to 4.10 like the Mac, because supervision and trackers pull the unpinned opencv-python, which would otherwise install the newest cv2. Weights are not baked in: mount them at `/models`. Worker jobs take `"settings": {"compute_profile": "gpu"}` and the launcher takes `compute_profile`. The CPU `Dockerfile` and the `standard` default are unchanged. Measured on Modal with 4 CPUs per GPU: a 30-s two-camera slice took 321 s on a T4 and 299 s on an L4, against 1,000 s on the MacBook.
- affected_areas: [[wiki/core/api-and-worker-flow]], [[wiki/audit/product-change-log]]
- decision_refs: none
- evidence: [GPU image](../../deploy/gpu/Dockerfile), [worker settings](../../product_pipeline/src/product_pipeline/job_worker.py), [record](../../product_pipeline/GPU_COMPUTE_PROFILE_2026_10_13.md), [Modal scripts](../../deploy/gpu/cloud_tests/README.md)

## [2026-07-25] repository-health-gate | Canonical local validation before pilot runs

- change_type: `infra`
- summary: Promoted `./scripts/validate_pipeline_health.sh` to the single read-only repository gate. It verifies the pinned development toolchain, Ruff lint/format on the maintained Python surface, all product-pipeline tests, canonical launcher dry-run resolution, and patch whitespace. Tiny MP4 integration fixtures are now tracked, and explicitly externalized evidence paths no longer make the wiki audit depend on one developer machine.
- affected_areas: [[wiki/current-state]], [[wiki/audit/product-change-log]]
- decision_refs: none
- evidence: [pipeline health gate](../../scripts/validate_pipeline_health.sh), [Ruff contract](../../ruff.toml), [development requirements](../../requirements-dev.txt), [wiki verifier](../../product_pipeline/src/product_pipeline/wiki_audit_verify.py)

## [2026-04-06] baseline | Thin backend deployment decision backfilled

- change_type: `infra`
- summary: Recorded the current backend architecture as browser upload to S3, API job creation, SQS dispatch, EC2 worker execution, and S3-backed outputs plus status.
- affected_areas: [[wiki/core/api-and-worker-flow]], [[wiki/core/outputs-and-data-contract]], [[wiki/current-state]]
- decision_refs: [[wiki/audit/decisions/ADR-0002-thin-s3-api-sqs-worker-backend]]
- evidence: [product_pipeline/PRODUCT_DECISIONS.md](../../product_pipeline/PRODUCT_DECISIONS.md), [api_service.py](../../product_pipeline/src/product_pipeline/api_service.py), [job_worker.py](../../product_pipeline/src/product_pipeline/job_worker.py), [product_pipeline/README.md](../../product_pipeline/README.md)

## Read Next

- [[wiki/audit/decision-register]]
- [[wiki/core/api-and-worker-flow]]
- [[wiki/maintenance/change-classification]]
