# One-T4 AWS pilot (2026-10-30)

The first run of the pipeline on AWS. It processes the full QF-1 match (24.4 min, both halves) through
the production live path on one T4 (the account's whole GPU quota: 4 vCPUs). QF-1 is cut into the
Pi's 60-s segments and sent by the rig's own uplink, so it tests S3 events, the ingest, live slices,
the finish job, the worker image and the permissions, and produces the full-match outputs that the
identity labelling needs. Branch `release/aws-pilot` = #21 + #26 + #27 + #29 (692 tests pass).

| Step | Who | What | Cost |
|---|---|---|---|
| `1_setup.sh` | Aditya | Creates or updates the CloudFormation stack (bucket, queues, alarms, policies), the machines' role, code, models and `autostop.sh` to S3, the `prokick-qf` ground profile (its settings include `"period_breaks_s": "auto"`: the finish finds half-time from the footage) | ~$0.30/month for the three alarms |
| `2_launch.sh` | Aditya | Starts one g4dn.xlarge; it builds the image and runs the ingest and one GPU worker (`2_launch.sh worker`: a second T4 for slices) | ~$0.58/hour on demand each; switches itself off once every slice is done (or after 9 h) |
| `2_launch.sh finish` | Aditya | Starts the finish machine, an r7i.xlarge (4 vCPUs, 32 GiB, no GPU): one worker on the finish queue. Start it when the last slices are running; it needs ~15 min to build | ~$0.27/hour on demand; switches itself off when the finish has succeeded (or failed for the last time) |
| `make_spool.py`, `3_upload.sh` | Claude | Cuts QF-1 into Pi segments (no re-encode, right camera 1 frame later as measured), uploads them with the uplink | S3 storage, cents |
| `status.sh` | anyone | Machine state, ingest status, slices queued and done, the finish | — |
| `4_teardown.sh` | Aditya | Terminates every machine | charges stop |
| `profile_finish.py`, `compare_outputs.py` | Claude | Run a match's finish on the Mac with its memory recorded per stage; compare two output folders file by file | — |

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
turned SUCCEEDED; their logs are in `s3://<bucket>/deploy/pilot-logs/`.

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
