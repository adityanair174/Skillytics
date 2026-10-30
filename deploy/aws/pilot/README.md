# One-T4 AWS pilot (2026-10-30)

The first run of the pipeline on AWS. It processes the full QF-1 match (24.4 min, both halves) through
the production live path on one T4 (the account's whole GPU quota: 4 vCPUs). QF-1 is cut into the
Pi's 60-s segments and sent by the rig's own uplink, so it tests S3 events, the ingest, live slices,
the finish job, the worker image and the permissions, and produces the full-match outputs that the
identity labelling needs. Branch `release/aws-pilot` = #21 + #26 + #27 + #29 (692 tests pass).

| Step | Who | What | Cost |
|---|---|---|---|
| `1_setup.sh` | Aditya | CloudFormation stack (bucket, queues, alarms, policies), the GPU machine's role, code and models to S3, the `prokick-qf` ground profile | ~$0.20/month for the alarms |
| `2_launch.sh` | Aditya | Starts one g4dn.xlarge; it builds the image and runs the ingest and one GPU worker | ~$0.58/hour on demand; switches itself off after 9 h |
| `make_spool.py`, `3_upload.sh` | Claude | Cuts QF-1 into Pi segments (no re-encode, right camera 1 frame later as measured), uploads them with the uplink | S3 storage, cents |
| `status.sh` | anyone | Machine state, ingest status, slices queued and done, the finish | — |
| `4_teardown.sh` | Aditya | Terminates the machine | charges stop |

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
3. **A stuck worker loses its job to another**: under memory pressure the worker's visibility
   heartbeat stopped, so a second machine took the same finish after 15 min and got stuck too.

The machines switched themselves off (auto-stop watcher) two minutes after the finish job's status
turned SUCCEEDED; their logs are in `s3://<bucket>/deploy/pilot-logs/`.
