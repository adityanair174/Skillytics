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
