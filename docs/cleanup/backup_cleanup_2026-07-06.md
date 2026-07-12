# Desktop Backup Cleanup - 2026-07-06

Reviewed desktop backup:

- `/Users/adityanair/Desktop/skillytics_backup_20260601_154318`

Summary:

- Backup size: `8.5G`
- Live repo size at review time: `44G`
- Backup did not contain a `.git` directory.
- `models/rf-detr-large-2026.pth` matched the live repo by SHA-256.
- `.env.gbrain.local` matched the live repo by SHA-256.
- Excluding `.vision`, `data`, `data_output`, and `output`, backup had no missing source/doc paths relative to the live repo.
- `data/` had no backup-only paths; checksum differences were tiny metadata/manifests only.
- `data_output/` had no backup-only paths; checksum differences were tiny reports/manifests only.
- `output/` had the only meaningful backup-only material: about `961 MB` of old generated smoke/calibration/projection artifacts.

Decision:

- The full desktop backup is not required as a working project backup.
- The live repo and local artifact folders are newer and more complete.
- The backup can be deleted to recover desktop disk space.

