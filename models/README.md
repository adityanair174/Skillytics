# Model Weights

This folder should only hold product-facing model weights that are actively used by the pipeline.

## Active

- `rf-detr-large-2026.pth` - active RF-DETR person detector weight.
- `ball-rfdetr-base-phase2i.pth` - promoted ball detector alias.
- `osnet-ibn-x1-0-msmt17.pth` - pinned OSNet-IBN ReID checkpoint alias.
- `ball-proposer-v2.pt` - opt-in ball proposer (TorchScript, 1.4 MB): tells the broad ball searches where
  to look. Off unless a ball config sets `proposer_enabled` (product_pipeline/BALL_PROPOSER_2026_11.md).

The ReID alias must contain the
`kaiyangzhou/osnet` checkpoint from revision
`01af85e82a9db4f3a4f6ed3a72ed9150bd416d04` with SHA-256:

```text
2aca54945043301c82fe1a08bb22b045adb0c210673cb8319f0d4f44778f0566
```

Both the local launcher and `run_game --identity-mode reid` verify this
checkpoint before creating an output directory or starting detector inference.
Model files remain ignored and machine-local.

## Offsite Backup (provenance)

Weights are gitignored, so this repo cannot restore them. The runtime-critical
set is backed up to iCloud Drive at:

```text
~/Library/Mobile Documents/com~apple~CloudDocs/Skillytics-Model-Weights/
```

That folder carries a `RESTORE.md` with copy-paste restore commands. Verify
after any restore — these are the authoritative hashes as of 2026-09-05:

| File | SHA-256 |
|---|---|
| `ball-rfdetr-base-phase2i.pth` | `1db0a7beb46936354551f4a3a317e6a6ff2962bac4101d206573db88319a3133` |
| `osnet-ibn-x1-0-msmt17.pth` | `2aca54945043301c82fe1a08bb22b045adb0c210673cb8319f0d4f44778f0566` |
| `rf-detr-large-2026.pth` | `0f4e20e19a99c0f8a62b5685f57f6c8b5c371c59081feda6752a0561a79ccf38` |
| `ball-proposer-v2.pt` (added 2026-11-24) | `fcb0f24c4fed5c7da97d388c487523554155081d8f0962aca479ed9589301de9` |

`ball-rfdetr-base-phase2i.pth` is the only irreplaceable file: it is fine-tuned
and cannot be re-downloaded. The other two are public checkpoints; the OSNet
hash above is the same value the launcher enforces.

Superseded phase2e–2h training checkpoints (~7 GB) are **not** in that backup
and exist only under `data/finetune/`.

## Ball Tracker Weights

Ball tracker training artifacts currently live under:

- `data/finetune/cam1_open_ground_v1/trained_artifacts/phase2d_anchor_pair_tinyfar_v1_run1/checkpoint_best_total.pth` - latest candidate.
- `data/finetune/cam1_open_ground_v1/trained_artifacts/for_colab/cam1_open_ground_v1_phase1_hardneg20_best_ema.pth` - older/frozen baseline.

Do not move or delete weights during cleanup unless configs, docs, and evidence manifests are updated in the same change.
