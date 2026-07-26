# Issue: held-out visual evidence is not verified as decodable

**Status:** open, required before the first genuine held-out calibration
validation. **Not a blocker for the calibration-quality-contract PR** (`9ac6169`):
QF-1 is `in_sample_only` with `held_out_validation.status: unavailable`, so no
real evidence currently traverses this positive path.

**Filed as a repo document because the `gh` CLI is not installed in this
environment.**

## Summary

`_artifact_is_visual_evidence` in
[`calibration_evidence.py`](src/product_pipeline/calibration_evidence.py) gates the
visual-evidence requirement on the held-out validation path. It currently checks
only three things:

1. the reference resolves to a **regular file** (`resolved.is_file()`)
2. the **suffix** is in `VISUAL_EVIDENCE_SUFFIXES`
   (`.png .jpg .jpeg .webp .bmp .tif .tiff .mp4 .mov`)
3. the file is **non-empty** (`resolved.stat().st_size > 0`)

It never attempts to decode the file. Nothing verifies that the bytes are a
readable image or a playable video, so a malformed file with a valid-looking
extension satisfies the gate.

The intent stated in the function's own docstring — "The point of this
requirement is that somebody looked at a picture of the projection and accepted
it" — is therefore not enforced. The rejection code emitted on failure,
`visual_evidence_not_a_readable_image`, overstates what is actually checked: it
names readability, but readability is never tested.

## Reproduction

A one-byte file containing `x`, named `fake.png`, passes the check and is
sufficient to reach `accepted: True` when the other held-out requirements are
met:

```python
from product_pipeline.calibration_evidence import (
    _artifact_is_visual_evidence, evaluate_held_out_validation,
)

# 1-byte file whose contents are the single character "x"
_artifact_is_visual_evidence("/tmp/probe/fake.png", None)
# -> True

stats = {"n": 4, "mean_m": 0.4, "median_m": 0.4,
         "p90_m": 0.5, "max_m": 0.6, "rmse_m": 0.45}
block = {
    "status": "available",
    "independent_of_solve": True,
    "decision": "pass",
    "evidence_artifacts": ["/tmp/probe/fake.png"],
    "per_camera": {"left_camera": dict(stats), "right_camera": dict(stats)},
}
evaluate_held_out_validation(block, schema_version=2, field_diagonal_m=46.450242195278165)
# -> {"accepted": True, "rejections": [], ...}
```

## Severity and scope

Bounded, and deliberately not treated as a release blocker:

- **The accuracy policy is unaffected.** `mean_m <= 1.0 m` under
  `calibration_accuracy_policy/2.0.0`, `>= 4` held-out observations per camera,
  independence assertion, explicit pass decision, distribution consistency, and
  physical plausibility are all enforced separately and independently. A
  placeholder image cannot make a bad calibration pass.
- **The gate is an attestation check, not a measurement check.** Anyone able to
  write `decision: pass` and hand-author per-camera residual statistics is
  already fully trusted by the contract. The weakness lets a placeholder file
  stand in for a real projection overlay; it does not admit bad accuracy.
- **Currently latent.** No calibration in the repository submits held-out
  evidence, so the path is unreachable in practice today. It becomes reachable
  the moment a real held-out truth pack is produced — which is exactly when this
  must already be fixed.

## Acceptance criteria

- Images must **successfully decode** and report valid non-zero dimensions.
- Video evidence must **successfully open** and yield at least one decodable
  frame.
- Unsupported, malformed, truncated, or zero-dimension files must be rejected.
- Preserve the existing regular-file, suffix, and non-empty checks — the new
  decode step is additive, not a replacement.
- Add tests covering valid images and videos, and malformed files carrying
  valid-looking extensions (for example a one-byte `.png`, a truncated JPEG, and
  a text file renamed to `.mp4`).
- Update the rejection reason so it accurately reflects the enforced behaviour.
  The current `visual_evidence_not_a_readable_image` becomes accurate once
  decoding is enforced; if decode failure is distinguished from a wrong suffix,
  emit separate codes so a rejected attempt stays debuggable.

## Implementation notes

- `cv2` is already a pipeline dependency, so `cv2.imread` (non-`None`, and
  `shape[0] > 0 and shape[1] > 0`) covers the image cases without adding a
  requirement. A magic-byte/header check is a cheaper alternative if full decode
  is considered too heavy for a gate.
- Video needs `cv2.VideoCapture` with `isOpened()` **and** a successful `read()`
  — `isOpened()` alone returns true for some truncated containers, so it is not
  sufficient on its own.
- Keep the check total and non-raising: it runs inside
  `evaluate_held_out_validation`, which is expected to collect rejection reasons
  rather than propagate exceptions. Wrap decode failures and map them to a
  rejection code.
- Guard against cost: evidence lists are short, but decoding a large video on
  every verdict build is avoidable by reading a single frame and releasing the
  capture immediately.

## Provenance

- Raised by the independent review of `fix/calibration-quality-contract` at
  `9ac6169`, as the single finding against an otherwise passing review.
- Affected code: `_artifact_is_visual_evidence`, `VISUAL_EVIDENCE_SUFFIXES`, and
  the `visual_evidence_not_a_readable_image` rejection in
  [`calibration_evidence.py`](src/product_pipeline/calibration_evidence.py).
- Existing coverage that stays valid: `test_nonexistent_evidence_artifact_cannot_validate`
  and `test_non_visual_artifacts_do_not_satisfy_the_evidence_gate` in
  [`test_calibration_evidence.py`](tests/test_calibration_evidence.py) already
  reject missing paths, data files, prose, and directories. Neither exercises a
  malformed file with a valid image suffix — that is the gap to close.
