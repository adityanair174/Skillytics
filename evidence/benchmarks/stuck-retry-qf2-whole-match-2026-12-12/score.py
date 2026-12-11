"""Rules 3 and 4 of the stuck-camera retry's pass rule (product_pipeline/BALL_STUCK_RETRY_2026_12.md), on QF-2.

Compares two finishes of QF-2 made by finish.sh with the same code and settings: `base` from the AWS slices as they
were, `retry` from the same slices with the Colab retry's kept passes (stuck_retry_replay assemble).

  python evidence/benchmarks/stuck-retry-qf2-whole-match-2026-12-12/score.py <out_base> <out_retry> [--summary out.json]

Rule 3: the finished report's camera_stuck_on_still_object check clears (it fires on base).
Rule 4: the right camera's ball frames kept after the post-filter rise by at least 1.5x.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict


def _find(node: Any, key: str) -> Any:
    if isinstance(node, dict):
        if key in node:
            return node[key]
        for value in node.values():
            found = _find(value, key)
            if found is not None:
                return found
    elif isinstance(node, list):
        for value in node:
            found = _find(value, key)
            if found is not None:
                return found
    return None


def read(out: Path) -> Dict[str, Any]:
    manifest = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    report = json.loads((out / "post_game_report.json").read_text(encoding="utf-8"))
    cameras = manifest["ball_tracking"]["post_filter"]["cameras"]
    team_ball = _find(report, "team_ball_stats") or {}
    touches = team_ball.get("touches") or {}
    return {
        "stuck_check_fires": "camera_stuck_on_still_object" in json.dumps(report),
        "checks": team_ball.get("checks"),
        "team_touches": {k: touches.get(k) for k in ("status", "eligibility", "reasons", "teams") if k in touches}
        or touches,
        "kept_ball_frames": {c: cameras[c]["output_detected_frames"] for c in sorted(cameras)},
        "raw_ball_frames": {c: cameras[c]["input_detected_frames"] for c in sorted(cameras)},
        "fused_ball_frames": manifest["ball_tracking"].get("fused_ball_frames_detected"),
        "frames": (manifest.get("counts") or {}).get("right_frames"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("base", type=Path)
    parser.add_argument("retry", type=Path)
    parser.add_argument("--summary", type=Path, default=None)
    ns = parser.parse_args()
    base, retry = read(ns.base), read(ns.retry)
    ratio = retry["kept_ball_frames"]["right"] / max(1, base["kept_ball_frames"]["right"])
    rules = {
        "3_stuck_check_clears": bool(base["stuck_check_fires"] and not retry["stuck_check_fires"]),
        "4_right_kept_frames_ratio": round(ratio, 2),
        "4_passes": ratio >= 1.5,
    }
    summary = {
        "base": base,
        "retry": retry,
        "rules": rules,
        "pass": rules["3_stuck_check_clears"] and rules["4_passes"],
    }
    text = json.dumps(summary, indent=1)
    print(text)
    if ns.summary:
        ns.summary.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
