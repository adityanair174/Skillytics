"""Redo a finished run's touches, passes and possession with the touch classifier, without rerunning it.

``run_game`` decides touches from the ball timeline and the field positions after team identification. Both are in a
finished bundle (``ball_timeline.json``, ``field_positions_timeline.json``, ``team_identification.json``), so the
touch stage alone can be redone in a minute or two instead of a whole ``run_game --reuse-detections-from``. The new
bundle links every other file of the run, writes its own ``game_analytics.json`` and rebuilds
``post_game_report.json``, so ``evaluate_touch_labels --run-dir`` and the report gates can be checked on it.

    PYTHONPATH=product_pipeline/src .vision/bin/python -m product_pipeline.research.reanalyse_touches \\
      --run-dir output/aws_pilot/qf1_heldout_validated --out-dir output/touch_classifier_v1/qf1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..game_analytics import compute_game_analytics
from ..post_game_report import main as post_game_report_main
from ..touch_detection import (
    DEFAULT_TOUCH_MODEL_PATH,
    detect_touches,
    load_touch_model,
    touch_team_map_of,
    with_touch_teams,
)

# Written fresh in the new bundle; every other file of the run is linked.
REWRITTEN = {"game_analytics.json", "post_game_report.json"}


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def reanalyse(run_dir: Path, out_dir: Path, model_path: Path = DEFAULT_TOUCH_MODEL_PATH) -> Dict[str, Any]:
    manifest = _load_json(run_dir / "run_manifest.json")
    fps = float(manifest.get("fps") or 30.0)
    field = manifest.get("field") or {}
    ball_timeline: List[Dict[str, Any]] = _load_json(run_dir / "ball_timeline.json")
    team_identification = _load_json(run_dir / "team_identification.json")
    team_map = {
        int(gid): str(team)
        for gid, team in (team_identification.get("analytics_team_map") or {}).items()
        if team is not None
    }
    positions = _load_json(run_dir / "field_positions_timeline.json")["frames"]
    touches = detect_touches(
        ball_timeline=ball_timeline,
        position_frames=with_touch_teams(positions, touch_team_map_of(team_identification)),
        n_frames=int(manifest["alignment"]["aligned_frames"]),
        fps=fps,
        field_size_m=(float(field["length_m"]), float(field["width_m"])),
        model=load_touch_model(model_path),
    )
    del positions
    analytics = compute_game_analytics(
        ball_timeline=ball_timeline, field_map_timeline={"frames": []}, team_map=team_map, fps=fps, touches=touches
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    for source in run_dir.iterdir():
        target = out_dir / source.name
        if source.name not in REWRITTEN and not target.exists():
            target.symlink_to(source.resolve())
    (out_dir / "game_analytics.json").write_text(json.dumps(analytics), encoding="utf-8")
    post_game_report_main(["--run-dir", str(out_dir), "--out", str(out_dir / "post_game_report.json")])
    return {
        "run_dir": str(run_dir),
        "out_dir": str(out_dir),
        "contact_peaks": touches["contact_peaks"],
        "candidates": touches["candidates"],
        "touch_events": len(analytics["touch_events"]),
        "dead_ball_touches": int(touches.get("dead_ball_touches", 0)),
        "touches": analytics["summary"]["total_touches"],  # counted: touches while the ball was dead are not
        "passes": len(analytics["pass_events"]),
        "team_stats": analytics["team_stats"],
        "touch_model": analytics["quality"]["touch_model"],
        "warnings": analytics["quality"]["warnings"],
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Redo a finished run's touches with the touch classifier.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=DEFAULT_TOUCH_MODEL_PATH)
    args = parser.parse_args(argv)
    print(json.dumps(reanalyse(args.run_dir, args.out_dir, args.model), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
