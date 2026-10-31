"""Export a Skillytics run as the player app's match bundle, on this machine.

The bundle is built by ``product_pipeline.app_bundle`` (positions, metrics, the pipeline's own
statuses, frames and crops, the moments players tag themselves in). The cloud finish uses the same
builder and publishes the bundle to the app's store by itself (``product_pipeline.app_publish``);
this script is for the matches that ship with the app (Game 4, Game 2) under ``public/data/``.

One preview assumption is supported and is always recorded in the bundle:
``--assume-calibration-validated`` treats calibration accuracy as validated.
Under the shipped 0.4.0 contract a run without held-out calibration evidence
is withheld in full; this flag shows what the experience looks like once that
evidence exists. It never upgrades anything else.

Run from the repository root:

    .vision/bin/python player-app/scripts/export_match_bundle.py \
        --assume-calibration-validated
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "product_pipeline" / "src"))

from product_pipeline.app_bundle import MatchInfo, build_bundle  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run-dir", type=Path, default=REPO_ROOT / "output/game4_prokick_90s_production_v3")
    parser.add_argument(
        "--metrics-dir", type=Path, default=REPO_ROOT / "output/game4_prokick_90s_production_v3_metricsfix"
    )
    parser.add_argument("--left-video", type=Path, default=REPO_ROOT / "data/test_clips/game4_cam0_53s_to_223s.mp4")
    parser.add_argument("--right-video", type=Path, default=REPO_ROOT / "data/test_clips/game4_cam1_53s_to_223s.mp4")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "player-app/public/data/game4")
    parser.add_argument("--match-id", default="game4")
    parser.add_argument("--title", default="Game 4")
    parser.add_argument("--assume-calibration-validated", action="store_true")
    parser.add_argument(
        "--no-tag-moments", action="store_true", help="Leave out the moments players tag themselves in."
    )
    args = parser.parse_args(argv)

    build_bundle(
        run_dir=args.run_dir,
        metrics_dir=args.metrics_dir,
        videos={"left": args.left_video, "right": args.right_video},
        out=args.out,
        # The January matches: clips cut from the Pro Kick tournament's recordings.
        info=MatchInfo(
            match_id=args.match_id,
            title=args.title,
            venue="ProKick",
            occasion="ProKick tournament",
            month="January 2026",
            is_partial=True,
        ),
        assume_calibration_validated=args.assume_calibration_validated,
        tag_moments=not args.no_tag_moments,
        log=lambda line: print(line, flush=True),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
