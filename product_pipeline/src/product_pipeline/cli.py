from __future__ import annotations

import argparse

from . import (
    calibrate_field,
    calibration_builder,
    calibration_debug,
    calibration_forensics,
    calibration_rebuild,
    projection_audit,
    run_game,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Canonical product pipeline CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("run-game", help="Run end-to-end game pipeline")
    sub.add_parser("calibrate", help="Solve field calibration from manual points")
    sub.add_parser(
        "build-calibration",
        help="Build calibration_points.yaml from cone layout + click payload",
    )
    sub.add_parser("calibration-debug", help="Export calibration reprojection and projection QA overlays")
    sub.add_parser("calibration-forensics", help="Audit a suspect calibration YAML against the accepted baseline")
    sub.add_parser("calibration-rebuild", help="Evaluate one repeated-click calibration rebuild candidate")
    sub.add_parser("projection-audit", help="Audit projected field truth against known marker clicks")
    sub.add_parser("run-worker", help="Run SQS worker for cloud jobs")
    sub.add_parser("run-api", help="Run FastAPI backend for job orchestration")

    args, remaining = parser.parse_known_args(argv)

    if args.command == "run-game":
        return run_game.main(remaining)
    if args.command == "calibrate":
        return calibrate_field.main(remaining)
    if args.command == "build-calibration":
        return calibration_builder.main(remaining)
    if args.command == "calibration-debug":
        return calibration_debug.main(remaining)
    if args.command == "calibration-forensics":
        return calibration_forensics.main(remaining)
    if args.command == "calibration-rebuild":
        return calibration_rebuild.main(remaining)
    if args.command == "projection-audit":
        return projection_audit.main(remaining)
    if args.command == "run-worker":
        from . import job_worker

        return job_worker.main(remaining)
    if args.command == "run-api":
        from . import api_server

        return api_server.main(remaining)

    raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
