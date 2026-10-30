"""Where a live finish's memory goes: run its whole-match stages locally and record the memory per stage.

Does what `live_slices.process_live_finish` does between fetching the slices and uploading the outputs
(merge_chunks, then run_game --reuse-detections-from), on a folder holding a match's slices and inputs,
with nothing sent to AWS. A thread samples the process's memory every 0.2 s and each stage of run_game
(the functions run_pipeline calls, and every output file it writes) records its memory before, after
and at its peak. Memory is the physical footprint on macOS (what the process holds in RAM or the
memory compressor: about what Linux must keep resident) and anonymous RSS plus swap on Linux.

    <work>/slices/chunk_<i>/   a match's live/slices/slice_<iiii>/ folders
    <work>/inputs/             left.mp4, right.mp4, calibration_points.yaml, field_spec.yaml,
                               camera_intrinsics.json (the finish job's inputs)
    <work>/state.json          the match's live/state.json (the finish job's settings)

    PYTHONPATH=product_pipeline/src .vision/bin/python deploy/aws/pilot/profile_finish.py \
        --work output/aws_pilot/finish_profile --out <outputs dir> --report <report.json> [--census]

`--census` also measures, after the outputs are written, how much memory each of run_pipeline's
variables holds (objects shared between variables count once, under the first one listed).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import platform
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List

GB = 1e9


class _RusageInfoV4(ctypes.Structure):
    _fields_ = [("ri_uuid", ctypes.c_uint8 * 16)] + [
        (name, ctypes.c_uint64)
        for name in (
            "ri_user_time ri_system_time ri_pkg_idle_wkups ri_interrupt_wkups ri_pageins ri_wired_size "
            "ri_resident_size ri_phys_footprint ri_proc_start_abstime ri_proc_exit_abstime "
            "ri_child_user_time ri_child_system_time ri_child_pkg_idle_wkups ri_child_interrupt_wkups "
            "ri_child_pageins ri_child_elapsed_abstime ri_diskio_bytesread ri_diskio_byteswritten "
            "ri_cpu_time_qos_default ri_cpu_time_qos_maintenance ri_cpu_time_qos_background "
            "ri_cpu_time_qos_utility ri_cpu_time_qos_legacy ri_cpu_time_qos_user_initiated "
            "ri_cpu_time_qos_user_interactive ri_billed_system_time ri_serviced_system_time "
            "ri_logical_writes ri_lifetime_max_phys_footprint ri_instructions ri_cycles ri_billed_energy "
            "ri_serviced_energy ri_interval_max_phys_footprint ri_runnable_time"
        ).split()
    ]


def memory_reader() -> Callable[[], Dict[str, int]]:
    """A function returning this process's memory now: {"footprint", "rss", "lifetime_max"} in bytes."""
    if platform.system() == "Darwin":
        libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        import os

        pid = os.getpid()

        def read_darwin() -> Dict[str, int]:
            info = _RusageInfoV4()
            if libc.proc_pid_rusage(pid, 4, ctypes.byref(info)) != 0:
                raise OSError("proc_pid_rusage failed")
            return {
                "footprint": int(info.ri_phys_footprint),
                "rss": int(info.ri_resident_size),
                "lifetime_max": int(info.ri_lifetime_max_phys_footprint),
            }

        return read_darwin

    def read_linux() -> Dict[str, int]:
        fields = {}
        for line in Path("/proc/self/status").read_text().splitlines():
            key, _, value = line.partition(":")
            if key in ("VmRSS", "RssAnon", "VmSwap", "VmHWM"):
                fields[key] = int(value.split()[0]) * 1024
        return {
            "footprint": fields.get("RssAnon", 0) + fields.get("VmSwap", 0),
            "rss": fields.get("VmRSS", 0),
            "lifetime_max": fields.get("VmHWM", 0),
        }

    return read_linux


class Recorder:
    """Samples memory on a thread; stages record their memory before, after and at the peak."""

    def __init__(self, interval_s: float = 0.2) -> None:
        self.read = memory_reader()
        self.t0 = time.time()
        self.interval_s = interval_s
        self.samples: List[List[float]] = []
        self.stages: List[Dict[str, Any]] = []
        self._open: List[Dict[str, Any]] = []
        self.paused = False  # while the census runs: it is not part of the finish
        self.lifetime_max_before_census: int | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)

    def _observe(self) -> Dict[str, int]:
        now = self.read()
        with self._lock:
            for stage in [] if self.paused else self._open:
                stage["peak_footprint"] = max(stage["peak_footprint"], now["footprint"])
        return now

    def _run(self) -> None:
        last_kept = -1.0
        while not self._stop.wait(self.interval_s):
            now = self._observe()
            elapsed = time.time() - self.t0
            if elapsed - last_kept >= 1.0:  # the report keeps one sample a second
                self.samples.append([round(elapsed, 1), now["footprint"], now["rss"]])
                last_kept = elapsed

    def wrap(self, name: str, func: Callable, label: Callable[..., str] | None = None) -> Callable:
        def wrapped(*args, **kwargs):
            before = self._observe()
            stage = {
                "stage": name if label is None else f"{name}:{label(*args, **kwargs)}",
                "start_s": round(time.time() - self.t0, 1),
                "footprint_before": before["footprint"],
                "peak_footprint": before["footprint"],
                "depth": len(self._open),
            }
            with self._lock:
                self._open.append(stage)
            try:
                return func(*args, **kwargs)
            finally:
                after = self._observe()
                with self._lock:
                    self._open.remove(stage)
                stage["end_s"] = round(time.time() - self.t0, 1)
                stage["footprint_after"] = after["footprint"]
                self.stages.append(stage)

        return wrapped


# The functions run_pipeline calls (as imported into run_game), in the order it calls them.
RUN_GAME_STAGES = (
    "solve_field_calibration",
    "_load_reused_detections",
    "_load_identity_features",
    "project_detections_to_field",
    "annotate_on_field_player_candidates",
    "build_alignment_plan",
    "associate_global_tracks_reid",
    "build_field_map_timeline",
    "filter_field_map_timeline",
    "field_map_timeline_to_track_timeline",
    "compute_player_metrics_with_quality",
    "annotate_ball_projection_metadata",
    "_post_filter_ball_track_pair",
    "fuse_ball_timelines",
    "prepare_ball_timeline_for_display",
    "compute_game_analytics",
    "export_analytics_visuals",
    "bridge_field_map_timeline",
    "smooth_field_map_timeline",
    "compute_production_readiness",
    "compute_fusion_stats",
    "compute_render_coverage_stats",
    "summarize_projection_support",
    "build_post_game_report",
    "export_output_bundle",
)


def retained_bytes(roots: Dict[str, Any]) -> Dict[str, int]:
    """Bytes each root's objects take (sys.getsizeof, numpy buffers by nbytes, memory maps as 0);
    an object reachable from several roots counts once, under the first."""
    import numpy as np

    seen: set = set()
    sizes: Dict[str, int] = {}
    for name, root in roots.items():
        total = 0
        stack = [root]
        while stack:
            obj = stack.pop()
            if isinstance(obj, (float, int, bool)) or obj is None:
                if not (isinstance(obj, int) and -5 <= obj <= 256) and obj is not None and not isinstance(obj, bool):
                    total += sys.getsizeof(obj)  # parsed numbers are their own objects: no need to dedupe
                continue
            key = id(obj)
            if key in seen:
                continue
            seen.add(key)
            if isinstance(obj, np.ndarray):
                owner = obj
                while isinstance(owner, np.ndarray) and owner.base is not None:
                    owner = owner.base
                total += 112  # the array header
                if isinstance(owner, np.ndarray) and not isinstance(owner, np.memmap) and id(owner) not in seen:
                    seen.add(id(owner))
                    total += owner.nbytes  # the buffer, once; a memory map's pages are the file's
                continue
            total += sys.getsizeof(obj)
            if isinstance(obj, dict):
                stack.extend(obj.keys())
                stack.extend(obj.values())
            elif isinstance(obj, (list, tuple, set, frozenset)):
                stack.extend(obj)
            elif hasattr(obj, "__dict__") and not isinstance(obj, type):
                stack.append(vars(obj))
        sizes[name] = total
    return sizes


def finish_argv(work: Path, out: Path, compute_profile: str) -> List[str]:
    """run_game's arguments as process_live_finish builds them, on the local copies."""
    from product_pipeline.job_worker import _settings_to_cli_args

    state = json.loads((work / "state.json").read_text(encoding="utf-8"))
    job = state["finish_job"]
    settings = {**job["settings"], "compute_profile": compute_profile}
    inputs = work / "inputs"
    argv = [
        "--left-video",
        str(inputs / "left.mp4"),
        "--right-video",
        str(inputs / "right.mp4"),
        "--right-offset-frames",
        str(int(job["input"].get("right_offset_frames", 0))),
        "--calibration-points",
        str(inputs / "calibration_points.yaml"),
        "--field-spec",
        str(inputs / "field_spec.yaml"),
    ]
    if job["input"].get("camera_intrinsics_s3_uri"):
        argv += ["--camera-intrinsics", str(inputs / "camera_intrinsics.json")]
    if job["input"].get("frame_times_s3_uri"):
        argv += ["--frame-times", str(inputs / "frame_times.json")]
    argv += _settings_to_cli_args(settings)
    return argv + ["--reuse-detections-from", str(work / "bundle"), "--output-dir", str(out)]


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--compute-profile", default="standard", help="the Mac has no CUDA: standard")
    parser.add_argument("--skip-merge", action="store_true", help="reuse <work>/bundle from an earlier run")
    parser.add_argument("--census", action="store_true")
    args = parser.parse_args(argv)

    from product_pipeline.gpu import match_chunks

    from product_pipeline import report_export, run_game

    recorder = Recorder()
    recorder.start()
    if not args.skip_merge:
        recorder.wrap("merge_chunks", match_chunks.merge_chunks)(args.work / "slices", args.work / "bundle")

    for name in RUN_GAME_STAGES:
        setattr(run_game, name, recorder.wrap(name, getattr(run_game, name)))
    for name in ("_write_json", "_write_csv", "_write_chunks_atomic"):
        if hasattr(report_export, name):  # _write_chunks_atomic: the streamed writer, since 2026-10-30
            setattr(report_export, name, recorder.wrap(name, getattr(report_export, name), lambda path, *_: path.name))

    census: Dict[str, int] = {}
    if args.census:
        exporter = run_game.export_output_bundle

        def export_then_census(*a, **kw):
            result = exporter(*a, **kw)
            recorder.lifetime_max_before_census = recorder.read()["lifetime_max"]
            recorder.paused = True
            frame = sys._getframe(1)  # run_pipeline's: every variable it still holds
            local_vars = {k: v for k, v in frame.f_locals.items() if not callable(v) and k != "args"}
            t0 = time.time()
            census.update(retained_bytes(dict(sorted(local_vars.items(), key=lambda kv: _CENSUS_ORDER(kv[0])))))
            census["_census_seconds"] = round(time.time() - t0, 1)
            return result  # the recorder stays paused: run_pipeline only returns from here

        run_game.export_output_bundle = export_then_census

    t0 = time.time()
    parsed = run_game.build_parser().parse_args(finish_argv(args.work, args.out, args.compute_profile))
    manifest = recorder.wrap("run_pipeline", run_game.run_pipeline)(parsed)
    recorder.stop()
    lifetime_max = recorder.lifetime_max_before_census or recorder.read()["lifetime_max"]
    report = {
        "machine": {"system": platform.system(), "machine": platform.machine(), "python": platform.python_version()},
        "seconds": round(time.time() - t0, 1),
        "lifetime_max_footprint_gb": round(lifetime_max / GB, 2),
        "counts": manifest.get("counts"),
        "stages": sorted(recorder.stages, key=lambda s: s["start_s"]),
        "census_bytes": dict(sorted(census.items(), key=lambda kv: -kv[1])),
        "samples_s_footprint_rss": recorder.samples,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"peak footprint {report['lifetime_max_footprint_gb']} GB, {report['seconds']} s")
    for stage in report["stages"]:
        if stage["peak_footprint"] - stage["footprint_before"] > 0.2 * GB or stage["depth"] == 0:
            print(
                f"{'  ' * stage['depth']}{stage['stage']:<60} {stage['start_s']:>7.0f}s "
                f"before {stage['footprint_before'] / GB:5.2f}  peak {stage['peak_footprint'] / GB:5.2f}  "
                f"after {stage['footprint_after'] / GB:5.2f} GB"
            )
    for name, size in report["census_bytes"].items():
        if size > 50e6:
            print(f"census {name:<40} {size / GB:6.2f} GB")
    return 0


def _CENSUS_ORDER(name: str) -> tuple:
    # The big shared structures first, so what a derived timeline shares is counted under its source.
    first = [
        "left_detections",
        "right_detections",
        "association",
        "field_map_timeline",
        "polished_field_map_timeline",
        "debug_field_map_timeline",
        "exact_track_timeline",
        "bridged_render_timeline",
        "render_field_map_timeline",
        "identity_features",
    ]
    return (first.index(name) if name in first else len(first), name)


if __name__ == "__main__":
    raise SystemExit(main())
