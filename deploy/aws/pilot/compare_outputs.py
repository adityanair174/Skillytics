"""Compare two run_game output folders file by file: which files are byte-identical, and where the others differ.

A JSON file that differs is compared value by value and every differing key path is listed, so a
change that should not move any result can be shown to move only timings and machine details.

    .vision/bin/python deploy/aws/pilot/compare_outputs.py <outputs A> <outputs B> [--report diff.json]
"""

from __future__ import annotations

import argparse
import filecmp
import json
from pathlib import Path
from typing import Any, List


def json_differences(a: Any, b: Any, path: str = "$", out: List[str] | None = None, limit: int = 200) -> List[str]:
    out = [] if out is None else out
    if len(out) >= limit:
        return out
    if type(a) is not type(b):
        out.append(f"{path}: {type(a).__name__} != {type(b).__name__}")
    elif isinstance(a, dict):
        if list(a) != list(b):
            out.append(f"{path}: keys {sorted(set(a) ^ set(b)) or 'reordered'}")
        for key in a:
            if key in b:
                json_differences(a[key], b[key], f"{path}.{key}", out, limit)
    elif isinstance(a, list):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} != {len(b)}")
        for index, (x, y) in enumerate(zip(a, b)):
            json_differences(x, y, f"{path}[{index}]", out, limit)
    elif a != b:
        out.append(f"{path}: {str(a)[:80]!r} != {str(b)[:80]!r}")
    return out


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    names = sorted(
        {p.relative_to(args.a).as_posix() for p in args.a.rglob("*") if p.is_file()}
        | {p.relative_to(args.b).as_posix() for p in args.b.rglob("*") if p.is_file()}
    )
    report = {"identical": [], "only_in_a": [], "only_in_b": [], "different": {}}
    for name in names:
        a, b = args.a / name, args.b / name
        if not b.exists():
            report["only_in_a"].append(name)
        elif not a.exists():
            report["only_in_b"].append(name)
        elif filecmp.cmp(a, b, shallow=False):
            report["identical"].append(name)
        elif name.endswith(".json"):
            with a.open(encoding="utf-8") as fa, b.open(encoding="utf-8") as fb:
                report["different"][name] = json_differences(json.load(fa), json.load(fb))
        else:
            report["different"][name] = ["bytes differ"]
    print(
        f"{len(report['identical'])} identical, {len(report['different'])} different, "
        f"{len(report['only_in_a'])} only in A, {len(report['only_in_b'])} only in B"
    )
    for name in report["only_in_a"] + report["only_in_b"]:
        print(f"  missing on one side: {name}")
    for name, differences in report["different"].items():
        print(f"  {name}:")
        for line in differences[:60]:
            print(f"    {line}")
    if args.report:
        args.report.write_text(json.dumps(report, indent=1), encoding="utf-8")
    return 0 if not report["different"] and not report["only_in_a"] and not report["only_in_b"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
