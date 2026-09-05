# Colab notebook: phase2g ball tracker on paired_benchmark_v2
#
# Copy each `# %%` section into its own Colab cell, or upload this file and run with:
#   %run colab_paired_benchmark_v2_phase2g.py
#
# Before Colab — on your Mac, zip assets and upload to Google Drive:
#
#   cd ~/Dev/skillytics
#   zip -r ~/Desktop/skillytics_colab_benchmark.zip \
#     data/finetune/cam1_open_ground_v1/trained_artifacts/phase2g_diverse_v1/runs/phase2g-output/checkpoint_best_total.pth \
#     data_output/ball_track_v2_gt/paired_benchmark_v2/manifest.json \
#     data_output/ball_track_v2_gt/paired_benchmark_v2/gt_pack_summary.json \
#     data_output/ball_track_v2_gt/paired_benchmark_v2/gt_labels
#
#   cd ~/Desktop/Footy-videos-Adi/test_videos
#   zip -r ~/Desktop/paired_benchmark_v2_videos.zip paired_benchmark_v2/*.mp4
#
#   zip -r ~/Desktop/skillytics_repo.zip requirements.txt product_pipeline
#
# Upload all three zips to Drive (any folder):

# %% [markdown]
# # Skillytics — paired_benchmark_v2 (phase2g)
#
# Runs the 10-clip GT benchmark with phase2g weights.
# Change `PRESET` / `CONFIG_JSON` to compare 4×8 tiling vs default 2×3.

# %% 1 — config
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

# --- edit these ---
DRIVE_ROOT = Path("/content/drive/MyDrive/skillytics_colab")
# --- repo source (pick one) ---
# Option A: public/private GitHub clone (private needs token in Colab Secrets as GITHUB_TOKEN)
REPO_URL = "https://github.com/adityanair174/Skillytics.git"
REPO_BRANCH = "main"
USE_GITHUB = True  # set False if you only upload skillytics_repo.zip to Drive

# Option B: zip uploaded to Drive (recommended if clone fails)
REPO_ZIP_NAME = "skillytics_repo.zip"

# Candidate run (change for A/B)
RUN_ID = "phase2g_finer_tiling_4x8"  # or "phase2g_hybrid_moderate"
PRESET = "finer_tiling_4x8"  # or "hybrid_moderate"
CONFIG_JSON = "configs/ball_track_v2.hybrid_moderate.finer_tiling_4x8.json"
# CONFIG_JSON = "configs/ball_track_v2.hybrid_moderate.json"  # 2×3 default

# Paths resolved in cell 2 (auto-discovered from Drive or /content uploads)
WEIGHTS_ZIP_MEMBER = "checkpoint_best_total.pth"
REQUIRED_CLIP_MP4 = "anchor_jan19_cam0.mp4"
VIDEOS_DIR: Path | None = None
GT_DIR: Path | None = None
WEIGHTS: Path | None = None

# Where to look first; cell 2 also searches all of MyDrive for the zip names.
DRIVE_ROOT = Path("/content/drive/MyDrive/skillytics_colab")
UPLOAD_ROOT = Path("/content/skillytics_uploads")

# Smoke test: anchor pair only (~30-40 min on Colab T4 with 4x8). Empty = all 10.
CLIP_FILTER: list[str] = ["anchor_jan19_cam0", "anchor_jan19_cam1"]

WORKSPACE = Path("/content/skillytics")
PRODUCT_ROOT = WORKSPACE / "product_pipeline"
RUN_ROOT = WORKSPACE / "data_output" / "ball_track_v2_runs" / f"paired_benchmark_v2_{RUN_ID}"
GT_WORKSPACE = WORKSPACE / "data_output" / "ball_track_v2_gt" / f"paired_benchmark_v2_{RUN_ID}"

# Exact 10 clips (paired_benchmark_v2 benchmark of record)
CLIPS: list[tuple[str, str, str]] = [
    ("anchor_jan19_cam0", "Jan 19 anchor 105-150s cam0", "regression_anchor"),
    ("anchor_jan19_cam1", "Jan 19 anchor 105-150s cam1", "regression_anchor"),
    ("jan19_g2_cam0", "Jan 19 Game 2 trim 0:35-1:20 cam0", "holdout_same_family"),
    ("jan19_g2_cam1", "Jan 19 Game 2 trim 0:35-1:20 cam1", "holdout_same_family"),
    ("qf1_cam0", "Pro Kick QF-1 trim 1:15-2:00 cam0", "holdout_daylight"),
    ("qf1_cam1", "Pro Kick QF-1 trim 1:15-2:00 cam1", "holdout_daylight"),
    ("prokick_game1_cam0", "Pro Kick Game1 trim 1:15-2:00 cam0", "holdout_daylight"),
    ("prokick_game1_cam1", "Pro Kick Game1 trim 1:15-2:00 cam1", "holdout_daylight"),
    ("night_cam0", "Night Game trim 9:00-9:45 cam0", "holdout_night"),
    ("night_cam1", "Night Game trim 9:00-9:45 cam1", "holdout_night"),
]

# %% 2 — mount Drive, find/unzip assets (run once per session)
import shutil
import zipfile

from google.colab import drive

drive.mount("/content/drive")

MYDRIVE = Path("/content/drive/MyDrive")
DRIVE_ROOT.mkdir(parents=True, exist_ok=True)
UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)

BENCHMARK_ZIP_NAMES = (
    "skillytics_colab_benchmark.zip",
    "paired_benchmark_v2_videos.zip",
)


def _find_files(name: str, roots: list[Path]) -> list[Path]:
    hits: list[Path] = []
    for root in roots:
        if not root.exists():
            continue
        hits.extend(root.rglob(name))
    return sorted(set(hits))


def _unzip_if_needed(zpath: Path, dest: Path) -> None:
    marker = dest / f".unzipped_{zpath.name}"
    if marker.exists():
        print(f"[skip unzip] already extracted {zpath.name}")
        return
    print(f"[unzip] {zpath} -> {dest}")
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zpath, "r") as zf:
        zf.extractall(dest)
    marker.touch()


def _find_videos_dir(roots: list[Path]) -> Path | None:
    for root in roots:
        if not root.exists():
            continue
        direct = root / "paired_benchmark_v2"
        if (direct / REQUIRED_CLIP_MP4).exists():
            return direct
        for hit in root.rglob(REQUIRED_CLIP_MP4):
            return hit.parent
    return None


def _find_gt_dir(roots: list[Path]) -> Path | None:
    for root in roots:
        if not root.exists():
            continue
        for manifest in root.rglob("manifest.json"):
            parent = manifest.parent
            if (parent / "gt_pack_summary.json").exists() and (parent / "gt_labels").is_dir():
                return parent
    return None


def _find_weights(roots: list[Path]) -> Path | None:
    hits = _find_files(WEIGHTS_ZIP_MEMBER, roots)
    return hits[0] if hits else None


# 1) Find zips anywhere under MyDrive (not only DRIVE_ROOT)
search_roots = [DRIVE_ROOT, UPLOAD_ROOT, MYDRIVE]
for zip_name in BENCHMARK_ZIP_NAMES:
    matches = _find_files(zip_name, search_roots)
    if not matches:
        print(f"[missing zip] {zip_name}")
        print("  Upload to Drive (any folder) or run the upload cell below.")
        continue
    for zpath in matches:
        _unzip_if_needed(zpath, DRIVE_ROOT)

# 2) Resolve videos / GT / weights from extracted tree or pre-uploaded folders
extract_roots = [DRIVE_ROOT, UPLOAD_ROOT, MYDRIVE]
VIDEOS_DIR = _find_videos_dir(extract_roots)
GT_DIR = _find_gt_dir(extract_roots)
WEIGHTS = _find_weights(extract_roots)

print("\n=== Resolved paths ===")
print("VIDEOS_DIR:", VIDEOS_DIR)
print("GT_DIR    :", GT_DIR)
print("WEIGHTS   :", WEIGHTS)
if VIDEOS_DIR:
    print("Videos found:", len(list(VIDEOS_DIR.glob("*.mp4"))))

if not (VIDEOS_DIR and GT_DIR and WEIGHTS):
    print(
        "\nSTOP — assets not found yet.\n"
        "Do ONE of the following, then re-run this cell:\n"
        "  A) Upload both zips to Google Drive (any folder is fine):\n"
        "       - skillytics_colab_benchmark.zip\n"
        "       - paired_benchmark_v2_videos.zip\n"
        "  B) Run the next cell ('upload from laptop') and re-run this cell.\n"
        "  C) Manually set VIDEOS_DIR / GT_DIR / WEIGHTS in cell 1 if files are already on Drive.\n"
    )
    raise SystemExit(1)

# %% 2b — OPTIONAL: upload zips from laptop (skip if already on Drive)
# from google.colab import files
# import shutil
#
# UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)
# uploaded = files.upload()  # pick skillytics_colab_benchmark.zip + paired_benchmark_v2_videos.zip
# for name, data in uploaded.items():
#     dest = UPLOAD_ROOT / name
#     dest.write_bytes(data)
#     print("saved", dest, f"({len(data)/1e6:.1f} MB)")
# print("Done — re-run cell 2 above")

# %% 3 — get repo code + install deps (GPU runtime required)
import os
import subprocess
import zipfile
from pathlib import Path

import torch

if not torch.cuda.is_available():
    raise RuntimeError(
        "No GPU detected. In Colab: Runtime -> Change runtime type -> Hardware accelerator -> GPU (T4 is fine), then re-run from cell 1."
    )

MYDRIVE = Path("/content/drive/MyDrive")
search_roots = [DRIVE_ROOT, UPLOAD_ROOT, MYDRIVE]


def _find_repo_zip() -> Path | None:
    for root in search_roots:
        if not root.exists():
            continue
        for hit in root.rglob(REPO_ZIP_NAME):
            return hit
    return None


def _bootstrap_from_zip(zpath: Path) -> Path:
    print(f"[repo zip] {zpath} -> {WORKSPACE}")
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zpath, "r") as zf:
        zf.extractall(WORKSPACE)

    if (WORKSPACE / "product_pipeline").exists() and (WORKSPACE / "requirements.txt").exists():
        return WORKSPACE

    for req in WORKSPACE.rglob("requirements.txt"):
        root = req.parent
        if (root / "product_pipeline").exists():
            print(f"[repo zip] using nested root {root}")
            return root

    raise RuntimeError(f"Zip does not contain requirements.txt + product_pipeline/: {zpath}")


def _bootstrap_from_git() -> None:
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    url = REPO_URL
    if token:
        url = REPO_URL.replace("https://", f"https://{token}@")
    cmd = ["git", "clone", "--branch", REPO_BRANCH, "--depth", "1", url, str(WORKSPACE)]
    print("[git clone]", REPO_URL, f"(branch={REPO_BRANCH})")
    subprocess.run(cmd, check=True)


if WORKSPACE.exists() and (WORKSPACE / "product_pipeline").exists():
    print("[skip] repo already present at", WORKSPACE)
    code_root = WORKSPACE
elif USE_GITHUB:
    try:
        _bootstrap_from_git()
        code_root = WORKSPACE
    except subprocess.CalledProcessError as exc:
        print("[git clone failed]", exc)
        zpath = _find_repo_zip()
        if zpath is None:
            raise RuntimeError(
                "Could not clone repo (likely private) and no skillytics_repo.zip found on Drive.\n"
                "Fix ONE of:\n"
                "  1) Colab Secrets: add GITHUB_TOKEN with repo read access, then re-run.\n"
                "  2) On Mac:\n"
                "       cd ~/Dev/skillytics\n"
                "       zip -r ~/Desktop/skillytics_repo.zip requirements.txt product_pipeline\n"
                "     Upload skillytics_repo.zip to Drive, set USE_GITHUB = False, re-run cell 3.\n"
            ) from exc
        code_root = _bootstrap_from_zip(zpath)
else:
    zpath = _find_repo_zip()
    if zpath is None:
        raise RuntimeError(f"Upload {REPO_ZIP_NAME} to Drive (see instructions above).")
    code_root = _bootstrap_from_zip(zpath)

WORKSPACE = code_root
PRODUCT_ROOT = WORKSPACE / "product_pipeline"
RUN_ROOT = WORKSPACE / "data_output" / "ball_track_v2_runs" / f"paired_benchmark_v2_{RUN_ID}"
GT_WORKSPACE = WORKSPACE / "data_output" / "ball_track_v2_gt" / f"paired_benchmark_v2_{RUN_ID}"
REQ = WORKSPACE / "requirements.txt"
if not PRODUCT_ROOT.exists():
    raise RuntimeError(f"product_pipeline not found under {WORKSPACE}")
if not REQ.exists():
    raise RuntimeError(f"requirements.txt not found under {WORKSPACE}")

os.chdir(WORKSPACE)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "pip", "setuptools", "wheel"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(REQ)], check=True)

os.environ["PYTHONPATH"] = str(PRODUCT_ROOT / "src")
sys.path.insert(0, str(PRODUCT_ROOT / "src"))

print("workspace :", WORKSPACE)
print("torch     :", torch.__version__)
print("cuda      :", torch.cuda.is_available(), torch.cuda.get_device_name(0))

# %% 4 — run tracker on each clip
import subprocess

config_path = PRODUCT_ROOT / CONFIG_JSON
assert config_path.exists(), config_path
RUN_ROOT.mkdir(parents=True, exist_ok=True)

for clip_id, label, scenario in CLIPS:
    if CLIP_FILTER and clip_id not in CLIP_FILTER:
        continue
    video = VIDEOS_DIR / f"{clip_id}.mp4"
    assert video.exists(), video

    out_dir = RUN_ROOT / clip_id
    meta = out_dir / f"detections_meta_{PRESET}.json"
    coco = out_dir / f"detections_coco_{PRESET}.json"
    if meta.exists() and coco.exists():
        print(f"[skip] {clip_id}")
        continue

    print(f"[run] {clip_id} — {label} ({scenario})")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "product_pipeline.research.run_ball_track_v2",
            "--input-video",
            str(video),
            "--weights",
            str(WEIGHTS),
            "--output-dir",
            str(out_dir),
            "--run-tag",
            PRESET,
            "--config-json",
            str(config_path),
            "--no-draw-base-roi",
            "--no-draw-active-search",
            "--no-draw-trace",
        ],
        check=True,
        cwd=str(PRODUCT_ROOT),
        env={**os.environ, "PYTHONPATH": str(PRODUCT_ROOT / "src")},
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "product_pipeline.research.benchmark_ball_track_v2",
            "--meta-json",
            str(meta),
            "--coco-json",
            str(coco),
        ],
        check=True,
        cwd=str(PRODUCT_ROOT),
        env={**os.environ, "PYTHONPATH": str(PRODUCT_ROOT / "src")},
    )

print("Run root:", RUN_ROOT)

# %% 5 — GT pack eval + compare vs frozen baseline
GT_LABELS_DIR = GT_DIR / "gt_labels"
assert GT_LABELS_DIR.is_dir(), f"Missing GT labels dir: {GT_LABELS_DIR}"

baseline_manifest = GT_DIR / "manifest.json"
baseline_summary = GT_DIR / "gt_pack_summary.json"
assert baseline_manifest.exists(), baseline_manifest
assert baseline_summary.exists(), baseline_summary

GT_WORKSPACE.mkdir(parents=True, exist_ok=True)
candidate_manifest = GT_WORKSPACE / "manifest.json"

subprocess.run(
    [
        sys.executable,
        "-m",
        "product_pipeline.research.reuse_ball_track_v2_gt_pack_labels",
        "--source-manifest-json",
        str(baseline_manifest),
        "--out-dir",
        str(GT_WORKSPACE),
        "--run-root",
        str(RUN_ROOT),
        "--preset",
        PRESET,
    ],
    check=True,
    cwd=str(PRODUCT_ROOT),
    env={**os.environ, "PYTHONPATH": str(PRODUCT_ROOT / "src")},
)

# Manifest copied from Mac still points gt_json at /Users/... — rewrite to Colab paths.
manifest = json.loads(candidate_manifest.read_text())
for clip in manifest.get("clips", []):
    clip_id = str(clip["clip_id"])
    local_gt = GT_LABELS_DIR / f"{clip_id}.gt.json"
    if not local_gt.exists():
        raise FileNotFoundError(f"Missing label file: {local_gt}")
    clip["gt_json"] = str(local_gt)
candidate_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print(f"Patched gt_json paths -> {GT_LABELS_DIR} ({len(manifest['clips'])} clips)")

subprocess.run(
    [
        sys.executable,
        "-m",
        "product_pipeline.research.evaluate_ball_track_v2_gt_pack",
        "--manifest-json",
        str(candidate_manifest),
    ],
    check=True,
    cwd=str(PRODUCT_ROOT),
    env={**os.environ, "PYTHONPATH": str(PRODUCT_ROOT / "src")},
)

compare_out = GT_WORKSPACE / "gt_pack_summary.compare_vs_baseline.json"
subprocess.run(
    [
        sys.executable,
        "-m",
        "product_pipeline.research.compare_ball_track_v2_gt_pack_summaries",
        "--baseline-summary-json",
        str(baseline_summary),
        "--candidate-summary-json",
        str(GT_WORKSPACE / "gt_pack_summary.json"),
        "--out-json",
        str(compare_out),
    ],
    check=True,
    cwd=str(PRODUCT_ROOT),
    env={**os.environ, "PYTHONPATH": str(PRODUCT_ROOT / "src")},
)

summary = json.loads((GT_WORKSPACE / "gt_pack_summary.json").read_text())
compare = json.loads(compare_out.read_text())
print("\n=== Candidate pack ===")
print("mean visible recall:", summary["visible_recall_stats"]["mean"])
print("min visible recall :", summary["visible_recall_stats"]["min"])
print("\n=== vs frozen baseline ===")
print(json.dumps(compare.get("decision", compare), indent=2))
print("\nPer-clip deltas:")
for row in compare.get("clip_deltas", []):
    if row.get("status") == "missing_in_one_summary":
        print(f"  {row['clip_id']:22s} [missing eval]")
        continue
    print(
        f"  {row['clip_id']:22s} "
        f"{row.get('baseline_visible_recall', 0):.3f} -> {row.get('candidate_visible_recall', 0):.3f} "
        f"(delta {row.get('visible_recall_delta', 0):+.3f})"
    )

# %% 6 — copy results back to Drive (optional)
import shutil

dest = DRIVE_ROOT / "results" / RUN_ID
dest.mkdir(parents=True, exist_ok=True)
shutil.copytree(RUN_ROOT, dest / "runs", dirs_exist_ok=True)
shutil.copytree(GT_WORKSPACE, dest / "gt_eval", dirs_exist_ok=True)
print("Saved to", dest)
