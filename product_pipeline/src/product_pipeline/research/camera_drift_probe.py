"""Measure how far two cameras of one match drift apart, from the pictures alone.

The recordings we have (Jan-2026 and Jul-2025 1080p30, the June-2026 12-MP test) are MP4s remuxed
at one constant rate, so their timestamps say nothing about dropped frames. What the cameras see
does: both look at the middle of the pitch, so a player moving there moves in both pictures at the
same instant. This probe

1. decodes each camera small and grey (ffmpeg) and records, for every frame, the motion energy
   (mean absolute frame difference) of each cell of a coarse grid;
2. masks the encoder's keyframes (every 30 frames in all our recordings, at the same frame numbers
   in both cameras): a keyframe changes the whole picture's compression noise, and left in, that
   pulse lines the cameras up by frame number, not by what they see;
3. removes what every cell of a frame shares and takes the frame-to-frame change, which sharpens
   the correlation peak to a single frame;
4. finds the cell pairs, one per camera, whose motion moves together with a clear peak (the shared
   view), over the two minutes with the most movement in both cameras (not half-time);
5. slides a window along the match and finds, in each window, the lag k at which those pairs
   correlate best: right frame i + k shows the instant of left frame i (k is `right_offset_frames`
   in associate_global.build_alignment_plan's convention).

It needs players moving in the shared view: a near-empty pitch (the June 12-MP test, one person)
gives no confident window, and the probe says so rather than guessing.

A constant k means one offset is right for the whole match; every frame one camera drops and the
other keeps moves k by one from then on. `--inject-drop right:600:3` deletes 3 frames from the
right camera's signal at 600 s, to check that the probe sees a step of -3 there.

    python -m product_pipeline.research.camera_drift_probe extract <video> --out <cam.npz>
    python -m product_pipeline.research.camera_drift_probe analyze <left.npz> <right.npz> --out <dir>
"""

from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

SMALL_SIZE = (192, 108)
GRID = (9, 16)  # rows, columns: 12x12-pixel cells at SMALL_SIZE


# ---- extract ----------------------------------------------------------------------------------
def video_fps(video: Path) -> float:
    out = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=r_frame_rate",
            "-of",
            "csv=p=0",
            str(video),
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    num, _, den = out.partition("/")
    return float(num) / float(den or 1)


def keyframes(video: Path) -> np.ndarray:
    """Frame numbers (presentation order) of the video's keyframes, from the packet flags."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts,flags"]
        + ["-of", "csv=p=0", str(video)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    rows = []
    for line in out.splitlines():
        pts, _, flags = line.strip().partition(",")
        if pts and pts != "N/A":
            rows.append((int(pts), "K" in flags))
    rows.sort()
    return np.array([i for i, (_pts, key) in enumerate(rows) if key], dtype=np.int64)


def cell_motion(frames: np.ndarray, grid: Tuple[int, int] = GRID) -> np.ndarray:
    """Mean absolute difference to the previous frame, per grid cell: [T, rows, cols], row 0 zero."""
    t, h, w = frames.shape
    rows, cols = grid
    diff = np.zeros((t, h, w), dtype=np.float32)
    diff[1:] = np.abs(frames[1:].astype(np.float32) - frames[:-1].astype(np.float32))
    return diff.reshape(t, rows, h // rows, cols, w // cols).mean(axis=(2, 4))


def extract(video: Path, out: Path, hwaccel: bool = True, chunk_frames: int = 1800) -> Dict[str, Any]:
    """Decode `video` at SMALL_SIZE grey and save its per-frame cell motion and keyframes."""
    width, height = SMALL_SIZE
    cmd = ["ffmpeg", "-v", "error"]
    if hwaccel:
        cmd += ["-hwaccel", "videotoolbox"]
    cmd += ["-i", str(video), "-vf", f"scale={width}:{height}:flags=area,format=gray", "-f", "rawvideo", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    assert proc.stdout is not None
    frame_bytes = width * height
    motion: List[np.ndarray] = []
    previous: Optional[np.ndarray] = None
    while True:
        buf = proc.stdout.read(frame_bytes * chunk_frames)
        if not buf:
            break
        n = len(buf) // frame_bytes
        frames = np.frombuffer(buf[: n * frame_bytes], dtype=np.uint8).reshape(n, height, width)
        stack = frames if previous is None else np.concatenate([previous[None], frames])
        m = cell_motion(stack)
        motion.append(m if previous is None else m[1:])
        previous = frames[-1]
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed on {video}")
    fps = video_fps(video)
    result = {
        "motion": np.concatenate(motion),
        "keyframes": keyframes(video),
        "fps": np.float64(fps),
        "video": np.str_(str(video)),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **result)
    return {"video": str(video), "frames": int(result["motion"].shape[0]), "fps": fps, "out": str(out)}


# ---- analyze ----------------------------------------------------------------------------------
def _highpass(x: np.ndarray, width: int) -> np.ndarray:
    """x minus its centred moving average over `width` frames, along axis 0."""
    if width <= 1:
        return x - x.mean(axis=0)
    kernel = np.ones(width, dtype=np.float64) / width
    pad = width // 2
    padded = np.pad(x, ((pad, width - 1 - pad), (0, 0)), mode="edge")
    csum = np.cumsum(padded, axis=0, dtype=np.float64)
    csum = np.concatenate([np.zeros((1, x.shape[1])), csum])
    smooth = (csum[width:] - csum[:-width]) * kernel[0]
    return x - smooth[: x.shape[0]]


def prepare(motion: np.ndarray) -> np.ndarray:
    """[T, cells] signal for correlation: per-frame common mode removed, then differenced."""
    n = motion.shape[0]
    x = motion.reshape(n, -1).astype(np.float64)
    x = x - np.median(x, axis=1, keepdims=True)
    out = np.zeros_like(x)
    out[1:] = np.diff(x, axis=0)
    return out


def mask_keyframes(motion: np.ndarray, frames: Sequence[int]) -> np.ndarray:
    """Motion with each keyframe and the frame after it (both differ from their neighbour in
    compression noise, not content) replaced by a straight line between the frames around them."""
    out = motion.astype(np.float64, copy=True)
    n = out.shape[0]
    for k in frames:
        k = int(k)
        lo, hi = k - 1, k + 2
        if k <= 0 or hi >= n:
            out[max(0, k) : min(n, k + 2)] = out[lo] if k > 0 else out[min(n - 1, hi)]
            continue
        for step, frame in enumerate((k, k + 1), start=1):
            out[frame] = out[lo] + (out[hi] - out[lo]) * step / 3
    return out


def _ncc_curves(a: np.ndarray, b: np.ndarray, max_lag: int) -> np.ndarray:
    """Normalised cross-correlation of every column of a with every column of b.

    Returns [lags, a_cols, b_cols] for lags -max_lag..max_lag, where lag k pairs a[i] with b[i + k].
    Each window's columns are z-scored first; the edges are not re-normalised (windows are long)."""
    n = a.shape[0]
    a = (a - a.mean(axis=0)) / (a.std(axis=0) + 1e-9)
    b = (b - b.mean(axis=0)) / (b.std(axis=0) + 1e-9)
    size = 1 << int(np.ceil(np.log2(2 * n)))
    fa = np.conj(np.fft.rfft(a, size, axis=0))
    fb = np.fft.rfft(b, size, axis=0)
    out = np.empty((2 * max_lag + 1, a.shape[1], b.shape[1]))
    for col in range(a.shape[1]):
        # corr[k] = sum_i a[i] b[i + k]  ->  irfft(conj(fa) * fb)[k]
        full = np.fft.irfft(fa[:, col, None] * fb, size, axis=0)
        out[:, col, :] = np.concatenate([full[size - max_lag :], full[: max_lag + 1]])
    return out / n


@dataclass(frozen=True)
class Window:
    start: int
    end: int
    lag: Optional[float]
    lag_int: Optional[int]
    peak: float
    margin: float

    def to_dict(self, fps: float) -> Dict[str, Any]:
        return {
            "start_frame": self.start,
            "end_frame": self.end,
            "centre_s": round((self.start + self.end) / 2 / fps, 2),
            "lag_frames": None if self.lag is None else round(self.lag, 3),
            "lag_int": self.lag_int,
            "peak_ncc": round(self.peak, 4),
            "margin": round(self.margin, 4),
        }


def select_pairs(
    left: np.ndarray, right: np.ndarray, max_lag: int, top_k: int = 24, guard: int = 3
) -> Tuple[List[Tuple[int, int]], np.ndarray]:
    """The cell pairs (left cell, right cell) whose motion correlates with the clearest single peak:
    the peak minus the best value more than `guard` frames from it (a broad or repeating curve is
    not a shared view)."""
    curves = _ncc_curves(left, right, max_lag)
    peak_at = curves.argmax(axis=0)
    lags = np.arange(curves.shape[0])[:, None, None]
    away = np.where(np.abs(lags - peak_at[None]) > guard, curves, -np.inf).max(axis=0)
    best = curves.max(axis=0) - away
    order = np.argsort(best, axis=None)[::-1]
    pairs: List[Tuple[int, int]] = []
    for flat in order[:top_k]:
        i, j = np.unravel_index(flat, best.shape)
        pairs.append((int(i), int(j)))
    return pairs, best


def window_lag(
    left: np.ndarray, right: np.ndarray, pairs: Sequence[Tuple[int, int]], max_lag: int, guard: int = 3
) -> Window:
    """The lag at which the chosen pairs agree best in this window, refined to a fraction of a frame."""
    li = sorted({i for i, _ in pairs})
    ri = sorted({j for _, j in pairs})
    curves = _ncc_curves(left[:, li], right[:, ri], max_lag)
    lpos = {c: k for k, c in enumerate(li)}
    rpos = {c: k for k, c in enumerate(ri)}
    summed = np.mean([curves[:, lpos[i], rpos[j]] for i, j in pairs], axis=0)
    k = int(np.argmax(summed))
    peak = float(summed[k])
    away = np.concatenate([summed[: max(0, k - guard)], summed[k + guard + 1 :]])
    margin = peak - float(away.max()) if away.size else peak
    lag = float(k - max_lag)
    if 0 < k < len(summed) - 1:
        y0, y1, y2 = summed[k - 1], summed[k], summed[k + 1]
        denom = y0 - 2 * y1 + y2
        if denom < 0:
            lag += 0.5 * (y0 - y2) / denom
    return Window(0, 0, lag, k - max_lag, peak, margin)


def busiest_span(left: np.ndarray, right: np.ndarray, span: int, hop: int) -> int:
    """Start of the `span` frames where the quieter camera moves most (prepared signals)."""
    activity = np.minimum(np.abs(left).sum(axis=1), np.abs(right).sum(axis=1))
    csum = np.concatenate([[0.0], np.cumsum(activity)])
    starts = range(0, max(1, left.shape[0] - span + 1), max(1, hop))
    return max(starts, key=lambda start: csum[min(start + span, left.shape[0])] - csum[start])


def inject_drop(motion: np.ndarray, at_frame: int, count: int) -> np.ndarray:
    """The camera's signal as if it had lost `count` frames at `at_frame`."""
    return np.concatenate([motion[:at_frame], motion[at_frame + count :]])


def analyze(
    left_motion: np.ndarray,
    right_motion: np.ndarray,
    fps: float,
    left_keyframes: Sequence[int] = (),
    right_keyframes: Sequence[int] = (),
    window_s: float = 60.0,
    hop_s: float = 30.0,
    max_lag_s: float = 2.0,
    top_k: int = 24,
    min_peak: float = 0.15,
    min_margin: float = 0.03,
) -> Dict[str, Any]:
    """Lag of the right camera behind the left, window by window."""
    n = min(left_motion.shape[0], right_motion.shape[0])
    left = prepare(mask_keyframes(left_motion[:n], left_keyframes))
    right = prepare(mask_keyframes(right_motion[:n], right_keyframes))
    win = int(round(window_s * fps))
    hop = int(round(hop_s * fps))
    max_lag = int(round(max_lag_s * fps))
    # The shared view: the pairs that move together over the busiest two minutes.
    span = min(n, int(round(120 * fps)))
    lo = busiest_span(left, right, span, hop)
    pairs, _best = select_pairs(left[lo : lo + span], right[lo : lo + span], max_lag, top_k)
    windows: List[Window] = []
    for start in range(0, max(1, n - win + 1), hop):
        end = min(n, start + win)
        w = window_lag(left[start:end], right[start:end], pairs, max_lag)
        valid = w.peak >= min_peak and w.margin >= min_margin
        windows.append(Window(start, end, w.lag if valid else None, w.lag_int if valid else None, w.peak, w.margin))
    return {
        "pairs": pairs,
        "pairs_from_frame": lo,
        "windows": windows,
        "frames_compared": n,
        "max_lag_frames": max_lag,
    }


def summarize(result: Dict[str, Any], fps: float, left_frames: int, right_frames: int) -> Dict[str, Any]:
    windows: List[Window] = result["windows"]
    valid = [w for w in windows if w.lag is not None]
    ints = [w.lag_int for w in valid]
    summary: Dict[str, Any] = {
        "fps": round(fps, 4),
        "left_frames": left_frames,
        "right_frames": right_frames,
        "frame_count_difference": right_frames - left_frames,
        "windows": len(windows),
        "valid_windows": len(valid),
    }
    if not valid:
        return summary
    first = float(np.median([w.lag for w in valid[:3]]))
    last = float(np.median([w.lag for w in valid[-3:]]))
    lags = np.array([w.lag for w in valid])
    summary.update(
        start_offset_frames=round(first, 3),
        end_offset_frames=round(last, 3),
        drift_frames=round(last - first, 3),
        max_abs_excursion_frames=round(float(np.max(np.abs(lags - first))), 3),
        integer_lags_seen=sorted(set(int(v) for v in ints)),
        windows_off_start_integer=int(sum(1 for v in ints if v != int(round(first)))),
        drift_rate_frames_per_10min=round(float(np.polyfit([w.start / fps for w in valid], lags, 1)[0]) * 600, 3)
        if len(valid) >= 3
        else None,
        median_peak_ncc=round(float(np.median([w.peak for w in valid])), 4),
    )
    return summary


def plot(result: Dict[str, Any], fps: float, title: str, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    windows: List[Window] = result["windows"]
    t = [(w.start + w.end) / 2 / fps / 60 for w in windows if w.lag is not None]
    lag = [w.lag for w in windows if w.lag is not None]
    bad = [(w.start + w.end) / 2 / fps / 60 for w in windows if w.lag is None]
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.plot(t, lag, "o-", ms=3, lw=1, color="#2a6fdb", label="lag (right frame i+k = left frame i)")
    if bad:
        ax.plot(bad, [np.nan_to_num(np.median(lag)) for _ in bad], "x", color="#c33", label="low-confidence window")
    if lag:
        centre = round(float(np.median(lag)))
        ax.set_ylim(min(centre - 2.5, min(lag) - 0.5), max(centre + 2.5, max(lag) + 0.5))
        ax.yaxis.get_major_locator().set_params(integer=True)
    ax.set_xlabel("match time (min)")
    ax.set_ylabel("k (frames)")
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)


def _grab_frame(video: Path, seconds: float) -> Optional[np.ndarray]:
    """One frame as BGR at SMALL_SIZE x 4, or None if the video is not on this machine."""
    if not video.exists():
        return None
    width, height = SMALL_SIZE[0] * 4, SMALL_SIZE[1] * 4
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", f"{seconds:.2f}", "-i", str(video), "-frames:v", "1"]
        + ["-vf", f"scale={width}:{height}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
        capture_output=True,
    ).stdout
    if len(raw) != width * height * 3:
        return None
    return np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3).copy()


def plot_pairs(
    left_video: Path, right_video: Path, pairs: Sequence[Tuple[int, int]], seconds: float, out: Path
) -> bool:
    """The shared-view cell pairs drawn on one frame of each camera, same colour per pair."""
    import cv2

    frames = [_grab_frame(left_video, seconds), _grab_frame(right_video, seconds)]
    if any(f is None for f in frames):
        return False
    rows, cols = GRID
    cell_w, cell_h = frames[0].shape[1] // cols, frames[0].shape[0] // rows
    palette = [(219, 111, 42), (60, 60, 220), (40, 170, 60), (0, 170, 230), (180, 60, 180), (200, 200, 30)]
    for rank, (i, j) in enumerate(pairs[:12]):
        colour = palette[rank % len(palette)]
        for frame, cell in ((frames[0], i), (frames[1], j)):
            r, c = divmod(int(cell), cols)
            x0, y0 = c * cell_w, r * cell_h
            cv2.rectangle(frame, (x0 + 2, y0 + 2), (x0 + cell_w - 2, y0 + cell_h - 2), colour, 2)
            cv2.putText(frame, str(rank + 1), (x0 + 6, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)
    for frame, name in zip(frames, ("left", "right")):
        cv2.putText(frame, name, (10, frame.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.hstack(frames))
    return True


def _load(path: Path) -> Tuple[np.ndarray, float, Path, np.ndarray]:
    data = np.load(path)
    video = Path(str(data["video"]))
    keys = data["keyframes"] if "keyframes" in data.files else keyframes(video)
    return data["motion"], float(data["fps"]), video, keys


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("extract", help="decode a video into per-frame cell motion")
    ex.add_argument("video", type=Path)
    ex.add_argument("--out", type=Path, required=True)
    ex.add_argument("--no-hwaccel", action="store_true")
    an = sub.add_parser("analyze", help="lag between two cameras, window by window")
    an.add_argument("left", type=Path)
    an.add_argument("right", type=Path)
    an.add_argument("--out", type=Path, required=True, help="directory for summary.json and drift.png")
    an.add_argument("--label", default="")
    an.add_argument("--window-s", type=float, default=60.0)
    an.add_argument("--hop-s", type=float, default=30.0)
    an.add_argument("--max-lag-s", type=float, default=2.0)
    an.add_argument(
        "--inject-drop",
        action="append",
        default=[],
        metavar="CAMERA:SECONDS:FRAMES",
        help="delete FRAMES from left|right at SECONDS before analysing (checks the probe)",
    )
    args = parser.parse_args(argv)
    if args.cmd == "extract":
        print(json.dumps(extract(args.video, args.out, hwaccel=not args.no_hwaccel)))
        return 0
    left, fps, left_video, left_keys = _load(args.left)
    right, fps_right, right_video, right_keys = _load(args.right)
    left_frames, right_frames = int(left.shape[0]), int(right.shape[0])
    # Keyframes are masked in the recording's own frame numbers, before any injected drop.
    left = mask_keyframes(left.reshape(left_frames, -1), left_keys)
    right = mask_keyframes(right.reshape(right_frames, -1), right_keys)
    injected = []
    for spec in args.inject_drop:
        camera, seconds, count = spec.split(":")
        at = int(round(float(seconds) * fps))
        if camera == "left":
            left = inject_drop(left, at, int(count))
        else:
            right = inject_drop(right, at, int(count))
        injected.append({"camera": camera, "at_s": float(seconds), "frames": int(count)})
    result = analyze(left, right, fps, window_s=args.window_s, hop_s=args.hop_s, max_lag_s=args.max_lag_s)
    summary = summarize(result, fps, left_frames, right_frames)
    summary.update(
        label=args.label,
        left=str(args.left),
        right=str(args.right),
        right_fps=round(fps_right, 4),
        injected_drops=injected,
        keyframe_interval_frames=sorted({int(v) for v in np.diff(left_keys)})[:3],
        keyframes_at_same_frame_numbers=bool(
            np.array_equal(left_keys[: len(right_keys)], right_keys[: len(left_keys)])
        ),
        method={
            "small_size": list(SMALL_SIZE),
            "grid": list(GRID),
            "window_s": args.window_s,
            "hop_s": args.hop_s,
            "max_lag_s": args.max_lag_s,
            "pairs": result["pairs"],
            "pairs_from_s": round(result["pairs_from_frame"] / fps, 1),
        },
        per_window=[w.to_dict(fps) for w in result["windows"]],
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot(result, fps, args.label or args.out.name, args.out / "drift.png")
    if not injected:
        at_s = (result["pairs_from_frame"] + 60 * fps) / fps
        plot_pairs(left_video, right_video, result["pairs"], at_s, args.out / "shared_view_pairs.jpg")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("per_window", "method")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
