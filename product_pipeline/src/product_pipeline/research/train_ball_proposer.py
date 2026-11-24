"""Train the ball proposer heatmap network on ball_proposer_data samples (BALL_PROPOSER_2026_11.md).

Each step takes three frames of a sample's 7-frame strip at a random frame step (1, 2 or 3: the
footage's 30 fps seen at 30, 15 or 10 fps), a random 256-px crop at a random scale (0.75-1.33: other
recording resolutions and fields of view) and a brightness/contrast jitter, and fits a Gaussian peak
at the ball (none on a crop without a ball) with the CenterNet focal loss. Groups listed in the spec's
``dev_groups`` are held out of training and scored after every epoch.

  python -m product_pipeline.research.train_ball_proposer --data DIR --out DIR [--epochs 16]
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ..ball_proposer import STRIDE, build_network, peaks, stack_input
from .ball_proposer_data import CROP, HISTORY

TRAIN_CROP = 256
STEP_WEIGHTS = {1: 0.6, 2: 0.25, 3: 0.15}
SIGMA_CELLS = 1.25


def gaussian_target(size: int, centre: Optional[Tuple[float, float]], sigma: float = SIGMA_CELLS) -> np.ndarray:
    """Heatmap target at stride 4: 1 at the ball's cell, a Gaussian around it, zero without a ball."""
    cells = size // STRIDE
    target = np.zeros((cells, cells), np.float32)
    if centre is None:
        return target
    cx, cy = centre[0] / STRIDE - 0.5, centre[1] / STRIDE - 0.5
    ys, xs = np.mgrid[0:cells, 0:cells].astype(np.float32)
    target = np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * sigma**2)).astype(np.float32)
    ix, iy = int(round(cx)), int(round(cy))
    if 0 <= ix < cells and 0 <= iy < cells:
        target[iy, ix] = 1.0
    return target


def sample_frames(
    strip_rgb: np.ndarray,
    ball_xy: Optional[Sequence[float]],
    rng: random.Random,
    train: bool,
    step: Optional[int] = None,
) -> Tuple[np.ndarray, Optional[Tuple[float, float]]]:
    """Three frames (oldest first) cropped to TRAIN_CROP, and the ball's position in the crop."""
    frames = [strip_rgb[i * CROP : (i + 1) * CROP] for i in range(HISTORY)]
    if step is None:
        step = rng.choices(list(STEP_WEIGHTS), weights=list(STEP_WEIGHTS.values()))[0] if train else 1
    picked = [frames[HISTORY - 1 - 2 * step], frames[HISTORY - 1 - step], frames[HISTORY - 1]]
    ball = (float(ball_xy[0]), float(ball_xy[1])) if ball_xy is not None else None
    if train:
        scale = math.exp(rng.uniform(math.log(0.75), math.log(1.33)))
        size = max(TRAIN_CROP, int(round(CROP * scale)))
        scale = size / CROP
        picked = [
            cv2.resize(f, (size, size), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR) for f in picked
        ]
        if ball is not None:
            ball = (ball[0] * scale, ball[1] * scale)
    size = picked[0].shape[0]
    if ball is not None:
        lo_x, hi_x = max(0, int(ball[0]) - TRAIN_CROP + 8), min(size - TRAIN_CROP, int(ball[0]) - 8)
        lo_y, hi_y = max(0, int(ball[1]) - TRAIN_CROP + 8), min(size - TRAIN_CROP, int(ball[1]) - 8)
        if hi_x < lo_x or hi_y < lo_y:  # a ball at the strip's edge: centre on it as far as possible
            lo_x = hi_x = int(np.clip(ball[0] - TRAIN_CROP / 2, 0, size - TRAIN_CROP))
            lo_y = hi_y = int(np.clip(ball[1] - TRAIN_CROP / 2, 0, size - TRAIN_CROP))
        x0 = rng.randint(lo_x, hi_x) if train else (lo_x + hi_x) // 2
        y0 = rng.randint(lo_y, hi_y) if train else (lo_y + hi_y) // 2
    else:
        x0 = rng.randint(0, size - TRAIN_CROP) if train else (size - TRAIN_CROP) // 2
        y0 = rng.randint(0, size - TRAIN_CROP) if train else (size - TRAIN_CROP) // 2
    picked = [f[y0 : y0 + TRAIN_CROP, x0 : x0 + TRAIN_CROP] for f in picked]
    if ball is not None:
        ball = (ball[0] - x0, ball[1] - y0)
        if not (0 <= ball[0] < TRAIN_CROP and 0 <= ball[1] < TRAIN_CROP):
            ball = None
    if train:
        if rng.random() < 0.5:
            picked = [f[:, ::-1] for f in picked]
            if ball is not None:
                ball = (TRAIN_CROP - 1 - ball[0], ball[1])
        gain, bias = rng.uniform(0.7, 1.3), rng.uniform(-25, 25)
        picked = [np.clip(f.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8) for f in picked]
    return stack_input([np.ascontiguousarray(f) for f in picked]), ball


def focal_loss(logits, target):
    """CenterNet's penalty-reduced focal loss, normalised by the number of balls (at least one)."""
    import torch

    pred = torch.sigmoid(logits).clamp(1e-4, 1 - 1e-4)
    pos = target.eq(1.0).float()
    neg = 1.0 - pos
    pos_loss = torch.log(pred) * (1 - pred) ** 2 * pos
    neg_loss = torch.log(1 - pred) * pred**2 * (1 - target) ** 4 * neg
    return -(pos_loss.sum() + neg_loss.sum()) / pos.sum().clamp(min=1.0)


class StripDataset:
    def __init__(self, root: Path, rows: List[Dict[str, Any]], train: bool, seed: int = 0) -> None:
        self.root = root
        self.rows = rows
        self.train = train
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        row = self.rows[i]
        rng = random.Random(f"{self.seed}:{self.epoch}:{i}") if self.train else random.Random(i)
        strip = cv2.imread(str(self.root / "strips" / row["file"]))[:, :, ::-1]
        if strip.shape[:2] != (HISTORY * CROP, CROP):
            raise ValueError(f"{row['file']}: strip is {strip.shape[:2]}, not {(HISTORY * CROP, CROP)}")
        x, ball = sample_frames(strip, row["ball_xy"], rng, self.train)
        return x, gaussian_target(TRAIN_CROP, ball), 1.0 if ball is not None else 0.0


def evaluate(net, loader, device) -> Dict[str, float]:
    """Dev loss, and on crops with a ball whether the top peak lies within 4 cells (16 working px)."""
    import torch

    net.eval()
    losses, hits1, hits3, n_pos, neg_max = [], 0, 0, 0, []
    with torch.no_grad():
        for x, target, has_ball in loader:
            logits = net(x.to(device))
            losses.append(float(focal_loss(logits, target.to(device))))
            hm = torch.sigmoid(logits)[:, 0].cpu().numpy()
            for h, t, b in zip(hm, target.numpy(), has_ball.numpy()):
                if b > 0.5:
                    n_pos += 1
                    ty, tx = np.unravel_index(np.argmax(t), t.shape)
                    found = peaks(h, 3, 0.0, 4.0)
                    near = [abs(px - tx) <= 4 and abs(py - ty) <= 4 for px, py, _ in found]
                    hits1 += int(bool(near) and near[0])
                    hits3 += int(any(near))
                else:
                    neg_max.append(float(h.max()))
    net.train()
    return {
        "dev_loss": float(np.mean(losses)) if losses else float("nan"),
        "dev_top1": hits1 / max(n_pos, 1),
        "dev_top3": hits3 / max(n_pos, 1),
        "dev_neg_max_median": float(np.median(neg_max)) if neg_max else float("nan"),
    }


def main(argv: Sequence[str] | None = None) -> int:
    import torch
    from torch.utils.data import DataLoader

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="ball_proposer_data output folder")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--width", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args(argv)

    torch.manual_seed(args.seed)
    spec = json.loads((args.data / "spec.json").read_text())
    dev_groups = set(spec.get("dev_groups", []))
    rows = [json.loads(line) for line in (args.data / "samples.jsonl").read_text().splitlines() if line]
    train_rows = [r for r in rows if r["group"] not in dev_groups]
    dev_rows = [r for r in rows if r["group"] in dev_groups]
    train_set = StripDataset(args.data, train_rows, train=True, seed=args.seed)
    dev_set = StripDataset(args.data, dev_rows, train=False)
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.workers,
        drop_last=True,
        persistent_workers=False,
    )
    dev_loader = DataLoader(dev_set, batch_size=64, shuffle=False, num_workers=args.workers)

    device = torch.device(args.device)
    net = build_network(args.width).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * len(train_loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    args.out.mkdir(parents=True, exist_ok=True)
    history = []
    best = None
    for epoch in range(args.epochs):
        train_set.epoch = epoch
        started = time.time()
        losses = []
        for x, target, _ in train_loader:
            loss = focal_loss(net(x.to(device)), target.to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(float(loss.detach()))
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "wall_s": round(time.time() - started, 1)}
        row.update(evaluate(net, dev_loader, device))
        history.append(row)
        print(json.dumps(row), flush=True)
        checkpoint = {
            "state_dict": {k: v.cpu() for k, v in net.state_dict().items()},
            "width": args.width,
            "epoch": epoch,
            "metrics": row,
            "data": str(args.data),
            "train_samples": len(train_rows),
            "dev_samples": len(dev_rows),
        }
        torch.save(checkpoint, args.out / "last.pth")
        if best is None or row["dev_top3"] > best:
            best = row["dev_top3"]
            torch.save(checkpoint, args.out / "best.pth")
    (args.out / "history.json").write_text(json.dumps(history, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
