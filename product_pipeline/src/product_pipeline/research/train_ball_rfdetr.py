"""Fine-tune the RF-DETR ball detector with phase2i's recipe on a new dataset (phase2j and later).

phase2i was trained in Colab on a Tesla T4 with rfdetr 1.4.3 by this exact call (``Fine_Tune_(RF_DETR)_Aditya.ipynb``):
``RFDETRBase(pretrain_weights=<phase1_hardneg20_best_ema>, num_classes=1)`` then ``train(epochs=6, batch_size=1,
grad_accum_steps=8, lr=2e-5, resolution=728)``; rfdetr widens the head to the dataset's two COCO categories, which
is why phase2i's checkpoint records ``num_classes=2``. Repeating the call with only the dataset changed is the
like-for-like comparison. Each phase starts from that same base, not from the previous phase.

    python -m product_pipeline.research.train_ball_rfdetr --dataset-dir <coco dataset> --output-dir <run dir> \\
        --pretrain-weights <phase1_hardneg20_best_ema.pth> [--device cuda|mps|cpu] [--epochs 6]
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, Dict, List, Optional

# phase2i's notebook call.
PHASE2I_MODEL = {"num_classes": 1}
PHASE2I_TRAIN = {"epochs": 6, "batch_size": 1, "grad_accum_steps": 8, "lr": 2e-5, "resolution": 728}


def train(dataset_dir: Path, output_dir: Path, pretrain_weights: Path, device: str, epochs: int) -> Dict[str, Any]:
    from rfdetr import RFDETRBase

    output_dir.mkdir(parents=True, exist_ok=True)
    train_kwargs = dict(PHASE2I_TRAIN, epochs=epochs)
    record = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "rfdetr": metadata.version("rfdetr"),
        "torch": metadata.version("torch"),
        "machine": platform.platform(),
        "device": device,
        "dataset_dir": str(dataset_dir),
        "pretrain_weights": str(pretrain_weights),
        "model": PHASE2I_MODEL,
        "train": train_kwargs,
    }
    (output_dir / "train_record.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    model = RFDETRBase(pretrain_weights=str(pretrain_weights), device=device, **PHASE2I_MODEL)
    started = time.monotonic()
    model.train(dataset_dir=str(dataset_dir), output_dir=str(output_dir), **train_kwargs)
    record["train_seconds"] = round(time.monotonic() - started, 1)
    record["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    (output_dir / "train_record.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    return record


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Fine-tune the RF-DETR ball detector with phase2i's recipe.")
    parser.add_argument("--dataset-dir", type=Path, required=True, help="COCO dataset with train/valid/test.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pretrain-weights", type=Path, required=True)
    parser.add_argument("--device", default="cuda", choices=["cuda", "mps", "cpu"])
    parser.add_argument("--epochs", type=int, default=PHASE2I_TRAIN["epochs"])
    args = parser.parse_args(argv)
    record = train(args.dataset_dir, args.output_dir, args.pretrain_weights, args.device, args.epochs)
    print(json.dumps(record, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
