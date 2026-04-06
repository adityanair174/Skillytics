#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
PRODUCT_PIPELINE_SRC = REPO_ROOT / "product_pipeline" / "src"
sys.path.insert(0, str(PRODUCT_PIPELINE_SRC))

from product_pipeline.wiki_audit_autodraft import main


if __name__ == "__main__":
    raise SystemExit(main())
