"""Pin the product_pipeline package under test to THIS checkout.

Most test files import product_pipeline directly; without this, files that
lack their own sys.path insert silently import whichever installed (editable)
copy pip resolves — which can be a different checkout with different code.
That made several tests pass or fail depending on execution order and on
which git worktree ran them. Inserting src/ ahead of site-packages makes
every test exercise the code in this tree, standalone or in any order.
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
