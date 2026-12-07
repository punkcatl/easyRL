"""Location of the LAFAN1 G1 motion data (kept outside the repository: CC BY-NC-ND 4.0).

Set ``LAFAN1_G1_DIR`` to override; the default is ``<repo_root>/../data/lafan1_g1``,
i.e. a ``data/`` directory next to the repository checkout.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
LAFAN1_G1_DIR = Path(os.environ.get("LAFAN1_G1_DIR", REPO_ROOT.parent / "data" / "lafan1_g1"))
RAW_DIR = LAFAN1_G1_DIR / "raw"
NPZ_DIR = LAFAN1_G1_DIR / "npz"
