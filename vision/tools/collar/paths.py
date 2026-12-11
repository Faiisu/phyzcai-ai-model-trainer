"""Project paths and .env loading. Import this first in every entry point.

Everything is derived from this file's location: ROOT is the vision/ directory
(vision/tools/collar/paths.py -> vision/). Nothing is hard-coded to an absolute path.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]           # vision/tools/collar/paths.py -> vision/
REPO_ROOT = ROOT.parent                              # <repo> (auto-finetune)
DATA = ROOT / "dataset"
LABELLED = DATA / "collar_labelled_data"
GT = DATA / "collar_ground_truth"                    # FROZEN: evaluate only, never train/tune on it
BASELINES = ROOT / "baselines"
RUNS = ROOT / "runs"
MLRUNS = ROOT / "mlruns"
CACHE = ROOT / "cache"
SPLITS = ROOT / "dataset" / "splits"
CONFIGS = ROOT / "tools" / "configs"
DERIVED = RUNS / "_derived"          # generated COCO files for mmdet

CLASSES = ("Manager_Collar", "Manager_ sleeve")   # keep identical to label_map.txt
COLLAR = 0


def load_env() -> None:
    """Load vision/.env into os.environ (existing variables win).

    Values may use the ${VISION_ROOT} placeholder, expanded to ROOT.
    """
    os.environ.setdefault("VISION_ROOT", str(ROOT))
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = v.strip().strip('"').strip("'").replace("${VISION_ROOT}", str(ROOT))
        os.environ.setdefault(k.strip(), v)
    for k in ("TMPDIR", "UV_CACHE_DIR", "TORCH_HOME", "HF_HOME"):
        if os.environ.get(k):
            Path(os.environ[k]).mkdir(parents=True, exist_ok=True)
    MLRUNS.mkdir(parents=True, exist_ok=True)


load_env()
