"""Centralized paths, environment loading, and label definitions for KWS track."""
from pathlib import Path
import os
from dotenv import load_dotenv

KWS_ROOT = Path(__file__).resolve().parents[2]  # kws/tools/core/paths.py -> kws/
REPO_ROOT = KWS_ROOT.parent

# Load kws/.env without clobbering explicit shell overrides
load_dotenv(KWS_ROOT / ".env", override=False)

DATA_DIR = KWS_ROOT / "dataset"
CLIPS_DIR = DATA_DIR / "clips"
RAW_TTS_DIR = DATA_DIR / "raw_tts"
STREAMS_DIR = DATA_DIR / "streams"
RUNS_DIR = KWS_ROOT / "runs"
CACHE_DIR = KWS_ROOT / "cache"
REPORTS_DIR = KWS_ROOT / "reports"
CONFIGS_DIR = KWS_ROOT / "tools" / "configs"

SAMPLE_RATE = 16000
CLIP_SECONDS = 2.0
CLIP_SAMPLES = int(SAMPLE_RATE * CLIP_SECONDS)

# Fixed class ordering across all models and evaluations
LABELS = ["other", "subway", "sawasdee"]
LABEL_TO_ID = {name: idx for idx, name in enumerate(LABELS)}
ID_TO_LABEL = {idx: name for idx, name in enumerate(LABELS)}
KEYWORD_LABELS = ["subway", "sawasdee"]
KEYWORD_IDS = [LABEL_TO_ID[k] for k in KEYWORD_LABELS]

MLFLOW_TRACKING_URI = os.environ.get(
    "MLFLOW_TRACKING_URI",
    "sqlite:////mnt/nvme0/auto-finetune/mlruns/mlflow.db",
)
MLFLOW_EXPERIMENT_NAME = os.environ.get("MLFLOW_EXPERIMENT_NAME", "kws-benchmark")
