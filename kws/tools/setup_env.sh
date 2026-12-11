#!/usr/bin/env bash
# Rebuild the KWS (keyword spotting) venv at /mnt/nvme0/auto-finetune/venv-kws (symlinked to .venv-kws).
set -euo pipefail
KWS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # kws/tools/setup_env.sh -> kws/
REPO_ROOT="$(dirname "$KWS_ROOT")"
NVME_BASE="/mnt/nvme0/auto-finetune"
VENV_TARGET="$NVME_BASE/venv-kws"
VENV_LINK="$REPO_ROOT/.venv-kws"

export UV_CACHE_DIR="${UV_CACHE_DIR:-$NVME_BASE/uv_cache}"
export TMPDIR="${TMPDIR:-$NVME_BASE/tmp}"
mkdir -p "$UV_CACHE_DIR" "$TMPDIR" "$NVME_BASE/kws"/{data,runs,cache}

ln -sfn "$NVME_BASE/kws/data" "$KWS_ROOT/dataset"
ln -sfn "$NVME_BASE/kws/runs" "$KWS_ROOT/runs"
ln -sfn "$NVME_BASE/kws/cache" "$KWS_ROOT/cache"

[ -d "$VENV_TARGET" ] || uv venv --python 3.12 "$VENV_TARGET"
ln -sfn "$VENV_TARGET" "$VENV_LINK"
PY="$VENV_LINK/bin/python"

uv pip install --python "$PY" \
  torch==2.15.0 torchaudio==2.11.1 \
  --index-url https://download.pytorch.org/whl/cu132 \
  --extra-index-url https://pypi.org/simple

uv pip install --python "$PY" \
  transformers accelerate safetensors huggingface-hub \
  onnx onnxscript onnxruntime-gpu \
  soundfile scipy librosa scikit-learn pyyaml python-dotenv mlflow pynvml rapidfuzz tqdm tabulate matplotlib

uv pip install --python "$PY" --no-deps openwakeword
uv pip install --python "$PY" vachanatts "kokoro>=0.9.4" "misaki[en]" \
  https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl

# Ensure onnxruntime-gpu owns onnxruntime (vachanatts depends on cpu onnxruntime)
uv pip uninstall --python "$PY" onnxruntime || true
uv pip install --python "$PY" --reinstall --no-deps onnxruntime-gpu

echo "KWS environment ready at $VENV_LINK"
