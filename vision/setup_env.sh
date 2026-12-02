#!/usr/bin/env bash
# Rebuild the vision-track venv (<repo>/.venv-vision) from vision/requirements.lock.txt.
# Usage: bash vision/setup_env.sh            (from anywhere)
#        UV_CACHE_DIR=/some/cache bash vision/setup_env.sh   (override cache)
set -euo pipefail
VISION_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$VISION_ROOT")"
VENV="$REPO_ROOT/.venv-vision"
LOCK="$VISION_ROOT/requirements.lock.txt"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$VISION_ROOT/cache/uv}"
export TMPDIR="${TMPDIR_VISION:-$VISION_ROOT/cache/tmp}"
mkdir -p "$UV_CACHE_DIR" "$TMPDIR"

cd "$REPO_ROOT"
[ -d "$VENV" ] || uv venv --python 3.10 "$VENV"
PY="$VENV/bin/python"

# 1) torch (CUDA 12.1 wheels)
uv pip install --python "$PY" torch==2.1.2 torchvision==0.16.2 \
    --index-url https://download.pytorch.org/whl/cu121
# 2) mmcv prebuilt for cu121/torch2.1 (needs numpy<2)
uv pip install --python "$PY" "numpy<2" mmcv==2.1.0 \
    -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1/index.html
# 3) everything else, pinned; torch/torchvision/triton/mmcv already satisfied
grep -vE '^(torch|torchvision|triton|mmcv)==' "$LOCK" > "$TMPDIR/req.rest.txt"
uv pip install --python "$PY" -r "$TMPDIR/req.rest.txt" \
    --extra-index-url https://download.pytorch.org/whl/cu121 \
    -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1/index.html \
    --index-strategy unsafe-best-match

"$PY" - <<'PY'
import torch, mmcv, mmdet, mmdeploy, onnxruntime as ort
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "devices", torch.cuda.device_count())
print("mmcv", mmcv.__version__, "mmdet", mmdet.__version__, "mmdeploy", mmdeploy.__version__)
print("onnxruntime", ort.__version__, ort.get_available_providers())
PY
