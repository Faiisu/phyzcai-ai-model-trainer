#!/usr/bin/env bash
# Rebuild the vision-track venv (<repo>/.venv-vision) from vision/tools/requirements.lock.txt.
# Usage: bash vision/tools/setup_env.sh            (from anywhere)
#        UV_CACHE_DIR=/some/cache bash vision/tools/setup_env.sh   (override cache)
set -euo pipefail
VISION_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # vision/tools/setup_env.sh -> vision/
REPO_ROOT="$(dirname "$VISION_ROOT")"
VENV="$REPO_ROOT/.venv-vision"
LOCK="$VISION_ROOT/tools/requirements.lock.txt"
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
# 3) onnxruntime-gpu 1.18.0 CUDA-12 build (CUDA 12 + cuDNN 8.9, same as torch 2.1.2+cu121).
#    NOT from PyPI: PyPI 1.18.x is the CUDA 11.8 build; the CUDA-12 feed's 1.18.1+ needs cuDNN 9.
#    --no-deps: its deps (numpy, protobuf, flatbuffers, coloredlogs, sympy, packaging) are in the lock.
ORT_CUDA12_INDEX=https://aiinfra.pkgs.visualstudio.com/PublicPackages/_packaging/onnxruntime-cuda-12/pypi/simple/
uv pip install --python "$PY" --no-deps onnxruntime-gpu==1.18.0 --index-url "$ORT_CUDA12_INDEX"
# 4) everything else, pinned (incl. ultralytics==8.4.218 and nvidia-{cuda-runtime,curand,cufft}-cu12,
#    which collar/infer.py preloads for ORT). torch/torchvision/numpy/triton held by constraints.
grep -vE '^(torch|torchvision|triton|mmcv|onnxruntime-gpu)==' "$LOCK" > "$TMPDIR/req.rest.txt"
grep -E '^(torch|torchvision|triton|numpy)==' "$LOCK" > "$TMPDIR/req.constraints.txt"
uv pip install --python "$PY" -r "$TMPDIR/req.rest.txt" -c "$TMPDIR/req.constraints.txt" \
    --extra-index-url https://download.pytorch.org/whl/cu121 \
    -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1/index.html \
    --index-strategy unsafe-best-match
uv pip check --python "$PY"

cd "$VISION_ROOT/tools"   # so `from collar import infer` resolves
YOLO_CONFIG_DIR="$VISION_ROOT/cache/ultralytics" "$PY" - <<'PY'
import torch, mmcv, mmdet, mmdeploy, ultralytics, onnxruntime as ort, onnx
from onnx import helper, TensorProto
from collar import infer
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "devices", torch.cuda.device_count())
print("mmcv", mmcv.__version__, "mmdet", mmdet.__version__, "mmdeploy", mmdeploy.__version__, "ultralytics", ultralytics.__version__)
print("onnxruntime", ort.__version__, ort.get_available_providers())
# real CUDA session (infer._session raises if it would fall back to CPU)
import tempfile, os
g = helper.make_graph([helper.make_node("Relu", ["x"], ["y"])], "g",
                      [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 8, 8])],
                      [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3, 8, 8])])
f = os.path.join(tempfile.mkdtemp(), "relu.onnx")
onnx.save(helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)]), f)
print("ORT session providers", infer._session(f, 0).get_providers())
PY
