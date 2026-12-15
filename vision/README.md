# Vision track: collar object detection

A separate track inside auto-finetune for training and evaluating an object detector
for "manager collar" in store-camera frames (RTMDet / mmdet 3.x, deployed as an mmdeploy
ONNX `.nam` package). It has its own venv (`.venv-vision`), env file (`vision/.env`) and
MLflow: shares the repo-wide MLflow server/UI/MCP (tools/) (experiment `collar-autotrain`); otherwise it shares nothing with the other tracks;
do not use the LLM `.venv`, `.env`, `mlruns` or `outputs` from here.

Merged on 2026-12-02 from the old standalone project `/mnt/data/workspaces/collar-autotrain`
(kept until the user approves deletion).

## Layout

```
.venv-vision/            uv venv, python 3.10 (gitignored; rebuild with vision/tools/setup_env.sh)
vision/
  tools/
    collar/              python package: paths.py (ROOT = vision/, loads .env), data.py
    scripts/             collar entry points (see import convention below)
    configs/             mmdet configs (tracked)
    persondet/           person-detection experiment scripts (run from vision/, see below)
    table_analyze/       dining table analysis pipeline (RF-DETR ONNX + FSM + demo renderer; see reports/table_analyze_design.md)
    requirements.lock.txt  exact package versions (uv pip freeze)
    setup_env.sh         rebuilds .venv-vision from the lock
  dataset/               (gitignored except splits/)
    splits/              split_vN.json (tracked)
    collar_labelled_data/, collar_ground_truth/   collar images (806 / 200)
    label-reviewed-dataset/   person-detection GT (frozen; Customer/Employee boxes) + .zip
    subway-footage/           raw CCTV recording + frames (see its DATA_GUIDE.md) + .zip
  model/                 packaged models (binaries gitignored, published on Hugging Face)
    subway-supervisor-collar/       collar detector (HF faiisu/subway-supervisor-collar)
    subway-cctv-person-detector/    RF-DETR Small person detector (HF faiisu/subway-cctv-person-detector)
    subway_emp_cus_detect/          RTMDet Employee/customer detector (HF faiisu/subway_emp_cus_detect)
  .env                   vision env (TMPDIR/caches/MLflow/CUDA), uses ${VISION_ROOT}
  baselines/             (gitignored) the two production .nam packages + unzipped dirs
  runs/                  (gitignored) training outputs; runs/_derived = generated COCO jsons;
                         runs/persondet = person-detection results (gt_all.json, zero-shot jsons, dfineL)
  reports/, experiments.md   collar experiment history
  mlruns/                (gitignored, unused) runs are logged to the shared MLflow server instead
  cache/                 (gitignored) uv, torch, hf caches and tmp; cache/persondet = person-det weights/caches
.venv-det/, .venv-rf/    (inside vision/, gitignored) person-detection venvs (HF D-FINE / mmdet, RF-DETR)
```

Person detection scripts use paths relative to `vision/`, so run them from there, for example
`cd vision && .venv-rf/bin/python tools/persondet/verify_onnx.py`.

## Environment

```bash
bash vision/tools/setup_env.sh                 # (re)build .venv-vision; idempotent
source .venv-vision/bin/activate         # optional; or call .venv-vision/bin/python directly
```

Stack: torch 2.1.2+cu121 (bundles cuDNN 8.9.2 + cuBLAS 12.1 in torch/lib), torchvision 0.16.2,
ultralytics 8.4.218 (YOLO11; same version the existing collar models were trained with),
mmcv 2.1.0 (openmmlab cu121/torch2.1 wheel), mmengine 0.10.7, mmdet 3.3.0, mmdeploy 1.3.1,
onnxruntime-gpu 1.18.0 **CUDA-12 build**, mlflow 2.22.5, numpy 1.26.4.

ONNX Runtime on GPU:
- `onnxruntime-gpu==1.18.0` comes from the CUDA-12 feed
  (`https://aiinfra.pkgs.visualstudio.com/PublicPackages/_packaging/onnxruntime-cuda-12/pypi/simple/`).
  Do not take it from PyPI (1.18.x there is the CUDA 11.8 build and needs libcublasLt.so.11), and
  do not upgrade to 1.18.1 or newer (CUDA-12 builds from 1.18.1 on need cuDNN 9; torch 2.1.2 uses cuDNN 8.9).
- `collar.infer.preload_cuda_libs()` loads the CUDA libs from the venv only (never /usr/local/cuda),
  with ctypes RTLD_GLOBAL, before the session is created: `import torch` loads torch/lib's
  libcudnn*.so.8 and libcublas(Lt).so.12; libcudart.so.12, libcurand.so.10 and libcufft.so.11 come
  from the pip wheels nvidia-{cuda-runtime,curand,cufft}-cu12 (site-packages/nvidia/*/lib).
- `collar.infer._session(path, device)` raises if CUDA was requested but the session would run
  CPU-only (no silent fallback). Use `eval.py --gpu -1` to run on CPU on purpose.

Ultralytics: set `YOLO_CONFIG_DIR=$VISION_ROOT/cache/ultralytics` (settings.json, and Arial.ttf
if plotting during training needs it) so nothing gets written to ~/.config. Local weights are in
`vision/cache/weights/` (`yolo11s.pt`, `collar_trained_1280_best.pt`, copied from
~/workspaces/vision_model_training).

`import collar.paths` (done by `collar.data` too) loads `vision/.env` with
`os.environ.setdefault`, so variables already set in the shell win. `${VISION_ROOT}` in
`.env` expands to the absolute `vision/` directory, so the tree can be moved freely.
MLflow: shared by all tracks. Start the UI with `./tools/start_mlflow_ui.sh` (port 5000) and open the `collar-autotrain` experiment; agents use `./tools/start_mlflow_mcp.sh`. Vision code logs over HTTP (`MLFLOW_TRACKING_URI=http://127.0.0.1:5000`), so the UI server must be running during training.
`run_experiment.py` creates its MLflow run before training and logs per-epoch `epoch_*` curves live (status RUNNING until the run ends).

## Import convention

`vision/` is the import root (the `collar` package lives directly in it). Every script in
`vision/tools/scripts/` starts with this bootstrap, so it runs from any working directory:

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # vision/
from collar import paths, data                                 # paths loads vision/.env
```

Run scripts as `.venv-vision/bin/python vision/tools/scripts/<name>.py`. For ad-hoc use:
`cd vision && ../.venv-vision/bin/python -c "from collar import data; ..."`.

## Data API (`collar.data`)

- `load(dataset_dir) -> list[Sample]`; `Sample(sample_id, image, width, height, source, camera, ts, boxes)`,
  `boxes = [[x1, y1, x2, y2, cls], ...]` in pixels. Boxes come from `annotations.jsonl`
  (`collar_boxes` + `sleeve_boxes`) and every load is cross-checked against `annotations_coco.json`.
  Expected: `load(paths.LABELLED)` 806 samples / 540 collar boxes; `load(paths.GT)` 200 / 156.
- `ts` is naive Asia/Bangkok local time: the `ts_bkk` row field when present, else parsed from
  the filename (`YYYYMMDD_HHMMSSmmm_...` or `YYYYMMDDTHHMMSS_ffffff_camN_...`). All rows parse.
- `make_split()`, `split_summary()`, `load_split(name)` (reads `splits/<name>.json`),
  `to_coco()`, `write_coco_files(split_name)` (writes `runs/_derived/*.json`), `eval_set(name)`.

## Deployment build (no retraining)

`vision/runs/best_deploy/` (gitignored like `runs/best`) holds the deployable ONNX + `deploy.json` + README:
exp_07 weights re-exported at 384x640 with the preprocessing fused into the graph
(`scripts/export_deploy.py --imgsz 384 640 --fuse-pre`), ORT CUDA options `cudnn_conv_use_max_workspace=0`,
`enable_cuda_graph=1`, IOBinding (`--gpu-pre ort`). Load it with `collar.infer.load_deploy(dir)`.
`eval.py` / `benchmark.py` take the deploy flags `--conf`, `--cuda-opt KEY=VALUE`, `--gpu-pre`; their defaults
are the training-loop setup, so earlier numbers reproduce. `scripts/deploy_experiment.py` compares two deploy
configs (val + GT report-only + alternating benchmarks + MLflow run tagged `phase=deploy`). Results:
`experiments.md`, section "Deployment phase".

## Rules

1. **The GT set `vision/dataset/collar_ground_truth` is FROZEN.** Evaluate on it only. Never
   train on it, never use it for model selection/early stopping/threshold tuning, never edit it.
   Model selection uses the `val` part of a split of `collar_labelled_data`.
2. **Deploy score threshold default: 0.4** (report metrics at 0.4 alongside mAP).
3. **Baselines** (`vision/baselines/Subway_collar.nam`, `vision/baselines/261111_trilling_collar.nam`):
   both are RTMDet-s exported with mmdeploy 1.3.1 to ONNX (onnxruntime, FP32, static input
   `1x3x640x640`, outputs `dets [1,N,5]` + `labels [1,N]`). NMS is baked into the graph:
   score 0.05 / IoU 0.5 / keep_top_k 100 (`detail.json` -> `post_processing`). The
   `test_cfg` in `pipeline.json` (score_thr 0.001, IoU 0.65) is NOT what the ONNX runs.
   Preprocess: keep-ratio resize to 640, pad 114.
4. **Classes:** `0 Manager_Collar`, `1 "Manager_ sleeve"` (with the space). Keep both, in this
   order and spelling, for `label_map.txt` compatibility, even though the current data has
   no sleeve boxes.
5. Splits are tracked in `vision/dataset/splits/`; once a split is used for a reported result, do not
   overwrite it, make a new version.
6. Heavy files stay in the gitignored dirs above; never commit data, models, venvs or caches.
