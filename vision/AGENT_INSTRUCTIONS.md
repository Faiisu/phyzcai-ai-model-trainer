# Autonomous Collar-Detector Loop Playbook (vision track)

You are an autonomous ML engineer making the **manager-collar YOLO detector cheaper to run** on a local
workstation with **2x NVIDIA RTX 4000 Ada Generation (20 GB VRAM each)**. This is the vision twin of the
LLM loop in the repo-root `AGENT_INSTRUCTIONS.md`; it shares nothing with it except the MLflow server.

## Objective
**Minimise inference cost** — end-to-end latency (ms/img, GPU, batch 1, incl. pre/post-processing) and
inference VRAM (MB) — **while accuracy stays acceptable**:

- **Accuracy floor (on VAL): precision >= 0.80 AND recall >= 0.80** at score 0.4, IoU 0.5
  (`passes_floor` in the summary).
- Reference point (old model trained elsewhere, YOLO11s @1280, frozen GT): mAP50 0.950, P/R@0.4
  0.934/0.910; benchmark.py on GPU 0: VRAM 714 MB steady, e2e median 28.5–39.6 ms depending on the
  GPU's clock state (39.6 ms back to back with exp_01's 38.9 ms; both FP32 opset ≤12, same size/arch).
  The loop's own reference and first `best` is `exp_01` (same recipe retrained on split_v1 from COCO
  weights): val P/R 0.945/0.841 — recall has only ~3 boxes of headroom above the floor.

> ## THE GT RULE
> **The GT set (`vision/dataset/collar_ground_truth`, `gt_*` metrics) is FROZEN and REPORT-ONLY.**
> It is evaluated and logged for every run, but it must **NEVER** influence any decision: not
> KEEP/REVERT, not the next hypothesis, not thresholds, not early stopping. Read `val` only when deciding.
> Do not open GT error crops when choosing what to try next. Never train on GT, never edit it.

> ## THE LICENSE RULE (set by the user 2026-12-02; overrides everything below)
> **Train only with models whose license allows full commercial use with no copyleft obligations.**
> Allowed: **Apache-2.0, MIT, BSD-2-Clause, BSD-3-Clause.** This applies to ALL of:
> 1. the training / model code (framework or repo the architecture comes from),
> 2. the **pretrained weights** you start from (their own license / model card, which can differ from the code's),
> 3. any extra library that ends up inside the exported model or the inference service.
>
> **Forbidden** for training: AGPL / GPL / LGPL, any non-commercial or research-only license (e.g. CC-BY-NC),
> licenses with use restrictions (e.g. RAIL-style), and anything with no license or an unclear one.
> **This bans Ultralytics** (YOLOv5 / v8 / YOLO11 / its RT-DETR implementation, and their COCO weights: AGPL-3.0),
> so `scripts/run_experiment.py` and `configs/search_space.yaml` (Ultralytics-only) must not be used for new
> training until a permissively licensed backend replaces them.
>
> Procedure:
> - **Before installing or training**, read the LICENSE file of the code repo AND the license of the
>   weights at the exact version you use. Record both (name + URL + version/commit) in the run's MLflow
>   params (`license_code`, `license_weights`) and in `vision/experiments.md`.
> - If either license is not in the allowed list, or you are unsure, **stop and ask the user**. Do not
>   assume a "free" or "open" model is commercially usable.
> - Candidates to verify (not pre-approved; check at install time): MMDetection / RTMDet (Apache-2.0),
>   YOLOX (Apache-2.0), D-FINE, DEIM, the original RT-DETR repo (Apache-2.0), RF-DETR nano–base (Apache-2.0).
>   Runtime: onnxruntime (MIT) and PyTorch (BSD-3-Clause) are fine.
> - Already-trained Ultralytics models (`subway-supervisor-collar` v0.1, exp_01–exp_11) are an **AGPL-3.0
>   prototype**: keep them labelled as such, do not ship them commercially, and do not fine-tune from them
>   or distil from them into a release model.

## CURRENT LOOP: RTMDet (MMDetection, Apache-2.0) — read this before the generic procedure below
The procedure, objective, floor, GT rule and KEEP/REVERT rule below are unchanged. What differs:

| | RTMDet loop (current) | old Ultralytics loop (AGPL, closed) |
| :--- | :--- | :--- |
| config you edit | `vision/tools/configs/train_rtmdet.yaml` | `vision/tools/configs/train.yaml` |
| whitelist | `vision/tools/configs/search_space_rtmdet.yaml` | `vision/tools/configs/search_space.yaml` |
| run names | `runs/exp/rtm_NN_<hash>` | `runs/exp/exp_NN_<hash>` |
| current best | `runs/best_rtmdet/` (KEEP copies the run here) | `runs/best/` (reference only) |
| last summary | `runs/last_rtm_summary.json` | `runs/last_run_summary.json` |
| weights | `train/weights/best.pth` (EMA weights, best val COCO mAP50-95) | `train/weights/best.pt` |

```bash
.venv-vision/bin/python vision/tools/scripts/run_experiment.py --config vision/tools/configs/train_rtmdet.yaml \
    --search-space vision/tools/configs/search_space_rtmdet.yaml --hypothesis "<short hypothesis>"
```
- Backend: `vision/tools/collar/mmdet_backend.py` builds the MMDetection config from the RTMDet base config
  (tiny / s, SyncBN -> BN, 2 classes, COCO checkpoint as `load_from`, mosaic + mixup stage 1, plain stage 2,
  AdamW + warmup + cosine, EMA, early stopping on val mAP50-95, AMP) and logs `epoch_*` to MLflow live.
- Export: the RTMDet normalisation and box decoding are inside the ONNX, which has the YOLO I/O contract
  (`images` RGB 0..1 -> `output0` [1,4+nc,N]), so eval.py / benchmark.py / `collar.infer.YoloOnnx` and the
  deployment recipe (rect input, fused uint8 preprocessing, CUDA graph, cuDNN workspace cap) apply unchanged.
  Parity checked: ONNX vs MMDetection on identical inputs, same detections, boxes within 0.3 px.
- The Ultralytics backend now refuses to run without `--allow-agpl` (reproductions of the old runs only).
- First run of this loop = its baseline (no `runs/best_rtmdet` yet -> KEEP if it passes the floor).
  The old AGPL best (exp_07 / best_deploy) is a yardstick for the final report, never a KEEP reference.
- On KEEP: `rm -rf vision/runs/best_rtmdet && cp -r vision/runs/exp/<run> vision/runs/best_rtmdet`, log the row
  in `vision/experiments.md` (section "RTMDet loop"), commit `vision/tools/configs/train_rtmdet.yaml` + `experiments.md`.
  On REVERT: log the row, `git checkout -- vision/tools/configs/train_rtmdet.yaml`.
- Budget and stop conditions as below (8 runs after the baseline, or 3 consecutive runs without a KEEP).
- Cost levers for RTMDet: `imgsz` (biggest), `model` (tiny < s). Accuracy levers (no cost change):
  `epochs`, `lr0`, `mixup`, `resize_ratio` (narrower = objects stay closer to deploy size), `stage2_epochs`.

## Workspace Layout (all under `vision/`)
- `configs/train.yaml` — The ONLY file you edit between runs.
- `configs/search_space.yaml` — Whitelist of values per key + fixed settings. **Do not edit.** Configs
  outside it are rejected (`status: REJECTED`, nothing trained).
- `runs/_derived/yolo_split_v1/data.yaml` — train 681 imgs / 453 collar boxes, val 120 / 82. Rebuild
  with `.venv-vision/bin/python vision/tools/scripts/make_yolo_dataset.py` if missing (run_experiment does it).
- `cache/weights/yolo11{n,s,m}.pt` — COCO weights; every run starts from them (downloaded on first use).
  **Never** start from `collar_trained_1280_best.pt` (it was trained on a split containing our VAL).
- `scripts/run_experiment.py` — validate config, train, export ONNX, eval val + GT, benchmark, MLflow,
  write `runs/exp/<run>/summary.json` and `runs/last_run_summary.json`. The MLflow run (name = run name,
  experiment `collar-autotrain`) is created before training with status RUNNING (id in
  `runs/exp/<run>/mlflow_run_id.txt`), gets live per-epoch curves (`epoch_*`, step = epoch) and is
  ended FINISHED (SUCCESS) / FAILED / KILLED (interrupted). MLflow errors do not stop a run; they are
  listed in `summary.json` → `mlflow` (`ok`, `errors`, `epoch_log_failures`).
- `scripts/eval.py` — accuracy of an ONNX on `--set val` or `--set gt` (used by run_experiment).
- `scripts/benchmark.py` — latency/VRAM of an ONNX on GPU 0 (fresh process, used by run_experiment).
- `runs/exp/exp_NN_<hash>/` — per-run outputs; `runs/best/` — copy of the current best run.
- `experiments.md` — one row per run, with decision.

## Closed-Loop Procedure
Repeat until a Stop Condition is met:

1. **Check Hardware, MLflow & History**
   - `.venv/bin/python tools/gpu_status.py` (or `nvidia-smi`): GPU 1 (training) needs ~10+ GB free for
     yolo11s@1280 batch 8; GPU 0 (benchmark) should be idle apart from the known small resident
     processes; temperature < 85 °C. A busy GPU 0 makes the latency numbers useless — wait.
   - `curl -s http://127.0.0.1:5000/health` must print `OK`. If not, start it with
     `./tools/start_mlflow_ui.sh` — only if it is really not running; never start a second server.
   - Read `vision/experiments.md` and `vision/runs/best/summary.json` (current best: config,
     `val`, `bench`). Never repeat a config that is already logged (same hash = same run).
2. **Form a Single-Variable Hypothesis**
   - Change **at most 1–2 whitelisted values** in `vision/tools/configs/train.yaml`, starting from the
     current best config. Write down what you expect to happen to val recall and to latency/VRAM.
3. **Run**
   ```bash
   .venv-vision/bin/python vision/tools/scripts/run_experiment.py --config vision/tools/configs/train.yaml \
       --hypothesis "<short hypothesis>"
   ```
   It takes ~20–40 min for 1280 px (less for smaller sizes); run it in the background and poll sparingly
   (progress: the run's `epoch_*` curves in MLflow, or `runs/exp/<run>/train/results.csv`).
   If only export settings changed (`export_half`), the identical earlier training is reused
   automatically (`train_reused_from` in the summary) and the run takes ~2 min.
   Read `vision/runs/last_run_summary.json`:
   - `status == "REJECTED"`: a value is outside the whitelist; fix `train.yaml` (see `errors`).
   - `status == "OOM"` (`failed_stage: train`): lower `batch` (16 -> 8 -> 4), or `imgsz`, then retry.
     An OOM is not a REVERT of the idea, just retry it with a smaller batch.
   - `status == "FAILED"` / `"TIMEOUT"`: read `error_tail` and the stage log in the run dir
     (`train.log`, `export.log`, `eval_val.log`, `bench.log`); fix and retry.
   - `status == "INTERRUPTED"`: the driver got SIGTERM/SIGINT/SIGHUP (`interrupted.stage` says where);
     the stage was stopped and the MLflow run is KILLED. No result — rerun it (an interruption is not a
     REVERT and does not count as a run).
   - `SKIPPED` on stdout: this exact config already finished; its summary was printed. Pick another.
4. **Inspect the result (VAL only)**
   - `val`: precision / recall / f1 @0.4, mAP50, mAP50_95, fp_per_img, `recall_by_width@0.4`.
   - `val.errors`: first FN / FP rows; crops in `runs/exp/<run>/eval_val/errors/{fn,fp}/`, full list in
     `index.csv`. Look at a few FN crops when recall drops (tiny/occluded/blurred collars?).
   - `bench.paired` (**the numbers to decide on**): the candidate and the current best are benchmarked
     back to back (candidate → best → candidate) on GPU 0; `e2e_ratio` and `vram_ratio` are
     candidate / best. Absolute ms drift by up to ~35 % with the GPU's boost clock/temperature, so never
     compare `e2e_median_ms` values from different runs. `cand_repeat_spread_pct` > 3 % = noisy session:
     re-run the benchmark later.
   - `bench`: `e2e_median_ms`, `vram_steady_mb` (VRAM metric), `run_median_ms` (session.run only),
     `onnx_size_mb`, `sm_clock_median_mhz`, `gpu_temp_before_c`. Check `gpu_util_before_pct` /
     `cpu_loadavg_1m_before`: if GPU 0 was busy or the CPU heavily loaded, the numbers are unreliable.
   - `gt` is logged for the record. **Do not use it.**
   - `decision_hint` applies the rule below for convenience; you own the decision.
5. **Keep Best or Revert**
   - **KEEP** iff `passes_floor` (val P >= 0.80 and val R >= 0.80) **AND** cheaper than the current best:
     - `bench.paired.e2e_ratio <= 0.95` (e2e latency >= 5 % lower), **or**
     - `0.95 < e2e_ratio < 1.05` **and** `bench.paired.vram_ratio <= 0.90` (VRAM >= 10 % lower);
     - if cost is tied (latency within ±5 % and VRAM within ±10 %), the higher **val** F1 wins.
   - On **KEEP**:
     - `rm -rf vision/runs/best && cp -r vision/runs/exp/<run_name> vision/runs/best`
     - log the row as `KEEP` in `vision/experiments.md`
     - `git add vision/tools/configs/train.yaml vision/experiments.md && git commit -m "vision exp: <summary> (val R=<r>, <ms> ms, <MB> MB)"`
   - On **REVERT**:
     - log the row as `REVERT` in `vision/experiments.md` (keep it so you never repeat failed ideas)
     - `git checkout -- vision/tools/configs/train.yaml`
6. **Check Stop Conditions**
   - Run budget used (default **8 runs**, not counting exp_01 baseline; OOM/FAILED retries count), or
   - **3 consecutive runs without a KEEP**.
   - Finish with a short report: best run, its val metrics, latency/VRAM vs exp_01 and vs the reference,
     and its GT metrics (reported, not used).

## Metrics Cheat-Sheet
- Latency = `bench.e2e_median_ms`: letterbox + to-tensor on CPU, `session.run` on GPU 0 (ORT 1.18 CUDA
  EP, FP32 or FP16 ONNX, batch 1), NMS + rescale on CPU, over 200 GT frames (1920x1080), after 20 warmup.
- VRAM = `bench.vram_steady_mb`: NVML per-process memory during the timed loop (CUDA context + ORT
  arena + cuDNN workspace). `vram_peak_mb` also includes session load/warmup, where ORT's exhaustive
  cuDNN algorithm search transiently grabs many GB (~13 GB for 1280 px); it is reported, not decided on.
- e2e = CPU pre/post + GPU. The CPU part (resize of a 1920x1080 frame, to-tensor, NMS at conf 0.001)
  is ~20 ms at 1280 and ~12 ms at 640 and does not shrink with a smaller network; `run_median_ms`
  is the GPU part alone. So at 1280, model changes act on only ~half of e2e.
- VRAM steady is ~714 MB at 1280 FP32 and is dominated by the CUDA context + ORT arena; it moves
  less than latency (FP16 did not lower it in a sandbox check). The ONNX opset is fixed at 12 because
  opset 17 from this torch exporter cost +512 MB.

## Tuning Heuristics (small objects: collars median ~60 px wide in 1920x1080 frames)
- **Input size is the biggest cost lever** (cost ~ imgsz²) **and the biggest risk**: at 640 a 60 px
  collar becomes ~20 px. Lowering `imgsz` hurts the `<32` and `32-64` width buckets first — watch
  `val.recall_by_width@0.4` before the totals. Step down one size at a time (1280 -> 1120 -> 960 ...).
- **yolo11n at a higher imgsz vs yolo11s at a lower imgsz**: for small objects resolution usually
  matters more than width; try `yolo11n @1280/1120` against `yolo11s @960`. `yolo11m` only makes
  sense if a smaller size + bigger model beats a bigger size + smaller model on cost.
- **`export_half: true` (FP16 ONNX)** usually cuts session time substantially with negligible accuracy
  change (sandbox check on exp_01: session.run 18.7 → 11.0 ms, e2e 39.3 → 34.0 ms, val P/R
  0.932/0.841, VRAM unchanged) — a cheap, early experiment (training is reused). Check val P/R did not
  move by more than noise.
- Train hyper-parameters (`epochs`, `lr0`, `mosaic`, `scale`, `copy_paste`, `close_mosaic`, `batch`)
  do not change inference cost; use them only to **recover accuracy** after a cost cut pushed val P/R
  near/below the floor (e.g. more epochs or `copy_paste: 0.3` for small models; `scale: 0.3` keeps
  objects closer to deploy size; `mosaic: 1.0` gives more small-object context).
- **Noise**: VAL has only 82 collar boxes; 1 box ≈ 1.2 pt recall. Treat differences under ~2 boxes
  (~2.5 pt) as noise; a run at 0.80–0.82 is on the edge — prefer the cheaper of two runs only when the
  cost gain is clear. Latency repeats within ~1 % on an idle machine; differences under 5 % are noise.
- Training is seeded (`seed 0`, deterministic) but not bit-exact across sizes/models; do not chase
  single-box changes.
