# Collar YOLO Experiment Log

Objective: minimise inference latency (e2e ms/img, GPU 0, batch 1) and VRAM, subject to **val** P >= 0.80
and R >= 0.80 @ score 0.4, IoU 0.5. Decisions use VAL only; GT columns are **report only**.
Playbook: `vision/AGENT_INSTRUCTIONS.md`. Reference (old model, not a loop row): YOLO11s @1280 FP32,
GT mAP50 0.950, GT P/R@0.4 0.934/0.910, VRAM 714 MB, e2e 39.6 ms when benchmarked back to back with exp_01
(28.5 ms earlier the same day at a higher GPU clock: compare latency only within a session, via `bench.paired`).
Latency column = the run's own `bench.e2e_median_ms`; decisions use `bench.paired.e2e_ratio` / `vram_ratio`.

| Run # | Run Name | Hypothesis / Change | model | imgsz | half | val P@0.4 | val R@0.4 | val mAP50 | latency ms (e2e median) | VRAM MB | GT R@0.4 (report only) | Decision |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | exp_01_0ddbd8f5 | baseline: retrain yolo11s@1280 on split_v1 from COCO weights (60 ep, b8, lr0 0.002, AdamW; ONNX opset 12 FP32) | yolo11s | 1280 | false | 0.945 | 0.841 | 0.895 | 38.9 | 714 | 0.904 | BASELINE (KEEP, passes floor) |
| 2 | exp_02_3a082c30 | export_half true (FP16 ONNX, training reused). session.run 8.6 vs 13.9 ms (-38 %), but paired e2e_ratio 0.958 (spread 13.8 % = noisy); interleaved re-bench x3: FP16 e2e 28.0/31.2/30.7 vs FP32 28.5/28.3/28.3 ms (FP16 e2e has higher CPU-side variance) | yolo11s | 1280 | true | 0.932 | 0.841 | 0.893 | 29.5 | 718 | 0.904 | REVERT (cost tie: e2e within ±5 %, VRAM +0.6 %; val F1 0.885 < 0.890) |
| 3 | exp_03_49a85d3e | imgsz 1280 -> 960 (FP32). Paired e2e 18.1 vs 39.3 ms (ratio 0.462, spread 0.7 %), session.run 10.6 vs 18.9 ms; recall_by_width identical to exp_01 (<32: 4/8) | yolo11s | 960 | false | 0.896 | 0.841 | 0.882 | 18.2 | 714 | 0.949 | KEEP (e2e -54 %, passes floor) |
| 4 | exp_04_6abef1ad | imgsz 960 -> 800 (FP32). Paired e2e 12.9 vs 18.5 ms (ratio 0.697, spread 2.3 %), session.run 8.1 vs 10.6 ms; val R +2 boxes (within noise; <32: 6/8) | yolo11s | 800 | false | 0.934 | 0.866 | 0.891 | 12.7 | 714 | 0.910 | KEEP (e2e -30 %, passes floor) |
| 5 | exp_05_dc610638 | imgsz 800 -> 640 (FP32). Paired e2e 9.5 vs 13.1 ms (ratio 0.728, spread 5.6 %: noisy but far beyond threshold), VRAM 456 vs 716 MB (ratio 0.637); val R -2 boxes vs exp_04 (noise; <32: 4/8, same as exp_01) | yolo11s | 640 | false | 0.920 | 0.841 | 0.878 | 9.3 | 456 | 0.936 | KEEP (e2e -27 %, VRAM -36 %, passes floor) |
| 6 | exp_06_af4063d4 | model yolo11s -> yolo11n @640 (FP32). Paired e2e 8.2 vs 9.4 ms (ratio 0.865, spread 0.3 %), VRAM 392 vs 456 MB (ratio 0.860), session.run 4.9 vs 6.3 ms; val R -2 boxes (67/82, only 1 box above floor; <32: 3/8), best_epoch 54/60 (still improving) | yolo11n | 640 | false | 0.918 | 0.817 | 0.851 | 8.1 | 392 | 0.859 | KEEP (e2e -13.5 %, VRAM -14 %, passes floor; recall on the edge) |
| 7 | exp_07_998e4ea1 | yolo11n@640 epochs 60 -> 120 (early-stopped at 107, best_epoch 77; inference graph identical). Paired e2e ratio 0.965, vram_ratio 1.245 (488 vs 392). Interleaved re-bench x3: e2e 8.15/8.10/8.08 vs 7.97/8.16/8.07 ms; VRAM steady 392/488/392 vs 264/264/392 MB, i.e. steady VRAM of identical-shape graphs jumps in ~100 MB steps between sessions (cuDNN workspace choice) = noise, not model cost | yolo11n | 640 | false | 0.932 | 0.829 | 0.875 | 8.1 | 488 | 0.872 | KEEP (cost tie: same graph, e2e within ±5 %, VRAM diff is session noise; val F1 0.877 > 0.865, recall margin 2 boxes vs 1) |
| 8 | exp_08_c70f2589 | export_half true on exp_07 training (reused). session.run 4.2 vs 4.8 ms (-12 %) but paired e2e 9.6 vs 8.0 ms (ratio 1.194, spread 9.9 %): the CPU-side uint8->fp16 input conversion costs more than the GPU saves at 640 and adds variance (same pattern as exp_02); val identical | yolo11n | 640 | true | 0.932 | 0.829 | 0.875 | 9.1 | 494 | 0.872 | REVERT (e2e +19 %) |
| 9 | exp_09_157e796c | yolo11n@640/120ep mosaic 0.5 -> 1.0 (no inference change). Paired e2e ratio 1.005, vram_ratio 1.00; val +1 TP but +3 FP (<32: 3/8) | yolo11n | 640 | false | 0.896 | 0.841 | 0.871 | 8.2 | 392 | 0.910 | REVERT (cost tie; val F1 0.868 < 0.877) |

## Deployment phase (no retraining, model = exp_07 weights)

Same weights as exp_07_998e4ea1 (`runs/best/train/weights/best.pt`); only the ONNX export / ORT session /
pre- and post-processing change. Driver: `vision/scripts/deploy_experiment.py` (candidate vs reference =
the current kept deploy config): `eval.py --set val` for both (decision), `--set gt` for the candidate
(report only), then `benchmark.py` on GPU 0 alternating cand/ref for 3 rounds (AB, BA, AB), each a fresh
process. Cost columns = median of the 3 per-process medians, with spread = (max - min) / median, and the
reference's numbers from the same session in brackets. "dets@0.4" compares the candidate's detections
>= 0.4 on val with the reference's (count/labels per image and max box difference). Each row is an MLflow
run `deploy_<name>` (tag `phase=deploy`). Outputs: `vision/runs/deploy/<name>/summary.json`.
KEEP rule as in the loop (e2e >= 5 % lower, or tie and VRAM >= 10 % lower), plus: val TP/FP must not change.

| # | change | val P | val R | TP/FP | e2e ms (median, spread) | session.run ms | steady VRAM MB | peak VRAM MB | load s | decision |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| D1a | ORT CUDA `cudnn_conv_algo_search=HEURISTIC` + `arena_extend_strategy=kSameAsRequested` (ref = exp_07 defaults: EXHAUSTIVE, kNextPowerOfTwo, max workspace) | 0.932 | 0.829 | 68/5 (ref 68/5; boxes differ <= 0.02 px) | 8.08, 1.4 % (ref 6.92, 0.6 %) | 4.79 (ref 3.66) | 486 x3 (ref 392 x3) | 486 (ref 2506) | 1.21 (ref 1.21) | REVERT (e2e +17 %, session.run +31 %: heuristic picks slower conv algos; steady VRAM higher) |
| D1b | `cudnn_conv_algo_search=DEFAULT` + `kSameAsRequested` | 0.932 | 0.829 | 68/5 (ref 68/5; <= 0.02 px) | 8.21, 1.5 % (ref 6.90, 1.2 %) | 4.97 (ref 3.64) | 486 x3 (ref 490/488/392) | 486 (ref 2476) | 1.21 (ref 1.19) | REVERT (e2e +19 %) |
| D1c | EXHAUSTIVE kept, `cudnn_conv_use_max_workspace=0` + `kSameAsRequested` | 0.932 | 0.829 | 68/5 (ref 68/5; <= 0.01 px) | 6.93, 0.6 % (ref 6.87, 1.3 %) | 3.59 (ref 3.60) | 288 x3 (ref 392 x3) | 290 (ref 2506) | 1.20 (ref 1.21) | superseded by D1e (same latency, steady 288 vs 264) |
| D1d | `arena_extend_strategy=kSameAsRequested` only | 0.932 | 0.829 | 68/5 (ref 68/5; <= 0.01 px) | 6.92, 1.0 % (ref 6.94, 0.4 %) | 3.63 (ref 3.63) | 492 x3 (ref 392 x3) | 2478 (ref 2506) | 1.20 (ref 1.20) | REVERT (no gain: the load peak and the steady jumps come from the cuDNN max workspace, not the arena) |
| D1e | `cudnn_conv_use_max_workspace=0` only (EXHAUSTIVE, default arena) | 0.932 | 0.829 | 68/5 (ref 68/5; <= 0.01 px) | 6.95, 1.7 % (ref 7.07, 2.1 %) | 3.61 (ref 3.76) | **264 x3** (ref 488/392/488) | **296** (ref 2474) | 1.21 (ref 1.20) | **KEEP** (latency tie, steady VRAM -46 % vs 488 / -33 % vs 392 and now stable, load-time peak -88 %; TP/FP unchanged) |
| D2 | pre-NMS conf 0.001 -> 0.25 (on D1e; ref = D1e) | 0.932 | 0.829 | 68/5 (ref 68/5; <= 0.01 px) | 6.92, 0.7 % (ref 6.94, 0.8 %) | 3.64 (ref 3.67) | 264 x3 (ref 264 x3) | 296 (ref 296) | 1.20 (ref 1.19) | REVERT for now (no measurable gain: NMS on ~8400 candidates is cheap next to pre-processing; val mAP50 0.875 -> 0.807 as expected, dets >= 0.4 unchanged). Re-tested on top of D4 |
| D3 | same best.pt re-exported (`export_deploy.py`) at static **384x640** (HxW); 1920x1080 -> 640x360 + 12 px pad top/bottom (centered letterbox); on D1e, ref = D1e at 640x640 | 0.932 | 0.829 | 68/5 (ref 68/5; same count per image, boxes differ <= 2.2 px, scores <= 0.07) | 5.55, 2.8 % (ref 6.88, 2.9 %) | 3.27 (ref 3.55) | 264 x3 (ref 264 x3) | 296 (ref 296) | 1.19 (ref 1.21) | **KEEP** (e2e -19 %: smaller resize output / tensor / H2D copy and 5040 vs 8400 anchors; val TP/FP identical, mAP50 0.873 vs 0.875) |
| D4a | `--gpu-pre resize_cpu`: cv2 resize on CPU (uint8), upload the 360x640 uint8 image, pad / BGR->RGB / /255 on GPU (torch) into a fixed device buffer, ORT IOBinding (pinned-host D2H of the output); on D3, ref = D3 (CPU path) | 0.932 | 0.829 | 68/5 (ref 68/5; <= 0.01 px) | 3.80, 3.0 % (ref 5.50, 1.4 %) | 2.88 (ref 3.23; GPU path = run_with_iobinding + D2H) | 308 x3 (ref 264 x3) | 340 (ref 296) | 1.24 (ref 1.20) | **KEEP** (e2e -31 %; VRAM +44 MB from torch's CUDA kernels/allocator, accepted for the latency win) |
| D4b | `--gpu-pre full`: upload the full 1920x1080 uint8 frame, torch bilinear resize (rounded) on GPU; ref = D3 | 0.932 | 0.829 | 68/5 (ref 68/5; <= 0.01 px) | 4.28, 0.8 % (ref 5.55, 1.6 %) | 2.94 (ref 3.29) | 332 x3 (ref 264 x3) | 332 (ref 296) | 1.22 (ref 1.21) | REVERT vs D4a (6 MB upload of the full frame costs more than the CPU uint8 resize; e2e 4.28 vs D4a 3.80 in comparable sessions, VRAM higher) |
| D4c | D4a + ORT `enable_cuda_graph=1` (static shapes, fixed IOBinding buffers; captured during warmup); ref = D4a | 0.932 | 0.829 | 68/5 (ref 68/5; <= 0.01 px) | 2.82, 3.0 % (ref 3.82, 1.4 %) | 1.81 (ref 2.88) | 294 x3 (ref 308 x3) | 294 (ref 308) | 1.23 (ref 1.23) | **KEEP** (e2e -26 %, session.run -37 %: kernel-launch overhead of the nano graph removed; VRAM -5 %) |
| D4d | FP16 re-export (384x640, `--half`) with D4c's pipeline (cast on GPU); ref = D4c | 0.932 | 0.829 | 68/5 (ref 68/5; boxes differ <= 4.5 px) | 2.84, 9.3 % (ref 2.86, 4.5 %) | 1.83 (ref 1.85) | 268/300/268 (ref 294 x3) | 296 (ref 322) | 1.23 (ref 1.23) | REVERT (cost tie: e2e ratio 0.99, vram_ratio 0.91 > 0.90 and noisy; the GPU part of a nano model at 384x640 is launch/memory-bound, FP16 compute saves nothing) |
| D4e | preprocessing fused into the ONNX graph (`export_deploy.py --fuse-pre`: input `images_u8` uint8 [1,384,640,3] BGR letterboxed on CPU; Cast/Transpose/Gather/Div in graph), `--gpu-pre ort` (input copied into a fixed ORT OrtValue, output from a fixed device OrtValue, IOBinding, CUDA graph): no torch on the GPU; ref = D4c | 0.932 | 0.829 | 68/5 (ref 68/5; boxes identical, 0.0 px) | 2.62, 3.9 % (ref 2.83, 1.2 %) | 1.81 (ref 1.81) | **254 x3** (ref 294 x3) | 254 (ref 294) | 1.20 (ref 1.23) | **KEEP** (e2e -7.4 %, VRAM -14 %: torch's CUDA kernels/allocator no longer resident; outputs identical) |
| D4f | D4e with FP16 weights (fused pre casts uint8 -> half in graph); ref = D4e | 0.932 | 0.829 | 68/5 (ref 68/5; <= 4.5 px) | 2.77, 2.3 % (ref 2.69, 10.2 %) | 1.82 (ref 1.88) | 228 x3 (ref 254 x3) | 256 (ref 254) | 1.20 (ref 1.21) | edge (vram_ratio 0.898, e2e +3 %): re-benchmarked as D4f2 |
| D4f2 | D4f confirmation, 5 alternating rounds; ref = D4e | 0.932 | 0.829 | 68/5 (ref 68/5; <= 4.5 px) | 2.83, 7.7 % (ref 2.63, 1.4 %) | 1.90 (ref 1.79) | 260/228/228/228/228 (ref 254 x5) | 256 (ref 282/254 x4) | 1.20 (ref 1.21) | REVERT (e2e +7 % with higher variance, VRAM -26 MB only; FP16 also moves boxes by up to 4.5 px) |
| D2b | pre-NMS conf 0.25 re-tested on D4e (pre/post now ~30 % of e2e); ref = D4e | 0.932 | 0.829 | 68/5 (ref 68/5; dets >= 0.4 identical) | 2.60, 7.7 % (ref 2.58, 1.4 %) | 1.78 (ref 1.76) | 254 x3 (ref 254 x3) | 254 (ref 254) | 1.19 (ref 1.20) | REVERT (no gain: the conf filter is a vectorised numpy compare over 5040 anchors; NMS input is small either way. Safe to use, val mAP50 0.873 -> 0.806 only) |
| F1 | **final `runs/best_deploy`** (= D4e: 384x640 FP32 fused-pre ONNX, `cudnn_conv_use_max_workspace=0`, `enable_cuda_graph=1`, `--gpu-pre ort`, conf 0.001) vs exp_07 as run by the training loop (640x640, CPU pre/post, ORT defaults) | 0.932 | 0.829 | 68/5 (ref 68/5; same count per image, boxes <= 2.2 px) | **2.63**, 1.7 % (ref 6.88, 1.6 %) | 1.83 (ref 3.60) | **254 x3** (ref 392 x3) | **254** (ref 2506) | 1.20 (ref 1.19) | FINAL: e2e -62 %, steady VRAM -35 %, peak VRAM -90 %, val identical. GT (report only): P/R 0.918/0.865, TP 135 FP 12 (exp_07 default: 136/12) |
| F2 | final `runs/best_deploy` vs the exp_01 baseline (yolo11s @1280 FP32, CPU pre/post, ORT defaults) | 0.932 | 0.829 | 68/5 (ref 69/4) | **2.62**, 5.0 % (ref 28.36, 0.2 %) | 1.77 (ref 13.68) | 254 x3 (ref 716/714/718) | 254 (ref 13414) | 1.21 (ref 1.23) | e2e -91 % (10.8x faster), steady VRAM -65 %, peak VRAM -98 %; val -1 TP / +1 FP vs exp_01 (see note) |

Deployment-phase notes:
- F2 accuracy: best_deploy val P/R 0.932/0.829 (TP 68, FP 5) vs exp_01 0.945/0.841 (TP 69, FP 4): the -1 TP / +1 FP comes
  from the training loop (exp_07 weights), not from the deployment changes (F1: identical TP/FP to exp_07).
- Default path re-verified after all code changes (F1's reference eval = `eval.py --set val` on `runs/best/model.onnx`
  with no deploy flags): P/R/F1/TP/FP/FN @0.4 and mAP50 exactly equal to exp_07's logged `eval_val`; 445/445
  detections with the same per-image counts, max box difference 0.07 px, mAP50-95 0.49581 vs 0.49582 (cuDNN
  EXHAUSTIVE algorithm choice differs between sessions; not bit-exact even between two default runs). exp_01's
  default val P/R/TP/FP also reproduce exactly (F2 reference).
- Not tried / blocked: TensorRT EP (listed by onnxruntime-gpu, but no libnvinfer on the machine and no pip installs
  allowed); `gpu_mem_limit` (moot: steady 254 MB without it).
- `load s` = InferenceSession creation; the CUDA graph is captured during the first (warm-up) runs, not included.

## Accuracy tiers (user request 2026-12-02, after the loop; not loop rows)

The user asked to retrain the exp_04 recipe and a yolo11s@640 middle tier with 120 epochs (configs
`configs/exp04_120ep.yaml`, `configs/exp05_120ep.yaml`; `configs/train.yaml` still = exp_07). exp_10 and exp_11 trained
in parallel (GPU 1 / GPU 0), so the run's own bench numbers are inflated: use the re-bench below.

| Run | change | val P/R@0.4 | val TP/FP | val F1 | val mAP50 | GT P/R@0.4 (report only) | best_epoch |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| exp_10_22593a23 | exp_04 recipe (yolo11s@800), epochs 60 -> 120 | 0.959 / 0.854 | 70 / 3 | 0.903 | 0.913 | 0.920 / 0.955 | 104/120 |
| exp_11_29be2540 | exp_05 recipe (yolo11s@640), epochs 60 -> 120 | 0.919 / 0.829 | 68 / 6 | 0.872 | 0.888 | 0.898 / 0.955 | 104/120 |

Deploy builds (same recipe as best_deploy: `export_deploy.py --fuse-pre`, `cudnn_conv_use_max_workspace=0`,
`enable_cuda_graph=1`, `--gpu-pre ort`), output `runs/deploy/tiers/`. Rect input for 1920x1080: 480x800 (800x450 + 15 px pad)
and 384x640. Benchmark: GPU 0 idle (no training, llama-8000 stopped), 3 alternating rounds (ABCD, DCBA, ABCD), median
of the per-process medians; SM clock 2325 MHz in every process. Absolute ms are higher than F1/F2 (2.63) due to the
session; compare within this table.

| tier | model | val P/R | val TP/FP | GT P/R | e2e ms | session.run ms | steady VRAM MB | peak VRAM MB |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| fast | best_deploy (exp_07, n, 384x640) | 0.932 / 0.829 | 68 / 5 | 0.918 / 0.865 | 3.11 | 1.81 | 254 | 254 |
| middle | exp_11 deploy (s, 384x640) | 0.933 / 0.854 | 70 / 5 | 0.903 / 0.955 | 4.25 | 2.96 | 318 | 346 |
| accurate | exp_10 deploy (s, 480x800) | 0.959 / 0.854 | 70 / 3 | 0.920 / 0.955 | 5.00 | 3.32 | 320 | 346 |
| (ref) | exp_10 as trained (800x800, ORT defaults, CPU pre) | 0.959 / 0.854 | 70 / 3 | 0.920 / 0.955 | 13.07 | 8.15 | 714 | 9100 |

Notes: the exp_11 rect build gains 2 val TP over its square 640x640 export (68/6 -> 70/5): the 16:9 rect input changes the
letterbox, i.e. a real but small (2-box) difference within val noise. exp_10's rect build reproduces its square export
exactly on val (70/3) and GT. exp_10 deploy is 2.6x faster than exp_10 as trained, steady VRAM -55 %, peak -96 %.

## RTMDet loop (Apache-2.0, THE LICENSE RULE; started 2026-12-02)

Backend `collar/mmdet_backend.py` (MMDetection 3.3 RTMDet from OpenMMLab COCO checkpoints), config
`configs/train_rtmdet.yaml`, whitelist `configs/search_space_rtmdet.yaml`, best `runs/best_rtmdet`.
License: code Apache-2.0 (mmdetection 3.3.0 / mmcv 2.1.0 / mmengine 0.10.7, https://github.com/open-mmlab/mmdetection),
weights Apache-2.0 (OpenMMLab RTMDet COCO checkpoints released with MMDetection; sha256 prefix = filename suffix verified).
Yardstick only (AGPL, not a reference for decisions): best_deploy = exp_07, val P/R 0.932/0.829.

| Run # | Run Name | Hypothesis / Change | model | imgsz | val P@0.4 | val R@0.4 | val F1 | val mAP50 | latency ms (e2e median) | VRAM MB | GT R@0.4 (report only) | Decision |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| rtm_01 | rtm_01_a8e46fbd | baseline rtmdet_s@800, 100 ep, mixup 0.5, stage2 10 (best ep 86) | rtmdet_s | 800 | 0.913 | 0.890 | 0.901 | 0.900 | 13.01 (run 8.30) | 460 (peak 4824) | 0.974 | BASELINE / KEEP (TP/FP 73/7) |
| rtm_02 | rtm_02_ad31d80d | imgsz 800->640 (best ep 90) | rtmdet_s | 640 | 0.921 | 0.854 | 0.886 | 0.854 | 9.54 (run 6.33); paired 9.48 vs 13.39 = -29 % | 456 (peak 4820) | 0.942 (GT P 0.930, 147/11) | KEEP (TP/FP 70/6, recall margin 4 boxes; <32 px 5/8) |
| rtm_03 | (stopped) | rtmdet_tiny@640 | rtmdet_tiny | 640 | - | - | - | - | - | - | - | STOPPED by user during training |

**2026-12-03: loop stopped by the user, who accepted rtm_01 (rtmdet_s@800, val P/R 0.913/0.890, GT R 0.974) as the
chosen model.** It is published as HF `faiisu/subway-supervisor-collar` tag v0.2; `runs/best_rtmdet` = rtm_01.
rtm_02 (s@640, 0.921/0.854, -29 % e2e) remains the faster alternative. Not done: deploy tuning of rtm_01 (rect input,
fused pre, CUDA graph, cudnn workspace 0).
