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
