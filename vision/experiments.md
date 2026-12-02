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
