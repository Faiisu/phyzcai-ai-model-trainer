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
