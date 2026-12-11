# Autonomous Fine-Tuning Loop Playbook

You are an autonomous ML engineer optimizing a fine-tuned model on a local workstation equipped with **2x NVIDIA RTX 4000 Ada Generation (20GB VRAM each)**.

## Workspace Layout
- `configs/train.yaml` — The ONLY configuration file you should edit between runs.
- `data/train.jsonl` — Training dataset.
- `data/eval_golden.jsonl` — **IMMUTABLE** golden evaluation set. NEVER edit, leak, or train on this file.
- `scripts/gpu_status.py` — Returns live GPU VRAM, utilization, and temperature as JSON.
- `scripts/run_experiment.py` — Runs LLaMA-Factory training, monitors GPU/OOM, logs to MLflow, writes `outputs/last_run_summary.json`.
- `scripts/evaluate.py` — Runs inference on `data/eval_golden.jsonl`, computes metrics + worst error cases, logs to MLflow, writes `outputs/last_eval_summary.json`.
- `experiments.md` — Append one row per experiment with hypothesis, key change, metrics, and decision (`KEEP` or `REVERT`).

## Closed-Loop Procedure
Repeat the following loop until a Stop Condition is met:

1. **Check Hardware & History**
   - Run `.venv/bin/python scripts/gpu_status.py` to confirm free VRAM and safe GPU temperature (< 85°C).
   - Review `experiments.md` (and MLflow via MCP if connected) to inspect the current best `eval_primary_score` and past hypotheses.
2. **Form a Single-Variable Hypothesis**
   - Change **at most 1–2 hyperparameters** in `configs/train.yaml` per run (e.g., `learning_rate`, `lora_rank`, `lora_alpha`, `num_train_epochs`, `warmup_ratio`, `lora_dropout`, `lr_scheduler_type`, or `stage`).
3. **Run Training**
   - Execute:
     ```bash
     .venv/bin/python scripts/run_experiment.py --config configs/train.yaml --hypothesis "<short hypothesis>"
     ```
   - Inspect `outputs/last_run_summary.json`:
     - **If `status == "OOM"`**: Do NOT give up. Reduce `per_device_train_batch_size` (and proportionally increase `gradient_accumulation_steps`), ensure `gradient_checkpointing: true`, or reduce `cutoff_len`, then retry.
     - **If `status == "FAILED"`**: Read `error_tail`, fix the config issue, and retry.
4. **Evaluate Actual Outputs**
   - Execute:
     ```bash
     .venv/bin/python scripts/evaluate.py --config configs/train.yaml
     ```
   - Read `outputs/last_eval_summary.json`: inspect both `eval_primary_score` AND `worst_cases` (expected vs predicted outputs).
5. **Keep Best or Revert Bad**
   - **If `eval_primary_score` improved** (or tied with lower `eval_loss` / faster training):
     - Copy `outputs/current_run` to `outputs/best_run` (`rm -rf outputs/best_run && cp -r outputs/current_run outputs/best_run`).
     - Log the result as `KEEP` in `experiments.md`.
     - Run `git add configs/train.yaml experiments.md && git commit -m "exp: <short summary> (score=<score>)"`.
   - **If `eval_primary_score` did NOT improve**:
     - Log the result as `REVERT` in `experiments.md` (keep the log entry so you never repeat failed ideas).
     - Revert `configs/train.yaml` to the last best commit: `git checkout -- configs/train.yaml`.
6. **Check Stop Conditions**
   - Stop when ANY of the following is true:
     - `eval_primary_score >= 0.95` (or user-specified target).
     - Maximum run budget reached (default: 10 runs).
     - No improvement for 3 consecutive runs.

## Tuning Heuristics for RTX 4000 Ada (20GB VRAM)
- Keep `bf16: true` and `quantization_bit: 4` (QLoRA) for models 7B–14B.
- For 1.5B–3B models, you can also test 16-bit LoRA (`quantization_bit` omitted) for higher quality.
- Use `CUDA_VISIBLE_DEVICES=0` by default; set `CUDA_VISIBLE_DEVICES=0,1` in `.env` if you need 2x GPU DDP training.
- Typical LoRA LR sweep range: `5e-5`, `1e-4`, `2e-4`, `3e-4`.
- If `train_loss` drops rapidly while `eval_loss` rises → Overfitting: lower `num_train_epochs`, increase `lora_dropout` (e.g., `0.1`), or lower `lora_rank`.
- If outputs are truncated or malformed → Check `cutoff_len` and `worst_cases` in `outputs/last_eval_summary.json`.
