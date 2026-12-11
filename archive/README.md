# archive

Retired material, kept for reference. Nothing here is maintained.

- `llm-template/`: the original LLaMA-Factory + MLflow closed-loop fine-tuning template that used to sit at
  the repo root (`configs/train.yaml`, `scripts/run_experiment.py`, `scripts/evaluate.py`, toy Alpaca data,
  `AGENT_INSTRUCTIONS.md`, `experiments.md`). It never got real data. Its scripts resolve paths from their own
  folder (`archive/llm-template/`): to run them again, copy the root `.env` into that folder and use the root `.venv`.
  `outputs` is a symlink to `/mnt/nvme0/auto-finetune/outputs`.
- `data__MACOSX/`: macOS metadata left over from unzipping the vision datasets (gitignored, safe to delete).
