# Auto-Finetune Workstation System

Autonomous closed-loop fine-tuning setup for **2x NVIDIA RTX 4000 Ada (20GB VRAM each)** using **LLaMA-Factory + MLflow (with official MCP) + Automated Golden-Set Evaluation**.

> **Storage Note:** All heavy files (`.venv`, `outputs`, `mlruns`, Hugging Face cache, uv cache) are stored on `/mnt/nvme0/auto-finetune` (1.7TB NVMe) via symlinks and `.env` so the root `/` partition stays clean.

## Quick Commands

### 1. Check GPU Status
```bash
.venv/bin/python scripts/gpu_status.py
```

### 2. Run One Fine-Tuning + Evaluation Cycle Manually
```bash
.venv/bin/python scripts/run_experiment.py --config configs/train.yaml --hypothesis "baseline"
.venv/bin/python scripts/evaluate.py --config configs/train.yaml
```

### 3. Start MLflow Dashboard (Web UI)
```bash
./scripts/start_mlflow_ui.sh
# Open http://<workstation-ip>:5000
```

### 4. Connect AI Agent to MLflow MCP
Copy `mcp_config.example.json` into your MCP client config (Antigravity, Cursor, or Claude Desktop), or run directly:
```bash
./scripts/start_mlflow_mcp.sh
```

### 5. Run the Autonomous AI Agent Loop
1. Replace `data/train.jsonl` and `data/eval_golden.jsonl` with your real dataset (keep Alpaca JSONL format: `instruction`, `input`, `output`).
2. Update `model_name_or_path` and `template` in `configs/train.yaml`.
3. Tell your AI Agent:
   > "Follow `AGENT_INSTRUCTIONS.md`. Run up to 8 experiments to maximize `eval_primary_score` on `data/eval_golden.jsonl`."

## Vision track

A separate collar object-detection track (RTMDet / mmdet, ONNX `.nam` deploys) lives in
[`vision/`](vision/README.md), with its own venv `.venv-vision` (`bash vision/setup_env.sh`),
env file `vision/.env` and MLflow store `vision/mlruns`. It does not use or change the LLM
pipeline above. See `vision/README.md` for layout, rules and the import convention.
