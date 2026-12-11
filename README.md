# auto-finetune

Model training and evaluation workstation (**2x NVIDIA RTX 4000 Ada, 20 GB each**) for the Subway store AI.
Work is split by model type. Each track has the same three folders:

| folder | holds |
| :--- | :--- |
| `tools/` | code: scripts, python packages, configs, environment setup |
| `dataset/` | data (large data is gitignored or symlinked to `/mnt/nvme0`) |
| `model/` | packaged models ready to deploy, also published on Hugging Face |

Experiment outputs (`runs/`), reports and caches stay next to these, outside the three folders.

```
auto-finetune/
├── vision/     image models: supervisor collar, person detection, Employee/customer detection
├── kws/        keyword spotting: "Subway สวัสดี" / "สวัสดี" (audio)
├── asr/        speech recognition: MOSS ASR evaluation against KWS
├── tools/      shared: gpu_status.py, MLflow UI / MCP launchers, MCP config example
└── archive/    retired: llm-template (original LLaMA-Factory loop), data__MACOSX
```

| track | models (Hugging Face, all private) | venv | README |
| :--- | :--- | :--- | :--- |
| vision | `faiisu/subway-supervisor-collar`, `faiisu/subway-cctv-person-detector`, `faiisu/subway_emp_cus_detect` | `.venv-vision`, `vision/.venv-det`, `vision/.venv-rf` | [vision/README.md](vision/README.md) |
| kws | `faiisu/subway-greeting-kws` (v3.5, v4) | `.venv-kws` | [kws/README.md](kws/README.md) |
| asr | `faiisu/moss-asr-th-finetuned-subway` (trained in `~/workspaces/MOSS-fine-tune`) | MOSS-fine-tune's `.venv` | [asr/README.md](asr/README.md) |

## Rules

- **Frozen ground truth:** `kws/dataset/ground_truth/`, `vision/dataset/collar_ground_truth/` and
  `vision/dataset/label-reviewed-dataset/` are for evaluation only. Never train on them, never choose
  thresholds or checkpoints on them, never edit them.
- **Storage:** heavy files (venvs, `kws/dataset`, `kws/runs`, `kws/cache`, `mlruns`, HF cache) live on
  `/mnt/nvme0/auto-finetune` through symlinks, so the root partition stays small.
- **Licenses:** only commercially usable code, weights and data (MIT, Apache-2.0, CC0).

## Shared tools

```bash
.venv/bin/python tools/gpu_status.py     # GPU memory, utilisation and temperature as JSON
./tools/start_mlflow_ui.sh               # MLflow UI on http://<workstation-ip>:5000
./tools/start_mlflow_mcp.sh              # MLflow MCP server for agents (see tools/mcp_config.example.json)
```

MLflow uses one SQLite store for all tracks (`/mnt/nvme0/auto-finetune/mlruns/mlflow.db`); each track
logs to its own experiment (`collar-autotrain`, `kws-benchmark`, ...). The root `.env` holds the shared
settings (HF cache, MLflow URI).
