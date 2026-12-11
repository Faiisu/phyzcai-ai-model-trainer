#!/usr/bin/env python3
"""Run a LLaMA-Factory fine-tuning experiment with GPU monitoring, OOM detection, and MLflow logging."""
import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import mlflow
import pynvml
import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


class GPUMonitor:
    def __init__(self, interval: float = 2.0):
        self.interval = interval
        self._stop = threading.Event()
        self.peak_vram_gb = 0.0
        self.peak_temp_c = 0
        self.samples = []
        self._thread = None

    def _poll(self):
        try:
            pynvml.nvmlInit()
            count = pynvml.nvmlDeviceGetCount()
            visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
            indices = (
                [int(x.strip()) for x in visible.split(",") if x.strip().isdigit()]
                if visible
                else list(range(count))
            )
            while not self._stop.is_set():
                total_used = 0.0
                max_temp = 0
                for idx in indices:
                    if idx < count:
                        h = pynvml.nvmlDeviceGetHandleByIndex(idx)
                        mem = pynvml.nvmlDeviceGetMemoryInfo(h)
                        temp = pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)
                        used_gb = mem.used / (1024**3)
                        total_used = max(total_used, used_gb)
                        max_temp = max(max_temp, temp)
                self.peak_vram_gb = max(self.peak_vram_gb, round(total_used, 2))
                self.peak_temp_c = max(self.peak_temp_c, max_temp)
                self._stop.wait(self.interval)
        except Exception:
            pass
        finally:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass

    def start(self):
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)


def extract_trainer_metrics(output_dir: Path) -> dict:
    metrics = {}
    trainer_state = output_dir / "trainer_state.json"
    if trainer_state.exists():
        try:
            state = json.loads(trainer_state.read_text())
            log_history = state.get("log_history", [])
            train_losses = [x["loss"] for x in log_history if "loss" in x]
            eval_losses = [x["eval_loss"] for x in log_history if "eval_loss" in x]
            if train_losses:
                metrics["final_train_loss"] = round(float(train_losses[-1]), 4)
                metrics["min_train_loss"] = round(float(min(train_losses)), 4)
            if eval_losses:
                metrics["final_eval_loss"] = round(float(eval_losses[-1]), 4)
                metrics["min_eval_loss"] = round(float(min(eval_losses)), 4)
            if "global_step" in state:
                metrics["global_step"] = int(state["global_step"])
        except Exception as e:
            metrics["trainer_state_parse_error"] = str(e)

    for fname in ("train_results.json", "eval_results.json", "all_results.json"):
        fpath = output_dir / fname
        if fpath.exists():
            try:
                data = json.loads(fpath.read_text())
                for k, v in data.items():
                    if isinstance(v, (int, float)):
                        metrics[k] = round(float(v), 4)
            except Exception:
                pass
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Run fine-tuning experiment with telemetry.")
    parser.add_argument("--config", default="configs/train.yaml", help="Path to LLaMA-Factory YAML config")
    parser.add_argument("--run-name", default=None, help="Optional MLflow run name")
    parser.add_argument("--hypothesis", default="", help="Short hypothesis note for this run")
    parser.add_argument("--timeout", type=int, default=3600, help="Max training duration in seconds")
    args = parser.parse_args()

    config_path = (ROOT / args.config).resolve()
    if not config_path.exists():
        print(json.dumps({"status": "ERROR", "error": f"Config not found: {config_path}"}))
        sys.exit(1)

    cfg = yaml.safe_load(config_path.read_text())
    output_dir = (ROOT / cfg.get("output_dir", "outputs/current_run")).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:////{ROOT / mlruns/mlflow.db}")
    exp_name = os.environ.get("MLFLOW_EXPERIMENT_NAME", "auto-finetune")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(exp_name)

    run_name = args.run_name or f"run_{time.strftime(%Y%m%d_%H%M%S)}"
    cli_bin = ROOT / ".venv/bin/llamafactory-cli"
    cmd = [str(cli_bin), "train", str(config_path)]

    log_file = output_dir / "train_stdout.log"
    monitor = GPUMonitor(interval=2.0)
    monitor.start()
    t0 = time.time()

    env = os.environ.copy()
    # Disable nested mlflow inside trainer so our wrapper owns a single clean MLflow run
    cfg_for_run = dict(cfg)
    if cfg_for_run.get("report_to") == "mlflow":
        cfg_for_run["report_to"] = "none"
    runtime_cfg_path = output_dir / "runtime_train.yaml"
    runtime_cfg_path.write_text(yaml.safe_dump(cfg_for_run, sort_keys=False))
    cmd = [str(cli_bin), "train", str(runtime_cfg_path)]

    status = "SUCCESS"
    error_tail = ""
    return_code = 0

    try:
        with open(log_file, "w") as lf:
            proc = subprocess.run(
                cmd,
                cwd=str(ROOT),
                env=env,
                stdout=lf,
                stderr=subprocess.STDOUT,
                timeout=args.timeout,
            )
            return_code = proc.returncode
    except subprocess.TimeoutExpired:
        status = "TIMEOUT"
        return_code = 124
    finally:
        monitor.stop()

    duration_sec = round(time.time() - t0, 2)
    log_text = log_file.read_text(errors="replace") if log_file.exists() else ""

    if status == "SUCCESS" and return_code != 0:
        if re.search(r"OutOfMemoryError|CUDA out of memory|CUBLAS_STATUS_ALLOC_FAILED", log_text, re.IGNORECASE):
            status = "OOM"
        else:
            status = "FAILED"
        error_tail = "\n".join(log_text.splitlines()[-40:])

    metrics = extract_trainer_metrics(output_dir) if status == "SUCCESS" else {}
    metrics["duration_sec"] = duration_sec
    metrics["peak_vram_gb"] = monitor.peak_vram_gb
    metrics["peak_temp_c"] = monitor.peak_temp_c

    with mlflow.start_run(run_name=run_name) as run:
        run_id = run.info.run_id
        flat_params = {
            k: str(v)[:250]
            for k, v in cfg.items()
            if isinstance(v, (str, int, float, bool))
        }
        flat_params["cuda_visible_devices"] = env.get("CUDA_VISIBLE_DEVICES", "all")
        mlflow.log_params(flat_params)
        mlflow.set_tag("status", status)
        if args.hypothesis:
            mlflow.set_tag("hypothesis", args.hypothesis)
        for k, v in metrics.items():
            if isinstance(v, (int, float)):
                mlflow.log_metric(k, v)
        mlflow.log_artifact(str(config_path), artifact_path="config")
        if log_file.exists():
            mlflow.log_artifact(str(log_file), artifact_path="logs")

    summary = {
        "run_id": run_id,
        "run_name": run_name,
        "status": status,
        "return_code": return_code,
        "output_dir": str(output_dir),
        "metrics": metrics,
        "error_tail": error_tail,
    }
    summary_path = ROOT / "outputs/last_run_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    sys.exit(0 if status == "SUCCESS" else 1)


if __name__ == "__main__":
    main()
