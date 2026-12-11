#!/usr/bin/env python3
"""Run all commercial-safe KWS models and generate a comparative benchmark report + Pareto chart."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from kws.tools.core.paths import DATA_DIR, REPORTS_DIR, REPO_ROOT, RUNS_DIR

DEFAULT_MODELS = [
    "openwakeword_head",
    "bc_resnet",
    "matchboxnet",
    "whisper_tiny_kws",
    "distilhubert_kws",
    "whisper_tiny_asr",
]


def generate_pareto_chart(results: List[Dict], out_png: Path) -> None:
    """Create a 2-panel Pareto chart: Model Size vs Score & Latency vs Score."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)

    names = [r["model_name"] for r in results]
    sizes = [max(r["resources"]["onnx_size_mb"], 0.05) for r in results]
    lat_gpu = [r["resources"]["pytorch_gpu_latency_ms"] for r in results]
    clip_f1 = [r["clip_metrics"]["clip_macro_f1"] for r in results]
    stream_rec = [r["stream_metrics"]["stream_recall_at_2fa_hr"] for r in results]
    primary = [r["primary_score"] for r in results]

    colors = ["#2563eb", "#16a34a", "#0d9488", "#d97706", "#7c3aed", "#dc2626"]

    # Panel 1: Size (log MB) vs Primary Score
    ax = axes[0]
    for i, name in enumerate(names):
        ax.scatter(sizes[i], primary[i], s=140, color=colors[i % len(colors)], zorder=4, edgecolors="white", linewidth=1.2)
        ax.annotate(
            f"{name}\n({sizes[i]:.2f} MB)",
            (sizes[i], primary[i]),
            textcoords="offset points",
            xytext=(6, -12 if i % 2 == 0 else 8),
            fontsize=8.5,
        )
    ax.set_xscale("log")
    ax.set_xlabel("Model Size (MB, log scale) — smaller is better", fontsize=10)
    ax.set_ylabel("Primary KWS Score (0.5 Clip F1 + 0.5 Stream Recall)", fontsize=10)
    ax.set_title("Accuracy vs Model Footprint", fontsize=11, fontweight="bold")
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.set_ylim(0.0, 1.08)

    # Panel 2: GPU Latency (log ms/window) vs Stream Recall @ 2 FA/hr
    ax2 = axes[1]
    for i, name in enumerate(names):
        ax2.scatter(lat_gpu[i], stream_rec[i], s=140, color=colors[i % len(colors)], zorder=4, edgecolors="white", linewidth=1.2)
        ax2.annotate(
            f"{name}\n({lat_gpu[i]:.1f} ms)",
            (lat_gpu[i], stream_rec[i]),
            textcoords="offset points",
            xytext=(6, -12 if i % 2 == 0 else 8),
            fontsize=8.5,
        )
    ax2.set_xscale("log")
    ax2.set_xlabel("GPU Latency per 2.0s Window (ms, log scale) — faster is better", fontsize=10)
    ax2.set_ylabel("Continuous Stream Recall @ 2 FA/hr", fontsize=10)
    ax2.set_title("Stream Detection vs Inference Latency", fontsize=11, fontweight="bold")
    ax2.grid(True, which="both", linestyle="--", alpha=0.35)
    ax2.set_ylim(0.0, 1.08)

    fig.suptitle('KWS Model Comparison: "subway" & "sawasdee" (Open-Source Commercial-Safe)', fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def format_report(results: List[Dict], ds_summary: Dict) -> str:
    ranked = sorted(results, key=lambda r: -r["primary_score"])

    lines = [
        '# KWS Model Architecture Benchmark Report (`"subway"` & `"สวัสดี"`)',
        "",
        "All evaluated models and synthetic TTS generators are **100% open-source and commercially usable (MIT / Apache-2.0)**.",
        "",
        "## 1. Dataset & Evaluation Protocol",
        f"- **TTS Generators:** Thai `{ds_summary['tts_licenses']['thai']}` | English `{ds_summary['tts_licenses']['english']}`",
        f"- **Speaker-Disjoint Split:** Train voices never appear in Val or Frozen Golden Test.",
        f"  - Train speakers: TH `{ds_summary['speakers']['train']['th']}`, EN `{ds_summary['speakers']['train']['en']}`",
        f"  - Val speakers: TH `{ds_summary['speakers']['val']['th']}`, EN `{ds_summary['speakers']['val']['en']}`",
        f"  - Frozen Golden Test speakers: TH `{ds_summary['speakers']['test']['th']}`, EN `{ds_summary['speakers']['test']['en']}`",
        f"- **Clip Set (2.0s @ 16kHz):** Train `{ds_summary['clips']['train']}` | Val `{ds_summary['clips']['val']}` | Golden Test `{ds_summary['clips']['test']}` (includes hard negatives like *someway, highway, สบายดี, สวรรค์* + store ambient noise + RIR)",
        f"- **Continuous Stream Set:** Val `{ds_summary['streams']['val_minutes']:.0f} min` ({ds_summary['streams']['val_events']} events, threshold calibration only) | Frozen Golden Test `{ds_summary['streams']['test_minutes']:.0f} min` ({ds_summary['streams']['test_events']} events, sliding window stride 0.25s)",
        "",
        "## 2. Overall Leaderboard (Ranked by Primary Score)",
        "",
        "| Rank | Model | Primary Score | Clip Macro F1 | Hard-Neg FPR | Stream R@0 FA/hr | Stream R@2 FA/hr | Stream Mean R(0-6FA) | Size (MB) | GPU Lat (ms) | CPU ORT (ms) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rank, r in enumerate(ranked, 1):
        cm = r["clip_metrics"]
        sm = r["stream_metrics"]
        res = r["resources"]
        cpu_s = f"{res['ort_cpu_latency_ms']:.2f}" if res.get("ort_cpu_latency_ms") is not None else "N/A"
        lines.append(
            f"| {rank} | `{r['model_name']}` ({r['display_name']}) | **{r['primary_score']:.4f}** | "
            f"{cm['clip_macro_f1']:.4f} | {cm['hard_neg_fpr']:.3f} | "
            f"{sm['stream_recall_at_0fa_hr']:.4f} | {sm['stream_recall_at_2fa_hr']:.4f} | "
            f"{sm['stream_mean_recall_0_6fa']:.4f} | {res['onnx_size_mb']:.2f} | "
            f"{res['pytorch_gpu_latency_ms']:.2f} | {cpu_s} |"
        )

    lines += [
        "",
        "## 3. Per-Keyword Breakdown (Clip + Continuous Stream)",
        "",
        "| Model | `subway` Clip F1 | `subway` EN Rec | `subway` TH (ซับเวย์) Rec | `สวัสดี` Clip F1 | `subway` Stream R@2FA | `สวัสดี` Stream R@2FA | Val-Cal Stream Rec / FA/hr |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in ranked:
        cm = r["clip_metrics"]
        sm = r["stream_metrics"]
        sub_s = sm["per_keyword"]["subway"]
        saw_s = sm["per_keyword"]["sawasdee"]
        lines.append(
            f"| `{r['model_name']}` | {cm['per_class']['subway']['f1']:.4f} | "
            f"{cm['subway_en_recall']:.4f} | {cm['subway_th_recall']:.4f} | "
            f"{cm['per_class']['sawasdee']['f1']:.4f} | "
            f"{sub_s['recall_at_2fa_hr']:.4f} | {saw_s['recall_at_2fa_hr']:.4f} | "
            f"{sm['stream_val_cal_recall']:.3f} @ {sm['stream_val_cal_fa_hr']:.1f} FA/hr |"
        )

    lines += [
        "",
        "## 4. Resource Efficiency & Commercial License Audit",
        "",
        "| Model | Total Params | Trainable Params | ONNX / Weight Size | PyTorch GPU (ms) | ORT GPU (ms) | ORT CPU 4T (ms) | Peak Train VRAM (GB) | Train Time (s) | Commercial License |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in ranked:
        res = r["resources"]
        ts = r["train_stats"]
        og = f"{res['ort_gpu_latency_ms']:.2f}" if res.get("ort_gpu_latency_ms") is not None else "N/A"
        oc = f"{res['ort_cpu_latency_ms']:.2f}" if res.get("ort_cpu_latency_ms") is not None else "N/A"
        lines.append(
            f"| `{r['model_name']}` | {res['total_params']:,} | {res['trainable_params']:,} | "
            f"{res['onnx_size_mb']:.2f} MB | {res['pytorch_gpu_latency_ms']:.2f} | {og} | {oc} | "
            f"{ts['peak_train_vram_gb']:.2f} | {ts['train_time_sec']:.1f} | {r['license']} |"
        )

    lines += [
        "",
        "## 5. Key Takeaways",
        "",
    ]
    best = ranked[0]
    lightest = min(results, key=lambda r: r["resources"]["onnx_size_mb"])
    fastest_cpu = min(
        [r for r in results if r["resources"].get("ort_cpu_latency_ms") is not None],
        key=lambda r: r["resources"]["ort_cpu_latency_ms"],
        default=lightest,
    )
    lines.append(
        f"- **Highest Overall Accuracy:** `{best['model_name']}` — Primary Score **{best['primary_score']:.4f}**, "
        f"Clip Macro F1 **{best['clip_metrics']['clip_macro_f1']:.4f}**, Stream Recall @ 2 FA/hr **{best['stream_metrics']['stream_recall_at_2fa_hr']:.4f}**."
    )
    lines.append(
        f"- **Smallest Footprint:** `{lightest['model_name']}` — **{lightest['resources']['onnx_size_mb']:.2f} MB** ONNX "
        f"({lightest['resources']['total_params']:,} params), Primary Score **{lightest['primary_score']:.4f}**."
    )
    if fastest_cpu["resources"].get("ort_cpu_latency_ms") is not None:
        lines.append(
            f"- **Fastest on CPU (ONNXRuntime):** `{fastest_cpu['model_name']}` — "
            f"**{fastest_cpu['resources']['ort_cpu_latency_ms']:.2f} ms** per 2.0s window "
            f"(RTF = {fastest_cpu['resources']['ort_cpu_latency_ms']/250.0:.4f} at 0.25s stride)."
        )
    lines.append("")
    lines.append("![Model Comparison Pareto Chart](model_comparison.png)")
    lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Benchmark all KWS model architectures.")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    py = str(REPO_ROOT / ".venv-kws/bin/python")
    script = str(Path(__file__).resolve().parent / "run_model.py")

    results: List[Dict] = []
    for m in args.models:
        summary_path = RUNS_DIR / m / "summary.json"
        if args.skip_existing and summary_path.exists():
            print(f"[SKIP] Loading cached summary for {m}")
            results.append(json.loads(summary_path.read_text(encoding="utf-8")))
            continue
        cmd = [py, script, "--model", m, "--seed", str(args.seed)]
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT))
        if proc.returncode != 0:
            print(f"[ERROR] Model {m} failed with return code {proc.returncode}")
            sys.exit(proc.returncode)
        results.append(json.loads(summary_path.read_text(encoding="utf-8")))

    ds_summary = json.loads((DATA_DIR / "dataset_summary.json").read_text(encoding="utf-8"))
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "benchmark_summary.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    generate_pareto_chart(results, REPORTS_DIR / "model_comparison.png")
    report_md = format_report(results, ds_summary)
    report_path = REPORTS_DIR / "benchmark_report.md"
    report_path.write_text(report_md, encoding="utf-8")
    print(f"\nBenchmark complete! Report saved to: {report_path}")


if __name__ == "__main__":
    main()
