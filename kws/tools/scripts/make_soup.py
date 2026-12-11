#!/usr/bin/env python3
"""Uniform weight-averaging ("model soup") of runs that share the same init/architecture.

Usage: python kws/tools/scripts/make_soup.py --name v4_base_soup --runs a,b,c [--backbone base]
Writes runs/<name>/{best.pt, model.onnx, model_fp16.onnx}; then score with
  python kws/tools/scripts/run_v4.py --name <name> --eval-only
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from kws.tools.core.export_bench import export_model_onnx
from kws.tools.core.paths import CLIP_SAMPLES, RUNS_DIR
from kws.tools.nets.whisper_v3 import WhisperV3SequentialKWS
from kws.tools.scripts.run_v35_benchmark import export_fp16_onnx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--backbone", choices=["base", "tiny"], default="base")
    a = ap.parse_args()
    runs = a.runs.split(",")
    sds = [torch.load(RUNS_DIR / r / "best.pt", map_location="cpu") for r in runs]
    avg = {}
    for k, v in sds[0].items():
        avg[k] = (sum(sd[k].float() for sd in sds) / len(sds)).to(v.dtype) if v.is_floating_point() else v
    mid = "openai/whisper-base" if a.backbone == "base" else "openai/whisper-tiny"
    model = WhisperV3SequentialKWS(mid, head_type="bigru", proj_dim=256, dropout=0.25)
    model.load_state_dict(avg)
    model.eval()
    out = RUNS_DIR / a.name
    out.mkdir(parents=True, exist_ok=True)
    torch.save(avg, out / "best.pt")
    (out / "soup_members.txt").write_text("\n".join(runs) + "\n")
    export_model_onnx(model, torch.randn(1, CLIP_SAMPLES), out / "model.onnx", input_name="audio")
    export_fp16_onnx(out / "model.onnx")
    print(f"soup of {len(runs)} -> {out}")


if __name__ == "__main__":
    main()
