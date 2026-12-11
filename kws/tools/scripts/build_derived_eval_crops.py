#!/usr/bin/env python3
"""Build an EVAL-ONLY derived set by cropping the 59 real "Subway สวัสดี" GT clips into:
  - sawasdee_only : from the start of "สวัสดี" to the end      -> [subway=0, sawasdee=1, compound=0]
  - subway_only   : from the start of the clip up to "สวัสดี"   -> [subway=1, sawasdee=0, compound=0]

Boundary: CTC forced alignment of the KNOWN GT transcript ("Subway" written as "ซับเวย์") with the
Thai wav2vec2 CTC model `airesearch/wav2vec2-large-xlsr-53-th` (CC-BY-SA-4.0, used only as a
labeling tool, not shipped). Cut point = aligned start of the first "ส" of สวัสดี (minus 40 ms).

Verification of every crop (both must pass, otherwise rejected and logged):
  1. CTC greedy decode of the crop  2. typhoon-ai/typhoon-whisper-large-v3 (MIT, Thai-tuned) greedy transcription
  sawasdee_only must contain สวัส/หวัด and no ซับ/ซัพ/เวย์/subway; subway_only must contain no สวัส/หวัด.

FROZEN GT RULE: raw GT files are only READ. Output goes to kws/dataset/derived_eval/ (not ground_truth/).
EVALUATION ONLY: never train on it, never select checkpoints or thresholds with it.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torchaudio.functional as TAF
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor, pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from kws.tools.core.audio import save_audio
from kws.tools.core.paths import DATA_DIR, SAMPLE_RATE
from kws.tools.scripts.eval_real_gt import load_real_gt

OUT = DATA_DIR / "derived_eval" / "compound_crops"
CTC_ID = "airesearch/wav2vec2-large-xlsr-53-th"
ASR_ID = "typhoon-ai/typhoon-whisper-large-v3"  # Thai-tuned whisper-large-v3, MIT
SUB_TXT = re.compile(r"(sub\s?way|ซั[บพ]\s?เว[ย]?์?|สับเวย์)", re.I)
SAW_TXT = re.compile(r"(สวัสดี|หวัดดี|สวัดดี)")
SUB_ANY = re.compile(r"(sub\s?way|sab\s?way|ซั[บพ]|เวย|เวส)", re.I)
SAW_ANY = re.compile(r"(สวัส|หวัด|สวัด|sawa)", re.I)
PAD = int(0.04 * SAMPLE_RATE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asr", default=ASR_ID, help="verification ASR: HF id or local snapshot path")
    args = ap.parse_args()
    asr_name = ASR_ID if args.asr == ASR_ID else args.asr
    dev = "cuda:0"
    proc = Wav2Vec2Processor.from_pretrained(CTC_ID)
    ctc = Wav2Vec2ForCTC.from_pretrained(CTC_ID).to(dev).eval()
    vocab = proc.tokenizer.get_vocab()
    blank = proc.tokenizer.pad_token_id
    asr = pipeline("automatic-speech-recognition", model=args.asr, torch_dtype=torch.float16, device=dev)

    def whisper(w):
        return asr({"raw": w, "sampling_rate": SAMPLE_RATE}, generate_kwargs={"language": "th", "task": "transcribe", "num_beams": 1})["text"].strip()

    @torch.no_grad()
    def emissions(w):
        x = proc(w, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_values.to(dev)
        return torch.log_softmax(ctc(x).logits.float(), dim=-1)[0]  # [T, V]

    def greedy(em):
        ids = em.argmax(-1).tolist()
        out, prev = [], None
        for i in ids:
            if i != prev and i != blank:
                out.append(i)
            prev = i
        return proc.tokenizer.decode(out).replace(" ", "")

    recs, wavs = load_real_gt()
    idx = [i for i, r in enumerate(recs) if r["has_subway"] and r["has_sawasdee"]]
    print(f"{len(idx)} compound GT clips")
    OUT.mkdir(parents=True, exist_ok=True)
    rows, log = [], []

    for i in idx:
        w = wavs[i].astype(np.float32)
        name = Path(recs[i]["audio_rel"]).stem
        gt = recs[i]["transcript"]
        text = SUB_TXT.sub("ซับเวย์", gt)
        m = SAW_TXT.search(text)
        entry = {"source": recs[i]["audio_rel"], "gt_transcript": gt, "duration_sec": round(len(w) / SAMPLE_RATE, 3)}
        chars = [c for c in text if c in vocab and c not in ("|",)]
        # index (in `chars`) of the first char of สวัสดี
        saw_char_idx = len([c for c in text[: m.start()] if c in vocab and c != "|"])
        em = emissions(w)
        T = em.shape[0]
        targets = torch.tensor([[vocab[c] for c in chars]], dtype=torch.int32, device=dev)
        try:
            ali, scores = TAF.forced_align(em[None], targets, blank=blank)
            spans = TAF.merge_tokens(ali[0], scores[0].exp(), blank=blank)  # one span per target char, in order
        except Exception as e:  # transcript longer than audio frames, etc.
            entry["status"] = f"skip: alignment failed ({type(e).__name__})"
            log.append(entry); print(f"  SKIP {name}: {entry['status']}"); continue
        starts = [s.start for s in spans]
        if len(starts) != len(chars) or len(starts) <= saw_char_idx:
            entry["status"] = "skip: could not locate สวัสดี in alignment"
            log.append(entry); print(f"  SKIP {name}: {entry['status']}"); continue
        sec_per_frame = len(w) / SAMPLE_RATE / T
        cut_sec = starts[saw_char_idx] * sec_per_frame
        cut = max(0, int(cut_sec * SAMPLE_RATE) - PAD)
        entry["cut_sec"] = round(cut / SAMPLE_RATE, 3)
        saw_crop, sub_crop = w[cut:], w[:cut]

        checks = {}
        for kind, crop in [("sawasdee_only", saw_crop), ("subway_only", sub_crop)]:
            if len(crop) < int(0.2 * SAMPLE_RATE):
                checks[kind] = {"ok": False, "why": "too short"}
                continue
            c_txt, w_txt = greedy(emissions(crop)), whisper(crop)
            if kind == "sawasdee_only":
                ok = bool(SAW_ANY.search(c_txt + w_txt)) and not SUB_ANY.search(c_txt) and not SUB_ANY.search(w_txt)
            else:
                ok = not SAW_ANY.search(c_txt) and not SAW_ANY.search(w_txt)
            checks[kind] = {"ok": ok, "ctc": c_txt, "whisper": w_txt, "dur": round(len(crop) / SAMPLE_RATE, 3)}
            if ok:
                y = (0, 1, 0) if kind == "sawasdee_only" else (1, 0, 0)
                rel = f"derived_eval/compound_crops/{kind}/{name}.wav"
                save_audio(DATA_DIR / rel, crop, SAMPLE_RATE)
                rows.append({"id": f"{kind}_{name}", "audio_path": rel, "kind": kind, "source": recs[i]["audio_rel"],
                             "gt_transcript": gt, "cut_sec": entry["cut_sec"], "y_subway": y[0], "y_sawasdee": y[1],
                             "y_subway_sawasdee": y[2], "duration_sec": checks[kind]["dur"],
                             "check_ctc": c_txt, "check_whisper": w_txt, "eval_only": True})
        entry["checks"] = checks
        entry["status"] = ", ".join(f"{k}={'ok' if v['ok'] else 'rejected'}" for k, v in checks.items())
        log.append(entry)
        s = checks.get("sawasdee_only", {}); b = checks.get("subway_only", {})
        print(f"  {name}: cut@{entry['cut_sec']:.2f}s/{entry['duration_sec']:.2f}s | saw[{s.get('ctc','')[:14]} / {s.get('whisper','')[:14]}] "
              f"sub[{b.get('ctc','')[:12]} / {b.get('whisper','')[:12]}] | {entry['status']}")

    with (OUT / "manifest.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (OUT / "build_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "README.md").write_text(
        "# EVAL ONLY: derived crops of the frozen real-store GT\n\n"
        "Built by `kws/tools/scripts/build_derived_eval_crops.py` from the 59 real `Subway สวัสดี` GT clips. "
        "NEVER train on these files and never pick checkpoints or thresholds with them.\n\n"
        "- `sawasdee_only/`: from the start of สวัสดี to the end (labels subway=0, sawasdee=1, compound=0)\n"
        "- `subway_only/`: everything before สวัสดี (labels subway=1, sawasdee=0, compound=0)\n"
        f"- cut point: CTC forced alignment of the GT transcript with `{CTC_ID}`\n"
        f"- every crop re-checked with CTC greedy decoding and `{ASR_ID}`; rejected crops are listed in `build_log.json`\n",
        encoding="utf-8")
    n_saw = sum(r["kind"] == "sawasdee_only" for r in rows); n_sub = sum(r["kind"] == "subway_only" for r in rows)
    print(f"\nkept sawasdee_only={n_saw}/{len(idx)}, subway_only={n_sub}/{len(idx)} -> {OUT}")


if __name__ == "__main__":
    main()
