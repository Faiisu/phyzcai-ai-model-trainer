# ASR track

Speech recognition for the Subway greeting. Training of the ASR model itself happens in a separate repo,
`~/workspaces/MOSS-fine-tune`; this folder holds the evaluation work done here.

```
asr/
  tools/
    eval_moss_asr_gt.py      transcribe the frozen KWS ground truth with the MOSS ASR model
    compare_moss_vs_kws.py   detection metrics: ASR transcript match vs KWS v4
  dataset/   README only: the evaluation audio is the frozen KWS ground truth (kws/dataset/ground_truth)
  model/     README only: the model lives on Hugging Face
  runs/      (gitignored) moss_asr_eval/gt_transcripts.json, comparison.json
```

## Run

```bash
# 1. Transcribe (needs moss_transcribe_diarize: use the MOSS-fine-tune venv), about 10 min on one GPU
CUDA_VISIBLE_DEVICES=0 ~/workspaces/MOSS-fine-tune/.venv/bin/python -I asr/tools/eval_moss_asr_gt.py \
    --out asr/runs/moss_asr_eval/gt_transcripts.json
# 2. Compare with KWS v4 (reads kws/runs/v4_base_soup3/v4_eval_gt_utt.npy)
.venv-kws/bin/python -I asr/tools/compare_moss_vs_kws.py
```

Audio is resampled to 16 kHz before it goes to the model; feeding 48 kHz samples directly gives garbage.

## Result (2026-12-11)

`faiisu/moss-asr-th-finetuned-subway` was fine-tuned on 20 clips that are also in the KWS ground truth,
so the fair numbers exclude them (39 "Subway สวัสดี" clips left):

| "Subway สวัสดี" | TP | FP | FN | F1 |
| :--- | ---: | ---: | ---: | ---: |
| KWS v4 (0.93) | 34 | 3 | 5 | 0.895 |
| MOSS ASR | 2 | 0 | 37 | 0.098 |

The ASR rarely writes "Subway"; for "สวัสดี" alone it is more precise than KWS (P 0.97 vs 0.59).
