# Real Subway Store Ground Truth Evaluation (Zero-Shot from Synthetic Training)

> **Strict Frozen GT Rule:** Models were trained ONLY on synthetic TTS (`VachanaTTS` + `Kokoro`). ZERO real store recordings were used for training or checkpoint selection.

## 1. Real Ground Truth Counts (`voices.subway.data/dataset.jsonl`)
- **Total real utterances:** `1054` (25.87 min, 48 kHz mono -> resampled to 16 kHz)
- **Exact `"Subway สวัสดีค่ะ"`:** `58`
- **Contains `subway` / `ซับเวย์`:** `59` (58 `Subway สวัสดีค่ะ` + 1 `Subway สวัสดี`)
- **Contains `สวัสดี`:** `67` (59 with Subway + 8 `สวัสดี` only)
- **Total ANY target keyword:** `67` | **Non-keyword (`other`):** `987`

## 2. Greeting / Any-Keyword Detection (67 Positive vs 987 Real Store Negatives)

| Rank | Model | ROC-AUC | PR-AUC | Best F1 (TP/67, FP/987) | Recall @ 5% FPR (FP<=49) | Recall @ 1% FPR (FP<=10) | Default thr=0.5 (TP/67, FP/987) | Exact 58 Detected (at Best F1 / at 0.5) |
|---:|---|---:|---:|---|---:|---:|---|---|
| 1 | `whisper_tiny_kws` | **0.7179** | **0.3087** | **0.3279** (20/67, FP=35) | 0.313 (21/67) | 0.164 (11/67) | 0.257 (31/67, FP=143) | 20/58 (def: 29/58) |
| 2 | `distilhubert_kws` | **0.6654** | **0.2357** | **0.3206** (21/67, FP=43) | 0.313 (21/67) | 0.194 (13/67) | 0.235 (27/67, FP=136) | 21/58 (def: 25/58) |
| 3 | `whisper_tiny_asr` | **0.5901** | **0.1691** | **0.2000** (18/67, FP=95) | 0.179 (12/67) | 0.104 (7/67) | 0.162 (6/67, FP=1) | 16/58 (def: 6/58) |
| 4 | `openwakeword_head` | **0.6882** | **0.1058** | **0.2049** (25/67, FP=152) | 0.075 (5/67) | 0.000 (0/67) | 0.177 (34/67, FP=282) | 19/58 (def: 27/58) |
| 5 | `matchboxnet` | **0.4401** | **0.0585** | **0.1195** (67/67, FP=987) | 0.045 (3/67) | 0.000 (0/67) | 0.097 (16/67, FP=248) | 58/58 (def: 13/58) |
| 6 | `bc_resnet` | **0.4513** | **0.0561** | **0.1230** (67/67, FP=955) | 0.030 (2/67) | 0.000 (0/67) | 0.058 (8/67, FP=201) | 58/58 (def: 6/58) |

## 3. Per-Keyword Discrimination (`subway` 59 pos & `สวัสดี` 67 pos)

| Model | `subway` ROC-AUC | `subway` PR-AUC | `subway` R@5%FPR (hits/59) | `สวัสดี` ROC-AUC | `สวัสดี` PR-AUC | `สวัสดี` R@5%FPR (hits/67) |
|---|---:|---:|---:|---:|---:|---:|
| `whisper_tiny_kws` | 0.7542 | 0.3439 | 0.373 (22/59) | 0.4377 | 0.0543 | 0.030 (2/67) |
| `distilhubert_kws` | 0.7421 | 0.2786 | 0.373 (22/59) | 0.2280 | 0.0386 | 0.000 (0/67) |
| `whisper_tiny_asr` | 0.5764 | 0.1148 | 0.102 (6/59) | 0.5495 | 0.1215 | 0.134 (9/67) |
| `openwakeword_head` | 0.5941 | 0.0740 | 0.068 (4/59) | 0.7109 | 0.1147 | 0.075 (5/67) |
| `matchboxnet` | 0.5057 | 0.0698 | 0.068 (4/59) | 0.2902 | 0.0416 | 0.000 (0/67) |
| `bc_resnet` | 0.4821 | 0.0542 | 0.017 (1/59) | 0.4278 | 0.0530 | 0.000 (0/67) |

## 4. Sample `whisper_tiny_asr` Transcripts on Real `"Subway สวัสดีค่ะ"` Clips

| GT Transcript | `whisper_tiny_asr` Output | `p_subway` | `p_sawasdee` |
|---|---|---:|---:|
| Subway สวัสดีค่ะ | `Samaranya sama di...` | 0.00 | 0.05 |
| Subway สวัสดีค่ะ | `我們下次再見` | 0.00 | 0.00 |
| Subway สวัสดีค่ะ | `咱们也好` | 0.00 | 0.00 |
| Subway สวัสดีค่ะ | `¿Sabes a dejar?` | 0.04 | 0.04 |
| Subway สวัสดีค่ะ | `Bye bye.` | 0.00 | 0.00 |
| Subway สวัสดีค่ะ | `¿Sabes a dejar?` | 0.04 | 0.04 |
| Subway สวัสดีค่ะ | `สบริสนิค่ะ` | 0.00 | 0.00 |
| Subway สวัสดีค่ะ | `¡Tabes a dirás!` | 0.00 | 0.00 |
| Subway สวัสดีค่ะ | `Sabernya, saya lihat.` | 0.00 | 0.00 |
| Subway สวัสดีค่ะ | `สาวเวลิธา` | 0.00 | 0.00 |
| Subway สวัสดีค่ะ | `咱們也一起吃` | 0.00 | 0.00 |
| Subway สวัสดีค่ะ | `¡Pabes a lija!` | 0.00 | 0.00 |
