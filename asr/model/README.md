# asr/model

No model files are stored here.

- `faiisu/moss-asr-th-finetuned-subway` (Hugging Face, private): MOSS-Transcribe-Diarize
  (`OpenMOSS-Team/MOSS-Transcribe-Diarize`) fine-tuned for 3 epochs on 20 store clips, 1.8 GB bf16.
  Load with `MossTranscribeDiarizeProcessor` from the `moss_transcribe_diarize` package
  (`AutoProcessor` picks the wrong processor class in transformers 5.22).
- Training code: `~/workspaces/MOSS-fine-tune`.
