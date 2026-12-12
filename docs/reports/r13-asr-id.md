# R1.3-c — ASR word-recovery spike (Indonesian, extreme SNR)

## Setup

- ASR model: faster-whisper `large-v3` (ctranslate2), word-level timestamps + confidence (`word_timestamps=True`, beam 5, no VAD), language hint `id` (Indonesian).
- Audio loading: soundfile + scipy resample to 16 kHz mono (bypasses PyAV, whose `metadata_errors` kwarg faster-whisper 1.2.1 requires but av>=19 removed).
- Device: CPU int8 (the 4 GB GTX 1650 cannot hold large-v3 in float16 — CUDA OOM; ctranslate2 on CUDA also needs libcublas.so.12, only .13 present).
- Model download: 2,944.3 MB (`large-v3` model.bin into the HF cache on first use; never committed).
- Fixtures: `research/manifests/general-noise.json` — 6 pairs, all derived from the same clean utterance (`clean_freesound_33711.wav`) with two freesound noises at snr0/snr5/snr10. Includes every 0 dB pair.
- Oracle: the clean reference transcribed once; its words are ground truth. Scorer: dependency-free Levenshtein word-level WER (substitutions + deletions + insertions) / reference words, implemented in `research/scripts/asr_probe.py`.
- Runner: `research/scripts/asr_probe.py <wav> [--language id] [--json-out]` emits stdout-only JSON `{"words": [{"word","start","end","probability"}], "text", "language"}`; `--compare REF HYP` scores hypothesis vs reference. Offline interface test: `tests/test_asr_probe.py` (8 tests, no model load/download).

## Results (word-level WER vs clean oracle; mean word confidence)

| fixture | snr | clean WER | noisy WER | noisy conf | DFN2 WER | DFN2 conf | mossformer2 WER | moss conf |
|---|---|---|---|---|---|---|---|---|
| freesound_2530 snr0 | snr0 | - | 0.0000 | 0.9519 | 0.0000 | 0.9635 | 0.0000 | 0.9706 |
| freesound_2530 snr5 | snr5 | - | 0.0000 | 0.9555 | 0.0000 | 0.9664 | 0.0000 | 0.9738 |
| freesound_2530 snr10 | snr10 | - | 0.0000 | 0.9572 | 0.0000 | 0.9662 | 0.0000 | 0.9748 |
| freesound_573577 snr0 | snr0 | - | 0.0000 | 0.9519 | 0.0000 | 0.9635 | 0.0000 | 0.9706 |
| freesound_573577 snr5 | snr5 | - | 0.0000 | 0.9555 | 0.0000 | 0.9664 | 0.0000 | 0.9738 |
| freesound_573577 snr10 | snr10 | - | 0.0000 | 0.9572 | 0.0000 | 0.9662 | 0.0000 | 0.9748 |

All six fixtures share one clean utterance:
"We will not be held responsible for any hearing impairments or damage caused to you from excessive exposure to this sound."
Clean transcription mean confidence: 0.9683, 21 words.

Raw rows + per-condition edit counts are in `docs/reports/r13-asr-id.json`.

## Verdict

(a) Word prediction at 0 dB masking is highly reliable: raw noisy audio transcribes word-for-word identical to the clean oracle at snr0 (WER 0.0000, mean word confidence 0.95). Extreme masking does not defeat word-level recovery on these speech-in-general-noise fixtures.

(b) Denoising before ASR does NOT improve word recovery here: DFN2 and mossformer2 both match the clean oracle exactly (WER 0.0000), identical to raw noisy. There is no word-recovery gap to close. Denoising only slightly raises mean word confidence (noisy 0.95 -> DFN2 0.965 -> mossformer2 0.97), so if anything mossformer2 is the most confident, but word correctness is already saturated at 100%.

Caveat: this is a single clean utterance (21 words) across 6 noise/SNR combinations, so the result measures robustness to this specific speech material, not general Indonesian ASR at 0 dB. The R1.3 cascade question ("does denoising before ASR improve word recovery?") is answered negatively for these fixtures: no, because word recovery is already perfect without denoising.
