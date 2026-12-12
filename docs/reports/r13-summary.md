# R1.3-e — composition A/B + listening decision (video3)

## Setup

- Source: `~/Downloads/wavefix-test/wav_src/video3.wav` (48 kHz mono, ~224 s muffled Indonesian lecture dialogue).
- All compositions are sequential CLI enhances (each stage its own process, so no two models share the 4 GB GPU at once):
  `PYTHONPATH=DeepFilterNet .venv/bin/python -m df.cli enhance IN -o OUT -m MODEL --device auto` for DeepFilterNet2/DeepFilterNet3 (in-process, `.venv`);
  `research/venvs/shared/bin/python -m df.cli enhance ... -m voicefixer|mossformer2-se-48k` (subprocess adapters, `voicefixer_runner.py`/`clearvoice_runner.py`).
- VoiceFixer ran in mode 0 (registry default, R1.2 best mode), whole-clip restoration per the runner protocol.
- Listening set written to `~/.cache/WaveFix/datasets/r13-listening/` (*.wav is gitignored; paths recorded here). No code under `DeepFilterNet/` or `research/` was changed, so `docs/ARCHITECTURE.md` needs no touch.
- DNSMOS OVRL via `research/venvs/shared/bin/python` + `PYTHONPATH=DeepFilterNet` `df.eval.metrics.dnsmos_score` (ONNX `dnsmos_v2`, CPU; no-reference). Advisory only — human listening on the muffled segments is the acceptance gate, per R1.2 (user preferred DFN2->voicefixer despite DNSMOS disagreeing).
- ASR probe: `research/venvs/shared/bin/python research/scripts/asr_probe.py <wav> --language id --device cpu` (faster-whisper large-v3, word timestamps + confidence).
- Respeak: `research/venvs/tts/bin/python research/scripts/chatterbox_respeak.py` (grandhigh/Chatterbox-TTS-Indonesian, Apache-2.0 fine-tune of MIT ResembleAI/chatterbox; zero-shot cloning from a speaker WAV; 24 kHz output).

## Compositions and DNSMOS

| # | file | config | DNSMOS OVRL | notes |
|---|------|--------|-------------|-------|
| 1 | `~/.cache/WaveFix/datasets/r13-listening/v3-01-dfn2-default.wav` | DeepFilterNet2 default (control) | 3.2960 | baseline denoise only |
| 2 | `~/.cache/WaveFix/datasets/r13-listening/v3-02-dfn2-voicefixer.wav` | DeepFilterNet2 -> VoiceFixer mode 0 cascade | 3.2943 | R1.2 user-preferred composition |
| 3 | `~/.cache/WaveFix/datasets/r13-listening/v3-03-mossformer2-alone.wav` | MossFormer2-SE-48k alone | 3.2876 | 48 kHz native enhance |
| 4 | `~/.cache/WaveFix/datasets/r13-listening/v3-04-dfn2-mossformer2.wav` | DeepFilterNet2 -> MossFormer2-SE-48k cascade | 3.2976 | denoise then clean-up |
| 5 | `~/.cache/WaveFix/datasets/r13-listening/v3-05-dfn2-voicefixer-mossformer2.wav` | DeepFilterNet2 -> VoiceFixer mode 0 -> MossFormer2-SE-48k | 3.3472 | NOVEL 3-stage: denoise -> restore -> clean-up |
| 6 | `~/.cache/WaveFix/datasets/r13-listening/v3-06-respeak-demo.wav` | v3-02 + in-place respeak of flagged span | 3.3074 | word-recovery demonstration (see below) |

Context (not a composition): raw `video3.wav` DNSMOS OVRL 2.5144 — every denoised composition is far above the muffled source.

All five denoised compositions cluster within DNSMOS 3.28–3.35 (spread ~0.06), so DNSMOS cannot meaningfully distinguish them. v3-05 is highest at 3.3472, consistent with the hypothesis that a light MossFormer2 pass after VoiceFixer reduces its robotic artifacts, but the delta is small. Human listening decides.

## v3-06 respeak demo — word recovery

- Probed v3-02 (`dfn2 -> voicefixer`) with ASR; the lowest-confidence real span is "queue ini dia" at 118.24–119.02 s:
  - `queue` 118.24–118.44 s, confidence 0.0006 (lowest-confidence word in the file)
  - `ini` 118.44–118.68 s, confidence 0.4234
  - `dia` 118.68–119.02 s, confidence 0.4864
- Re-spoke "queue ini dia" with chatterbox-tts-indonesian (`--language id`, device cuda) cloned from the clean speaker reference
  `~/.cache/WaveFix/datasets/general-noise/clean_freesound_33711.wav` (48 kHz mono, 10.6 s).
- respeak output: 24 kHz, 1.92 s, resampled to 48 kHz and mixed in place of the 118.24–119.02 s span with 10 ms linear crossfades at both junctions.
- Output `v3-06-respeak-demo.wav` is 225.24 s (source 224.1 s; +1.14 s because the 1.92 s respeak replaced a 0.78 s span, so subsequent audio shifts). Peak normalized to 0.98; no clipping.
- Honesty note: the reference speaker is a DIFFERENT voice than the lecturer, so the insert is audible as a replacement — the demo shows word recovery is feasible, not that the edit is invisible. If video3's own audio contained a ~5 s clean lecturer segment, that would be the preferred reference; none was clean enough to use, so the freesound fixture stands in and is disclosed here.

## Verdict — for the user to decide (no auto-adoption)

None of these is adopted automatically. Listening on video3's muffled segments is the acceptance gate; DNSMOS is advisory.

- If you liked the R1.2 choice, re-listen to v3-02 (`dfn2 -> voicefixer`) against v3-01 (control): it was preferred before despite lower DNSMOS.
- The novel hypothesis for this cycle is v3-05 (`dfn2 -> voicefixer -> mossformer2`): does a light MossFormer2 pass after VoiceFixer cut the robotic artifacts? It has the best DNSMOS (3.3472) — listen and confirm or reject.
- v3-03 (mossformer2 alone) and v3-04 (dfn2 -> mossformer2) are the plain MossFormer2 references.
- v3-06 is a word-recovery demo, not an enhancement candidate; its insert is in a different voice.

Raw JSON rows (per-file DNSMOS, durations, ASR provenance) live alongside at `docs/reports/r13-evidence.json` (optional, not required for the listening decision).
