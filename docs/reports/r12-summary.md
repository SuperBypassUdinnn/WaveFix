# R1.2 Position A/B Report Summary — Track C Model Research

WaveFix R1.2 benchmarks the restore-task position A/B matrix: voicefixer alone vs.
DeepFilterNet2 -> voicefixer vs. DeepFilterNet3 -> voicefixer (cascade), with
DeepFilterNet2 and DeepFilterNet3 alone as controls. Evidence with per-row
`si_sdr_db`, `dnsmos_ovrl`, `rtf`, `duration_s`, `device_effective`, and the
per-chain `stages` list (model, device, sample rate) is in
`docs/reports/r12-position.json`; the cascade chain definitions are recorded
there as the `stages` array of each row, produced by
`research/scripts/cascade_runner.py` (unchanged report shape, R2 conventions).

## 1. Scope

| Item | Value |
|---|---|
| Date | 2026-12-08 |
| Host | recorded in the report JSON (`host` field) |
| Chains | `voicefixer`; `DeepFilterNet2 -> voicefixer`; `DeepFilterNet3 -> voicefixer`; `DeepFilterNet2` (control); `DeepFilterNet3` (control) |
| Metrics | si_sdr (ref=clean), DNSMOS OVRL, RTF, duration |
| Device | cpu for all stages (voicefixer research venv is CPU-only; DFN stages pinned to cpu so features and weights agree) |
| Fixture manifests | `research/manifests/general-noise.json` (sha256 `d69c5644c0eb...3331`, 6 pairs: freesound_2530 / freesound_573577 x 0/5/10 dB SNR, clean references available); `research/manifests/video3.json` (sha256 `11b17208260a...b88bca1f`, 1 file, ~224 s muffled dialogue, no clean reference -> DNSMOS only, `si_sdr_db: null`) |
| Voicefixer | offline whole-clip 44.1 kHz vocoder in `research/venvs/voicefixer`; chunks arrive at the 48 kHz boundary rate, are resampled 48k <-> 44.1k around restoration, and the chain output is normalized to the 48 kHz input rate; weights at `~/.cache/voicefixer/`, never committed |
| Total wall time | ~45 minutes (voicefixer runs dominate; controller ruling permits > 20 min for offline voicefixer runs) |

## 2. video3 (real user audio, DNSMOS only, no clean reference)

| Chain | DNSMOS OVRL | RTF |
|---|---|---|
| voicefixer | 3.4796 | 2.2552 |
| DeepFilterNet2 -> voicefixer | 3.2806 | 2.4078 |
| DeepFilterNet3 -> voicefixer | 3.2748 | 2.4718 |
| DeepFilterNet2 (control) | 3.3022 | 0.0222 |
| DeepFilterNet3 (control) | 3.2326 | 0.0201 |

voicefixer alone leads on DNSMOS (3.4796) on the muffled video3 audio. Prefacing it
with DeepFilterNet2 or DeepFilterNet3 costs about 0.2 DNSMOS and adds almost no
runtime (the DFN stages run at RTF ~0.02), so the cascade buys no measurable DNSMOS
gain over voicefixer alone on this input.

## 3. general-noise (si_sdr + DNSMOS, references available; values are averages over the 6 pairs)

| Chain | si_sdr | DNSMOS | RTF | Real-time? |
|---|---|---|---|---|
| DeepFilterNet2 (control) | 15.8325 | 3.6127 | 0.0245 | yes |
| DeepFilterNet3 (control) | 14.5533 | 3.5878 | 0.0214 | yes |
| voicefixer | -24.7781 | 3.3493 | 3.5721 | no (offline) |
| DeepFilterNet2 -> voicefixer | -23.5411 | 3.2325 | 3.4080 | no (offline) |
| DeepFilterNet3 -> voicefixer | -23.8705 | 3.1932 | 3.3176 | no (offline) |

Per-pair rows are in `docs/reports/r12-position.json`. Honest reading: voicefixer is a
restoration (denoise + dereverb + declip + super-res) model, not a denoiser matched
to these clean references, so its si_sdr is deeply negative on general noise and the
cascades inherit that (denoising first does not restore reference-match; restoring
after denoising re-colors the signal). DNSMOS is the fairer cross-model signal here:
DFN controls lead (3.58-3.61), voicefixer alone matches them (3.35), and the cascades
sit slightly below voicefixer alone (3.19-3.23).

## 4. Adoption decision

None triggered. voicefixer remains a `criterion_class = "offline"` restore-task
candidate (evidence re-pointed at `docs/reports/r12-position.json`); it is not
promoted to `live` (RTF >> 1 on long clips, offline-only). No `DeepFilterNet/df/**`
or `models/registry.json` changes were required for this wave: the existing
cascade runner already resolves models by name regardless of task, and voicefixer's
subprocess adapter reports the 48 kHz boundary rate, so `DFN -> voicefixer` chains
run with the 48k <-> 44.1k resample at the stage boundary and chain output at the
input rate. One fix was needed in `research/scripts/cascade_runner.py`: a
subprocess stage's `config.use_defaults(allow_reload=True)` clobbered the df train
`DEVICE` pin an in-process DFN stage set at load, so mixed chains ran features on
cuda with cpu weights; the pin is now re-pinned for every in-process stage after a
chain loads. Docs touch: `docs/ARCHITECTURE.md` (one line, section 7, R1.2-b).

## Listening verdict (user, 2026-12-09)

The user preferred DFN2 -> voicefixer over voicefixer-alone on the muffled-dialogue
segments of video3: voicefixer-alone produces more robotic/artifacted dialogue
(its generative stage hallucinates more on the raw heavily-degraded input).
DNSMOS disagreed (3.4796 alone > 3.2806 cascade) - recorded as advisory-only
for restoration adoption; human listening is the acceptance gate. Both variants
remain unsatisfactory overall (artifacts, robotic timbre, no missing-word
restoration) - driving the R1.3 cycle.
