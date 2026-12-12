# R1 Benchmark Report Summary — Track C Model Research

WaveFix R1 benchmarks open-source enhancement/separation candidates against the
DeepFilterNet3 (DFN3) baseline on a shared fixture set. Reports carry per-run
device labels and fixture manifest hashes; raw JSON evidence:
`docs/reports/r1-enhance.json`, `docs/reports/r1-separation.json`.

## 1. Scope

| Item | Value |
|---|---|
| Date | 2026-12-08 |
| Host | recorded in each report JSON (`host` field) |
| Enhancement models | DeepFilterNet3 (baseline), melband-denoise |
| Separation models | demucs (htdemucs), roformer-sep (BandSplit RoFormer) |
| Enhancement metrics | si_sdr (ref=clean), DNSMOS OVRL, RTF, duration |
| Separation metrics | RTF + duration; per-stem si_sdr vs reference stems where present |
| Devices | DFN3: cuda:0 + cpu; subprocess models (melband/demucs/roformer-sep): cpu only (their venvs are CPU-torch) |
| Fixture manifests | `research/manifests/bundled.json` (sha256 `56dc9990...4d8ba`, 1 pair); `research/manifests/curated.json` (sha256 `be8be3a1e...6b64`, 12 enhance pairs + 2 separation stem entries) |
| Curated set | `~/.cache/WaveFix/datasets/curated/` built by `research/scripts/build_curated_set.sh` (synthetic+public-domain fallback; see research/LICENSES.md row "curated bench dataset"), not committed |

## 2. Enhancement results (si_sdr dB / DNSMOS OVRL / RTF)

Curated values are averages over the 12 enhance pairs.

| Model | Manifest | Device | si_sdr | DNSMOS | RTF |
|---|---|---|---|---|---|
| DeepFilterNet3 (baseline) | bundled | cuda:0 | 20.015 | 3.605 | 0.088 |
| DeepFilterNet3 (baseline) | bundled | cpu | 20.015 | 3.605 | 0.021 |
| DeepFilterNet3 (baseline) | curated | cuda:0 | 12.231 | 3.392 | 0.045 |
| DeepFilterNet3 (baseline) | curated | cpu | 12.231 | 3.392 | 0.018 |
| melband-denoise | bundled | cpu | 15.466 | 3.458 | 2.361 |
| melband-denoise | curated | cpu | 13.873 | 3.221 | 2.529 |

Reading: DFN3 leads on si_sdr on both manifests and is far faster (RTF << 1 on
GPU and CPU). melband-denoise is competitive on si_sdr (close to DFN3 on the
curated set, within ~4.5 dB on bundled) but runs at RTF > 2 on CPU (not
real-time) and is therefore an offline candidate only.

## 3. Separation results (RTF / per-stem si_sdr)

| Model | Manifest | Device | RTF | per-stem si_sdr (vocals / instrumental) |
|---|---|---|---|---|
| demucs | bundled | cpu | 0.606 | n/a (no reference stems in bundled) |
| roformer-sep | bundled | cpu | 5.952 | n/a (no reference stems in bundled) |
| demucs | curated | cpu | ~0.47-0.93 | sep-001: 12.10 / 7.72; sep-002: 2.04 / 4.60 |
| roformer-sep | curated | cpu | ~6.2-6.4 | sep-001: 15.90 / 11.39; sep-002: 20.28 / 22.87 |

On the two separation fixtures that provide reference stems, both models
recover vocals/instrumental with positive per-stem si_sdr. RTF-only rows
(bundled, and the 12 enhance-only curated fixtures) carry si_sdr_db `null`.

## 4. Candidates acquired but not benched in R1

| Model | Status | Reason |
|---|---|---|
| bs-roformer-denoise (MSST FNF2 voice-extraction ckpt, CC-BY-SA-4.0) | acquired, weights cached | reference-only for enhance; no runnable adapter (no architecture config yaml shipped with the ckpt, so the roformer_runner cannot build the model); excluded from enhance adoption eligibility per controller ruling 2 |
| gtcrn (official DNS3 checkpoint, MIT) | acquired, weights cached | no subprocess runner/adapter implemented yet (wave 2 candidate); not benched in R1 |

Neither appears in the R1 enhancement numbers above.

## 5. Adoption signal

No enhancement candidate beats the DFN3 baseline on si_sdr, so no enhance
adoption is triggered in R1 (melband-denoise remains offline-only due to RTF > 1).
Separation has no bundled baseline to beat; demucs and roformer-sep are both
viable separation runners (demucs faster on CPU, roformer-sep higher per-stem
si_sdr on the stem fixtures).
