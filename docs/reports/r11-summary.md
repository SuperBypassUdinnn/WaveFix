# R1.1 Benchmark Report Summary — Track C Model Research (general-noise wave)

WaveFix R1.1 benchmarks runnable enhance candidates against the DeepFilterNet3
(DFN3) baseline on the general-noise fixture manifest plus the bundled manifest
for continuity. Reports carry per-run device labels, fixture manifest hashes,
and raw JSON evidence: `docs/reports/r11-general-noise.json`.

## 1. Scope

| Item | Value |
| :--- | :--- |
| Date | 2026-12-08 |
| Host | recorded in each report JSON (`host` field) |
| Enhancement models | DeepFilterNet3 (baseline), DeepFilterNet2, melband-denoise, gtcrn |
| Enhancement metrics | si_sdr (ref=clean), DNSMOS OVRL, RTF, duration |
| Devices | DFN3 + DFN2: cuda:0 and cpu; subprocess models (melband-denoise, gtcrn): cpu only (their venvs are CPU-torch) |
| Fixture manifests | `research/manifests/general-noise.json` (sha256 `d69c5644c0eb...`, 6 pairs: noise_freesound_2530 / noise_freesound_573577 x 0/5/10 dB SNR); `research/manifests/bundled.json` (sha256 `56dc9990...4d8ba`, 1 pair) |
| Runtime | ~8 minutes (11 runs), under the ~20 minute controller cap |

## 2. General-noise results (si_sdr dB / DNSMOS OVRL / RTF, cpu unless noted)

Values are averages over the 6 general-noise pairs; per-pair rows are in the JSON report.

| Model | Device | si_sdr | delta vs DFN3 | DNSMOS | RTF | Real-time? |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| DeepFilterNet3 (baseline) | cpu | 14.553 | — | 3.556 | 0.037 | yes |
| DeepFilterNet3 (baseline) | cuda:0 | 14.553 | — | 3.556 | 0.044 | yes |
| DeepFilterNet2 | cpu | 15.833 | +1.279 | 3.563 | 0.034 | yes |
| DeepFilterNet2 | cuda:0 | 15.833 | +1.279 | 3.563 | 0.016 | yes |
| melband-denoise | cpu | 17.730 | +3.176 | 3.552 | 4.493 | no (offline) |
| gtcrn | cpu | 4.699 | −9.855 | 3.141 | 0.077 | yes |

Honest reading: melband-denoise (a music-noise specialist per its upstream
provenance) does NOT degrade on general noise — it outscores DFN3 on si_sdr by
+3.18 dB on average and matches DFN3 on DNSMOS — but at RTF ~4.5 it is not
real-time and remains an offline-only candidate. gtcrn, despite its DNS3
general-noise lineage, underperforms DFN3 by ~10 dB si_sdr on these fixtures and
is not adopted. DeepFilterNet2 is a slight si_sdr gain over DFN3 (+1.28 dB) at
real-time RTF, but DFN3 remains the baseline.

## 3. Bundled continuity results

| Model | Device | si_sdr | DNSMOS | RTF |
| :--- | :--- | :--- | :--- | :--- |
| DeepFilterNet3 | cuda:0 | 20.015 | 3.605 | 0.015 |
| DeepFilterNet3 | cpu | 20.015 | 3.605 | 0.032 |
| DeepFilterNet2 | cpu | 19.417 | 3.483 | 0.031 |
| melband-denoise | cpu | 15.466 | 3.458 | 4.390 |
| gtcrn | cpu | 5.386 | 3.074 | 0.102 |

Consistent with the general-noise wave: melband-denoise trails DFN3 on the
bundled speech asset (~4.5 dB), gtcrn trails by ~15 dB, both offline/slow or
low-quality relative to DFN3.

## 4. Adoption decision (evidence-based, not assumption-based)

- **melband-denoise: NOT demoted.** The numbers contradict the prior
  expectation that a music-noise specialist fails on general noise. It beats
  DFN3 on general-noise si_sdr (+3.18 dB) and matches it on DNSMOS. It stays
  in the registry as `criterion_class = "offline"` (already offline), with
  `evidence` re-pointed at `docs/reports/r11-general-noise.json`. It is not
  promoted to `live` because RTF ~4.5 is not real-time.
- **gtcrn: NOT adopted.** DNS3 lineage notwithstanding, si_sdr is ~10 dB below
  DFN3 on general noise and ~15 dB below on bundled; DNSMOS is lower too. It
  remains a `criterion_class = ""` (unadopted) research entry with evidence
  recorded here.
- **DeepFilterNet3: remains the live baseline** (best real-time quality/RTF
  trade-off).
- **DeepFilterNet2: comparable alternative** (+1.28 dB si_sdr, real-time) but
  not promoted over DFN3; kept as a dfn-family weights-aware entry.

Registry/CANDIDATES/docs touch: `models/registry.json` melband-denoise and
gtcrn entries updated with `criterion_class` and `evidence` one-line docs touch;
`research/CANDIDATES.md` statuses unchanged (melband-denoise `done`, gtcrn
`acquired`); F-003 feature log unchanged (R1.1 addendum covers this wave).
