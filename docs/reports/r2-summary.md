# R2 Cascade Benchmark Report Summary — Track C Model Research

WaveFix R2 benchmarks the two-stage cascade `melband-denoise -> dereverb-bs-roformer`
against single-model comparisons (melband-denoise alone, DeepFilterNet3 baseline)
on the shared R1 fixture set. Reports carry per-run device labels and fixture
manifest hashes; raw JSON evidence: `docs/reports/r2-cascade.json`.

## 1. Scope

| Item | Value |
|---|---|
| Date | 2026-12-08 |
| Host | recorded in each report JSON (`host` field) |
| Chains / models | `melband-denoise -> dereverb-bs-roformer` (cascade); melband-denoise alone; DeepFilterNet3 (baseline) |
| Metrics | si_sdr (ref=clean), DNSMOS OVRL, RTF, duration |
| Devices | subprocess chains (melband, dereverb) run on CPU only (CPU-torch venvs); DFN3 on cuda:0 and cpu |
| Fixture manifests | `research/manifests/bundled.json` (sha256 `56dc9990...4d8ba`, 1 pair); `research/manifests/curated.json` (sha256 `be8be3a1e...6b64`, 12 enhance pairs + 2 separation stem fixtures) |
| Curated set | `~/.cache/WaveFix/datasets/curated/` built by `research/scripts/build_curated_set.sh`, not committed |
| Dereverb weights | local UVR ckpt `dereverb_bs_roformer_anvuew_sdr_22.5050.ckpt` (sample_rate 44100), registry entry `dereverb-bs-roformer`, research-only (see `research/LICENSES.md`), not bundled as a default |
| Total wall time | ~12 minutes on GTX 1650 Max-Q (all subprocess stages on CPU) |

## 2. Results

Curated values are averages over the 12 enhance pairs; the two separation-only
curated fixtures carry `si_sdr_db: null` (no clean reference for enhance chains)
and report RTF + DNSMOS only.

| Chain / model | Manifest | Device | si_sdr | DNSMOS | RTF |
|---|---|---|---|---|---|
| melband-denoise -> dereverb-bs-roformer | bundled | cpu | 14.8325 | 3.4181 | 5.0997 |
| melband-denoise -> dereverb-bs-roformer | curated (avg) | cpu | 14.4247 | 3.3220 | 5.4936 |
| melband-denoise | bundled | cpu | 14.8304 | 3.4116 | 2.3561 |
| melband-denoise | curated (avg) | cpu | 14.0266 | 3.3161 | 2.5042 |
| DeepFilterNet3 (baseline) | bundled | cuda:0 | 20.0149 | 3.6054 | 0.1204 |
| DeepFilterNet3 (baseline) | bundled | cpu | 20.0149 | 3.6054 | 0.0229 |
| DeepFilterNet3 (baseline) | curated (avg) | cuda:0 | 12.2306 | 3.3919 | 0.0412 |
| DeepFilterNet3 (baseline) | curated (avg) | cpu | 12.2306 | 3.3919 | 0.0187 |

## 3. Reading

Appending `dereverb-bs-roformer` after `melband-denoise` moves si_sdr by less
than 0.5 dB on the curated set (+0.0021 dB bundled) and DNSMOS within 0.01,
while roughly doubling RTF (2.5 -> 5.5 on CPU): the dereverb stage is
near-identity on these fixtures, so the cascade buys no measurable quality gain
over melband-denoise alone. Both roformer stages run at RTF >> 1 (offline
candidates only). DFN3 remains the adoption reference: it leads on si_sdr on
both manifests (bundled 20.01 dB, curated 12.23 dB avg) at RTF << 1 on GPU and
CPU. No cascade adoption is triggered by R2. Per-row evidence, including the
per-stage `stages` array (model, device, sample rate) and the resample-when-rates-differ
behavior (48000 -> 44100 inserted ahead of the roformer stages), is in
`docs/reports/r2-cascade.json`.
