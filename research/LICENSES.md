# License Ledger — Research Track

Ledger of asset/model licenses referenced by the research workspace.
Verification dates are when the license text was last confirmed against the
upstream source.

| Asset / Model | Source | License | Verified | Notes |
|---|---|---|---|---|
| `assets/noisy_snr0.wav` | bundled repo asset | CC0 / public domain (source: freesound) | 2026-12-08 | Bundled bench fixture, noisy input |
| `assets/clean_freesound_33711.wav` | bundled repo asset | CC0 / public domain (source: freesound 33711) | 2026-12-08 | Bundled bench fixture, clean reference |
| DeepFilterNet3 (baseline) | `models/` / `df/adapters/dfn3.py` | MIT | 2026-12-08 | Bundled baseline; see `LICENSE-MIT` |
| melband-denoise (model + vendored roformer code) | local ckpt under `~/.clone/Github/fadhlur-alaudin86/ultimatevocalremovergui/...`; vendored `third_party/roformer/` from UVR `lib_v5/roformer_native` | MIT (UVR code claim per README; no LICENSE file present in checkout, model asset license unconfirmed) | 2026-12-08 | research-only: license text not confirmed by an upstream LICENSE file; not for shipping pipeline |
