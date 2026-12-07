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
| `bs-roformer-denoise` | https://huggingface.co/MrDense267/BS_Roformer_FNF2/resolve/main/model.ckpt | CC-BY-SA-4.0 (per HF model card, access date 2026-12-08) | 2026-12-08 | MSST-community BS-RoFormer release; research-only (share-alike, not bundled as a default per spec 6.3). Weights cached at `~/.cache/WaveFix/models/bs-roformer-denoise/model.ckpt`, not committed. |
| `gtcrn` | https://github.com/Xiaobin-Rong/gtcrn/raw/main/checkpoints/model_trained_on_dns3.tar | MIT (repo LICENSE, Copyright 2024 Rong Xiaobin) | 2026-12-08 | Official GTCRN repo (ICASSP 2024 paper, Xiaobin-Rong/gtcrn); DNS3-trained checkpoint. Weights cached at `~/.cache/WaveFix/models/gtcrn/model_trained_on_dns3.tar`, not committed. |
| Demucs (`htdemucs` bundle) | https://github.com/facebookresearch/demucs | MIT | 2026-12-08 | Separation baseline; `pip demucs` in the isolated `research/venvs/demucs` venv, htdemucs weights fetched to the HF cache on first run, not committed. |
| `model_bs_roformer_ep_317_sdr_12.9755.ckpt` | local ckpt under `~/.clone/Github/fadhlur-alaudin86/ultimatevocalremovergui/models/MDX_Net_Models/` | research-only (UVR; model asset license unconfirmed, no upstream LICENSE file) | 2026-12-08 | BandSplit RoFormer 2-stem separation ckpt (Vocals/Instrumental per its yaml); wired as registry entry roformer-sep, not bundled as default. |
| `melband_roformer_inst_v2.ckpt` | local ckpt under `~/.clone/Github/fadhlur-alaudin86/ultimatevocalremovergui/models/MDX_Net_Models/` | research-only (UVR; model asset license unconfirmed, no upstream LICENSE file) | 2026-12-08 | MelBand RoFormer instrumental separation ckpt (Instrumental/Vocals per its yaml); usable via roformer_runner `--weights` override, not bundled as default. |
| `curated` bench dataset | built locally into `~/.cache/WaveFix/datasets/curated/` by `research/scripts/build_curated_set.sh` from bundled CC0 freesound assets (`assets/clean_freesound_33711.wav`, `assets/noise_freesound_2530.wav`, `assets/noise_freesound_573577.wav`) plus synthetic segmentation/noise scaling | CC0 / public domain (source assets: freesound CC0, verified 2026-12-08; synthetic additions are PD-equivalent) | 2026-12-08 | Primary public dataset license not verifiable via available web tools, so the documented synthetic+public-domain fallback (controller ruling 1) is used; 12 enhance pairs + 2 separation stem entries; data cached, not committed. |
