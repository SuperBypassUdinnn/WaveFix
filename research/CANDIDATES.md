# Candidate Model Ledger — Research Track

Candidates evaluated or planned for evaluation against the DeepFilterNet3
baseline. Status values: `done`, `to download`, `to acquire`, `stretch`, `wave 2`.

| Model | Task | Source / CKPT | Status | Notes |
|---|---|---|---|---|
| DFN3 | enhancement | bundled | done | Baseline; see `df/adapters/dfn3.py` |
| DeepFilterNet2 | enhancement | https://github.com/Rikorose/DeepFilterNet/raw/main/models/DeepFilterNet2.zip | acquired | DFN2 baseline comparison for R1.1 general-noise bench; adapter=dfn3, weights resolved via ensure_weights -> maybe_download_model, cached at ~/.cache/WaveFix/DeepFilterNet2/ |
| melband-denoise | enhancement | local ckpt | done | Local checkpoint, enhance via subprocess adapter on vendored roformer code |
| bs-roformer-denoise (FNF2) | enhancement | https://huggingface.co/MrDense267/BS_Roformer_FNF2/resolve/main/model.ckpt | benchmarked-rejected | FNF2 voice-extraction checkpoint (CC-BY-SA-4.0): reference-only, wrong task semantics for enhance, no runnable adapter -- rejected at C-9 adoption |
| gtcrn | enhancement | https://github.com/Xiaobin-Rong/gtcrn/raw/main/checkpoints/model_trained_on_dns3.tar | acquired | Acquired 2026-12-08; MIT; weights at ~/.cache/WaveFix/models/gtcrn/ |
| fullsubnet | enhancement | stretch | stretch, wave 2 | FullSubNet, wave 2 stretch goal |
| dccrn | enhancement | stretch | stretch, wave 2 | DCCRN, wave 2 stretch goal |
| mossformer2 | enhancement | stretch | stretch, wave 2 | MossFormer2, wave 2 stretch goal |
| demucs | separation | separation baseline | baseline | Demucs as separation baseline |
| roformer-sep | separation | local ckpts | local ckpts | RoFormer separation with local checkpoints |
