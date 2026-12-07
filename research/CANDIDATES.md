# Candidate Model Ledger — Research Track

Candidates evaluated or planned for evaluation against the DeepFilterNet3
baseline. Status values: `done`, `to download`, `to acquire`, `stretch`, `wave 2`.

| Model | Task | Source / CKPT | Status | Notes |
|---|---|---|---|---|
| DFN3 | enhancement | bundled | done | Baseline; see `df/adapters/dfn3.py` |
| melband-denoise | enhancement | local ckpt | done | Local checkpoint, enhance via subprocess adapter on vendored roformer code |
| bs-roformer-denoise | enhancement | https://huggingface.co/MrDense267/BS_Roformer_FNF2/resolve/main/model.ckpt | acquired | Acquired 2026-12-08; CC-BY-SA-4.0 (research-only); weights at ~/.cache/WaveFix/models/bs-roformer-denoise/ |
| gtcrn | enhancement | https://github.com/Xiaobin-Rong/gtcrn/raw/main/checkpoints/model_trained_on_dns3.tar | acquired | Acquired 2026-12-08; MIT; weights at ~/.cache/WaveFix/models/gtcrn/ |
| fullsubnet | enhancement | stretch | stretch, wave 2 | FullSubNet, wave 2 stretch goal |
| dccrn | enhancement | stretch | stretch, wave 2 | DCCRN, wave 2 stretch goal |
| mossformer2 | enhancement | stretch | stretch, wave 2 | MossFormer2, wave 2 stretch goal |
| demucs | separation | separation baseline | baseline | Demucs as separation baseline |
| roformer-sep | separation | local ckpts | local ckpts | RoFormer separation with local checkpoints |
