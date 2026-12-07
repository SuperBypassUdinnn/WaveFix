# Candidate Model Ledger — Research Track

Candidates evaluated or planned for evaluation against the DeepFilterNet3
baseline. Status values: `done`, `to download`, `to acquire`, `stretch`, `wave 2`.

| Model | Task | Source / CKPT | Status | Notes |
|---|---|---|---|---|
| DFN3 | enhancement | bundled | done | Baseline; see `df/adapters/dfn3.py` |
| melband-denoise | enhancement | local ckpt | done | Local checkpoint, enhance via subprocess adapter on vendored roformer code |
| bs-roformer-denoise | enhancement | to download | to download | Band-split RoFormer denoise checkpoint |
| gtcrn | enhancement | to acquire | to acquire | GTCRN model to acquire |
| fullsubnet | enhancement | stretch | stretch, wave 2 | FullSubNet, wave 2 stretch goal |
| dccrn | enhancement | stretch | stretch, wave 2 | DCCRN, wave 2 stretch goal |
| mossformer2 | enhancement | stretch | stretch, wave 2 | MossFormer2, wave 2 stretch goal |
| demucs | separation | separation baseline | baseline | Demucs as separation baseline |
| roformer-sep | separation | local ckpts | local ckpts | RoFormer separation with local checkpoints |
