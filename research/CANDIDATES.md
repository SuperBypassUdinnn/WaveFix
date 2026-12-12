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
| mossformer2-se-48k | enhance | https://huggingface.co/alibabasglab/MossFormer2_SE_48K | to download | ClearVoice-Studio (Alibaba SG Lab), Apache-2.0 code + weights; native 48 kHz speech enhancement; runner research/scripts/clearvoice_runner.py, registry entry mossformer2-se-48k (subprocess). Onboarded under track C R1.3-b. |
| fullsubnet | enhancement | stretch | stretch, wave 2 | FullSubNet, wave 2 stretch goal |
| dccrn | enhancement | stretch | stretch, wave 2 | DCCRN, wave 2 stretch goal |
| mossformer2 | enhancement | stretch | stretch, wave 2 | MossFormer2, wave 2 stretch goal |
| demucs | separation | separation baseline | baseline | Demucs as separation baseline |
| roformer-sep | separation | local ckpts | local ckpts | RoFormer separation with local checkpoints |
| melband-roformer-denoise (poiqazwsx) | enhance | https://huggingface.co/poiqazwsx/melband-roformer-denoise | rejected | aufr33 reupload ("All credits for models goes to aufr33"); melband-denoise aufr33 is music-noise, not DNS-trained speech denoise; no license declared on model card; access date 2026-12-08 |
| melband-roformer-denoise (oulianov) | enhance | https://huggingface.co/oulianov/melband-roformer-denoise | rejected | aufr33 reupload (reuploaded by poiqazwsx); music-noise melband-denoise, not speech denoise; no license declared on model card; access date 2026-12-08 |
| melband-roformer-denoise (vibrioidxire) | enhance | https://huggingface.co/vibrioidxire/melband-roformer-denoise | rejected | aufr33 reupload; music-noise melband-denoise, not speech denoise; no license declared on model card; access date 2026-12-08 |
| R1.1-d speech-denoise roformer search | research | websearch + fetcher: HF tag search ("roformer denoise", "speech denoise roformer", "dns denoise roformer", "bs-roformer denoise speech"); HF full-text ("speech denoise roformer", "dns roformer"); GitHub repo search ("Sucialus denoise", "melband-roformer denoise", "BS-RoFormer speech denoise") | closed-negative | No DNS-trained MelBand/BS-Roformer speech-denoise checkpoint with a workable license found; "Sucialus" has 0 GitHub results (entity does not exist); every HF melband-roformer-denoise hit is an aufr33 music reupload. Negative result recorded — task closed (valid deliverable per controller ruling 3). Access date 2026-12-08. |
| voicefixer | restore | https://github.com/haoheliu/voicefixer (pip: voicefixer 0.1.3); weights https://zenodo.org/record/5600188 | to download | Offline whole-clip restore (denoise + dereverb + super-res + declip) at 44.1 kHz; MIT code + CC-BY-4.0 weights (access date 2026-12-08). Wired as registry entry `voicefixer` (task `restore`, subprocess adapter) backed by `research/scripts/voicefixer_runner.py`; weights cached at ~/.cache/voicefixer/ on first use, not committed. Chunks cannot be processed independently — the runner buffers chunks and restores the complete audio at close. |
| xtts-v2 | tts / voice cloning | https://huggingface.co/coqui/XTTS-v2 | to download | Coqui XTTS-v2, CPML non-commercial, research-only; natively supports Indonesian (id). Runner research/scripts/tts_respeak.py; CLI `tts_respeak <text> <speaker_wav> <out_path> [--language id]`. CPML lead recorded in research/LICENSES.md; never a bundled default per spec 6.3. Weights to HF cache on first run, not committed. | |
