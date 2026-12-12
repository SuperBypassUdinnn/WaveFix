#!/usr/bin/env python3
# Purpose: chatterbox_respeak — Chatterbox-TTS-Indonesian voice cloning / re-synthesis
#   probe. Re-synthesizes TEXT cloned from a reference clip (speaker_wav, zero-shot
#   voice cloning via an audio prompt) and writes a 24 kHz mono WAV. Emits a single
#   JSON result to stdout only (diagnostics and progress go to stderr, protocol
#   hygiene as in asr_probe / tts_respeak).
#   Engine: grandhigh/Chatterbox-TTS-Indonesian, Apache-2.0 fine-tune of the
#   ResembleAI/chatterbox base (MIT code, MIT base weights). Indonesian-only
#   fine-tune — zero Indonesian support was the XTTS-v2 blocker that ended the
#   prior round; this pivot targets Indonesian directly. Weights (~532 MB) download
#   to the HF cache on first use via huggingface_hub snapshot_download, never
#   committed; see research/LICENSES.md and research/CANDIDATES.md. Nothing in
#   research/ is part of the shipping pipeline.
# Data & Logic Flow: argv -> respeak() -> snapshot_download("grandhigh/Chatterbox-TTS-Indonesian")
#   (HF cache, first use) -> build ChatterboxTTS from the .safetensors checkpoints
#   (ve / t3_cfg / s3gen) + tokenizer.json -> model.generate(text,
#   audio_prompt_path=speaker_wav) -> torchaudio.save(out_path, model.sr) ->
#   JSON {engine, device, text, out_path, duration_s} on stdout.
# Key Components: respeak() (synthesize + return result dict), main() (CLI).
#   Device ladder: CUDA fp32 first, then CPU fallback (0.5B model fp32 may not fit
#   a 4 GB card; the effective device is recorded in the result, never raised to
#   the caller as OOM).
#   Module import needs neither chatterbox-tts nor torch (all heavy imports are
#   local to respeak()), so offline tests can import the module stub-free.

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

CHATTERBOX_REPO = "grandhigh/Chatterbox-TTS-Indonesian"
DEFAULT_LANGUAGE = "id"
DEFAULT_DEVICE = "auto"
ENGINE = "chatterbox-tts-indonesian"


def _load_model(device: str):
    """Build a ChatterboxTTS from the Indonesian fine-tune checkpoint set.

    The grandhigh checkpoint ships safetensors weights (ve / t3_cfg / s3gen) plus
    tokenizer.json; chatterbox's own ChatterboxTTS.from_local expects legacy .pt
    pickles, so the tensors are loaded here with safetensors into the same model
    classes (identical architecture to the ResembleAI/chatterbox base).
    """
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file

    from chatterbox.models.t3 import T3
    from chatterbox.models.s3gen import S3Gen
    from chatterbox.models.voice_encoder import VoiceEncoder
    from chatterbox.models.tokenizers import EnTokenizer
    from chatterbox.tts import ChatterboxTTS

    ckpt_dir = Path(snapshot_download(repo_id=CHATTERBOX_REPO))

    ve = VoiceEncoder()
    ve.load_state_dict(load_file(ckpt_dir / "ve.safetensors"))
    ve.to(device).eval()

    t3 = T3()
    t3.load_state_dict(load_file(ckpt_dir / "t3_cfg.safetensors"))
    t3.to(device).eval()

    s3gen = S3Gen()
    # The checkpoint omits S3Tokenizer's derivable buffers
    # (tokenizer.window, _mel_filters — see
    # chatterbox.models.s3tokenizer.ignore_state_dict_missing); load non-strict
    # so they keep their freshly-initialized values.
    s3gen.load_state_dict(load_file(ckpt_dir / "s3gen.safetensors"), strict=False)
    s3gen.to(device).eval()

    tokenizer = EnTokenizer(str(ckpt_dir / "tokenizer.json"))
    return ChatterboxTTS(t3, s3gen, ve, tokenizer, device)


def respeak(
    text: str,
    speaker_wav: str | Path,
    out_path: str | Path,
    language: str = DEFAULT_LANGUAGE,
    device: str = DEFAULT_DEVICE,
) -> dict:
    """Re-synthesize ``text`` in the speaker's voice cloned from ``speaker_wav``.

    Uses grandhigh/Chatterbox-TTS-Indonesian (Apache-2.0 fine-tune of the
    ResembleAI/chatterbox base, MIT). Zero-shot voice cloning: the speaker voice
    comes from ``speaker_wav`` (audio prompt); ``language`` is recorded in the
    result (the fine-tune is Indonesian, "id" expected).

    Returns ``{"engine", "device", "text", "out_path", "duration_s"}``.
    """
    import soundfile as sf
    import torch
    import torchaudio

    resolved_device = device
    if resolved_device == "auto":
        resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
    last_error: Exception | None = None
    model = None
    wav = None
    # Device ladder wraps load AND generation: a 4 GB card can OOM mid-sampling
    # (fp32 0.5B model), in which case we fall back to CPU. The effective choice
    # is recorded in the result, never raised to the caller as OOM.
    for cand_device in ["cuda", "cpu"] if resolved_device == "cuda" else ["cpu", "cuda"]:
        try:
            model = _load_model(cand_device)
            wav = model.generate(str(text), audio_prompt_path=str(speaker_wav))
            resolved_device = cand_device
            break
        except Exception as error:  # OOM / unsupported device -> try next
            last_error = error
            continue
    if model is None or wav is None:
        raise RuntimeError(
            f"could not load/generate with ChatterboxTTS-Indonesian ({CHATTERBOX_REPO}): {last_error}"
        )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(wav, torch.Tensor):
        wav = wav.detach().cpu()
    torchaudio.save(str(out_path), wav.unsqueeze(0) if wav.ndim == 1 else wav, int(model.sr))
    info = sf.info(str(out_path))
    return {
        "engine": ENGINE,
        "device": resolved_device,
        "text": str(text),
        "out_path": str(out_path),
        "duration_s": round(float(info.duration), 3),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="chatterbox_respeak",
        description="Chatterbox-TTS-Indonesian voice cloning / re-synthesis "
        "(Apache-2.0 fine-tune of MIT-licensed ResembleAI/chatterbox): "
        "synthesize TEXT cloned from SPEAKER_WAV into OUT_PATH.",
    )
    parser.add_argument("text", help="text to synthesize (Indonesian, e.g. 'Halo semuanya')")
    parser.add_argument("speaker_wav", help="clean reference clip (speaker voice to clone)")
    parser.add_argument("out_path", help="output WAV path")
    parser.add_argument(
        "--language",
        default=DEFAULT_LANGUAGE,
        help="BCP-47 language code (default: id; Indonesian fine-tune)",
    )
    args = parser.parse_args(argv)

    try:
        result = respeak(args.text, args.speaker_wav, args.out_path, language=args.language)
    except Exception as error:  # model load / IO failures -> stderr + non-zero exit
        print(f"error: {error}", file=sys.stderr)
        return 3

    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
