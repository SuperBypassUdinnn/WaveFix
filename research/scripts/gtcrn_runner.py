#!/usr/bin/env python3
# Purpose: gtcrn_runner — isolated stdio subprocess runner for the GTCRN
#   speech-enhancement model (general-noise, DNS3 lineage; Task R1.1-b).
#   Implements the Task C-3 subprocess runner protocol (JSON lines on stdin/stdout):
#     in:  {"op": "load", "device": "cpu"|"cuda"}
#     out: {"ok": true, "data": {"sr": <int>}}
#     in:  {"op": "chunk", "data": {"audio": <base64 float32 LE>, "shape": [C,T], "sr": <int>}}
#     out: {"ok": true, "data": {"audio": <base64 float32 LE>, "shape": [C,T], "sr": <int>}}
#   The runner loads the PyTorch checkpoint once (persistent process; the loaded
#   model is the internal state carried across chunks) and enhances at the
#   model's ACTUAL sample rate (16 kHz, pinned from GTCRN's ERB fs=16000 and the
#   official Xiaobin-Rong/gtcrn infer.py, not assumed). The CLI boundary performs
#   the 48 kHz -> 16 kHz -> 48 kHz resampling, so the runner receives and returns
#   audio at 16 kHz.
# Data & Logic Flow: argv -> load GTCRN from weights (once, selected by --model-name)
#   -> loop: read one JSON request line, per-channel STFT -> complex-ratio mask ->
#   length-preserving ISTFT for each ``chunk`` op, write one JSON response per
#   request. All diagnostics go to stderr; stdout carries only protocol lines.
# Key Components: GTCRN and submodules (vendored from Xiaobin-Rong/gtcrn),
#   load_model, enhance_chunk, main stdin loop.

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

MODEL_NAME = "gtcrn"
MODEL_SR = 16000  # pinned from the model (ERB fs=16000, official infer.py asserts fs==16000)
REGISTRY = REPO_ROOT / "models" / "registry.json"
CACHE_MODELS_DIR = Path.home() / ".cache" / "WaveFix" / "models"

N_FFT = 512
HOP_LENGTH = 256
WIN_LENGTH = 512


def respond(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def fail(code: str, message: str) -> None:
    respond({"ok": False, "code": code, "message": message})


def _resolve_registry_spec(model_name: str) -> dict:
    data = json.loads(REGISTRY.read_text(encoding="utf-8"))
    entries = data if isinstance(data, list) else [data]
    for entry in entries:
        if entry.get("name") == model_name:
            return entry
    raise RuntimeError(f"{model_name!r} not found in {REGISTRY}")


def _resolve_weights(spec: dict) -> Path:
    weights = spec.get("weights")
    candidates: list[Path] = []
    if weights:
        candidates.append(Path(weights).expanduser())
    candidates.append(CACHE_MODELS_DIR / Path(spec.get("weights", f"{model_name_ckpt(spec)}")).name)
    for c in candidates:
        if c.is_file():
            return c
    raise RuntimeError(f"no weights file found for {spec.get('name')} (tried {candidates})")


def model_name_ckpt(spec: dict) -> str:
    return spec.get("name", MODEL_NAME) + ".tar"


class ERB(torch.nn.Module):
    """ERB analysis/synthesis filterbank (fixed, non-learned). fs pinned to 16000."""

    def __init__(
        self,
        erb_subband_1: int = 65,
        erb_subband_2: int = 64,
        nfft: int = N_FFT,
        high_lim: int = 8000,
        fs: int = MODEL_SR,
    ):
        super().__init__()
        erb_filters = self.erb_filter_banks(erb_subband_1, erb_subband_2, nfft, high_lim, fs)
        nfreqs = nfft // 2 + 1
        self.erb_subband_1 = erb_subband_1
        self.erb_fc = torch.nn.Linear(nfreqs - erb_subband_1, erb_subband_2, bias=False)
        self.ierb_fc = torch.nn.Linear(erb_subband_2, nfreqs - erb_subband_1, bias=False)
        self.erb_fc.weight = torch.nn.Parameter(erb_filters, requires_grad=False)
        self.ierb_fc.weight = torch.nn.Parameter(erb_filters.T, requires_grad=False)

    @staticmethod
    def hz2erb(freq_hz: float) -> float:
        return 21.4 * np.log10(0.00437 * freq_hz + 1)

    @staticmethod
    def erb2hz(erb_f: float) -> float:
        return (10 ** (erb_f / 21.4) - 1) / 0.00437

    def erb_filter_banks(
        self, erb_subband_1: int, erb_subband_2: int, nfft: int, high_lim: int, fs: int
    ) -> torch.Tensor:
        low_lim = erb_subband_1 / nfft * fs
        erb_low = self.hz2erb(low_lim)
        erb_high = self.hz2erb(high_lim)
        erb_points = np.linspace(erb_low, erb_high, erb_subband_2)
        bins = np.round(self.erb2hz(erb_points) / fs * nfft).astype(np.int32)
        erb_filters = np.zeros([erb_subband_2, nfft // 2 + 1], dtype=np.float32)
        erb_filters[0, bins[0] : bins[1]] = (bins[1] - np.arange(bins[0], bins[1]) + 1e-12) / (
            bins[1] - bins[0] + 1e-12
        )
        for i in range(erb_subband_2 - 2):
            erb_filters[i + 1, bins[i] : bins[i + 1]] = (
                np.arange(bins[i], bins[i + 1]) - bins[i] + 1e-12
            ) / (bins[i + 1] - bins[i] + 1e-12)
            erb_filters[i + 1, bins[i + 1] : bins[i + 2]] = (
                bins[i + 2] - np.arange(bins[i + 1], bins[i + 2]) + 1e-12
            ) / (bins[i + 2] - bins[i + 1] + 1e-12)
        erb_filters[-1, bins[-2] : bins[-1] + 1] = 1 - erb_filters[-2, bins[-2] : bins[-1] + 1]
        erb_filters = erb_filters[:, erb_subband_1:]
        return torch.from_numpy(np.abs(erb_filters))

    def bm(self, x):  # (B,C,T,F) -> (B,C,T,erb_subband_2)
        x_low = x[..., : self.erb_subband_1]
        x_high = self.erb_fc(x[..., self.erb_subband_1 :])
        return torch.cat([x_low, x_high], dim=-1)

    def bs(self, x_erb):  # (B,C,T,erb_subband_2) -> (B,C,T,F)
        x_erb_low = x_erb[..., : self.erb_subband_1]
        x_erb_high = self.ierb_fc(x_erb[..., self.erb_subband_1 :])
        return torch.cat([x_erb_low, x_erb_high], dim=-1)


class SFE(torch.nn.Module):
    """Subband feature extraction via time unfolding."""

    def __init__(self, kernel_size: int = 3, stride: int = 1):
        super().__init__()
        self.kernel_size = kernel_size
        self.unfold = torch.nn.Unfold(
            kernel_size=(1, kernel_size), stride=(1, stride), padding=(0, (kernel_size - 1) // 2)
        )

    def forward(self, x):  # (B,C,T,F) -> (B,C*kernel,T,F)
        xs = self.unfold(x)
        return xs.reshape(x.shape[0], x.shape[1] * self.kernel_size, x.shape[2], x.shape[3])


class TRA(torch.nn.Module):
    """Temporal recurrent attention."""

    def __init__(self, channels: int):
        super().__init__()
        self.att_gru = torch.nn.GRU(channels, channels * 2, 1, batch_first=True)
        self.att_fc = torch.nn.Linear(channels * 2, channels)
        self.att_act = torch.nn.Sigmoid()

    def forward(self, x):  # (B,C,T,F) -> (B,C,T,F)
        zt = torch.mean(x.pow(2), dim=-1)  # (B,C,T)
        at = self.att_gru(zt.transpose(1, 2))[0]
        at = self.att_fc(at).transpose(1, 2)
        at = self.att_act(at)
        return x * at[..., None]


class ConvBlock(torch.nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        groups=1,
        use_deconv=False,
        is_last=False,
    ):
        super().__init__()
        conv_module = torch.nn.ConvTranspose2d if use_deconv else torch.nn.Conv2d
        self.conv = conv_module(
            in_channels, out_channels, kernel_size, stride, padding, groups=groups
        )
        self.bn = torch.nn.BatchNorm2d(out_channels)
        self.act = torch.nn.Tanh() if is_last else torch.nn.PReLU()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class GTConvBlock(torch.nn.Module):
    """Group temporal convolution (ShuffleNetV2-style channel shuffle)."""

    def __init__(
        self, in_channels, hidden_channels, kernel_size, stride, padding, dilation, use_deconv=False
    ):
        super().__init__()
        self.use_deconv = use_deconv
        self.pad_size = (kernel_size[0] - 1) * dilation[0]
        conv_module = torch.nn.ConvTranspose2d if use_deconv else torch.nn.Conv2d
        from einops import rearrange

        self.rearrange = rearrange

        self.sfe = SFE(kernel_size=3, stride=1)
        self.point_conv1 = conv_module(in_channels // 2 * 3, hidden_channels, 1)
        self.point_bn1 = torch.nn.BatchNorm2d(hidden_channels)
        self.point_act = torch.nn.PReLU()
        self.depth_conv = conv_module(
            hidden_channels,
            hidden_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=hidden_channels,
        )
        self.depth_bn = torch.nn.BatchNorm2d(hidden_channels)
        self.depth_act = torch.nn.PReLU()
        self.point_conv2 = conv_module(hidden_channels, in_channels // 2, 1)
        self.point_bn2 = torch.nn.BatchNorm2d(in_channels // 2)
        self.tra = TRA(in_channels // 2)

    def shuffle(self, x1, x2):
        x = torch.stack([x1, x2], dim=1)
        x = x.transpose(1, 2).contiguous()  # (B,C,2,T,F)
        x = self.rearrange(x, "b c g t f -> b (c g) t f")  # (B,2C,T,F)
        return x

    def forward(self, x):  # (B,C,T,F) -> (B,C,T,F)
        x1, x2 = torch.chunk(x, chunks=2, dim=1)
        x1 = self.sfe(x1)
        h1 = self.point_act(self.point_bn1(self.point_conv1(x1)))
        h1 = torch.nn.functional.pad(h1, [0, 0, self.pad_size, 0])
        h1 = self.depth_act(self.depth_bn(self.depth_conv(h1)))
        h1 = self.point_bn2(self.point_conv2(h1))
        h1 = self.tra(h1)
        return self.shuffle(h1, x2)


class GRNN(torch.nn.Module):
    """Grouped RNN; optionally returns its final hidden state."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int = 1,
        batch_first: bool = True,
        bidirectional: bool = False,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.rnn1 = torch.nn.GRU(
            input_size // 2,
            hidden_size // 2,
            num_layers,
            batch_first=batch_first,
            bidirectional=bidirectional,
        )
        self.rnn2 = torch.nn.GRU(
            input_size // 2,
            hidden_size // 2,
            num_layers,
            batch_first=batch_first,
            bidirectional=bidirectional,
        )

    def forward(self, x, h=None):
        """x: (B, seq_length, input_size); h: (num_layers, B, hidden_size)."""
        if h is None:
            num_dirs = 2 if self.bidirectional else 1
            h = torch.zeros(
                self.num_layers * num_dirs, x.shape[0], self.hidden_size, device=x.device
            )
        x1, x2 = torch.chunk(x, chunks=2, dim=-1)
        h1, h2 = torch.chunk(h, chunks=2, dim=-1)
        h1, h2 = h1.contiguous(), h2.contiguous()
        y1, h1 = self.rnn1(x1, h1)
        y2, h2 = self.rnn2(x2, h2)
        return torch.cat([y1, y2], dim=-1), torch.cat([h1, h2], dim=-1)


class DPGRNN(torch.nn.Module):
    """Grouped dual-path RNN; carries hidden state across chunks when provided."""

    def __init__(self, input_size: int, width: int, hidden_size: int, **kwargs):
        super().__init__(**kwargs)
        self.input_size = input_size
        self.width = width
        self.hidden_size = hidden_size
        self.intra_rnn = GRNN(
            input_size=input_size, hidden_size=hidden_size // 2, bidirectional=True
        )
        self.intra_fc = torch.nn.Linear(hidden_size, hidden_size)
        self.intra_ln = torch.nn.LayerNorm((width, hidden_size), eps=1e-8)
        self.inter_rnn = GRNN(input_size=input_size, hidden_size=hidden_size, bidirectional=False)
        self.inter_fc = torch.nn.Linear(hidden_size, hidden_size)
        self.inter_ln = torch.nn.LayerNorm((width, hidden_size), eps=1e-8)

    def forward(self, x, h=None):
        """x: (B, C, T, F); h: optional intra-hidden carried across chunks."""
        intra_h = None if h is None else h[0]
        # Intra RNN over time.
        xp = x.permute(0, 2, 3, 1)  # (B, T, F, C)
        intra_x = xp.reshape(xp.shape[0] * xp.shape[1], xp.shape[2], xp.shape[3])  # (B*T, F, C)
        intra_y, intra_h = self.intra_rnn(intra_x, intra_h)  # (B*T, F, C)
        intra_x = self.intra_fc(intra_y)  # (B*T, F, hidden)
        intra_x = intra_x.reshape(x.shape[0], -1, self.width, self.hidden_size)  # (B, T, F, C)
        intra_x = self.intra_ln(intra_x)
        intra_out = torch.add(xp, intra_x)  # (B, T, F, C)
        # Inter RNN over frequency.
        x_inter = intra_out.permute(0, 2, 1, 3)  # (B, F, T, C)
        inter_x = x_inter.reshape(
            x_inter.shape[0] * x_inter.shape[1], x_inter.shape[2], x_inter.shape[3]
        )
        inter_y, _ = self.inter_rnn(inter_x, None)  # (B*F, T, C)
        inter_x = self.inter_fc(inter_y)
        inter_x = inter_x.reshape(x.shape[0], self.width, -1, self.hidden_size)  # (B, F, T, C)
        inter_x = inter_x.permute(0, 2, 1, 3)  # (B, T, F, C)
        inter_x = self.inter_ln(inter_x)
        inter_out = torch.add(intra_out, inter_x)  # (B, T, F, C)
        dual_out = inter_out.permute(0, 3, 1, 2)  # (B, C, T, F)
        return dual_out, (intra_h, None)


class Encoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.en_convs = torch.nn.ModuleList(
            [
                ConvBlock(3 * 3, 16, (1, 5), stride=(1, 2), padding=(0, 2), is_last=False),
                ConvBlock(16, 16, (1, 5), stride=(1, 2), padding=(0, 2), groups=2, is_last=False),
                GTConvBlock(16, 16, (3, 3), stride=(1, 1), padding=(0, 1), dilation=(1, 1)),
                GTConvBlock(16, 16, (3, 3), stride=(1, 1), padding=(0, 1), dilation=(2, 1)),
                GTConvBlock(16, 16, (3, 3), stride=(1, 1), padding=(0, 1), dilation=(5, 1)),
            ]
        )

    def forward(self, x):
        en_outs = []
        for conv in self.en_convs:
            x = conv(x)
            en_outs.append(x)
        return x, en_outs


class Decoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.de_convs = torch.nn.ModuleList(
            [
                GTConvBlock(
                    16,
                    16,
                    (3, 3),
                    stride=(1, 1),
                    padding=(2 * 5, 1),
                    dilation=(5, 1),
                    use_deconv=True,
                ),
                GTConvBlock(
                    16,
                    16,
                    (3, 3),
                    stride=(1, 1),
                    padding=(2 * 2, 1),
                    dilation=(2, 1),
                    use_deconv=True,
                ),
                GTConvBlock(
                    16,
                    16,
                    (3, 3),
                    stride=(1, 1),
                    padding=(2 * 1, 1),
                    dilation=(1, 1),
                    use_deconv=True,
                ),
                ConvBlock(
                    16,
                    16,
                    (1, 5),
                    stride=(1, 2),
                    padding=(0, 2),
                    groups=2,
                    use_deconv=True,
                    is_last=False,
                ),
                ConvBlock(
                    16, 2, (1, 5), stride=(1, 2), padding=(0, 2), use_deconv=True, is_last=True
                ),
            ]
        )

    def forward(self, x, en_outs):
        n_layers = len(self.de_convs)
        for i in range(n_layers):
            x = self.de_convs[i](x + en_outs[n_layers - 1 - i])
        return x


class Mask(torch.nn.Module):
    """Complex ratio mask."""

    def forward(self, mask, spec):
        s_real = spec[:, 0] * mask[:, 0] - spec[:, 1] * mask[:, 1]
        s_imag = spec[:, 1] * mask[:, 0] + spec[:, 0] * mask[:, 1]
        return torch.stack([s_real, s_imag], dim=1)  # (B, 2, T, F)


class GTCRN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.erb = ERB(65, 64)
        self.sfe = SFE(3, 1)
        self.encoder = Encoder()
        self.dpgrnn1 = DPGRNN(16, 33, 16)
        self.dpgrnn2 = DPGRNN(16, 33, 16)
        self.decoder = Decoder()
        self.mask = Mask()
        self._hn1 = None  # intra hidden state carried across chunks (chunk continuity)
        self._hn2 = None

    def forward(self, spec):
        """spec: (B, F, T, 2) real/imag stacked; returns (B, F, T, 2)."""
        spec_ref = spec
        spec_real = spec[..., 0].permute(0, 2, 1)  # (B, T, F)
        spec_imag = spec[..., 1].permute(0, 2, 1)
        spec_mag = torch.sqrt(spec_real**2 + spec_imag**2 + 1e-12)
        feat = torch.stack([spec_mag, spec_real, spec_imag], dim=1)  # (B, 3, T, 257)
        feat = self.erb.bm(feat)  # (B, 3, T, 129)
        feat = self.sfe(feat)  # (B, 9, T, 129)
        feat, en_outs = self.encoder(feat)
        feat, h1 = self.dpgrnn1(feat, self._hn1)
        self._hn1 = h1
        feat, h2 = self.dpgrnn2(feat, self._hn2)
        self._hn2 = h2
        m_feat = self.decoder(feat, en_outs)
        m = self.erb.bs(m_feat)
        spec_enh = self.mask(m, spec_ref.permute(0, 3, 2, 1))  # (B, 2, T, F)
        return spec_enh.permute(0, 3, 2, 1)  # (B, F, T, 2)

    def reset_state(self):
        """Clear the chunk-continuity hidden state (start of a new job)."""
        self._hn1 = None
        self._hn2 = None


def load_model(device: str, weights_path: Path) -> GTCRN:
    model = GTCRN().to(device).eval()
    state_dict = torch.load(weights_path, map_location=device, weights_only=False)
    if isinstance(state_dict, dict) and "model" in state_dict:
        state_dict = state_dict["model"]
    model.load_state_dict(state_dict)
    model.reset_state()
    return model


def _stft(sig: torch.Tensor, win: torch.Tensor) -> torch.Tensor:
    """Complex STFT (F, T). ``return_complex=True`` is explicit so the call is
    stable across PyTorch releases (real input otherwise errors in newer
    releases)."""
    return torch.stft(sig, N_FFT, HOP_LENGTH, WIN_LENGTH, win, return_complex=True)


def _istft(spec_c: torch.Tensor, win: torch.Tensor, length: int) -> torch.Tensor:
    """Length-preserving complex ISTFT back to ``length`` samples."""
    return torch.istft(spec_c, N_FFT, HOP_LENGTH, WIN_LENGTH, win, length=length)


def enhance_chunk(model: GTCRN, audio: np.ndarray, sr: int) -> np.ndarray:
    """Enhance one chunk.

    ``audio`` is [C, T] float32 at the model sample rate (``sr``, metadata only
    — the CLI boundary performs the 48 kHz <-> 16 kHz resampling). Each channel
    is enhanced independently: STFT -> complex-ratio mask -> length-preserving
    ISTFT. Output is [C, T] float32, same length as the input. The GRNN hidden
    state persists across calls (chunk continuity); call model.reset_state() to
    start a new job.
    """
    device = next(model.parameters()).device
    win = torch.hann_window(N_FFT).pow(0.5).to(device)
    channels, total = audio.shape
    outs = []
    for c in range(channels):
        sig = torch.from_numpy(np.ascontiguousarray(audio[c], dtype=np.float32)).to(device)
        spec_c = _stft(sig, win)  # (F, T) complex
        spec_ri = torch.view_as_real(spec_c.contiguous())[None]  # (1, F, T, 2) real
        with torch.no_grad():
            out = model(spec_ri)[0]  # (F, T, 2) real mask-applied spectrum
        out_c = torch.view_as_complex(out.contiguous())  # (F, T) complex
        outs.append(_istft(out_c, win, total).detach().cpu().numpy())
    return np.stack(outs, axis=0).astype(np.float32, copy=False)


def main() -> int:
    parser = argparse.ArgumentParser(prog="gtcrn_runner")
    parser.add_argument("--load", action="store_true", help="load model and keep running")
    parser.add_argument("--device", default="cpu", help="torch device for the model")
    parser.add_argument(
        "--model-name",
        default=MODEL_NAME,
        help="registry entry name (gtcrn)",
    )
    parser.add_argument("--weights", default=None, help="override checkpoint path")
    parser.add_argument(
        "--task",
        default="enhance",
        help="task type (enhance = single output)",
    )
    args = parser.parse_args()

    model = None
    model_sr = MODEL_SR
    reset_needed = True

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue
        op = req.get("op")
        if op == "load":
            if model is not None:
                respond({"ok": True, "data": {"sr": model_sr}})
                continue
            try:
                if args.weights:
                    weights_path = Path(args.weights).expanduser()
                else:
                    weights_path = _resolve_weights(_resolve_registry_spec(args.model_name))
                model = load_model(args.device, weights_path)
                model.reset_state()
                reset_needed = False
                respond({"ok": True, "data": {"sr": model_sr}})
            except Exception as exc:  # noqa: BLE001 - surface load failure to adapter
                sys.stderr.write(f"gtcrn load failed: {exc}\n")
                sys.stderr.flush()
                fail("ERR_LOAD", str(exc))
            continue
        if op == "chunk":
            if model is None:
                fail("ERR_NOT_LOADED", "model not loaded; send op=load first")
                continue
            data = req.get("data", {})
            try:
                audio_b64 = data["audio"]
                shape = data["shape"]
                audio = np.frombuffer(base64.b64decode(audio_b64), dtype="<f4").reshape(
                    [int(d) for d in shape]
                )
            except (KeyError, ValueError, TypeError) as exc:
                fail("ERR_BAD_CHUNK", str(exc))
                continue
            try:
                if reset_needed:
                    model.reset_state()
                    reset_needed = False
                enhanced = enhance_chunk(model, audio, int(data.get("sr", model_sr)))
                respond(
                    {
                        "ok": True,
                        "data": {
                            "audio": base64.b64encode(
                                np.ascontiguousarray(enhanced, dtype="<f4").tobytes()
                            ).decode("ascii"),
                            "shape": [int(d) for d in enhanced.shape],
                            "sr": model_sr,
                        },
                    }
                )
            except Exception as exc:  # noqa: BLE001 - surface inference failure
                sys.stderr.write(f"gtcrn chunk failed: {exc}\n")
                sys.stderr.flush()
                fail("ERR_INFERENCE", str(exc))
            continue
        # Unknown op: ignore.
    return 0


if __name__ == "__main__":
    sys.exit(main())
