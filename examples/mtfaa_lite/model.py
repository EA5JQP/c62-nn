# SPDX-License-Identifier: GPL-3.0-or-later
"""MTFAA-lite: a small MTFAA-style speech enhancement network for the c62's NPU.

Signal path (8 kHz): STFT (256-point FFT, hop 128, sine window), 128 bins (Nyquist dropped)
-> features (DSP) -> this network (NPU) -> complex mask -> inverse STFT (DSP).

Features, 3 channels per bin: |X|^0.5, and X/|X|^0.5 (real, imag): the spectrum with its
magnitude compressed. The network sees a chunk of T frames: input (1, 3, T, 128), output a
complex mask (1, 2, T, 128); the enhanced spectrum is X * (tanh(mr) + j tanh(mi))
(apply_mask: the tanh runs on the DSP).

Layout follows MTFAA (Zhang et al., 2022): frequency down-sampling encoder, a middle that
alternates frequency context (convolutions along frequency) and time context (a GRU), and a
transposed-convolution decoder with skip connections. Thinker's GRU on venus takes batch 1
only, so the time GRU runs over all bands at once instead of one GRU per band.
"""
import math
import torch
import torch.nn as nn

N_FFT, HOP, NB = 256, 128, 128


def stft(x):
    """x: (B, N) -> complex (B, T, NB)."""
    win = torch.sin(math.pi * torch.arange(N_FFT) / N_FFT)
    X = torch.stft(x, N_FFT, HOP, window=win, center=False, return_complex=True)
    return X[:, :NB].transpose(1, 2)


def istft(X, length):
    """complex (B, T, NB) -> (B, length): inverse FFT, sine window, overlap-add. The sine
    window applied twice at 50% overlap sums to 1, so this reconstructs exactly; it is
    also what the DSP does."""
    win = torch.sin(math.pi * torch.arange(N_FFT) / N_FFT)
    X = torch.cat([X, torch.zeros_like(X[..., :1])], -1)          # Nyquist bin back
    frames = torch.fft.irfft(X, N_FFT) * win                       # (B, T, N_FFT)
    B, T, _ = frames.shape
    y = torch.nn.functional.fold(frames.transpose(1, 2), (1, HOP * (T - 1) + N_FFT),
                                 (1, N_FFT), stride=(1, HOP))[:, 0, 0]
    return torch.nn.functional.pad(y, (0, max(0, length - y.shape[1])))[:, :length]


def features(X):
    """complex (B, T, F) -> (B, 3, T, F)."""
    mag = X.abs().clamp_min(1e-8)
    c = X / mag.sqrt()
    return torch.stack([mag.sqrt(), c.real, c.imag], 1)


def apply_mask(X, m):
    """X complex (B, T, F), m (B, 2, T, F) the network output -> complex (B, T, F).
    The tanh bounding the mask is here, not in the network: on venus, iqTanh takes int16
    input only, and on the DSP it costs little (2 x 128 values per frame)."""
    m = torch.tanh(m)
    return X * torch.complex(m[:, 0], m[:, 1])


class FreqBlock(nn.Module):
    """Frequency context: a convolution along frequency (residual). No dilation: venus
    convolutions take dilation 1 only, so wider kernels (at most 5) give the context instead."""

    def __init__(self, c, k):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(c, c, (1, k), 1, (0, k // 2)), nn.BatchNorm2d(c), nn.ReLU())

    def forward(self, x):
        return x + self.conv(x)


class TimeBlock(nn.Module):
    """Time context: one GRU over all bands (Thinker's GRU on venus takes batch 1 only).
    (B, C, T, F) -> (B, T, C*F) -> Linear -> GRU -> Linear -> back, residual."""

    def __init__(self, c, f, h):
        super().__init__()
        self.inp, self.gru, self.out = nn.Linear(c * f, h), nn.GRU(h, h, batch_first=True), nn.Linear(h, c * f)

    def forward(self, x):
        B, C, T, F = x.shape
        y = x.permute(0, 2, 1, 3).reshape(B, T, C * F)
        y = self.out(self.gru(self.inp(y))[0])
        return x + y.reshape(B, T, C, F).permute(0, 2, 1, 3)


def down(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, (1, 5), (1, 2), (0, 2)), nn.BatchNorm2d(cout), nn.ReLU())


def up(cin, cout, last=False):
    conv = nn.ConvTranspose2d(cin, cout, (1, 4), (1, 2), (0, 1))
    return conv if last else nn.Sequential(conv, nn.BatchNorm2d(cout), nn.ReLU())


class MTFAALite(nn.Module):
    def __init__(self, c1=16, c2=16, h=96):
        super().__init__()
        self.e1, self.e2 = down(3, c1), down(c1, c2)           # 128 -> 64 -> 32 bins
        self.mid = nn.Sequential(FreqBlock(c2, 3), FreqBlock(c2, 5), TimeBlock(c2, NB // 4, h),
                                 FreqBlock(c2, 5), TimeBlock(c2, NB // 4, h))
        self.d2, self.d1 = up(2 * c2, c1), up(2 * c1, 2, last=True)

    def forward(self, f):                        # f: (B, 3, T, 128)
        e1 = self.e1(f)
        e2 = self.e2(e1)
        m = self.mid(e2)
        d2 = self.d2(torch.cat([m, e2], 1))
        return self.d1(torch.cat([d2, e1], 1))              # (B, 2, T, 128), mask before tanh


def tie_gru_scales(model):
    """Thinker's GRU on venus requires the output scale to equal the hidden-state scale;
    Linger's output quantizer drifts from it during training. Copy the hidden quantizer's
    state into the output quantizer (both directions) before export."""
    import torch
    n = 0
    for mod in model.modules():
        for h, o in (("hidden_quantizer", "output_quantizer"),
                     ("hidden_reverse_quantizer", "output_reverse_quantizer")):
            hq, oq = getattr(mod, h, None), getattr(mod, o, None)
            if hq is None or oq is None:
                continue
            with torch.no_grad():
                for buf in ("scale", "running_data", "learning_data"):
                    if hasattr(hq, buf) and hasattr(oq, buf):
                        getattr(oq, buf).copy_(getattr(hq, buf))
            n += 1
    return n


def fix_onnx(path):
    """Linger 3.1.1 exports QTanh/QSigmoid with quant_mode only; this Thinker's tpacker wants
    platform_quant on them (other ops accept either). Add platform_quant="luna_quant" (the
    venus/LUNA quantization) where it is missing."""
    import onnx
    m = onnx.load(path)
    n = 0
    for node in m.graph.node:
        if node.op_type in ("QTanh", "QSigmoid") and "platform_quant" not in [a.name for a in node.attribute]:
            node.attribute.append(onnx.helper.make_attribute("platform_quant", "luna_quant"))
            n += 1
    onnx.save(m, path)
    return n
