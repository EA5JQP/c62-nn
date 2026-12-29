# SPDX-License-Identifier: GPL-3.0-or-later
"""Narrowband FM link simulator (12.5 kHz channel), in PyTorch, batched.

    noisy, clean = fm_link(speech_8k, cnr_db, rng)

Transmitter: (optional background noise at the microphone) -> 8 kHz to 48 kHz -> pre-emphasis
(+6 dB/octave from 300 Hz, levelling off at 3 kHz) -> level to a random RMS deviation ->
limiter at +-2.5 kHz peak deviation -> 3 kHz splatter filter -> frequency modulator.
Channel: complex white noise at the given carrier-to-noise ratio in 12.5 kHz, optionally
Rayleigh fading (Doppler 2-15 Hz: a moving radio). Receiver: IF filter (+-6 kHz) ->
discriminator -> de-emphasis -> 300 Hz high-pass (CTCSS) and 3 kHz low-pass -> 8 kHz.

Below about 10 dB CNR the discriminator gives clicks (FM threshold), above it hiss that rises
with frequency before de-emphasis: both come from the simulation itself, not from a noise
model. `clean` is the same speech through the same chain without any noise, so the
network only has to remove noise, not undo the radio's filters or limiter.
"""
import math
import numpy as np
import torch
import torchaudio.functional as AF

FS_AUDIO, FS_RF = 8000, 48000
CHANNEL_BW = 12500.0
DEV_PEAK = 2500.0           # Hz, limiter


def _fir_lowpass(fc, fs, taps=255):
    n = torch.arange(taps, dtype=torch.float64) - (taps - 1) / 2
    h = torch.sinc(2 * fc / fs * n) * 2 * fc / fs * torch.kaiser_window(taps, False, 8.0, dtype=torch.float64)
    return (h / h.sum()).float()


def _fftconv(x, h):
    """Linear convolution along the last axis, same length, zero phase (centred FIR)."""
    n = x.shape[-1] + h.shape[-1] - 1
    nf = 1 << (n - 1).bit_length()
    y = torch.fft.ifft(torch.fft.fft(x, nf) * torch.fft.fft(h.to(x.dtype), nf), nf) if x.is_complex() \
        else torch.fft.irfft(torch.fft.rfft(x, nf) * torch.fft.rfft(h, nf), nf)
    d = (h.shape[-1] - 1) // 2
    return y[..., d:d + x.shape[-1]]


_LP_RF_AUDIO = _fir_lowpass(3000.0, FS_RF)      # splatter filter and receiver audio low-pass
_LP_IF = _fir_lowpass(6000.0, FS_RF)            # IF filter (complex baseband, +-6 kHz)


def _emphasis_coefs(pre):
    """Pre-emphasis: zero at 300 Hz, pole at 3 kHz; de-emphasis is its inverse."""
    a = math.exp(-2 * math.pi * 300 / FS_RF)
    b = math.exp(-2 * math.pi * 3000 / FS_RF)
    num, den = torch.tensor([1.0, -a]), torch.tensor([1.0, -b])
    if not pre:
        num, den = den, num
    return num, den


def _iir(x, num, den):
    return AF.lfilter(x, den.to(x.dtype), num.to(x.dtype), clamp=False)


def _highpass300(x, fs):
    for _ in range(2):          # 4th order
        x = AF.highpass_biquad(x, fs, 300.0, 0.707)
    return x


def _fading(b, n, rng):
    """Complex Rayleigh fading, unit mean power: white complex noise low-passed to the Doppler
    frequency (computed at 1 kHz and interpolated: it changes slowly)."""
    fd = torch.tensor(rng.uniform(2, 15, b), dtype=torch.float32)
    m = n // 48 + 2
    g = torch.tensor(rng.standard_normal((b, m)) + 1j * rng.standard_normal((b, m)), dtype=torch.complex64)
    f = torch.fft.fftfreq(m, 1 / 1000.0)
    G = torch.fft.fft(g) * (f.abs()[None] < fd[:, None])
    g = torch.fft.ifft(G)
    g = g / g.abs().pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-6)
    t = torch.linspace(0, m - 1.001, n)
    i = t.floor().long()
    w = (t - i)[None]
    return g[:, i] * (1 - w) + g[:, i + 1] * w


def colored_noise(b, n, rng):
    """Background noise at the microphone: PSD ~ f^a, a in [-1.5, 1.5], random band limits."""
    out = np.empty((b, n), np.float32)
    f = np.fft.rfftfreq(n, 1 / FS_AUDIO)
    for k in range(b):
        a = rng.uniform(-1.5, 1.5)
        spec = (rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f))) * np.maximum(f, 20) ** (a / 2)
        lo, hi = rng.uniform(0, 300), rng.uniform(2500, 4000)
        spec[(f < lo) | (f > hi)] *= rng.uniform(0, 0.3)
        x = np.fft.irfft(spec, n)
        out[k] = x / x.std()
    return torch.tensor(out)


def _tx(audio8k, dev_rms, gain=None):
    """8 kHz audio (B, N) -> instantaneous deviation in Hz at 48 kHz (B, 6N), and the gain
    used (default: the one that gives an RMS deviation of dev_rms)."""
    x = AF.resample(audio8k, FS_AUDIO, FS_RF)
    num, den = _emphasis_coefs(True)
    x = _iir(x, num, den)
    if gain is None:
        gain = dev_rms[:, None] / x.pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-6)
    x = (x * gain).clamp(-DEV_PEAK, DEV_PEAK)         # limiter
    return _fftconv(x, _LP_RF_AUDIO), gain


def _rx(dev):
    """Instantaneous frequency in Hz at 48 kHz -> 8 kHz audio (B, N)."""
    num, den = _emphasis_coefs(False)
    y = _iir(dev / DEV_PEAK, num, den)
    y = _fftconv(y, _LP_RF_AUDIO)
    y = _highpass300(y, FS_RF)
    return AF.resample(y, FS_RF, FS_AUDIO)


def fm_link(speech, cnr_db, rng, bg_snr_db=None, fading=None):
    """speech: (B, N) float at 8 kHz. cnr_db: (B,) carrier-to-noise ratio in 12.5 kHz.
    bg_snr_db: (B,) SNR of background noise at the microphone (nan or None: none).
    fading: (B,) bool, Rayleigh fading. Returns (noisy, clean), both (B, N) at 8 kHz, on the
    same scale (deviation / 2.5 kHz)."""
    b, n = speech.shape
    speech = speech.float()
    dev_rms = torch.tensor(rng.uniform(500, 900, b), dtype=torch.float32)   # Hz, after pre-emphasis
    mic = speech
    if bg_snr_db is not None:
        bg = colored_noise(b, n, rng)
        p = speech.pow(2).mean(1, keepdim=True).clamp_min(1e-8)
        g = torch.sqrt(p / 10 ** (torch.as_tensor(bg_snr_db, dtype=torch.float32)[:, None] / 10))
        g = torch.nan_to_num(g, nan=0.0)
        mic = speech + bg * g
    f_noisy, gain = _tx(mic, dev_rms)
    f_clean, _ = _tx(speech, dev_rms, gain)     # the same gain: background noise takes part of
                                                # the deviation, and the target must match

    # Modulator and channel (complex baseband at 48 kHz, unit carrier power)
    phase = 2 * math.pi * torch.cumsum(f_noisy.double(), 1) / FS_RF
    s = torch.polar(torch.ones_like(phase), phase).to(torch.complex64)
    if fading is not None and np.any(fading):
        fd = _fading(b, s.shape[1], rng)
        fmask = torch.as_tensor(np.asarray(fading), dtype=torch.bool)[:, None]
        s = torch.where(fmask, s * fd, s)
    n0 = 1.0 / (10 ** (torch.as_tensor(cnr_db, dtype=torch.float32) / 10) * CHANNEL_BW)    # per Hz
    sigma = torch.sqrt(n0 * FS_RF / 2)[:, None]
    noise = torch.complex(torch.tensor(rng.standard_normal(s.shape), dtype=torch.float32),
                          torch.tensor(rng.standard_normal(s.shape), dtype=torch.float32))
    r = _fftconv(s + noise * sigma, _LP_IF)

    # Discriminator: phase difference between samples
    d = torch.angle(r[:, 1:] * r[:, :-1].conj()) * FS_RF / (2 * math.pi)
    d = torch.cat([d[:, :1], d], 1)
    noisy = _rx(d)
    clean = _rx(f_clean)
    m = min(noisy.shape[1], clean.shape[1], n)
    return noisy[:, :m], clean[:, :m]
