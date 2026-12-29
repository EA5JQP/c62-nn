# SPDX-License-Identifier: GPL-3.0-or-later
"""Speech-enhancement scores (docs/adaptive_audio.md, F3), 8 kHz signals.

  scores(clean, noisy, enhanced) -> dict

- pesq: PESQ narrowband (ITU-T P.862, the `pesq` package), clean as reference.
- stoi: short-time objective intelligibility (`pystoi`).
- si_sdr: scale-invariant signal-to-distortion ratio, dB.
- pause_nr: noise reduction in speech pauses, dB: energy of the noisy signal over that of
  the enhanced one, in the 20 ms frames where the clean signal is more than 40 dB below its
  loudest frame (F3's target: >= 20 dB).
"""
import numpy as np


def si_sdr(y, s):
    s = s - s.mean()
    y = y - y.mean()
    a = np.dot(y, s) / max(np.dot(s, s), 1e-12)
    e = y - a * s
    return 10 * np.log10(max(np.sum((a * s) ** 2), 1e-12) / max(np.sum(e ** 2), 1e-12))


def pause_nr(clean, noisy, enh, fs=8000, frame=160, below_db=40.0):
    n = min(len(clean), len(noisy), len(enh)) // frame * frame
    e = lambda x: (x[:n].reshape(-1, frame) ** 2).sum(1)
    ec, en, ey = e(clean), e(noisy), e(enh)
    pause = 10 * np.log10(ec + 1e-12) < 10 * np.log10(ec.max() + 1e-12) - below_db
    if pause.sum() < 5:
        return float("nan")
    return 10 * np.log10(en[pause].sum() / max(ey[pause].sum(), 1e-12))


def scores(clean, noisy, enh, fs=8000):
    from pesq import pesq
    from pystoi import stoi
    n = min(len(clean), len(noisy), len(enh))
    c, x, y = clean[:n].astype(np.float64), noisy[:n].astype(np.float64), enh[:n].astype(np.float64)
    r = {}
    try:
        r["pesq"] = float(pesq(fs, c, y, "nb"))
    except Exception:
        r["pesq"] = float("nan")
    r["stoi"] = float(stoi(c, y, fs, extended=False))
    r["si_sdr"] = float(si_sdr(y, c))
    r["pause_nr"] = float(pause_nr(c, x, y, fs))
    return r
