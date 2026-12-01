#!/usr/bin/env python3
"""Reimplementation of the stock c62 noise reduction (iFlytek CAE "ivMTFGRU", MTFAA-like).

DSP stages from the stock DSP image (weights read from its Data RAM init segment), the
network run by Thinker's x86 executor (run_stock). Reverse-engineered, see NOTES.md.

  stock_nr.py noisy.wav out.wav [--variant k=v,...]
"""
import argparse, os, struct, subprocess, sys, tempfile, wave
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
IMG = os.path.join(HERE, 'stock_dsp.bin')
B, SEG_DST, SEG_SRC = 0x60000000, 0x5feb8460, 0x60090ba8   # Data RAM init: dst 5feb8460.. <- src
N_FFT, HOP, NB = 512, 256, 256


def table(addr, n):
    d = open(IMG, 'rb').read()
    return np.frombuffer(d, '<f4', n, SEG_SRC - B + addr - SEG_DST).astype(np.float64)


def weights():
    W = {}
    # phase encoder, per signal: (real conv, imag conv, real bias, imag bias); 2 out x 3 taps
    for s, (wr, wi, br, bi) in enumerate([(0x5feb94c0, 0x5feb94a0, 0x5feb9838, 0x5feb9830),
                                          (0x5feb9480, 0x5feb9460, 0x5feb9828, 0x5feb9820),
                                          (0x5feb9500, 0x5feb94e0, 0x5feb9848, 0x5feb9840)]):
        W['pe', s] = (table(wr, 6).reshape(2, 3), table(wi, 6).reshape(2, 3), table(br, 2), table(bi, 2))
    # complex linear projection 6 -> 16
    W['clp'] = (table(0x5feb96a0, 96).reshape(16, 6), table(0x5feb9520, 96).reshape(16, 6),
                table(0x5feb98d0, 16), table(0x5feb9850, 16))
    # output masks: 16 -> 3 (magnitude, 3 bins) and 16 -> 2 (real, imag)
    W['mag'] = (table(0x5feb9920, 48).reshape(3, 16), table(0x5feb9910, 3))
    W['ri'] = (table(0x5feb99f0, 32).reshape(2, 16), table(0x5feb99e0, 2))
    return W


def stft(x):
    win = np.sin(np.pi * np.arange(N_FFT) / N_FFT)
    x = np.concatenate([np.zeros(HOP), x, np.zeros(N_FFT)])
    n = (len(x) - N_FFT) // HOP
    return np.stack([np.fft.rfft(win * x[i * HOP:i * HOP + N_FFT]) for i in range(n)])  # T x 257


def istft(S, length):
    win = np.sin(np.pi * np.arange(N_FFT) / N_FFT)
    y = np.zeros(HOP * (len(S) + 2))
    for i, s in enumerate(S):
        y[i * HOP:i * HOP + N_FFT] += win * np.fft.irfft(s, N_FFT)
    return y[HOP:HOP + length]


def features(specs, W, v):
    """specs: 3 x T x 256 complex -> T x 16 x 256 (|CLP|^0.5)."""
    T = specs.shape[1]
    reals, imags = [], []
    for s in range(3):
        wr, wi, br, bi = W['pe', s]
        if v['taps'] == 'rev': wr, wi = wr[:, ::-1], wi[:, ::-1]
        x = np.concatenate([np.zeros((2, NB), complex), specs[s]])       # causal pad 2
        taps = np.stack([x[k:k + T] for k in range(3)])                   # 3 x T x F, oldest first
        conv = lambda w, z: np.einsum('ck,ktf->ctf', w, z)
        re = conv(wr, taps.real) + br[:, None, None] - conv(wi, taps.imag) - bi[:, None, None]
        im = conv(wi, taps.real) + bi[:, None, None] + conv(wr, taps.imag) + br[:, None, None]
        reals.append(re); imags.append(im)
    re, im = np.concatenate(reals), np.concatenate(imags)                 # 6 x T x F
    wr, wi, br, bi = W['clp']
    r = np.einsum('oi,itf->otf', wr, re) + br[:, None, None] - np.einsum('oi,itf->otf', wi, im) - bi[:, None, None]
    i = np.einsum('oi,itf->otf', wi, re) + bi[:, None, None] + np.einsum('oi,itf->otf', wr, im) + br[:, None, None]
    return np.sqrt(np.sqrt(r * r + i * i)).transpose(1, 0, 2)            # T x 16 x F


WIN = 'pnn'
OUTL = 'cm'


def run_model(feat):
    """feat: T x 16 x 256 float -> T' x 16 x 256 float (2 new frames per call)."""
    q = np.clip(np.floor(feat * 4 + 0.5), -128, 127).astype(np.int8)
    T = len(q) // 2 * 2
    prev = np.zeros((16, NB), np.int8)
    calls = []
    for t in range(0, T, 2):
        win = {'pnn': [prev, q[t], q[t + 1]], 'nnp': [q[t], q[t + 1], prev],
               'rev': [q[t + 1], q[t], prev]}[WIN]
        win = np.stack(win)                                               # 3 x 16 x F
        calls.append(win.transpose(1, 0, 2).copy())                       # 16 x 3 x F
        prev = q[t + 1]
    with tempfile.TemporaryDirectory(dir=HERE) as td:
        np.stack(calls).tofile(os.path.join(td, 'in.bin'))
        subprocess.run([os.path.join(HERE, 'run_stock'), os.path.join(HERE, 'stock_model.bin'),
                        os.path.join(td, 'in.bin'), os.path.join(td, 'out.bin')],
                       check=True, stderr=subprocess.DEVNULL)
        out = np.fromfile(os.path.join(td, 'out.bin'), np.int8).reshape(-1, 16, 2, NB)
    if OUTL == 'fm': return out.astype(np.float64).reshape(-1, 16, NB) / 32.0     # [2][16][256]
    return out.astype(np.float64).transpose(0, 2, 1, 3).reshape(-1, 16, NB) / 32.0


def masks(dec, mix, W, v):
    """Stock output stage (0x60031990). dec T x 16 x F (network output), mix T x F complex.
    est = sum_k (Wm_k dec + bm_k) * |mix[t-1+k]| (linear, over time), then
    out = est * tanh(|r + j i|) * exp(j (angle(mix) + atan2(i, r))), (r, i) = Wri dec + bri."""
    wm, bm = W['mag']; wri, bri = W['ri']
    mm = np.einsum('ck,tkf->tcf', wm, dec) + bm[None, :, None]           # T x 3 x F
    ri = np.einsum('ck,tkf->tcf', wri, dec) + bri[None, :, None]         # T x 2 x F
    if v.get('sig') == '1': mm = 1 / (1 + np.exp(-mm))
    mag, pha = np.abs(mix), np.angle(mix)
    pad = np.pad(mag, ((1, 1), (0, 0)))                                   # time padding
    if v.get('mtaps') == 'freq':
        pad = np.pad(mag, ((0, 0), (1, 1))); est = sum(pad[:, k:k + NB] * mm[:, k] for k in range(3))
    else:
        est = sum(pad[k:k + len(mag)] * mm[:, k] for k in range(3))
    rm, im = ri[:, 0], ri[:, 1]
    g = np.tanh(np.sqrt(rm * rm + im * im))
    if v.get('mode') == 'nophase': return est * g * np.exp(1j * pha)
    return est * g * np.exp(1j * (pha + np.arctan2(im + 1e-8, rm + 1e-8)))


def denoise(x, v, ref=None):
    W = weights()
    g = float(v.get('gain', 1))
    S = stft(x * g)
    D = S[:, :NB] if v['bins'] == 'low' else S[:, 1:]
    R = np.zeros_like(D) if ref is None else (stft(ref * g)[:, :NB] if v['bins'] == 'low' else stft(ref)[:, 1:])
    sig = {'d0e': [D, R, D], 'dd0': [D, D, R], '0dd': [R, D, D], 'ddd': [D, D, D], 'd00': [D, R, R]}[v['sigs']]
    global WIN, OUTL; WIN = v.get('win', 'pnn'); OUTL = v.get('outl', 'cm')
    feat = features(np.stack(sig), W, v)
    dec = run_model(feat)
    lag = int(v['lag'])                                                  # network output delay, frames
    dec = np.concatenate([dec[lag:], np.zeros((lag, 16, NB))]) if lag > 0 else dec
    T = min(len(dec), len(D)); dec, mix = dec[:T], D[:T]
    Y = masks(dec, mix, W, v)
    full = np.zeros((T, NB + 1), complex)
    if v['bins'] == 'low': full[:, :NB] = Y
    else: full[:, 1:] = Y
    return istft(full, len(x)) / g


def read_wav(p):
    w = wave.open(p); x = np.frombuffer(w.readframes(w.getnframes()), '<i2') / 32768.0
    assert w.getframerate() == 16000 and w.getnchannels() == 1, 'need 16 kHz mono'
    return x


def write_wav(p, x):
    w = wave.open(p, 'wb'); w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
    w.writeframes((np.clip(x, -1, 1) * 32767).astype('<i2').tobytes()); w.close()


DEFAULT = dict(taps='fwd', bins='low', sigs='d0e', lag='0', gain='1')

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('noisy'); ap.add_argument('out'); ap.add_argument('--variant', default='')
    a = ap.parse_args()
    v = dict(DEFAULT, **dict(kv.split('=') for kv in a.variant.split(',') if kv))
    write_wav(a.out, denoise(read_wav(a.noisy), v))
