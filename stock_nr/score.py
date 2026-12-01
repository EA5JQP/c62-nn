#!/usr/bin/env python3
"""Score stock_nr.py variants on speech + noise: SNR against the clean speech (best gain)."""
import itertools, sys
import numpy as np
sys.path.insert(0, '.')
import stock_nr as nr

clean = nr.read_wav(sys.argv[1])
clean = np.concatenate([np.zeros(8000), clean, np.zeros(8000)])
rng = np.random.default_rng(1)
noise = rng.standard_normal(len(clean))
snr_in = float(sys.argv[2]) if len(sys.argv) > 2 else 5.0
noise *= np.sqrt(np.mean(clean ** 2) / np.mean(noise ** 2) / 10 ** (snr_in / 10))
noisy = clean + noise


def snr(y):
    g = np.dot(y, clean) / max(np.dot(y, y), 1e-12)
    e = clean - g * y
    return 10 * np.log10(np.sum(clean ** 2) / max(np.sum(e ** 2), 1e-12))


def quiet(y):  # level in the silent lead-in relative to the noisy input
    return 10 * np.log10(np.mean(y[1000:7000] ** 2) / np.mean(noisy[1000:7000] ** 2) + 1e-12)


print('input  SNR %.2f dB' % snr(noisy))
grid = dict(taps=['fwd', 'rev'], bins=['low', 'high'], sigs=['d0e', 'dd0', '0dd', 'ddd', 'd00'], lag=['0', '1', '-1'], gain=['1'])
keys = list(grid)
only = dict(kv.split('=') for kv in sys.argv[3].split(',')) if len(sys.argv) > 3 else {}
res = []
for vals in itertools.product(*[grid[k] if k not in only else [only[k]] for k in keys]):
    v = dict(zip(keys, vals))
    y = nr.denoise(noisy, v)
    res.append((snr(y), quiet(y), v))
    print('%6.2f dB  silence %6.1f dB  %s' % (snr(y), quiet(y), v), flush=True)
best = max(res, key=lambda r: r[0])
print('BEST', best)
nr.write_wav('test_noisy.wav', noisy)
nr.write_wav('test_best.wav', nr.denoise(noisy, best[2]))
