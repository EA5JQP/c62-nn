# SPDX-License-Identifier: GPL-3.0-or-later
"""Checks c62dsp's receive noise suppression (C, apps/audio_fw/aa*.c) against the training
pipeline, on the host.

  podman run --rm --userns=keep-id --security-opt label=disable -v "$PWD/examples:/scripts:ro" \\
    -v "$PWD/../c62dsp:/dsp:ro" -v "$PWD/data:/data:ro" -v "$PWD/out/check_dsp:/out" c62-nn \\
    python /scripts/fm_nr/check_dsp.py /data/trained/long_bandgru/model.bin /out

1. The C chain at 8 kHz against a Python reference written from train.py (double-precision
   high-pass and FFT, the network streamed by stream_x86.c, gains limited at -20 dB): the
   difference is reported as SNR. The network's int8 input rounds, so rare 1-LSB feature
   differences are expected and limit it to 50-70 dB; below 40 dB fails.
2. Scores (score.py) of the C chain on the test set of train.py: no limit in training, 20 dB
   here. Clean speech goes through the same 300 Hz high-pass, for its phase. All at -12 dB:
   the training signals peak above full scale of 16-bit audio.
3. The whole 48 kHz chain, resamplers included, scored after aligning its delay.
4. Input level: the scores with the signal 10 to 40 dB lower or 10 dB higher.
5. aa_in.bin, aa_ref.bin: test vectors for the firmware's self-test (AUDIO_FW_AA_BENCH).
"""
import os, subprocess, sys
import numpy as np
import torch
from scipy import signal
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "mtfaa_lite")]
import train as T  # noqa: E402
from candidates import build_stream_tool  # noqa: E402,F401
from score import scores, si_sdr  # noqa: E402

DSP = "/dsp/apps/audio_fw"
MODEL, OUT = sys.argv[1], sys.argv[2]
PER = int(sys.argv[3]) if len(sys.argv) > 3 else 8
KEYS = ("pesq", "stoi", "si_sdr", "pause_nr")


def build():
    exe = "/tmp/aa_host"
    subprocess.run(["gcc", "-O2", "-Wall", "-Wextra", "-ffp-contract=off", "-I" + DSP,
                    "-I/opt/thinker/executor/include", "-I/opt/thinker/executor",
                    os.path.join(HERE, "aa_host.c")] +
                   [os.path.join(DSP, f) for f in ("aa.c", "aa_ns.c", "aa_npu.c", "resampler.c", "resampler_taps.c")] +
                   ["-L/opt/thinker/bin", "-lthinker", "-lm", "-o", exe], check=True)
    return exe


def run_c(exe, x, strength=3, gain_db=0, rate=8000):
    np.clip(np.floor(x * 32768 + 0.5), -32768, 32767).astype("<i2").tofile("/tmp/in.s16")
    subprocess.run([exe, MODEL, str(strength), str(gain_db), str(rate), "/tmp/in.s16", "/tmp/out.s16"],
                   check=True, stdout=subprocess.DEVNULL)
    return np.fromfile("/tmp/out.s16", "<i2") / 32768


def high_pass(x):
    w = 2 * np.pi * 300 / 8000
    a = np.sin(w) / (2 * 0.707)
    b, c = np.array([1, -2, 1]) * (1 + np.cos(w)) / 2, np.array([1 + a, -2 * np.cos(w), 1 - a])
    for _ in range(2):
        x = signal.lfilter(b, c, x)
    return x


def reference(x, floor=0.1):
    """Python: the same samples out as the C chain at 8 kHz (one frame of delay)."""
    x = np.floor(x * 32768 + 0.5) / 32768
    n = len(x) // 80 * 80
    x = high_pass(x)
    task = T.BandTask()
    z = np.concatenate([np.zeros(80), x[:n], np.zeros(256)]).astype(np.float32)
    X = T.stft(torch.tensor(z[None]))[:, :n // 80]
    f = task.features(X)
    o, _, _ = T.run_x86(task, MODEL, f, SX, SO, "/tmp")
    g = torch.sigmoid(o).clamp_min(floor) @ task.W.T
    return T.istft(X * g, n + 80)[0].numpy()[:n]


def scales():
    subprocess.run([T.build_stream_tool(), MODEL, "1", "32", "/dev/stdin", "/tmp/y"], input=bytes(64), check=False,
                   stdout=subprocess.DEVNULL)
    np.zeros(64, np.int8).tofile("/tmp/x0")
    t = subprocess.run([T.build_stream_tool(), MODEL, "1", "32", "/tmp/x0", "/tmp/y"], check=True,
                       capture_output=True, text=True).stdout
    s = {l.split()[2]: 2 ** float(l.split()[4]) for l in t.splitlines()}
    return s["x"], [v for k, v in s.items() if k == "y"][0]


def table(title, rows):
    print(title)
    m = lambda sel: "  ".join("%6.3f" % np.nanmean([r[1][k] for r in sel]) for k in KEYS)
    for c in list(dict.fromkeys(r[0] for r in rows)):
        print("  %-13s %s" % (c, m([r for r in rows if r[0] == c])))
    print("  %-13s %s" % ("all", m(rows)), flush=True)


exe = build()
SX, SO = scales()
_, test = T.load_speech("/data")
items = [(name, x / 4, high_pass(s / 4), high_pass(x / 4)) for name, x, s in T.test_set(test, PER)]
print("model input scale %g, output scale %g; %d items; columns %s" % (SX, SO, len(items), KEYS))

snr, rows, rows48, base = [], [], [], []
for i, (name, x, s, xh) in enumerate(items):
    n = len(x) // 80 * 80
    y = run_c(exe, x)
    r = reference(x)
    snr.append(si_sdr(y, r))
    rows.append((name, scores(s[:n - 80], xh[:n - 80], y[80:])))
    base.append((name, scores(s[:n - 80], xh[:n - 80], xh[:n - 80])))
    if i % PER < 2:
        y48 = run_c(exe, signal.resample_poly(x[:n], 6, 1), rate=48000)
        y8 = signal.resample_poly(y48, 1, 6)
        lag = int(np.argmax(np.correlate(y8[:16000], xh[:16000], "full")) - 15999)
        rows48.append((name, scores(s[:n - lag], xh[:n - lag], y8[lag:])))
print("1. C against Python: SNR min %.1f, median %.1f dB" % (min(snr), np.median(snr)))
table("noisy input", base)
table("2. C chain at 8 kHz", rows)
table("3. 48 kHz chain (delay %.1f ms)" % (lag / 8), rows48)
print("4. input level (all conditions, 2 items each)")
sub = [it for i, it in enumerate(items) if i % PER < 2]
print("   test signals: %.1f dBFS RMS" % np.mean([10 * np.log10(np.mean(x ** 2)) for _, x, _, _ in sub]))
for db in (10, 0, -10, -20, -30, -40):
    for comp in ((0, -db) if db < 0 else (0,)):
        r = []
        for name, x, s, xh in sub:
            n = len(x) // 80 * 80
            y = run_c(exe, x * 10 ** (db / 20), gain_db=comp)
            r.append([scores(s[:n - 80], xh[:n - 80], y[80:] / 10 ** (db / 20))[k] for k in KEYS])
        print("   %+3d dB, input gain %+3d dB: %s" % (db, comp, "  ".join("%6.3f" % v for v in np.nanmean(r, 0))), flush=True)

os.makedirs(OUT, exist_ok=True)
x = np.concatenate([items[PER * 2][1][8000:16000], items[PER * 4][1][8000:16000]])     # 2 s: 10 and 20 dB CNR
x = np.floor(x * 32768 + 0.5)
x.astype("<i2").tofile(os.path.join(OUT, "aa_in.bin"))
(run_c(exe, x / 32768) * 32768).astype("<i2").tofile(os.path.join(OUT, "aa_ref.bin"))
sys.exit(0 if min(snr) > 40 else 1)
