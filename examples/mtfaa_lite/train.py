# SPDX-License-Identifier: GPL-3.0-or-later
"""Train MTFAA-lite (model.py) on speech + noise, quantize it for the c62's NPU, pack it.

  ./nn.sh examples/mtfaa_lite/train.py [--float-steps N] [--qat-steps N]

Speech: Mini LibriSpeech dev-clean-2 (CC BY 4.0) in data/ (download: README.md), 8 kHz.
Noise: synthetic, coloured (PSD ~ f^a, a in [-1.5, 1.5]: brown to blue, which covers
white noise and FM-like hiss), random band limits, SNR -5..20 dB.

Writes to OUT: model.bin, input_N.bin / output_N.bin (one 16-frame chunk each, Thinker's
x86 executor's outputs: the reference for the NPU), labels.txt, and test audio: clean.wav,
noisy.wav, enhanced_torch.wav (quantized model in PyTorch), enhanced_x86.wav (the packed
model on Thinker's x86 executor, i.e. what the NPU computes), with their SNRs.
"""
import argparse, glob, os, subprocess, sys, time, warnings, wave
import numpy as np
import onnx, torch, yaml
import linger
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import MTFAALite, stft, istft, features, apply_mask, tie_gru_scales, fix_onnx, NB

SR, T = 8000, 16            # sample rate; frames per chunk (the packed model's input)
SEG = 128 * (T - 1) + 256   # samples giving exactly T frames


def load_speech(data):
    cache = os.path.join(data, "speech8k.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        return z["train"], z["test"]
    import torchaudio
    files = sorted(glob.glob(os.path.join(data, "LibriSpeech", "dev-clean-2", "*", "*", "*.flac")))
    assert files, "no speech in %s: see examples/mtfaa_lite/README.md" % data
    utts = []
    for f in files:
        x, sr = torchaudio.load(f)
        x = torchaudio.functional.resample(x[0], sr, SR).numpy()
        utts.append((x / max(1e-3, np.abs(x).max()) * 0.5).astype(np.float32))
    n = len(utts) * 9 // 10
    train, test = np.concatenate(utts[:n]), np.concatenate(utts[n:])
    np.savez(cache, train=train, test=test)
    return train, test


def noise(n, rng):
    a = rng.uniform(-1.5, 1.5)
    f = np.fft.rfftfreq(n, 1 / SR)
    spec = (rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f))) * np.maximum(f, 20) ** (a / 2)
    lo, hi = rng.uniform(0, 300), rng.uniform(2500, 4000)
    spec[(f < lo) | (f > hi)] *= rng.uniform(0, 0.3)
    x = np.fft.irfft(spec, n)
    return x / x.std()


def mix(s, rng, snr=None):
    n = noise(len(s), rng)
    snr = rng.uniform(-5, 20) if snr is None else snr
    p = max(np.mean(s ** 2), 1e-6)
    return s + n * np.sqrt(p / 10 ** (snr / 10))


def batch(speech, rng, b=32):
    starts = rng.integers(0, len(speech) - SEG, b)
    s = np.stack([speech[i:i + SEG] * rng.uniform(0.1, 1.5) for i in starts])
    x = np.stack([mix(si, rng) for si in s])
    return torch.tensor(x, dtype=torch.float32), torch.tensor(s, dtype=torch.float32)


def loss_fn(model, x, s):
    X, S = stft(x), stft(s)
    Y = apply_mask(X, model(features(X)))
    c = lambda Z: Z.abs().clamp_min(1e-8) ** 0.3
    mag = torch.mean((c(Y) - c(S)) ** 2)
    cpx = torch.mean(torch.abs(Y / Y.abs().clamp_min(1e-8) * c(Y) - S / S.abs().clamp_min(1e-8) * c(S)) ** 2)
    return 0.7 * mag + 0.3 * cpx


def train(model, speech, steps, lr, rng, label):
    opt = torch.optim.Adam(model.parameters(), lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    model.train()
    t0, run = time.time(), 0.0
    for i in range(steps):
        x, s = batch(speech, rng)
        loss = loss_fn(model, x, s)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step(); sched.step()
        run = 0.98 * run + 0.02 * loss.item() if i else loss.item()
        if (i + 1) % max(1, steps // 10) == 0:
            print("%s step %d/%d loss %.4f (%.0f s)" % (label, i + 1, steps, run, time.time() - t0), flush=True)


def chunks(X):
    """complex (1, N, F) -> list of feature chunks (1, 3, T, F), zero-padded at the end."""
    n = -(-X.shape[1] // T) * T
    Xp = torch.cat([X, torch.zeros(1, n - X.shape[1], NB, dtype=X.dtype)], 1)
    return [features(Xp[:, i:i + T]) for i in range(0, n, T)], Xp


def snr(y, s):
    g = np.dot(y, s) / max(np.dot(y, y), 1e-12)
    return 10 * np.log10(np.sum(s ** 2) / max(np.sum((s - g * y) ** 2), 1e-12))


def write_wav(path, x):
    w = wave.open(path, "wb"); w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((np.clip(x / max(1e-6, np.abs(x).max()) * 0.9, -1, 1) * 32767).astype("<i2").tobytes()); w.close()


def attr(node, name):
    return next(onnx.helper.get_attribute_value(a) for a in node.attribute if a.name == name)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", nargs="?", default="out")
    ap.add_argument("--data", default="/data")
    ap.add_argument("--float-steps", type=int, default=3000)
    ap.add_argument("--qat-steps", type=int, default=1000)
    ap.add_argument("--tests", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(os.cpu_count())
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    speech, test = load_speech(os.path.abspath(args.data))
    print("speech: %.0f min train, %.1f min test" % (len(speech) / SR / 60, len(test) / SR / 60))
    os.makedirs(args.out, exist_ok=True)
    os.chdir(args.out)

    linger.config_save_to_yaml("./config.yaml")
    cfg = yaml.safe_load(open("config.yaml"))
    cfg["platform"], cfg["device"] = "venus", "cpu"
    yaml.safe_dump(cfg, open("config.yaml", "w"))

    model = linger.constrain(MTFAALite(), config_file="config.yaml")
    print("parameters: %d" % sum(p.numel() for p in model.parameters()))
    train(model, speech, args.float_steps, 2e-3, rng, "float")
    model = linger.init(model, config_file="config.yaml")
    train(model, speech, args.qat_steps, 2e-4, rng, "QAT")

    model.eval()
    tie_gru_scales(model)
    with torch.no_grad():
        linger.onnx.export(model, torch.zeros(1, 3, T, NB), "model.onnx", opset_version=12,
                           input_names=["input"], output_names=["mask"])
    fix_onnx("model.onnx")
    # All weights in NPU memory: venus deconvolutions take weights there only
    subprocess.run(["tpacker", "-g", "model.onnx", "-p", "venus", "-m", "params:share-mem",
                    "-o", "model.bin"], check=True, stdout=subprocess.DEVNULL)
    print("model.bin: %d bytes" % os.path.getsize("model.bin"))
    graph = onnx.load("model.onnx").graph
    scale_in = attr(next(n for n in graph.node if n.op_type == "Quant"), "scale_x")
    scale_out = attr(next(n for n in graph.node if n.op_type == "Dequant"), "scale_o")
    print("input int8 = x * %g, output = int8 / %g" % (scale_in, scale_out))

    # A test utterance (held-out speaker) at 5 dB: PyTorch and Thinker's x86 executor
    s = test[: SR * 8].astype(np.float64)
    x = mix(s, np.random.default_rng(1), snr=5.0)
    X = stft(torch.tensor(x[None], dtype=torch.float32))
    cs, Xp = chunks(X)
    m_torch, m_x86 = [], []
    with torch.no_grad():
        for i, f in enumerate(cs):
            m_torch.append(model(f))
            q = np.clip(np.floor(f.numpy() * scale_in + 0.5), -128, 127).astype(np.int8)
            q.tofile("in.bin")
            if os.path.exists("out.bin"):
                os.remove("out.bin")
            subprocess.run(["test_thinker", "model.bin", "in.bin", "out.bin"], check=True, stdout=subprocess.DEVNULL)
            o = np.fromfile("out.bin", np.int8).reshape(1, 2, T, NB)
            m_x86.append(torch.tensor(o / scale_out, dtype=torch.float32))
            if i < args.tests:
                os.replace("in.bin", "input_%d.bin" % i)
                os.replace("out.bin", "output_%d.bin" % i)
    for f in ("in.bin", "out.bin"):
        if os.path.exists(f):
            os.remove(f)
    yt = istft(apply_mask(Xp, torch.cat(m_torch, 2)), len(x))[0].numpy()
    yx = istft(apply_mask(Xp, torch.cat(m_x86, 2)), len(x))[0].numpy()
    n = min(len(s), len(yt), len(yx))
    s, x, yt, yx = s[:n], x[:n], yt[:n], yx[:n]
    for name, y in (("clean", s), ("noisy", x), ("enhanced_torch", yt), ("enhanced_x86", yx)):
        write_wav(name + ".wav", y)
    msg = "SNR: noisy %.2f dB, enhanced (PyTorch, quantized) %.2f dB, enhanced (packed, x86) %.2f dB" % (
        snr(x, s), snr(yt, s), snr(yx, s))
    print(msg)
    with open("labels.txt", "w") as lab:
        for i in range(min(args.tests, len(cs))):
            lab.write("%d frames %d-%d\n" % (i, i * T, i * T + T - 1))


if __name__ == "__main__":
    sys.exit(main())
