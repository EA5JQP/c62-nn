# SPDX-License-Identifier: GPL-3.0-or-later
"""Train a noise-reduction candidate on simulated FM reception, quantize it for venus, pack
it, and score what the NPU computes.

  ./nn.sh examples/fm_nr/train.py --model crn64|bandgru [--float-steps N] [--qat-steps N]
                                  [--speech FILE.npy] [--init float.pt]

Data: speech at 8 kHz through fm_channel.py: CNR 0-30 dB (15%: 30-45 dB, nearly clean), 40%
with background noise at the microphone (SNR 0-30 dB), 30% with Rayleigh fading. The target
is the same speech through the same radio chain without noise. Speech: --speech (int16,
prepare_speech.py: LibriSpeech train-clean-100), or without it the training part of Mini
LibriSpeech dev-clean-2 (data/speech8k.npz, examples/mtfaa_lite). The test set is always the
test part of dev-clean-2; with --speech its training part, whose speakers are not in
train-clean-100 either, is used for validation.

Loss: compressed spectrum (magnitude and complex) plus SI-SDR of the output signal, which
penalizes distorting speech that has little noise.

Framing (docs/adaptive_audio.md, section 2): 8 kHz, 160-sample (20 ms) sine window, hop 80
(10 ms), 256-point FFT, 128 bins (Nyquist dropped). The DSP computes the features and applies
the result:
  crn64    features |X|^0.5, X/|X|^0.5 (3 x 128 per frame) -> complex mask, tanh on the DSP
  bandgru  32 triangular bands (ERB-spaced): log10 band energy and its change from the last
           frame (64 per frame) -> 32 gains before the sigmoid, interpolated to the bins

Steps: float training, then quantization-aware training (Linger, with linger_gru.py: without
it the quantized GRUs are not the trained ones), export with the states as
inputs and outputs (one frame per call, as on the radio), tpacker, then the test set streamed
frame by frame through Thinker's x86 executor (stream_x86.c: bit-exact with the NPU), scored
with score.py per condition. Writes to OUT: model.bin and a 16-frame stream test for
firmware/thinker_demo (input_N.bin, output_N.bin, stream), scores.txt, and wav/ (one example
per condition: clean, noisy, enhanced as the NPU computes it).
"""
import argparse, math, os, subprocess, sys, time, warnings, wave
import numpy as np
import torch, yaml
import linger
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "mtfaa_lite"))
from model import tie_gru_scales, fix_onnx  # noqa: E402
from candidates import CRN, BandGRU, io_scales, name_outputs, build_stream_tool, fix_sigmoid_scales  # noqa: E402
from fm_channel import fm_link  # noqa: E402
from score import scores  # noqa: E402
from linger_gru import prepare_qat  # noqa: E402

SR, WIN, HOP, NFFT, NB = 8000, 160, 80, 256, 128
NBANDS = 32


# ---- framing (what the DSP does) ---------------------------------------------------------
def _window():
    return torch.sin(math.pi * (torch.arange(WIN) + 0.5) / WIN)


def stft(x):
    """x (B, N) -> complex (B, T, 128). Frame t covers samples [80 t, 80 t + 160)."""
    w = torch.zeros(NFFT)
    w[:WIN] = _window()
    fr = x.unfold(1, NFFT, HOP)          # (B, T, 256): the window covers the first 160
    X = torch.fft.rfft(fr * w, NFFT)
    return X[..., :NB]


def istft(X, length):
    """complex (B, T, 128) -> (B, length): inverse FFT, the first 160 samples, sine window,
    overlap-add at hop 80 (sine window twice at 50% overlap sums to 1)."""
    X = torch.cat([X, torch.zeros_like(X[..., :1])], -1)
    fr = torch.fft.irfft(X, NFFT)[..., :WIN] * _window()
    B, T, _ = fr.shape
    y = torch.nn.functional.fold(fr.transpose(1, 2), (1, HOP * (T - 1) + WIN), (1, WIN), stride=(1, HOP))[:, 0, 0]
    return torch.nn.functional.pad(y, (0, max(0, length - y.shape[1])))[:, :length]


def samples_for(T):
    return HOP * (T - 1) + NFFT


# ---- the two tasks: features in, result applied ------------------------------------------
def band_matrix():
    """W (128, 32): triangular bands, centres ERB-spaced (at least one bin apart); each bin's
    weights sum to 1 (energy pooling and gain interpolation use the same W)."""
    erb = lambda f: 21.4 * np.log10(1 + 0.00437 * f)
    inv = lambda e: (10 ** (e / 21.4) - 1) / 0.00437
    c = inv(np.linspace(erb(0), erb(SR / 2 * (NB - 1) / NB), NBANDS)) / (SR / 2 / NB)
    c = np.round(c).astype(int)
    for b in range(1, NBANDS):
        c[b] = max(c[b], c[b - 1] + 1)
    W = np.zeros((NB, NBANDS), np.float32)
    for k in range(NB):
        if k <= c[0]:
            W[k, 0] = 1
        elif k >= c[-1]:
            W[k, -1] = 1
        else:
            b = np.searchsorted(c, k, side="right") - 1
            t = (k - c[b]) / (c[b + 1] - c[b])
            W[k, b], W[k, b + 1] = 1 - t, t
    return torch.tensor(W)


class CrnTask:
    name, ybytes = "crn64", 2 * NB

    def make(self):
        return CRN(h=64)

    def features(self, X):                       # (B, 3, T, 128)
        mag = X.abs().clamp_min(1e-8)
        c = X / mag.sqrt()
        return torch.stack([mag.sqrt(), c.real, c.imag], 1)

    def frame(self, f, t):
        return f[:, :, t:t + 1]

    def frame_shape(self):
        return (1, 3, 1, NB)

    def cat_frames(self, ys):                    # list of (1, 2, 1, 128) -> (1, 2, T, 128)
        return torch.cat(ys, 2)

    def apply(self, X, out):
        m = torch.tanh(out)
        return X * torch.complex(m[:, 0], m[:, 1])


class BandTask:
    name, ybytes = "bandgru", NBANDS

    def __init__(self):
        self.W = band_matrix()

    def make(self):
        return BandGRU(nb=NBANDS, h=96)

    def features(self, X):                       # (B, T, 64)
        e = torch.log10((X.abs() ** 2) @ self.W + 1e-5)
        d = torch.cat([torch.zeros_like(e[:, :1]), e[:, 1:] - e[:, :-1]], 1)
        return torch.cat([e, d], 2)

    def frame(self, f, t):
        return f[:, t:t + 1]

    def frame_shape(self):
        return (1, 1, 2 * NBANDS)

    def cat_frames(self, ys):
        return torch.cat(ys, 1)

    def apply(self, X, out):
        g = torch.sigmoid(out) @ self.W.T
        return X * g


TASKS = {"crn64": CrnTask, "bandgru": BandTask}


# ---- data --------------------------------------------------------------------------------
def load_speech(data):
    p = os.path.join(data, "speech8k.npz")
    assert os.path.exists(p), "no %s: run examples/mtfaa_lite/train.py once (it builds it)" % p
    z = np.load(p)
    return z["train"], z["test"]


MARGIN = 800      # samples dropped at each end of a simulated segment (filter edges)


def simulate(speech_segs, rng, cnr, bg=None, fade=None):
    x, s = fm_link(torch.tensor(speech_segs), cnr, rng, bg, fade)
    return x[:, MARGIN:-MARGIN], s[:, MARGIN:-MARGIN]


def batch(speech, rng, b, T):
    n = samples_for(T) + 2 * MARGIN
    starts = rng.integers(0, len(speech) - n, b)
    segs = np.stack([speech[i:i + n] for i in starts]).astype(np.float32)
    if speech.dtype == np.int16:
        segs /= 32768
    silent = rng.random(b) < 0.05                       # squelch open on noise alone
    segs[silent] = 0
    cnr = np.where(rng.random(b) < 0.15, rng.uniform(30, 45, b), rng.uniform(0, 30, b))
    bg = np.where(rng.random(b) < 0.4, rng.uniform(0, 30, b), np.nan)
    fade = rng.random(b) < 0.3
    x, s = simulate(segs, rng, cnr, bg, fade)
    g = torch.tensor(rng.uniform(0.2, 2.0, b), dtype=torch.float32)[:, None]   # receive level
    return x * g, s * g


CONDITIONS = [   # name, CNR dB, mic background SNR dB (nan: none), fading
    ("cnr3", 3, np.nan, False), ("cnr6", 6, np.nan, False), ("cnr10", 10, np.nan, False),
    ("cnr15", 15, np.nan, False), ("cnr20", 20, np.nan, False), ("cnr30", 30, np.nan, False),
    ("fading_cnr15", 15, np.nan, True), ("mic5dB_cnr25", 25, 5.0, False),
]


def test_set(test, per=8, seconds=6.0):
    """The same items for every model: fixed seed, held-out speakers."""
    rng = np.random.default_rng(1234)
    n = int(seconds * SR) + 2 * MARGIN
    items = []
    for name, cnr, bg, fade in CONDITIONS:
        starts = rng.integers(0, len(test) - n, per)
        segs = np.stack([test[i:i + n] for i in starts]).astype(np.float32)
        x, s = simulate(segs, rng, np.full(per, float(cnr)), np.full(per, bg), np.full(per, fade))
        items += [(name, x[k].numpy(), s[k].numpy()) for k in range(per)]
    return items


# ---- training ----------------------------------------------------------------------------
def neg_si_sdr(y, s):
    """-SI-SDR in dB per item, limited to 30 dB; items without speech give 0."""
    s, y = s - s.mean(1, keepdim=True), y - y.mean(1, keepdim=True)
    ps = s.pow(2).sum(1)
    t = (y * s).sum(1, keepdim=True) / ps.clamp_min(1e-6)[:, None] * s
    r = 10 * torch.log10((t.pow(2).sum(1) + 1e-6) / ((y - t).pow(2).sum(1) + 1e-3 * t.pow(2).sum(1) + 1e-6))
    return torch.where(ps > 1e-2, -r, torch.zeros_like(r))


def loss_fn(task, model, x, s):
    X, S = stft(x), stft(s)
    out = model(task.features(X))[0]
    Y = task.apply(X, out)
    # |Z|^0.3 with a bounded slope at 0: an int8 mask gives exact zeros, where |Z|^0.3 itself
    # has a gradient ~1e4 times all others
    p = lambda Z: Z.real ** 2 + Z.imag ** 2 + 1e-5
    mag = torch.mean((p(Y) ** 0.15 - p(S) ** 0.15) ** 2)
    d = Y * p(Y) ** -0.35 - S * p(S) ** -0.35
    cpx = torch.mean(d.real ** 2 + d.imag ** 2)
    n = HOP * (X.shape[1] - 1)                  # samples both windows of the overlap-add cover
    sdr = neg_si_sdr(istft(Y, n)[:, HOP:], s[:, HOP:n]).mean()
    return 0.7 * mag + 0.3 * cpx + SDR_WEIGHT * sdr


SDR_WEIGHT = 0.004


def make_val(speech, T, b=64):
    rng = np.random.default_rng(99)
    return [batch(speech, rng, 16, T) for _ in range(b // 16)]


def validate(task, model, val):
    model.eval()
    with torch.no_grad():
        v = np.mean([loss_fn(task, model, x, s).item() for x, s in val])
    model.train()
    return v


def train(task, model, speech, val, steps, lr, rng, label, b, T, ckpt=None):
    opt = torch.optim.Adam(model.parameters(), lr)
    warm = min(500, steps // 10 + 1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / warm) * (
        0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * i / max(1, steps)))))
    model.train()
    t0, run = time.time(), 0.0
    for i in range(steps):
        x, s = batch(speech, rng, b, T)
        loss = loss_fn(task, model, x, s)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        run = 0.99 * run + 0.01 * loss.item() if i else loss.item()
        if (i + 1) % max(1, steps // 20) == 0:
            print("%s step %d/%d loss %.4f val %.4f (%.0f s)" % (
                label, i + 1, steps, run, validate(task, model, val), time.time() - t0), flush=True)
            if ckpt:
                torch.save(model.state_dict(), ckpt)


# ---- export, packing, streaming on Thinker's x86 executor -------------------------------
def export(task, model, workdir):
    st = [torch.zeros(s[0], 1, s[2]) for s in model.state_shapes]     # GRU states (1, 1, h)
    x1 = torch.zeros(*task.frame_shape())
    onnx_path = os.path.join(workdir, "model.onnx")
    ins = ["x"] + ["s%d_in" % i for i in range(len(st))]
    outs = ["y"] + ["s%d_out" % i for i in range(len(st))]
    with torch.no_grad():
        linger.onnx.export(model, (x1, *st), onnx_path, opset_version=12, input_names=ins, output_names=outs)
    fix_onnx(onnx_path)
    name_outputs(onnx_path)
    qi, qo, _ = io_scales(onnx_path)
    bin_path = os.path.join(workdir, "model.bin")
    subprocess.run(["tpacker", "-g", onnx_path, "-p", "venus", "-m", "params:share-mem", "-o", bin_path],
                   check=True, stdout=subprocess.DEVNULL)
    return bin_path, qi["x"], qo["y_f"]


def run_x86(task, bin_path, feats, sx, so, workdir):
    """feats: the model input for a whole utterance (batch 1). Streams it one frame per call;
    returns the dequantized outputs (as the model's T-frame output) and the int8 frames."""
    T = feats.shape[2] if feats.dim() == 4 else feats.shape[1]
    q = [np.clip(np.floor(task.frame(feats, t).numpy() * sx + 0.5), -128, 127).astype(np.int8) for t in range(T)]
    xp, yp = os.path.join(workdir, "x.bin"), os.path.join(workdir, "y.bin")
    np.concatenate([a.ravel() for a in q]).tofile(xp)
    subprocess.run([build_stream_tool(), bin_path, str(T), str(task.ybytes), xp, yp], check=True,
                   stdout=subprocess.DEVNULL)
    yq = np.fromfile(yp, np.int8).reshape(T, -1)
    shape = (1, 2, 1, NB) if task.name == "crn64" else (1, 1, NBANDS)
    ys = [torch.tensor(yq[t].reshape(shape) / so, dtype=torch.float32) for t in range(T)]
    return task.cat_frames(ys), q, yq


def write_wav(path, x):
    w = wave.open(path, "wb"); w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()); w.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", nargs="?", default="out")
    ap.add_argument("--model", choices=sorted(TASKS), required=True)
    ap.add_argument("--data", default="/data")
    ap.add_argument("--float-steps", type=int, default=4000)
    ap.add_argument("--qat-steps", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--frames", type=int, default=100, help="frames per training sequence")
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--per-condition", type=int, default=8)
    ap.add_argument("--speech", help="int16 .npy of 8 kHz speech (prepare_speech.py)")
    ap.add_argument("--init", help="float weights to start from (float.pt of an earlier run)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    task = TASKS[args.model]()
    speech, test = load_speech(os.path.abspath(args.data))
    if args.speech:
        val, speech = make_val(speech, args.frames), np.load(args.speech, mmap_mode="r")
    else:                                       # no other speakers: the last 5% of the speech
        cut = len(speech) * 95 // 100
        val, speech = make_val(speech[cut:], args.frames), speech[:cut]
    out = os.path.abspath(args.out)
    work = os.path.join(out, task.name)
    os.makedirs(work, exist_ok=True)
    os.makedirs(os.path.join(out, "wav"), exist_ok=True)

    cfg = os.path.join(out, "config.yaml")
    linger.config_save_to_yaml(cfg)
    c = yaml.safe_load(open(cfg))
    c["platform"], c["device"] = "venus", "cpu"
    yaml.safe_dump(c, open(cfg, "w"))

    model = linger.constrain(task.make(), config_file=cfg)
    print("%s: %d parameters; speech %.0f min train, %.1f min test" % (
        task.name, sum(p.numel() for p in model.parameters()), len(speech) / SR / 60, len(test) / SR / 60), flush=True)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location="cpu"))
    fp = os.path.join(work, "float.pt")
    train(task, model, speech, val, args.float_steps, 2e-3, rng, "float", args.batch, args.frames, fp)
    torch.save(model.state_dict(), fp)
    floatm = task.make()                        # for the scores: what quantization costs
    floatm.load_state_dict(model.state_dict())
    floatm.eval()
    model = prepare_qat(linger.init(model, config_file=cfg))
    train(task, model, speech, val, args.qat_steps, 3e-4, rng, "QAT", args.batch, args.frames)
    model.eval()
    tie_gru_scales(model)
    fix_sigmoid_scales(model)
    torch.save(model.state_dict(), os.path.join(work, "model.pt"))

    bin_path, sx, so = export(task, model, work)
    print("model.bin %d bytes; input int8 = x * %g, output = int8 / %g" % (os.path.getsize(bin_path), sx, so), flush=True)

    # Score: the packed model on Thinker's x86 executor, frame by frame (what the NPU
    # computes); the quantized PyTorch model on the whole sequence for comparison
    items = test_set(test, args.per_condition)
    rows, saved, emitted = [], set(), False
    t0 = time.time()
    for name, x, s in items:
        xt = torch.tensor(x[None])
        X = stft(xt)
        f = task.features(X)
        with torch.no_grad():
            out_t = model(f)[0].detach().as_subclass(torch.Tensor)
            y_f = istft(task.apply(X, floatm(f)[0]), len(x))[0].numpy()
        out_x, q, yq = run_x86(task, bin_path, f, sx, so, work)
        y_t = istft(task.apply(X, out_t), len(x))[0].numpy()
        y_x = istft(task.apply(X, out_x), len(x))[0].numpy()
        r = scores(s, x, y_x)
        r_noisy = scores(s, x, x)
        r["pesq_torch"] = scores(s, x, y_t)["pesq"]
        rows.append((name, r_noisy, r, scores(s, x, y_f)))
        if name not in saved:
            saved.add(name)
            peak = max(np.abs(x).max(), 1e-6) / 0.9
            for tag, sig in (("clean", s), ("noisy", x), ("enhanced", y_x)):
                write_wav(os.path.join(out, "wav", "%s_%s_%s.wav" % (task.name, name, tag)), sig / peak)
        if not emitted:     # the first 16 frames of the first item: the radio's stream test
            emitted = True
            open(os.path.join(out, "model.bin"), "wb").write(open(bin_path, "rb").read())
            with open(os.path.join(out, "labels.txt"), "w") as lab:
                for t in range(16):
                    q[t].tofile(os.path.join(out, "input_%d.bin" % t))
                    yq[t].tofile(os.path.join(out, "output_%d.bin" % t))
                    lab.write("%d %s frame %d\n" % (t, task.name, t))
            open(os.path.join(out, "stream"), "w").write("%s 16\n" % task.name)
    print("scored %d items in %.0f s" % (len(items), time.time() - t0), flush=True)

    lines = ["%s: float %d + QAT %d steps; %d x 6 s per condition; input > output of the x86 executor (= NPU) (float model)" % (
        task.name, args.float_steps, args.qat_steps, args.per_condition),
        "%-13s %-19s %-22s %-20s %-16s %s" % ("condition", "PESQ", "STOI", "SI-SDR dB", "pause NR dB", "PESQ torch")]
    for cond, *_ in CONDITIONS + [("all",)]:
        sel = [r for r in rows if cond == "all" or r[0] == cond]
        m = lambda i, k: np.nanmean([r[i][k] for r in sel])
        v = [m(i, k) for k in ("pesq", "stoi", "si_sdr") for i in (1, 2, 3)]
        lines.append("%-13s %4.2f > %4.2f (%4.2f)  %.3f > %.3f (%.3f)  %4.1f > %4.1f (%4.1f)   %4.1f (%4.1f)      %4.2f" % (
            cond, *v, m(2, "pause_nr"), m(3, "pause_nr"), m(2, "pesq_torch")))
    txt = "\n".join(lines)
    print(txt)
    open(os.path.join(out, "scores.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    sys.exit(main())
