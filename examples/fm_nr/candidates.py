# SPDX-License-Identifier: GPL-3.0-or-later
"""Packability check: candidate noise-reduction networks for FM, in streaming form, on venus.

  ./nn.sh examples/fm_nr/candidates.py [--only NAME] [--steps N]
  ./nn.sh examples/fm_nr/candidates.py --only NAME --emit [--steps N]   # for the radio

With --emit, the candidate's model.bin and its streamed test also go to the output
directory itself, for firmware/thinker_demo's stream mode: input_N.bin is frame N,
output_N.bin the x86 executor's result for it (states carried from frame 0), and the file
`stream` tells the build to carry the states.

Every candidate is written once for any number of frames T and runs one frame per call on
the radio (T=1): its state goes out as extra outputs and comes back as extra inputs on the
next call (GRU hidden states, or the last frames a causal time convolution needs). No
training: random weights, a few calibration passes, then the same path a trained model takes
(Linger QAT graph -> ONNX -> tpacker -p venus -> Thinker's x86 executor, streamed with
stream_x86.c, which requantizes the states between calls). Per candidate: packs or not, model.bin size, memory, op
count, and how far the streamed x86 output is from Linger's quantized PyTorch model.

Candidates (8 kHz, 256-point FFT, 128 bins):
  crn       mtfaa_lite: conv encoder along frequency, GRU over all bands (state h), decoder
  crn64     crn with GRU size 64 instead of 96 (to fit 256 KB of NPU memory)
  dptc      like the stock iFlytek model: intra-frame bidirectional GRU over the bands
            (batch 1 per frame) + causal 3-frame time convolutions with history inputs
  bandgru   RNNoise-like: per-frame band features (computed on the DSP) -> GRUs -> band gains
  gtcrn     GTCRN fitted to venus: 64 ERB-merged bands in (DSP), grouped temporal conv blocks
            with TRA (causal, history inputs for the dilations), crn's GRU in the middle
  gtcrn_notra  gtcrn without TRA
  gtcrn_nosplit  gtcrn_notra with GT blocks on all channels (no half split: fewer slices/concats)
"""
import argparse, os, subprocess, sys, warnings
import numpy as np
import onnx, torch, torch.nn as nn, yaml
import linger
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "mtfaa_lite"))
from model import tie_gru_scales, fix_onnx  # noqa: E402

NB = 128


def cbr(cin, cout, k, s=(1, 1), p=(0, 0)):
    return nn.Sequential(nn.Conv2d(cin, cout, k, s, p), nn.BatchNorm2d(cout), nn.ReLU())


def up(cin, cout, last=False):
    conv = nn.ConvTranspose2d(cin, cout, (1, 4), (1, 2), (0, 1))
    return conv if last else nn.Sequential(conv, nn.BatchNorm2d(cout), nn.ReLU())


# ---- crn: mtfaa_lite with its GRU states carried ------------------------------------------
class CRN(nn.Module):
    def __init__(self, c=16, h=96, nblk=2):
        super().__init__()
        self.e1 = cbr(3, c, (1, 5), (1, 2), (0, 2))
        self.e2 = cbr(c, c, (1, 5), (1, 2), (0, 2))
        self.freq = nn.ModuleList([cbr(c, c, (1, 5), p=(0, 2)) for _ in range(nblk)])
        self.inp = nn.ModuleList([nn.Linear(c * NB // 4, h) for _ in range(nblk)])
        self.gru = nn.ModuleList([nn.GRU(h, h, batch_first=True) for _ in range(nblk)])
        self.out = nn.ModuleList([nn.Linear(h, c * NB // 4) for _ in range(nblk)])
        self.d2, self.d1 = up(2 * c, c), up(2 * c, 2, last=True)
        self.state_shapes = [(1, 1, h)] * nblk

    def forward(self, x, *hs):
        hs = hs or [None] * len(self.gru)
        e1 = self.e1(x)
        e2 = self.e2(e1)
        m, new = e2, []
        for f, i, g, o, h in zip(self.freq, self.inp, self.gru, self.out, hs):
            m = m + f(m)
            B, C, T, F = m.shape
            y, hn = g(i(m.permute(0, 2, 1, 3).reshape(B, T, C * F)), h)
            m = m + o(y).reshape(B, T, C, F).permute(0, 2, 1, 3)
            new.append(hn)
        d2 = self.d2(torch.cat([m, e2], 1))
        return (self.d1(torch.cat([d2, e1], 1)), *new)


# ---- dptc: dual-path, time context from causal convolutions with history -----------------
class TimeConv(nn.Module):
    """Causal convolution over the last 3 frames (kernel 3 in time, 3 in frequency).
    hist (B, C, 2, F) holds the 2 frames before x; returns y and the new history."""

    def __init__(self, c):
        super().__init__()
        self.conv = cbr(c, c, (3, 3), p=(0, 1))

    def forward(self, x, hist):
        z = torch.cat([hist, x], 2)
        return x + self.conv(z), z[:, :, -2:]


class FreqGRU(nn.Module):
    """Bidirectional GRU along the bands of each frame (batch = frames: 1 on the radio)."""

    def __init__(self, c, h):
        super().__init__()
        self.gru = nn.GRU(c, h, batch_first=True, bidirectional=True)
        self.lin = nn.Linear(2 * h, c)

    def forward(self, x):
        B, C, T, F = x.shape
        y = self.gru(x.permute(0, 2, 3, 1).reshape(B * T, F, C))[0]
        return x + self.lin(y).reshape(B, T, F, C).permute(0, 3, 1, 2)


class DPTC(nn.Module):
    def __init__(self, c=32, h=32, nblk=3):
        super().__init__()
        self.e1 = cbr(3, c // 2, (1, 5), (1, 2), (0, 2))
        self.e2 = cbr(c // 2, c, (1, 5), (1, 2), (0, 2))
        self.tconv = nn.ModuleList([TimeConv(c) for _ in range(nblk)])
        self.fgru = nn.ModuleList([FreqGRU(c, h) for _ in range(nblk)])
        self.d2, self.d1 = up(2 * c, c // 2), up(c, 2, last=True)
        self.state_shapes = [(1, c, 2, NB // 4)] * nblk

    def forward(self, x, *hists):
        e1 = self.e1(x)
        e2 = self.e2(e1)
        m, new = e2, []
        for t, f, hist in zip(self.tconv, self.fgru, hists):
            m, hn = t(m, hist)
            m = f(m)
            new.append(hn)
        d2 = self.d2(torch.cat([m, e2], 1))
        return (self.d1(torch.cat([d2, e1], 1)), *new)


# ---- bandgru: RNNoise-like band gains ----------------------------------------------------
class BandGRU(nn.Module):
    """x (B, T, 2*nb): per band log energy and its change, from the DSP. Output (B, T, nb)
    band gains before the sigmoid (the DSP applies it and interpolates gains to bins)."""

    def __init__(self, nb=32, h=96):   # venus: input x 3*hidden GRU weights <= 32 KB
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(2 * nb, h), nn.ReLU())
        self.g1, self.g2 = nn.GRU(h, h, batch_first=True), nn.GRU(h, h, batch_first=True)
        self.out = nn.Linear(2 * h, nb)
        self.nb = nb
        self.state_shapes = [(1, 1, h)] * 2

    def forward(self, x, h1=None, h2=None):
        y = self.inp(x)
        y1, n1 = self.g1(y, h1)
        y2, n2 = self.g2(y1, h2)
        return self.out(torch.cat([y1, y2], 2)), n1, n2


# ---- gtcrn: GTCRN (Rong et al., ICASSP 2024) fitted to venus ------------------------------
# What changes from GTCRN, and why:
# - ERB band merging on the DSP (a fixed sparse matrix, as GTCRN's ERB module): the network
#   sees 64 bands (32 linear bins up to 1 kHz + 32 ERB bands over the other 96 bins) and
#   gives a complex mask over the same 64, which the DSP expands back to 128 bins.
# - SFE (unfold over 3 bins) followed by a pointwise conv is the same as a (1,3) conv.
# - Dilated time convolutions (venus: dilation 1 only) become causal convolutions over
#   frames t-2d, t-d, t taken from a history of 2d frames carried between calls.
# - The dual-path GRNN (bidirectional GRU over the bands: sequential steps, the `dptc`
#   problem; GRU over time per band: batch > 1, which venus lacks) becomes crn's single GRU
#   over all bands, plus a convolution along frequency.
# - No channel shuffle (5-D reshapes): GT blocks alternate which half they process.
# - ReLU for PReLU; no tanh on the mask (the DSP applies it, as in mtfaa_lite).
GT_C, GT_F = 16, 16   # channels and bands in the middle (64 -> 32 -> 16)


class TRA(nn.Module):
    """Temporal recurrent attention: per-channel frame energy -> GRU -> sigmoid gain. The
    mean over the bands is a Linear over channels x bands (a learned average): venus's
    AvgPool2d needs the same input and output scale, which x*x does not keep, and its
    kernels stop at 5."""

    def __init__(self, c):
        super().__init__()
        self.pool = nn.Linear(c * GT_F, c)
        self.gru = nn.GRU(c, 2 * c, batch_first=True)
        self.lin = nn.Linear(2 * c, c)

    def forward(self, x, h):
        B, C, T, F = x.shape
        e = self.pool((x * x).permute(0, 2, 1, 3).reshape(B, T, C * F))   # (B, T, C)
        y, hn = self.gru(e, h)
        g = torch.sigmoid(self.lin(y)).permute(0, 2, 1).reshape(B, C, T, 1)
        return x * g, hn


class GTBlock(nn.Module):
    """GTCRN's GT-Conv on half the channels: (1,3) conv (SFE + pointwise), causal depthwise
    time conv over frames t-2d, t-d, t (kernel 3 in frequency too), pointwise, TRA (if tra).
    States: the history, then TRA's hidden state (with TRA)."""

    def __init__(self, c, d, half, tra=True, split=True):
        super().__init__()
        h = c // 2 if split else c     # without split: all channels, no slices or concats
        self.d, self.half, self.split = d, half, split
        self.pw1 = cbr(h, h, (1, 3), p=(0, 1))
        self.dw = nn.Sequential(nn.Conv2d(h, h, (3, 3), 1, (0, 1), groups=h),
                                nn.BatchNorm2d(h), nn.ReLU())
        self.pw2 = nn.Sequential(nn.Conv2d(h, h, 1), nn.BatchNorm2d(h))
        self.tra = TRA(h) if tra else None

    def forward(self, x, hist, h=None):
        if self.split:
            c = x.shape[1] // 2
            a, b = x[:, :c], x[:, c:]
            if self.half:
                a, b = b, a
        else:
            a = x
        y = self.pw1(a)
        T, d = y.shape[2], self.d
        z = torch.cat([hist, y], 2)                                  # (B, h, 2d+T, F)
        B, C, _, F = y.shape
        # the three taps of each frame stacked in time, frames folded into the batch (on
        # the radio T = 1 and the folds are no-ops: the graph is one concatenation)
        fold = (lambda t: t) if T == 1 else (lambda t: t.permute(0, 2, 1, 3).reshape(B * T, C, 1, F))
        ab = torch.cat([fold(z[:, :, :T]), fold(z[:, :, d:d + T])], 2)   # Linger: 2-input cat only
        y = self.dw(torch.cat([ab, fold(z[:, :, 2 * d:])], 2))
        if T > 1:
            y = y.reshape(B, T, C, F).permute(0, 2, 1, 3)
        y = self.pw2(y)
        new = [z[:, :, -2 * d:]]
        if self.tra is not None:
            y, hn = self.tra(y, h)
            new.append(hn)
        y = a + y
        if self.split:
            y = torch.cat([b, y], 1) if self.half else torch.cat([y, b], 1)
        return (y, *new)


class GTCRN(nn.Module):
    DIL = (1, 2, 5)

    def __init__(self, c=GT_C, h=64, nmid=2, tra=True, split=True):
        super().__init__()
        self.nst = 2 if tra else 1     # states per GT block
        self.e1 = cbr(3, c, (1, 5), (1, 2), (0, 2))                         # 64 -> 32
        self.e2 = nn.Sequential(nn.Conv2d(c, c, (1, 5), (1, 2), (0, 2), groups=2),
                                nn.BatchNorm2d(c), nn.ReLU())               # 32 -> 16
        self.enc = nn.ModuleList([GTBlock(c, d, i % 2, tra, split) for i, d in enumerate(self.DIL)])
        self.freq = nn.ModuleList([cbr(c, c, (1, 5), p=(0, 2)) for _ in range(nmid)])
        self.inp = nn.ModuleList([nn.Linear(c * GT_F, h) for _ in range(nmid)])
        self.gru = nn.ModuleList([nn.GRU(h, h, batch_first=True) for _ in range(nmid)])
        self.out = nn.ModuleList([nn.Linear(h, c * GT_F) for _ in range(nmid)])
        self.dec = nn.ModuleList([GTBlock(c, d, i % 2, tra, split) for i, d in enumerate(reversed(self.DIL))])
        self.d2, self.d1 = up(c, c), up(c, 2, last=True)                     # 16 -> 32 -> 64
        hc = c // 2 if split else c    # channels a GT block works on
        hs = [(1, hc, 2 * d, GT_F) for d in self.DIL]
        # venus's sigmoid takes int16 input: the Linears before it output 16 bits
        self.int16_outputs = ["%s.%d.tra.lin" % (n, i) for n in ("enc", "dec")
                              for i in range(len(self.DIL))] if tra else []
        # states: per GT block its history then its TRA hidden state; then the middle GRUs
        self.state_shapes = []
        for s in hs + hs[::-1]:
            self.state_shapes += [s, (1, 1, 2 * hc)][:self.nst]     # TRA: GRU of 2 x hc
        self.state_shapes += [(1, 1, h)] * nmid

    def forward(self, x, *st):
        st = list(st) if st else [None] * len(self.state_shapes)
        new = []
        e1 = self.e1(x)
        m = self.e2(e1)
        skips = []
        k = 0
        n = self.nst
        for blk in self.enc:
            m, *ns = blk(m, *st[k:k + n])
            new += ns
            skips.append(m)
            k += n
        mid = []
        for f, i, g, o, hh in zip(self.freq, self.inp, self.gru, self.out, st[k + n * len(self.dec):]):
            m = m + f(m)
            B, C, T, F = m.shape
            y, hn = g(i(m.permute(0, 2, 1, 3).reshape(B, T, C * F)), hh)
            m = m + o(y).reshape(B, T, C, F).permute(0, 2, 1, 3)
            mid.append(hn)
        for blk, s in zip(self.dec, reversed(skips)):
            m, *ns = blk(m + s, *st[k:k + n])
            new += ns
            k += n
        y = self.d1(self.d2(m) + e1)
        return (y, *new, *mid)


CANDIDATES = {
    "crn": (CRN, (1, 3, 1, NB)),
    "crn64": (lambda: CRN(h=64), (1, 3, 1, NB)),
    "dptc": (DPTC, (1, 3, 1, NB)),
    "bandgru": (BandGRU, (1, 1, 64)),
    "gtcrn": (GTCRN, (1, 3, 1, 64)),
    "gtcrn_notra": (lambda: GTCRN(tra=False), (1, 3, 1, 64)),
    "gtcrn_nosplit": (lambda: GTCRN(tra=False, split=False), (1, 3, 1, 64)),
}


def fix_sigmoid_scales(model):
    """venus's iqSigmoid gives a fixed Q7 output; Linger learns that scale for venus like
    any other. Set it to 2^7 (after calibration or training, before export)."""
    n = 0
    for m in model.modules():
        if type(m).__name__ == "QSigmoid" and getattr(m, "output_quantizer", None) is not None:
            with torch.no_grad():
                m.output_quantizer.scale.fill_(128.0)
            n += 1
    return n


def name_outputs(path):
    """tpacker folds an output's Dequant into the model and names the output after the
    Dequant's input tensor (a number). Give that tensor the output's name, so the executor
    reports "sK_out" (the radio pairs state outputs with inputs by name: tpacker may
    reorder outputs)."""
    m = onnx.load(path)
    g = m.graph
    prod = {o: n for n in g.node for o in n.output}
    for out in g.output:
        n = prod.get(out.name)
        if n is None or n.op_type != "Dequant":
            continue
        old, new = n.input[0], out.name
        for other in g.node:
            other.input[:] = [new if i == old else i for i in other.input]
            other.output[:] = [new if o == old else o for o in other.output]
        n.output[0] = out.name = new + "_f"
    onnx.save(m, path)


def attr(node, name):
    return next(onnx.helper.get_attribute_value(a) for a in node.attribute if a.name == name)


def io_scales(path):
    """Quant scale of each graph input, Dequant scale of each graph output (by name)."""
    g = onnx.load(path).graph
    ins = {i.name for i in g.input}
    outs = {o.name for o in g.output}
    qi = {n.input[0]: attr(n, "scale_x") for n in g.node if n.op_type == "Quant" and n.input[0] in ins}
    qo = {n.output[0]: attr(n, "scale_o") for n in g.node if n.op_type == "Dequant" and n.output[0] in outs}
    ops = sorted({n.op_type for n in g.node})
    return qi, qo, ops


def build_stream_tool():
    exe = "/tmp/stream_x86"
    if not os.path.exists(exe):
        here = os.path.dirname(os.path.abspath(__file__))
        subprocess.run(["gcc", "-O1", "-w", os.path.join(here, "stream_x86.c"),
                        "-I/opt/thinker/executor/include", "-I/opt/thinker/executor",
                        "-L/opt/thinker/bin", "-lthinker", "-lm", "-o", exe], check=True)
    return exe


def check(name, steps, cfg_path, workdir, emit=False):
    cls, xshape = CANDIDATES[name]
    d = os.path.join(workdir, name)
    os.makedirs(d, exist_ok=True)
    torch.manual_seed(0)
    net = cls()
    parts = getattr(net, "int16_outputs", None)
    if parts:   # a Linger "mix part": these modules output int16
        c = yaml.safe_load(open(cfg_path))
        c["part_int16"] = {"name": parts, "quant_info": {"output_bits": 16}}
        cfg_path = os.path.join(d, "config.yaml")
        yaml.safe_dump(c, open(cfg_path, "w"))
    model = linger.constrain(net, config_file=cfg_path)
    nparam = sum(p.numel() for p in model.parameters())
    sshapes = model.state_shapes

    # Calibration: random sequences, training mode (Linger's running ranges), T frames at once
    def rand_x(T, B=4):
        s = list(xshape); s[0] = B
        s[-2 if len(xshape) == 4 else 1] = T
        return torch.randn(*s).abs() if len(xshape) == 4 else torch.randn(*s)

    def zero_states(B):
        return [torch.zeros(B if len(s) == 4 else s[0], *(s[1:] if len(s) == 4 else (B, s[2])))
                for s in sshapes]

    model = linger.init(model, config_file=cfg_path)
    model.train()
    with torch.no_grad():   # states carried from chunk to chunk, as when streaming
        # Linger's GRU takes its hidden scale from a given initial state and keeps it: start
        # without states (the hidden scale then starts from the input's and is learned)
        # (histories of causal time convolutions start at zero: they have no scale to learn)
        s = zero_states(4) if name == "dptc" else []
        if name.startswith("gtcrn"):
            s = [t if t.dim() == 4 else None for t in zero_states(4)]
        for _ in range(30):
            s = [t.detach().as_subclass(torch.Tensor) for t in model(rand_x(32), *s)[1:]]
    model.eval()
    tie_gru_scales(model)
    fix_sigmoid_scales(model)

    x1 = rand_x(1, 1)
    st = zero_states(1)
    onnx_path = os.path.join(d, "model.onnx")
    in_names = ["x"] + ["s%d_in" % i for i in range(len(st))]
    out_names = ["y"] + ["s%d_out" % i for i in range(len(st))]
    with torch.no_grad():
        linger.onnx.export(model, (x1, *st), onnx_path, opset_version=12,
                           input_names=in_names, output_names=out_names)
    fix_onnx(onnx_path)
    name_outputs(onnx_path)
    qi, qo, ops = io_scales(onnx_path)
    res = {"name": name, "params": nparam, "ops": ops}
    bin_path = os.path.join(d, "model.bin")
    p = subprocess.run(["tpacker", "-g", onnx_path, "-p", "venus", "-m", "params:share-mem", "-o", bin_path],
                       capture_output=True, text=True)
    if p.returncode != 0 or not os.path.exists(bin_path):
        res["packed"] = False
        res["error"] = (p.stdout + p.stderr).strip().splitlines()[-12:]
        return res
    res["packed"] = True
    res["bin"] = os.path.getsize(bin_path)

    # Stream `steps` frames: PyTorch (quantized model, float states) vs x86 executor (int8 states)
    sx = qi["x"]
    frames = [rand_x(1, 1) for _ in range(steps)]
    q = [np.clip(np.floor(f.numpy() * sx + 0.5), -128, 127).astype(np.int8) for f in frames]
    np.concatenate([a.ravel() for a in q]).tofile(os.path.join(d, "x.bin"))
    ref = []
    with torch.no_grad():
        s = zero_states(1)
        for a in q:
            out = model(torch.tensor(a, dtype=torch.float32) / sx, *s)
            ref.append(out[0].detach().as_subclass(torch.Tensor).numpy())
            s = [t.detach().as_subclass(torch.Tensor) for t in out[1:]]
    exe = build_stream_tool()
    ybytes = int(np.prod(ref[0].shape))
    p = subprocess.run([exe, bin_path, str(steps), str(ybytes), os.path.join(d, "x.bin"),
                        os.path.join(d, "y.bin")], capture_output=True, text=True)
    res["io"] = p.stdout.strip().splitlines()
    if p.returncode != 0:
        res["stream_error"] = "exit %d" % p.returncode
        return res
    so = qo["y_f"]
    ys = list(np.fromfile(os.path.join(d, "y.bin"), np.int8).astype(np.float32).reshape(steps, -1) / so)
    if len(ys) == steps:
        r = np.stack([a.ravel() for a in ref])
        g = np.stack(ys)
        err = np.abs(r - g) * so  # in output LSBs
        res["err_lsb"] = (float(err[0].max()), float(err.max()), float(err.mean()))
        res["corr"] = float(np.corrcoef(r.ravel(), g.ravel())[0, 1])
    if emit:
        import shutil
        shutil.copy(bin_path, os.path.join(workdir, "model.bin"))
        yb = np.fromfile(os.path.join(d, "y.bin"), np.int8).reshape(steps, -1)
        with open(os.path.join(workdir, "labels.txt"), "w") as f:
            for n in range(steps):
                q[n].tofile(os.path.join(workdir, "input_%d.bin" % n))
                yb[n].tofile(os.path.join(workdir, "output_%d.bin" % n))
                f.write("%d %s frame %d\n" % (n, name, n))
        open(os.path.join(workdir, "stream"), "w").write("%s %d\n" % (name, steps))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", nargs="?", default="out")
    ap.add_argument("--only", default=None)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--emit", action="store_true", help="write the --only candidate for the radio")
    args = ap.parse_args()
    if args.emit and not args.only:
        ap.error("--emit needs --only")
    torch.set_num_threads(os.cpu_count())
    os.makedirs(args.out, exist_ok=True)
    cfg = os.path.join(args.out, "config.yaml")
    linger.config_save_to_yaml(cfg)
    c = yaml.safe_load(open(cfg))
    c["platform"], c["device"] = "venus", "cpu"
    yaml.safe_dump(c, open(cfg, "w"))
    names = [args.only] if args.only else list(CANDIDATES)
    for n in names:
        try:
            r = check(n, args.steps, cfg, args.out, args.emit)
        except Exception as e:  # report and go on with the next candidate
            import traceback
            r = {"name": n, "exception": traceback.format_exc().strip().splitlines()[-6:]}
        print("==== %s" % n)
        for k, v in r.items():
            if k != "name":
                print("  %-12s %s" % (k, v))
        sys.stdout.flush()


if __name__ == "__main__":
    sys.exit(main())
