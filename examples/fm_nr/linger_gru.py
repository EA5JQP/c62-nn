# SPDX-License-Identifier: GPL-3.0-or-later
"""Quantization-aware training of GRUs for venus: works around faults in Linger 3.1.1.

  model = linger.init(model, config_file=cfg); prepare_qat(model)

What Linger does on venus, and what prepare_qat() changes (what the NPU computes does not
change: the forward pass here gives the same integers as Linger's and Thinker's):

- The update gate is reversed. PyTorch: h' = (1 - z) n + z h. Thinker's venus GRU, and
  Linger's model of it: h' = (1 - z) h + z n. Nothing converts a float model, so its memory
  works backwards after linger.init. Since 1 - sigmoid(a) = sigmoid(-a), negating the
  update gate's weights and biases makes them equal: prepare_qat does that, once.
- Linger detaches (n - h) in the training pass, so the candidate state's and the reset
  gate's weights get no gradient at all. The forward pass here is the same arithmetic with
  straight-through rounding and all gradients.
- The hidden state's scale is copied from the GRU's input at the first training step and
  stays there (16 for inputs up to 8: 5 bits for a state in [-1, 1]). Here always 128.
- Weight scales are 2^round(7 - log2(max)): the largest weights are clipped by up to 30%.
  Here the power of two (clipping or not) with the smaller squared error.
- Thinker's venus GRU needs input scale x input weight scale >= 2^11, or tpacker rejects the
  model ("input gate shift is unsupported"). Linger doesn't check. Here the weight scale is
  kept high enough, clipping the largest weights if it must (training adapts to it).
"""
import sys
import torch
import linger  # noqa: F401  (registers the modules looked up below)


def _linger(suffix, name):
    for n, m in list(sys.modules.items()):
        if n.endswith(suffix) and hasattr(m, name):
            return getattr(m, name)
    raise ImportError("%s not found in Linger" % name)


H_SCALE = 128.0
_lut = {}


def _table(kind):
    """The NPU's sigmoid / tanh, Q11 in [-32768, 32767] -> Q15, from Linger's kernels."""
    if kind not in _lut:
        f = _linger("qgru", "runtime_activation_q15_from_q11_ste")
        _lut[kind] = f(torch.arange(-32768, 32768).double(), kind).detach()
    return _lut[kind]


def _rnd(x):
    return x + (torch.floor(x.detach() + 0.5) - x.detach())


def _act(a11, kind):
    """Q11 integers -> Q15 integers, with the exact function's gradient."""
    f = (torch.sigmoid if kind == "sigmoid" else torch.tanh)(a11 / 2048) * 32768
    v = _table(kind)[(a11.detach().clamp(-32768, 32767) + 32768).long()]
    return f + (v - f.detach())


def _forward(self, input, hx=None):
    """Unidirectional, one layer, batch first. Training and evaluation."""
    self.hidden_quantizer.scale.fill_(H_SCALE)
    self.output_quantizer.scale.fill_(H_SCALE)
    n = self.hidden_size
    x = self.quantize_gru_input(input).double()
    self.weightih_quantizer.scale_floor = 2048 / float(self.input_quantizer.scale)
    w_ih, w_hh = self.qweight_ih_hh
    b_ih, b_hh = self.qbias_ih_hh
    # x, weights and biases are on their integer grids; exact in double
    gi = _rnd((x @ w_ih.double().T + b_ih.double()) * 2048)
    w, b = w_hh.double().T * 2048, b_hh.double() * 2048
    gi_rz, gi_n = gi[..., :2 * n].unbind(1), gi[..., 2 * n:].unbind(1)
    h = torch.zeros(x.shape[0], n, dtype=torch.float64) if hx is None else hx[0].double() * H_SCALE
    out = []
    for a_rz, a_n in zip(gi_rz, gi_n):
        gh = _rnd(h / H_SCALE @ w + b)
        rz = _act(a_rz + gh[:, :2 * n], "sigmoid")
        r, z = rz[:, :n], rz[:, n:]
        c = _act(a_n + _rnd(r * gh[:, 2 * n:] / 32768), "tanh")
        c = _rnd(c * (H_SCALE / 32768))
        h = h + _rnd(z * (c - h) / 32768)
        h = h.clamp(-128, 127)
        out.append(h)
    y = (torch.stack(out, 1) / H_SCALE).float()
    to_q = _linger("qtensor", "from_tensor_to_qtensor")
    return to_q(y, self.output_quantizer.scale, self.output_quantizer.data_bits), (h / H_SCALE).float()[None]


def _weight_quant(self, original):
    """Replaces a weight quantizer's fake_quant_native: best power-of-two scale."""
    def f(input, scale=None):
        if scale is not None:                   # evaluation: the scale saved in training
            return original(input, scale)
        with torch.no_grad():
            m = input.abs().max().clamp_min(1e-6)
            e = torch.floor(7 - torch.log2(m)).clamp(0, 14)
            q = lambda s: torch.floor(input * s + 0.5).clamp(-128, 127) / s
            s0, s1 = torch.exp2(e), torch.exp2(e + 1)
            q0, q1 = q(s0), q(s1)
            s, v = (s0, q0) if ((q0 - input) ** 2).sum() <= ((q1 - input) ** 2).sum() else (s1, q1)
            floor = getattr(self, "scale_floor", 1.0)
            if s < floor:
                s = torch.tensor(floor)
                v = q(s)
            self.scale.copy_(s)
            self.running_data.copy_(128 / s)
            self.is_init.fill_(True)
        return input + (v - input).detach()
    return f


def prepare_qat(model, negate=True):
    """After linger.init. negate=False when the weights already are in the NPU's convention
    (a saved quantized model is about to be loaded)."""
    QGRU, WQ = _linger("qgru", "QGRU"), _linger("quantizer", "WQuantizer")
    for m in model.modules():
        if isinstance(m, QGRU):
            assert not m.bidirectional and m.num_layers == 1 and m.batch_first
            n = m.hidden_size
            if negate:
                with torch.no_grad():
                    for p in (m.weight_ih_l0, m.weight_hh_l0, m.bias_ih_l0, m.bias_hh_l0):
                        p[n:2 * n] *= -1
            m.forward_train = _forward.__get__(m)
        if isinstance(m, WQ):
            m.fake_quant_native = _weight_quant(m, m.fake_quant_native)
    return model
