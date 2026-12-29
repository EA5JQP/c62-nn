# MTFAA-lite: speech enhancement on the c62's NPU

A small MTFAA-style network (after Zhang et al., "Multi-scale temporal frequency convolutional
network with axial attention for speech enhancement", ICASSP 2022) written for Linger and
Thinker, step 1 of our own noise reduction: it proves that this kind of network quantizes,
packs and runs bit-exactly on the NPU. Our own code and training, no vendor weights.

| | |
|---|---|
| Audio | 8 kHz, STFT 256-point FFT, hop 128 (16 ms), sine window; 128 bins (Nyquist dropped) |
| Input | `1x3x16x128` int8: per bin \|X\|^0.5 and X/\|X\|^0.5 (real, imag), 16 frames |
| Network | 2 strided convs along frequency (128 -> 32 bins), frequency convs + GRU over time (x2), 2 transposed convs with skips |
| Output | `1x2x16x128` int8: complex mask; Y = X * (tanh(mr) + j tanh(mi)) on the DSP |
| Packed | 339 KB (`model.bin`); 433 KB NPU memory, 14 KB PSRAM |
| NPU time | ~0.8 M cycles per 16-frame chunk (256 ms of audio): 2.7 ms, ~1% of real time |

`model.py` is the network and the DSP-side maths (STFT, features, mask, overlap-add),
`train.py` trains (float, then quantization-aware), exports, packs, and writes test data.

## Run it

```bash
mkdir -p data && curl -L https://www.openslr.org/resources/31/dev-clean-2.tar.gz | tar xz -C data
./nn.sh examples/mtfaa_lite/train.py            # --float-steps 3000 --qat-steps 1000 (defaults)
```

Speech: Mini LibriSpeech `dev-clean-2` (CC BY 4.0, ~126 MB). The first run converts it to
`data/speech8k.npz`. Noise is synthetic (coloured, band-limited, -5..20 dB SNR). `out/` gets
`model.bin`, 8 test chunks with Thinker's x86 outputs, and `clean.wav`, `noisy.wav`,
`enhanced_torch.wav`, `enhanced_x86.wav` with their SNRs. Then build `firmware/thinker_demo`
and run `check_npu.sh` (top-level README, steps 2 and 3): the outputs are too large for the
result area, so the demo reports a hash per output and `check_npu.sh` compares hashes.

## What venus needs (found here)

Thinker's packer for `venus` rejects, or the chip can't run:

- **GRU with batch > 1.** So no GRU per band or per frame: the time GRU runs over all bands
  at once (channels x bands flattened, projected to 96).
- **Dilated convolutions, kernels wider than 5.** Frequency context comes from kernels of 3-5.
- **tanh on int8.** `iqTanh` takes int16/int32 input; the mask's tanh runs on the DSP instead.
- **Transposed convolutions with weights outside NPU memory.** `tpacker -m params:share-mem`
  puts all weights there; the demo copies that block from the model (PSRAM) into NPU memory
  (`0x5FE00000`, 640 KB free in c62dsp's layout) before `tModelInit`.
- **A transposed convolution's input over 64 KB.** Chunks of 16 frames (32 was at the limit).
- Two Linger 3.1.1 / tpacker mismatches, worked around in `model.py`: the GRU output scale
  must equal its hidden scale (`tie_gru_scales`, before export), and `QTanh`/`QSigmoid` need
  a `platform_quant` attribute (`fix_onnx`, after export).

## Next

Streaming: one frame per call with the GRU state carried between calls (tpacker's
`--isstream`, as in the stock model's `*_history` tensors), then the DSP side in C in
`audio_fw`, then training on radio noise.
