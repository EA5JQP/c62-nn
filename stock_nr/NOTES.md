# Stock c62 noise reduction: reverse-engineering notes (2026-12-01)

Source: stock flash backups (`hifi4-base-master/backup/stock_radio2_20261115`, `c2_stock_300EC702988F32DB`; identical here).

## Flash layout of the stock DSP region (0x100000)
`IFLY` container, offsets relative to 0x100000:

| Tag | Offset | Size | Content |
|---|---|---|---|
| (program) | 0x1000 | 0x9391c | DSP program, boot header rev 0x1006, loads at 0x60000000, entry 0x600000d3 -> `stock_dsp.bin` |
| INFO, CONF | 0xaf000, 0xaf020 | 0x13 | build timestamp 2024-08-13_17:40:55 |
| CMLP | 0xaf040 | 0x68bf0 | Thinker model (`thinker10`), the denoiser -> `stock_model.bin` |
| EMLP, EKEY, ECMD, RSV6-9 | | 0x13 | empty (timestamp only) |
| AUD1 | 0x117d20 | 0x8b51e | voice prompts, WAV with every even byte -1 (`QIEF`=`RIFF`) |

The DSP in Ghidra's original project (`/dsp_firmware.bin`) is OpenRTX's official blob, NOT the stock one.
The stock one is imported as `/stock_dsp.bin` (base 0x60000000; functions seeded at `entry a1` sites).
Ghidra can't decode FLIX bundles: disassemble with xtensa-gcc-venus objdump -> `stock_dsp.s`.

## Engine
iFlytek CAE (`CAECreate`, `CAEAppendAudioData`, `CAEDoStep`, `set_cae_denoise_param`,
`nn_denoise_floor`, `nc_vad_threshold`, `tasks/task_algo.c`), model code `mtfaa`
(MTFAA-Net-like), kernel `../../kernel/ivMTFGRU/` = Thinker built in. Input formatting
function name string: `format_anker_model_input` (model made for an Anker product).

## Model (dump_thinker.py -> stock_layers.txt)
- 154 ops: grouped Conv2d encoder (16 ch -> 2x8 groups, freq 256 -> 64 -> 16),
  dual-path blocks (causal GRU over time per band, state carried in *_history tensors;
  bidirectional GRU pair over frequency), LayerNorm, gated skips (tanh * x), ConvTranspose2d
  decoder back to 16 x 256.
- Input `1x16x3x256` int8 (scale exponent 2 -> q/4), built as [3 frames][16][256] and transposed
  (`0x6003225a`, shape 1,3,16,256). Per call: 0x2000 bytes new (2 frames x 16 x 256) + 0x1000 kept
  (1 frame) (`0x60031f70`). Output `1x16x2x256` = 2 frames. 10 history tensors.
- Memory: ~380 KB NPU-reachable, ~430 KB PSRAM.

## Feature path (partial)
- `0x60030f70` per call: for each audio block (0x1800 B) `0x60031870`; then `0x60031170`
  (feature composition, not decoded yet); then `0x60031f70` (model input + forward);
  then per 0x800-byte block `0x60031990` (output / synthesis).
- `0x60031870`, per channel: `0x6006a900` de-interleave complex STFT -> re[], im[];
  `0x6002fee0` magnitude (re^2+im^2, exponent-scaled); `0x6006a2a0` re,im += 1e-8;
  `0x6005eb50` atan2 -> phase. So features come from magnitude and phase per bin.
- Config block written at `0x60031050`: 256 bins, 3 frames, groups of 1/2, 6, 8; constants
  0.998, 0.9, 1/65536 near 0x60001120.
- Still unknown: STFT size/hop/window, channel count (mic + reference for AEC?), what the
  16 values per bin are, how the 16x2x256 output is applied.

Tools here: `dump_thinker.py` (layer list), `inspect.c` (I/O via libthinker), `l32r_refs.py`.

## Session 2 (2026-12-01): pipeline decoded, reimplementation not yet working

Decoded from the disassembly (objdump):
- STFT `0x60053bd0`: sine (sqrt-Hann) window 512 (`0x6001cca0`), real FFT 512 (`0x6005c600`),
  hop 256; synthesis: inverse FFT `0x6005d180`, same window, overlap-add 256. 16 kHz.
- Data RAM init table `0x6001ee94` (dst_start, dst_end, src): weights at 0x5feb8460..0x5feb9a70
  come from image 0x60090ba8.
- Phase encoder `0x600383f0` (called 3x from `0x60031170`, one per signal): complex conv,
  2 out x 3 taps, frames contiguous oldest first; real = (Wr re + br) - (Wi im + bi),
  imag = (Wi re + bi) + (Wr im + br). Tables: s0 Wr 94c0 Wi 94a0 br 9838 bi 9830;
  s1 9480/9460/9828/9820; s2 9500/94e0/9848/9840 (stored imag before real: PyTorch order).
- CLP `0x600386a0`: 6 -> 16 complex, Wr 96a0, Wi 9520, br 98d0, bi 9850; then |z| (`0x6002fee0`),
  sqrt (`0x6006a4c0`) -> |z|^0.5; quantize `0x60030b80` (x*4). 0x2000 values per call.
- Output stage `0x60031990`, per frame: two plain matmuls + bias (`0x60038360`, no activation):
  16->3 (W 9920, b 9910) and 16->2 (W 99f0, b 99e0). est = sum_k m_k * |D[slot t-1+k]|
  (time taps, 5-slot ring of channel-0 magnitude/phase written by `0x60031870`),
  out = est * tanh(|r,i|) * exp(j(phase + atan2(i+1e-8, r+1e-8))).
- Model I/O: input scale exp 2 (q = x*4), output exp 5 (x = q/32); output non-negative, sparse.

Reimplementation: `stock_nr.py` (+ `run_stock.c`, the model on Thinker x86 with history state).
Result: silence suppressed 15-27 dB, but speech destroyed (clean in -> ~0.5-1 dB SNR out) for every
variant of: tap order, bin range, signal assignment (mic/ref/aec), input gain, window frame
order, output layout, lag, mask taps. So at least one stage is still wrong. Next step:
run the stock functions themselves (`0x60031170`, `0x60031990`) in Cadence's ISS (xt-run) on
the same input and compare buffer by buffer with stock_nr.py.
Test speech: speech.wav (PyTorch tutorial asset, VOiCES corpus). AUD1 prompts' scramble is
not a simple per-byte -1 (fmt -> fmu).
