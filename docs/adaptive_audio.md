# Adaptive audio for the c62: specification (draft, 2026-12-17)

A feature set similar to what commercial radios sell as "intelligent audio": the
radio adapts its audio to the environment and the link without the user touching
the volume. Split between the HiFi4 DSP (`c62dsp/apps/audio_fw`), the NPU
(networks from this repository) and OpenRTX on the ARM.

Name used in code and keys: **`aa`** (adaptive audio).

## 0. What the reference feature does, and what it becomes here

| Reference feature | On the c62 | Where |
|---|---|---|
| Automatic volume tracking: samples ambient noise, raises/lowers RX volume | **F1 AVT**: ambient noise from the microphone during RX, speaker gain offset on top of the user's volume; plus **RX AGC** (received speech brought to a constant level) | DSP |
| Distortion and buzz control | **F2**: RX limiter and loudness-dependent EQ (speaker protection), hum/CTCSS high-pass, hiss expander; TX AGC + limiter (no over-deviation) | DSP |
| Noise suppression and error correction (DMR) | **F3**: neural noise suppression on TX (mic) and RX (FM hiss, background noise in the received voice); M17 frame-error concealment (the c62 has M17, not DMR) | NPU + DSP; concealment on ARM |
| Accessory profiles (IMPRES) | **F4**: audio profiles (internal, speaker-mic, earpiece/headset) chosen in the menu; parameter sets sent to the DSP | ARM (settings) + DSP |

Non-goals: echo cancellation, multi-microphone processing (one mic), automatic
accessory identification (no ID chip on c62 accessories; see F4).

## 1. Current platform (what we build on)

- Codec at 48 kHz stereo: ADC ch0 = microphone, ch1 = BK4819 RX audio; DAC ch0 =
  speaker, ch1 = BK4819 TX audio. `audio_fw` resamples each ICStream to 8/16/24/48 kHz in
  10 ms frames (`streams.c`: `capture_stream_put()`, `playback_render()`).
- Today's OpenRTX opens one 48 kHz stereo record and one stereo track that stay open. So
  the DSP **cannot infer RX/TX from the streams**; it must be told (section 6).
- The pump thread (priority 9) runs every 10 ms (3,000,000 cycles at 300 MHz). The
  resamplers take about 2% per channel.
- NPU: Thinker executor, `venus` platform. Working memory: Data RAM 1 from `0x5FE00000`,
  ~640 KB free (the diag mirror at `0x5FEBF000` is in the same RAM, so it must stay
  outside the NPU arena). DSP image ≤ 1 MB (code + models).
- Proven so far (`examples/mtfaa_lite`, `examples/fm_nr`): an MTFAA-style network at
  8 kHz packs and runs bit-exactly on the NPU (339 KB model, 433 KB NPU memory, ~0.8 M
  cycles per 16 frames). Streaming candidates (`crn`, `dptc`, `bandgru`) with state
  carried between calls are in `examples/fm_nr/candidates.py`. The venus limits found
  there (no batched GRU, kernels ≤ 5, no int8 tanh, transposed conv input ≤ 64 KB, weights
  in shared memory) apply to every network here.
- Control: `setParameters("k=v;...")` with integer values already exists
  (`af_service.c`, `param_slot()`); OpenRTX calls it from `csk6_codec.c`.

## 2. Signal chains

The processing runs at a fixed internal rate of **8 kHz** (voice band 300–3400 Hz; both
FM and Codec2 are narrowband). The blocks sit between the 48 kHz codec and the stream
resamplers, on the codec channel involved, so they do not depend on the stream format
OpenRTX chooses.

```
RX (speaker path)
 BK4819 RX ─► (ARM: FM demod / M17+Codec2) ─► track ─► [48k→8k] ─► HPF ─► NS-RX (NPU) ─►
   RX AGC ─► AVT gain ─► profile EQ ─► limiter ─► [8k→48k] ─► DAC ch0 (speaker)

TX (mic path)
 ADC ch0 (mic) ─► [48k→8k] ─► HPF ─► NS-TX (NPU) ─► TX AGC ─► profile EQ ─► limiter ─►
   [8k→stream rate] ─► record ─► (ARM: FM mod / Codec2+M17)

Side chain (RX only)
 ADC ch0 (mic) ─► [48k→8k] ─► ambient noise estimator ─► AVT gain
```

For FM RX the received audio comes through the record (ADC ch1) and OpenRTX returns it as a
track (confirmed, Q1). The RX chain runs on the **track** (what the speaker plays), so it
covers FM and M17 the same way.

When `aa_enable=0`, or when the block is bypassed, every chain is bit-identical to today's
`audio_fw` (regression requirement).

### Framing

- One block per 10 ms frame = 80 samples at 8 kHz, aligned with the pump.
- Neural blocks: STFT with a 160-sample (20 ms) sine window, hop 80, FFT 256 (zero-padded),
  129 bins (Nyquist dropped as in mtfaa_lite → 128). Algorithmic latency 10 ms + 1 frame of
  NPU scheduling latency (section 5). **This changes mtfaa_lite's framing** (256/128):
  the networks are retrained for it.
- Total added latency budget: **≤ 30 ms** per direction (resampling to 8 kHz and back
  included). Measured with a loopback test, `AUDIO_FW_TONE`-style.

## 3. Features

### F1. Automatic volume tracking (AVT) and RX AGC

**Ambient estimate.** Only while receiving (`aa_state=rx`) and the squelch is open or closed;
never during TX (the mic picks up the user's own voice).
- Mic band energy in 4 bands (300–600, 600–1200, 1200–2400, 2400–3400 Hz), A-weighted
  sum → ambient level `L_amb` in dBFS.
- Noise floor by minimum statistics (window 1.5 s, smoothing 0.9), so that the user's voice
  and short events (door slams) don't count. A voice-activity flag from NS-TX's mask (if
  that network runs) or an energy-based VAD excludes frames with speech at the mic.
- Calibration: `aa_mic_cal` (dB, per profile) maps dBFS to an approximate dB SPL; set once per
  mic type by measuring a known noise.

**Gain law.** `G_avt = clamp(k · (L_amb − L_quiet), 0, G_max)` with defaults `L_quiet = 45 dB SPL`,
`k = 0.5 dB/dB`, `G_max = 12 dB`. Added to the user's volume, not replacing it: the knob
sets the volume in a quiet place.
- Slew limit: up at most 3 dB/s, down 1.5 dB/s; frozen while a transmission is being
  received (gain changes only between transmissions or during long pauses ≥ 1 s) so the
  level does not pump within an over.
- The limiter (F2) stays after AVT: AVT never causes clipping.

**RX AGC.** Received speech levels vary (FM deviation of the other station, Codec2 levels).
- Speech level from an RMS follower gated by the RX VAD (from NS-RX's mask or energy).
- Target −20 dBFS speech RMS (`aa_rx_agc_target`), max gain +12 dB, max cut −12 dB,
  attack 50 ms, release 500 ms, hold 200 ms; no gain change on noise-only frames (prevents
  hiss boosting during squelch tails).

**Acceptance.** With pink noise at 50, 65, 80 dB SPL at the radio, speaker output steps by
0 / ~7.5 / ~12 dB (± 1.5 dB) within 5 s. Received speech at −35 and −10 dBFS comes out
within ± 3 dB of the target. No audible pumping in an over (listening test, 5 listeners).

### F2. Distortion and buzz control

RX:
- **High-pass** 4th order at 300 Hz (`aa_hpf_hz`): CTCSS tones (67–254 Hz), mains hum,
  buzz. Optional adaptive notch at 50/60 Hz harmonics up to 300 Hz; it stays off unless
  measurements show buzz above 300 Hz.
- **Hiss expander** for FM: above 2.5 kHz, downward expansion (ratio 1:2, threshold from the
  noise floor) when NS-RX is not running. When NS-RX runs, it already removes the hiss and
  the expander stays off.
- **Loudness-dependent EQ (speaker protection):** above a volume threshold, a low shelf
  below 500 Hz cuts up to −6 dB so that the small speaker does not distort; per profile.
- **Lookahead peak limiter** at the end of the chain: lookahead 2 ms, threshold
  `aa_lim_dbfs` (default −1 dBFS), release 50 ms; a soft clipper (tanh-like polynomial) after
  it as a last guard. True-peak at 48 kHz is not needed (the 8k→48k interpolator does not
  overshoot by more than ~0.5 dB: verify).

TX:
- **TX AGC:** target −18 dBFS speech RMS at the codec TX output (FM) or at the Codec2 input
  (M17), max +18 dB / −12 dB, attack 10 ms, release 300 ms, gated by NS-TX's VAD so that
  background noise is not raised during pauses.
- **TX limiter:** threshold `aa_tx_lim_dbfs`, set so that the peak FM deviation stays at
  ±2.5 kHz (narrow) or ±5 kHz (wide) for the BK4819's TX audio gain: calibrated with a
  service monitor, stored per band width (Q3). Pre-emphasis is in the BK4819, after this
  limiter: the limiter's threshold must take the 6 dB/oct rise into account (measure the
  deviation at 3 kHz, not 1 kHz).

**Acceptance.** No clipping at the DAC (sample counter `aa_clip_count` stays 0) with
received audio at 0 dBFS and volume maximum. CTCSS 67–254 Hz attenuated ≥ 30 dB.
TX deviation ≤ limit with shouting (110 dB SPL at 5 cm) and with 1 kHz / 3 kHz tones.

### F3. Noise suppression (NPU) and error concealment

Two networks, trained here with Linger, packed for venus, streamed one 10 ms frame per call
with their state carried (as `examples/fm_nr/stream_x86.c` does on x86).

**NS-TX (microphone).** Background noise at the user (wind, engines, crowds, sirens).
- Input: STFT features as mtfaa_lite (|X|^0.5 and X/|X|^0.5), 1 frame + state.
- Output: complex mask (tanh on the DSP) or real gain per bin; plus a speech-presence value
  per frame (VAD, used by the AGCs and AVT).
- Training data: Mini LibriSpeech (as now) plus real noise: DEMAND, MUSAN noise, wind
  recordings; and recordings from the c62 mic itself (its frequency response and
  self-noise), −5…20 dB SNR, random level −40…−10 dBFS, random EQ for mic variation.
- Strength `aa_ns_tx` 0–3: mixes the mask with a floor, `G = max(mask, g_min)` with
  `g_min` = −6, −12, −20 dB, or 0 (off). The floor keeps residual noise natural and limits
  speech damage.

**NS-RX (received audio).** Noise in what the other station sent, plus FM channel noise.
- FM: hiss rising as the signal drops, squelch tails, clicks near the threshold. Train on
  speech passed through a simulated FM link (pre-emphasis, deviation, IF noise at 0–20 dB
  CNR, discriminator, de-emphasis, the BK4819's audio filters) with noise at the far end.
- M17: Codec2 3200 artefacts and the far-end noise Codec2 carries. Train on speech plus
  noise encoded and decoded with Codec2 3200, with bit errors at 0–5% BER.
- Optional side input: one value per frame of link quality (FM RSSI / noise indicator from
  the BK4819; M17 Viterbi metric), sent by the ARM (section 6). First version without it;
  add it only if it measurably helps.
- One network for FM and M17, with a mode input, unless one per mode is clearly better at the
  same size.

**Budgets (per network).**

| | Target | Hard limit |
|---|---|---|
| NPU + DSP-side features, per 10 ms frame | ≤ 300 k cycles (10%) | 600 k |
| NPU working memory | ≤ 256 KB | both models resident together in 640 KB |
| Model in the DSP image | ≤ 200 KB | ≤ 350 KB together (image ≤ 1 MB) |
| Added latency | 10 ms (window) + 10 ms (scheduling) | 30 ms |

Both models resident at once avoids reloading weights at every PTT press. Only one runs at a
time (the radio is half-duplex); their arenas may overlap only if a model switch can be
shown to finish within one frame (measure before relying on it).

**Quality targets** (test set: held-out speakers, real noise not used in training, 8 kHz).

| Metric | NS-TX | NS-RX (FM, 6–12 dB CNR) |
|---|---|---|
| Noise attenuation in speech pauses | ≥ 20 dB ("> 90 %" in amplitude terms) | ≥ 15 dB |
| SI-SDR improvement | ≥ 8 dB at 0 dB SNR | ≥ 5 dB |
| PESQ (NB) / STOI | not worse than input at ≥ 20 dB SNR; ≥ +0.5 PESQ at 5 dB | same |
| Bit-exactness | NPU output = Thinker x86 output for every test frame | same |

Python reference (float and quantized) ≥ these numbers first; x86 Thinker streamed; then the
radio, compared byte for byte (`check_npu.sh` hash mode).

**M17 error concealment (ARM, OpenRTX).** The DMR part of the reference feature maps here:
- Golay/convolutional decoding stays as it is; use the per-frame Viterbi cost (or
  uncorrectable-LICH/Golay count) as a frame-quality value.
- Bad frame: repeat the last good Codec2 frame with −6 dB, then mute after 3 bad frames
  (instead of playing garbled audio); fade in on recovery.
- This is OpenRTX work, independent of the DSP; it is specified here because it belongs to
  the same feature. The frame quality is also the optional NS-RX side input.

**Fallback.** If the NPU fails (init error, a call that overruns its frame), the chain
switches to bypass for that direction, counts it (`aa_npu_fault`), and retries at the next
RX/TX transition. Audio never stops because of the network.

### F4. Audio profiles (accessories)

No accessory identification on the c62: the user picks the profile in OpenRTX's menu
(Settings → Audio → Accessory). If the c62's jack has a plug-detect line, auto-switching
between "internal" and the last external profile is a later option (Q2).

| Profile | Use |
|---|---|
| 0 internal | radio's mic and speaker |
| 1 speaker-mic | external speaker-mic (louder speaker, mic further from the mouth) |
| 2 earpiece / headset | earpiece: much lower RX level, no AVT boost, small bass |
| 3 user | all values editable |

Each profile is a parameter set (section 6): mic calibration, TX/RX EQ (up to 5 biquads per
direction, as gain/frequency/Q triplets), AGC targets, limiter thresholds, AVT on/off and
`G_max`, NS strengths. The ARM keeps the profiles in its settings and sends the whole set
when it changes and at every DSP start (the DSP keeps nothing across reboots).

## 4. DSP implementation (`c62dsp/apps/audio_fw`)

New modules:

| File | Contents |
|---|---|
| `aa.c`, `aa.h` | chain control, state machine (off / rx / tx), parameter table, bypass |
| `aa_dsp.c` | biquads, HPF, AGC, limiter, expander, AVT estimator: float, FPU, per 80-sample block |
| `aa_stft.c` | 256-point real FFT, sine window, overlap-add, features, mask application |
| `aa_npu.c` | Thinker executor wrapper: model init from the image, state buffers, one call per frame |
| `aa_rs8k.c` | 48k↔8k for the processing (reuse `resampler.c`, factor 6) |

Rules:
- All DSP blocks: float on the FPU, as the resamplers (GCC and xt-clang identical results
  with `-ffp-contract=off`); host unit tests with Catch2 in `tests/` (as for `resampler.c`)
  against a Python reference (`c62-nn/examples/aa/ref.py`), max error stated per block.
- The neural part is not run in the pump (priority 9 must stay short). A new **aa thread at
  priority 8** (free after bring-up exits) takes a frame from the pump, runs STFT → NPU →
  mask → iSTFT, and hands the result back one frame later: one frame of extra latency, as
  budgeted. The cheap blocks (HPF, AGC, limiter, EQ) run in the pump.
- Under XOS, link the SDK's `opicpy` and call `dma_init()` (README "Limits"); FPU use in the
  aa thread is fine (lazy per-thread coprocessor context), never in interrupts.
- NPU arena at `0x5FE00000`, size fixed at link time, excluding the diag mirror page
  (`0x5FEBF000`); the linker script reserves it so that nothing else lands there.
- Models embedded in the image (`.rodata`, PSRAM), weights with `params:share-mem` copied
  to the arena at init.
- Diagnostic words (`diag.h`): `aa_state`, `aa_cycles_last/max` (pump part and aa thread),
  `aa_npu_cycles`, `aa_npu_fault`, `aa_clip_count`, `aa_amb_db`, `aa_avt_gain_db`,
  `aa_rx_agc_db`, `aa_tx_agc_db`, `aa_frames_late` (aa thread missed its frame).
- Build option `AUDIO_FW_AA` (default ON once accepted); with it OFF the image is today's.

## 5. Timing

Per 10 ms frame, worst case, the target is **≤ 25% of the CPU** for adaptive audio
(750 k cycles) on top of today's pump.

| Block | Estimate (cycles / frame) |
|---|---|
| 48k→8k + 8k→48k for the chain, plus the mic side chain | ~150 k |
| HPF, EQ (5 biquads), AGC, limiter, AVT | ~30 k |
| STFT + iSTFT (256 real FFT, 2-way SIMD via `hwfp`) | ~40 k |
| Features, mask, tanh | ~30 k |
| NPU call (streamed, 1 frame) | 41 k (`bandgru`) to 175 k (`crn`): measured, below |

### Measured on the radio (2026-12-17)

`firmware/thinker_demo` in stream mode (`candidates.py --only NAME --emit --steps 16`): 16
consecutive frames, states fed back between calls as in `stream_x86.c`. Untrained (random)
weights, the same structure and sizes a trained model has. GCC build, no XOS, CPU copies
instead of DMA. Every frame of every candidate is **byte-identical** to Thinker's x86
executor.

| Candidate | Params | `model.bin` | NPU memory | PSRAM | Whole call (set inputs, tForward, states) | Share of 10 ms |
|---|---|---|---|---|---|---|
| `crn` (mtfaa_lite + GRU states) | 316 k | 337 KB | 332 KB | 13 KB | 174–175 k cycles (first call 205 k) | 5.8 % |
| `dptc` (stock-like dual path) | 80 k | 107 KB | 106 KB | 22 KB | 2,062–2,073 k cycles | **69 %**: not viable |
| `bandgru` (RNNoise-like, 32 bands) | 124 k | 132 KB | 131 KB | 4 KB | 41 k cycles (first call 58 k) | 1.4 % |

Conclusions:
- The per-call overhead is small: `crn` streamed costs ~175 k cycles per 10 ms frame. Its
  16-frame version (`examples/mtfaa_lite`) cost ~0.8 M per 16 frames (~50 k per frame). So
  streaming costs about 3.5× in total, but it is still well inside the 300 k target.
- `dptc` is out: the bidirectional GRU along the bands runs 32 sequential steps per block,
  3 blocks, per frame. The stock model affords it because it runs 2 frames per call at
  16 kHz with a smaller GRU.
- `crn` at 332 KB of NPU memory is over the 256 KB per-model target: two of them can't be
  resident together (664 > 640 KB). Options: shrink it (fewer channels, `h` 64), use
  `crn` for one direction and `bandgru` for the other, or one shared model.
- Still to measure inside `audio_fw` (XOS, `opicpy` DMA, the pump running): see plan step 1.

## 6. Control interface (ARM → DSP)

Keys for the existing `setParameters` (integers; dB values in 0.1 dB, frequencies in Hz).
Unknown keys are ignored by today's firmware, so OpenRTX can send them unconditionally.

| Key | Values | Meaning |
|---|---|---|
| `aa_enable` | 0/1 | master switch (0 = bit-identical to today) |
| `aa_state` | 0 idle, 1 rx, 2 tx | sent on PTT and on squelch open/close |
| `aa_mode` | 0 FM, 1 M17 | selects NS-RX variant, TX limiter set |
| `aa_bw` | 0 12.5 kHz, 1 25 kHz | TX deviation limit |
| `aa_profile` | 0–3 | active profile (selects the stored set) |
| `aa_avt` | 0/1 | F1 on/off |
| `aa_avt_max` | 0–200 | `G_max` (0.1 dB) |
| `aa_rx_agc`, `aa_tx_agc` | 0/1 | AGCs on/off |
| `aa_rx_agc_target`, `aa_tx_agc_target` | dBFS × 10 | AGC targets |
| `aa_ns_tx`, `aa_ns_rx` | 0–3 | NS strength (0 = off) |
| `aa_lim_dbfs`, `aa_tx_lim_dbfs` | dBFS × 10 | limiter thresholds |
| `aa_hpf_hz` | 0, 200–400 | RX/TX high-pass corner (0 = off) |
| `aa_mic_cal` | dB × 10 | dBFS → dB SPL offset |
| `aa_eq_<rx|tx>_<n>_<f|g|q>` | | EQ band n (0–4): Hz, 0.1 dB, Q × 100 |
| `aa_link_q` | 0–255 | optional per-transmission link quality (Q4) |

`getParameters` returns the same keys, plus read-only `aa_amb_db`, `aa_avt_gain_db`,
`aa_npu_fault` for a menu display.

OpenRTX changes: send `aa_state` on PTT/squelch transitions (`csk6_codec.c` or the
audio path manager), the profile set at start and on change, a menu page; M17 concealment
(F3).

## 7. Training and verification (this repository)

- `examples/aa/`: `ref.py` (float reference of the whole chain, framing as in section 2),
  `ns_tx/train.py`, `ns_rx/train.py` (writing `out/` like every example: `model.bin`,
  test inputs, x86 outputs), `fm_channel.py` (FM link simulator), `codec2_channel.py`
  (Codec2 encode/decode with bit errors), `score.py` (the metrics of F3, per SNR bucket).
- Network choice starts from `examples/fm_nr/candidates.py`: pick the smallest candidate
  that meets F3's metrics inside the budgets; report size, memory, cycles, metrics per
  candidate in its README.
- Streaming check: `stream_x86.c` output = Linger quantized model output (within the
  requantization of the states), then NPU = x86 byte for byte on the radio.
- End-to-end on the radio: record the speaker and the TX audio (service monitor or a second
  radio) for a fixed set of noisy test signals played at the mic and injected at RX; score
  with `score.py`.

## 8. Implementation plan

1. **Measure:** a streamed candidate (one frame per call) in `firmware/thinker_demo`:
   cycles per call, memory (**done** 2026-12-17, section 5); still to do: under XOS in
   `audio_fw` with `opicpy`. Decide the network size budget from it.
2. **DSP chain without NPU** (F1, F2, F4 parameters, bypass, diag words, host tests).
   Useful on its own: AVT, AGC, limiter, HPF.
3. **OpenRTX:** `aa_state`/`aa_mode` messages, profile settings and menu.
4. **NS-TX:** retrain for 10 ms framing with real noise; integrate (aa thread); verify.
5. **NS-RX:** FM channel simulator, training, integration; then M17/Codec2.
6. **M17 concealment** in OpenRTX (independent; can run in parallel with 4–5).
7. Tuning on air with real accessories; profile defaults.

## 9. Open questions

- **Q1.** ~~Does FM RX audio reach the speaker through the af track?~~ Yes (2026-12-17):
  OpenRTX loops the record (BK4819 RX) back as a track, so the RX chain sits on the track.
- **Q2.** Does the c62 have a jack plug-detect line readable by the ARM (auto profile)?
- **Q3.** BK4819 TX audio gain and deviation calibration: which registers OpenRTX sets, so
  the TX limiter threshold can be computed rather than only measured.
- **Q4.** Is a link-quality value available on the ARM per frame for FM (BK4819 RSSI/noise
  registers polled at what rate?) and M17 (Viterbi metric exposed?), and is it worth an
  RPC per transmission rather than per frame?
- **Q5.** Is the mic audible enough during RX for AVT with the speaker playing (speaker
  leaking into the mic biases `L_amb` upward)? Mitigation: estimate only in RX pauses, or
  subtract the known playback level; to be measured.
- **Q6.** One NS-RX model for FM and M17, or two: decided by step 5's results.
