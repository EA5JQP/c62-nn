# Stock C62 noise reduction (reverse engineering)

The stock C62 firmware denoises audio with iFlytek's CAE engine: an MTFAA-Net-like network
("ivMTFGRU") on the NPU, with its feature and mask stages on the HiFi4 DSP. This directory
holds our notes and tools for understanding it and running it outside the radio. Findings,
addresses and status: `NOTES.md`.

The vendor files (DSP program, network, disassembly) are **not** in git. Extract them from a
stock flash backup of your own radio (c62dsp `dist/c62-openrtx-dsp/backup.sh`):

```bash
./extract.sh path/to/flash_full_4M.bin   # -> stock_dsp.bin, stock_model.bin, stock_dsp.s, speech.wav
```

| File | What |
|---|---|
| `NOTES.md` | flash layout, pipeline, addresses, weight tables, status |
| `dump_thinker.py` | lists the layers of a Thinker model (`python3 dump_thinker.py stock_model.bin`) |
| `inspect.c` | prints a model's memory plan and I/O shapes (libthinker, in the c62-nn image) |
| `run_stock.c` | runs the stock network call by call on Thinker's x86 executor, carrying its state |
| `stock_nr.py` | Python reimplementation of the whole denoiser (DSP stages + `run_stock`); **not working yet** |
| `score.py` | scores `stock_nr.py` variants on speech plus noise |
| `l32r_refs.py` | finds the Xtensa `l32r` instructions that load a value (string users) |

Build and run in the c62-nn image:

```bash
podman run --rm --security-opt label=disable -v "$PWD:/w" -w /w c62-nn bash -c '
  I=/opt/thinker/executor; H=$(dirname $(find /opt/thinker -name thinker_status.h | head -1))
  D=$(dirname $(find $I -name thinker_define.h | head -1))
  gcc -O1 -w run_stock.c -I$I/c_api -I$H -I$D -I$I -L/opt/thinker/bin -lthinker -lm -o run_stock &&
  python3 score.py speech.wav 5'
```

Ghidra cannot decode the HiFi4's FLIX bundles; use the disassembly (`stock_dsp.s`, from
xtensa-gcc-venus's objdump). The weights and the stock code belong to their vendors: keep
them out of this repository.
