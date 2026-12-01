#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Extract the stock C62 DSP program and its noise-reduction network from a full 4 MB flash
# backup (c62dsp's dist/c62-openrtx-dsp/backup.sh), plus the test speech. The outputs are
# vendor files: they stay out of git (.gitignore).
#
#   ./extract.sh path/to/flash_full_4M.bin
#
# Writes: stock_dsp.bin (DSP program, loads at 0x60000000), stock_model.bin (Thinker model,
# "CMLP" in the IFLY container), stock_dsp.s (disassembly, if xtensa-gcc-venus is next to
# this repository), speech.wav (public 16 kHz test speech).
set -e
cd "$(dirname "$0")"
F="${1:?usage: ./extract.sh flash_full_4M.bin}"
[ "$(stat -c %s "$F")" = 4194304 ] || { echo "$F is not a 4 MB flash dump"; exit 1; }
[ "$(dd if="$F" bs=1 skip=$((0x100000)) count=4 2>/dev/null)" = IFLY ] ||
    { echo "No stock IFLY container at 0x100000: not a stock backup"; exit 1; }

# IFLY container at 0x100000: program at +0x1000 (0x9391c bytes), CMLP at +0xaf040 (0x68bf0 bytes)
dd if="$F" of=stock_dsp.bin bs=1 skip=$((0x101000)) count=$((0x9391c)) 2>/dev/null
dd if="$F" of=stock_model.bin bs=1 skip=$((0x1af040)) count=$((0x68bf0)) 2>/dev/null
sha256sum -c <<'EOF'
11d440a6270b9a85737f880fee1529c64d85d034224acabbda771d221c98d8df  stock_dsp.bin
b6989939d0c36a142421f0fbc730cbeed69ed37508606611c3b65a966d9ca4e4  stock_model.bin
EOF

OD="${XTENSA_GCC_VENUS:-$(cd .. && pwd)/../xtensa-gcc-venus}/x-tools/xtensa-venus-elf/bin/xtensa-venus-elf-objdump"
if [ -x "$OD" ]; then
    "$OD" -b binary -m xtensa -D --adjust-vma=0x60000000 stock_dsp.bin > stock_dsp.s 2>/dev/null
    echo "stock_dsp.s: $(wc -l < stock_dsp.s) lines"
else
    echo "No xtensa-gcc-venus objdump ($OD): skipping the disassembly"
fi

[ -f speech.wav ] || curl -sfL -o speech.wav \
    https://download.pytorch.org/torchaudio/tutorial-assets/Lab41-SRI-VOiCES-src-sp0307-ch127535-sg0042.wav
echo "done"
