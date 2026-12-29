#!/bin/sh
# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 EA5JQP
#
# Build a neural network for the c62's NPU in the c62-nn container (Linger,
# Thinker; Containerfile, built on first use) and get it ready for
# firmware/thinker_demo:
#
#   ./nn.sh [SCRIPT.py [ARGS...]]   default: examples/waveform/example.py
#
# data/ (git-ignored: downloaded corpora) is mounted at /data; ARGS go to the script
# after the output directory. The script's parent directory is mounted too, so a script
# can import from a sibling directory (examples/fm_nr uses examples/mtfaa_lite).
#
# SCRIPT.py runs in the container with the output directory as argument and
# writes model.bin, input_N.bin and output_N.bin (Thinker's x86 executor's
# reference outputs) there: out/. Thinker's executor sources, the same
# version as the packer, go to thinker/ for the DSP build. Then build and
# run firmware/thinker_demo (README.md).
#
# Env: IMAGE (default c62-nn), DOCKER (docker or podman), OUT (default out/; emptied).
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
IMAGE=${IMAGE:-c62-nn}
DOCKER=${DOCKER:-$(command -v podman || command -v docker)}
DEFAULT=$HERE/examples/waveform/example.py
SCRIPT=$(cd "$(dirname "${1:-$DEFAULT}")" && pwd)/$(basename "${1:-$DEFAULT}")
OUT=${OUT:-$HERE/out}

"$DOCKER" image exists "$IMAGE" 2>/dev/null || "$DOCKER" image inspect "$IMAGE" >/dev/null 2>&1 ||
    "$DOCKER" build -t "$IMAGE" "$HERE"

USERNS=""
[ "$(basename "$DOCKER")" = podman ] && USERNS="--userns=keep-id"

[ $# -gt 0 ] && shift
rm -rf "$OUT"; mkdir -p "$OUT" "$HERE/data"
"$DOCKER" run --rm $USERNS --security-opt label=disable \
    -v "$(dirname "$(dirname "$SCRIPT")"):/scripts:ro" -v "$OUT:/out" -v "$HERE/data:/data" "$IMAGE" \
    python "/scripts/$(basename "$(dirname "$SCRIPT")")/$(basename "$SCRIPT")" /out "$@"

# The executor sources and the chip libraries, as the image has them
rm -rf "$HERE/thinker"; mkdir -p "$HERE/thinker"
"$DOCKER" run --rm $USERNS --security-opt label=disable -v "$HERE/thinker:/dst" "$IMAGE" \
    sh -c 'cp -r /opt/thinker/executor /dst/ && cp /opt/thinker/LICENSE /dst/'
echo "model and test data in $OUT; Thinker executor in $HERE/thinker"
