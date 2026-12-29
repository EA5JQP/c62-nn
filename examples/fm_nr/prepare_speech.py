# SPDX-License-Identifier: GPL-3.0-or-later
"""LibriSpeech archive -> one int16 .npy of 8 kHz speech for train.py --speech.

  python prepare_speech.py train-clean-100.tar.gz train-clean-100.npy

Archive: https://www.openslr.org/resources/12/train-clean-100.tar.gz (6.3 GB, CC BY 4.0).
Reads it as a stream (one utterance at a time); each utterance is scaled to a peak of
0.5. The result, about 5.8 GB, is memory-mapped by train.py.
"""
import os, sys, tarfile, tempfile
import numpy as np
import torch
import torchaudio


def main(src, dst):
    torch.set_num_threads(1)
    total, tmp = 0, dst + ".raw"
    with tarfile.open(src, "r|gz") as tar, open(tmp, "wb") as out:
        for k, m in enumerate(m for m in tar if m.name.endswith(".flac")):
            with tempfile.NamedTemporaryFile(suffix=".flac") as f:     # sox reads FLAC from files only
                f.write(tar.extractfile(m).read())
                f.flush()
                x, sr = torchaudio.load(f.name)
            x = torchaudio.functional.resample(x[0], sr, 8000).numpy()
            x = (x / max(1e-3, np.abs(x).max()) * 0.5 * 32767).astype("<i2")
            out.write(x.tobytes())
            total += len(x)
            if k % 2000 == 0:
                print("%d utterances, %.1f h" % (k + 1, total / 8000 / 3600), flush=True)
    a = np.lib.format.open_memmap(dst, "w+", np.int16, (total,))
    raw = np.memmap(tmp, "<i2", "r")
    for i in range(0, total, 1 << 26):
        a[i:i + (1 << 26)] = raw[i:i + (1 << 26)]
    a.flush()
    os.remove(tmp)
    print("%s: %.1f h" % (dst, total / 8000 / 3600))


if __name__ == "__main__":
    main(*sys.argv[1:])
