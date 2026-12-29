# SPDX-License-Identifier: GPL-3.0-or-later
"""Builds the listening demo: held-out speech through the simulated FM link, then through the
trained networks on Thinker's x86 executor. From the repository root:

  mkdir -p data/demo && podman run --rm --userns=keep-id --security-opt label=disable \\
    -v "$PWD/examples:/scripts:ro" -v "$PWD/data:/data:ro" -v "$PWD/data/demo:/out" c62-nn \\
    python /scripts/fm_nr/demo/make_demo.py /out

Then open data/demo/index.html (works from disk, no server).
"""
import base64, glob, io, json, os, shutil, sys, wave
import numpy as np
import torch, torchaudio

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), os.path.join(HERE, "..", "..", "mtfaa_lite")]
import train as T  # noqa: E402
from candidates import io_scales  # noqa: E402
from score import scores  # noqa: E402

# Speakers of the test part of dev-clean-2 (the last 10% of its files): not trained on
SPEAKERS = ["7976", "8297", "84", "8842"]
RADIO_FLOOR = 0.1     # audio_fw limits bandgru's band gains to -20 dB


def utterance(data, speaker):
    """The speaker's first utterance of 6 to 9 s, prepared as for training."""
    for f in sorted(glob.glob(os.path.join(data, "LibriSpeech", "dev-clean-2", speaker, "*", "*.flac"))):
        x, sr = torchaudio.load(f)
        if 6 <= x.shape[1] / sr <= 9:
            x = torchaudio.functional.resample(x[0], sr, T.SR).numpy()
            return os.path.basename(f)[:-5], (x / max(1e-3, np.abs(x).max()) * 0.5).astype(np.float32)
    raise SystemExit("no 6-9 s utterance for speaker %s" % speaker)


def wav_b64(x):
    b = io.BytesIO()
    w = wave.open(b, "wb"); w.setnchannels(1); w.setsampwidth(2); w.setframerate(T.SR)
    w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()); w.close()
    return base64.b64encode(b.getvalue()).decode()


def main(out, data="/data"):
    models = {}
    for name in ("bandgru", "crn64"):
        d = os.path.join(data, "trained", "long_" + name, name)
        qi, qo, _ = io_scales(os.path.join(d, "model.onnx"))
        models[name] = (T.TASKS[name](), os.path.join(d, "model.bin"), qi["x"], qo["y_f"])
    os.makedirs(os.path.join(out, "clips"), exist_ok=True)
    clips = []
    for i, speaker in enumerate(SPEAKERS):
        uid, speech = utterance(data, speaker)
        clips.append({"speaker": speaker, "utterance": uid, "seconds": round(len(speech) / T.SR, 1)})
        for j, (cond, cnr, bg, fade) in enumerate(T.CONDITIONS):
            rng = np.random.default_rng(1000 * i + j)
            x, s = T.simulate(np.pad(speech, T.MARGIN)[None], rng, np.array([float(cnr)]),
                              np.array([bg]), np.array([fade]))
            x, s = x[0].numpy(), s[0].numpy()
            X = T.stft(torch.tensor(x[None]))
            tracks = {"noisy": x}
            for name, (task, path, sx, so) in models.items():
                y, _, _ = T.run_x86(task, path, task.features(X), sx, so, "/tmp")
                tracks[name] = T.istft(task.apply(X, y), len(x))[0].numpy()
                if name == "bandgru":
                    g = (torch.sigmoid(y).clamp_min(RADIO_FLOOR)) @ task.W.T
                    tracks["bandgru_radio"] = T.istft(X * g, len(x))[0].numpy()
            tracks["clean"] = s
            peak = max(np.abs(v).max() for v in tracks.values()) / 0.95    # one gain per clip
            clip = {k: {"wav": wav_b64(v / peak)} for k, v in tracks.items()}
            for k, v in tracks.items():
                if k != "clean":
                    r = scores(s, x, v)
                    clip[k].update(pesq=round(r["pesq"], 2), stoi=round(r["stoi"], 3))
            with open(os.path.join(out, "clips", "%s_%s.js" % (speaker, cond)), "w") as f:
                f.write("clipLoaded(%s);\n" % json.dumps({"id": speaker + "_" + cond, "tracks": clip}))
            print(speaker, cond, {k: v.get("pesq") for k, v in clip.items()}, flush=True)
    with open(os.path.join(out, "clips.js"), "w") as f:
        f.write("const CLIPS = %s;\n" % json.dumps(clips))
    shutil.copy(os.path.join(HERE, "index.html"), out)


if __name__ == "__main__":
    main(*sys.argv[1:])
