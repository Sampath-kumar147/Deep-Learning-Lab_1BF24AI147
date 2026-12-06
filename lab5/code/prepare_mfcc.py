import argparse
import io
import urllib.request
import zipfile
from pathlib import Path

import librosa
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
URL = "https://github.com/Jakobovski/free-spoken-digit-dataset/archive/refs/heads/master.zip"


def prepare(output, archive=None):
    output.parent.mkdir(parents=True, exist_ok=True)
    archive = Path(archive) if archive is not None else output.parent / "fsdd.zip"
    if not archive.exists():
        urllib.request.urlretrieve(URL, archive)
    sequences, labels, speakers = [], [], []
    with zipfile.ZipFile(archive) as z:
        for name in sorted(z.namelist()):
            if "/recordings/" not in name or not name.endswith(".wav"):
                continue
            digit, speaker, _ = Path(name).stem.split("_")
            audio, sr = librosa.load(io.BytesIO(z.read(name)), sr=8000, mono=True)
            features = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13,
                                            n_fft=256, hop_length=80, n_mels=40).T
            sequences.append(features.astype(np.float32))
            labels.append(int(digit))
            speakers.append(speaker)
    if not sequences:
        raise ValueError("No spoken-digit recordings found.")
    lengths = np.array([len(s) for s in sequences])
    x = np.zeros((len(sequences), lengths.max(), 13), dtype=np.float32)
    for i, seq in enumerate(sequences):
        x[i, :len(seq)] = seq
    np.savez_compressed(output, X=x, lengths=lengths, y=labels, speakers=speakers)
    print(f"Saved {len(x)} recordings, {len(set(speakers))} speakers to {output}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=ROOT/"other"/"data"/"mfcc.npz")
    p.add_argument("--archive", type=Path)
    args = p.parse_args()
    prepare(args.output, args.archive)
