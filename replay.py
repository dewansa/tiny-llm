"""Repeat the GPU screen with extra measurements. Keep the original results separate."""
import hashlib
import itertools
import json
from pathlib import Path

from gpu_data import download
from model import Config
from train import stream, fit

REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"


def replay():
    root = Path("prefix")
    hashes = download(root, REVISION, pilot_only=True)
    data = {k:stream(root, k, "cuda") for k in ["train","validation"]}
    runs = []
    grid = itertools.product([.0003, .0006, .001], [6, 3], [41, 42])
    for i, (lr, h, seed) in enumerate(grid):
        cfg = Config(4096, 256, 6, 384, h)
        runs.append(fit(cfg, data, root/f"pilot{i:02}", 192, 64, lr, seed, pilot=True, trace=True))
    return dict(sha256=hashes, revision=REVISION, runs=runs,
                tokenizer_sha256=hashlib.sha256((root/"tokenizer.json").read_bytes()).hexdigest(),
                columns=["step","training_loss","learning_rate","gradient_norm_before_clipping"])


if __name__ == "__main__":
    Path("replay.json").write_text(json.dumps(replay(), indent=2))
