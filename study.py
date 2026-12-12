"""Run a paired screen before comparing three model sizes on identical text."""
import argparse
import itertools
import json
import shutil
from pathlib import Path
from statistics import mean

import torch

from model import Config
from train import fit, stream

# Each tuple specifies depth, feature width and number of attention heads.
SIZES = {"cpu": [(2, 96, 3), (3, 128, 4), (4, 192, 6)],
         "gpu": [(4, 192, 3), (6, 384, 6), (10, 640, 10)]}


def run(root, out, profile, steps, pilot_steps):
    if min(steps, pilot_steps) < 2:
        raise ValueError("Both training budgets need at least two updates")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Choose a fresh --out directory to keep earlier runs intact")
    gpu = profile == "gpu"
    if gpu and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        raise SystemExit("Select a CUDA GPU supporting BF16 or use --profile cpu")
    device = "cuda" if gpu else "cpu"
    if not gpu:
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    meta = json.loads((root/"manifest.json").read_text())
    vocab = meta["vocabulary"]
    length, rows = (256, 64) if gpu else (128, 16)
    if max(steps, pilot_steps)*length*rows >= meta["splits"]["train"]["tokens"]:
        raise SystemExit("Insufficient training tokens. Increase --shards in prepare.py")
    data = {s: stream(root, s, device) for s in meta["splits"]}
    out.mkdir(parents=True, exist_ok=True)
    for file in ["manifest.json", "tokenizer.json"]:
        shutil.copy(root/file, out/file)
    sizes = SIZES[profile]
    depth, width, heads = sizes[1]
    rates = [0.0003, 0.0006, 0.001] if gpu else [0.001, 0.003, 0.006]
    results = []
    for i, (lr, h, seed) in enumerate(itertools.product(rates, [heads, heads//2], [41, 42])):
        path = out / f"pilot{i:02}"
        cfg = Config(vocab, length, depth, width, h)
        run_data = fit(cfg, data, path, pilot_steps, rows, lr, seed, pilot=True)
        results.append(dict(**run_data["history"][-1], peak=lr, heads=h, seed=seed))
    def score(pair):
        return mean(r["val"] for r in results if (r["peak"],r["heads"]) == pair)
    winner = min(itertools.product(rates, [heads, heads//2]), key=score)
    choice = dict(peak=winner[0], middle_heads=winner[1], mean_validation=score(winner))
    print("Selection", choice, flush=True)
    (out/"screen.json").write_text(json.dumps(dict(results=results, choice=choice), indent=2))
    # Transfer only the winning learning rate. Keep head width constant across sizes.
    for name, shape in zip(["small", "medium", "large"], sizes):
        fit(Config(vocab, length, *shape), data, out/name, steps, rows, winner[0], 73)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("reproduced"))
    parser.add_argument("--profile", choices=SIZES, default="cpu")
    parser.add_argument("--steps", type=int, default=4096)
    parser.add_argument("--pilot-steps", type=int, default=96)
    args = parser.parse_args()
    run(args.data, args.out, args.profile, args.steps, args.pilot_steps)
