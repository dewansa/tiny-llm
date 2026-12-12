"""Build a portable data bundle from saved checkpoints and reproducible prompts."""
import argparse
import itertools
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from generate import load, sample, visible

PROMPTS = [
    "Once upon a time, a little girl named Lily found a tiny box.",
    "It was raining outside, so Tom took his",
    "The little girl was very",
    "Ben put an ice cube in the sun. After a while, the ice",
    "What is the capital of France?",
]
SIZES = ["small", "medium", "large"]


@torch.inference_mode()
def memory(model, tok):
    """A forced choice between two colors, counterbalanced for order and recency."""
    rows = []
    pairs = [("Lily","Tom"), ("Lucy","Ben"), ("Anna","Sam"), ("Tim","Mary")]
    colors = [(" red"," blue"), (" green"," yellow")]
    for names, pair, reverse, target, gap in itertools.product(pairs, colors, range(2), range(2), [0, 3, 8]):
        a, b = names
        c, d = pair[::(-1 if reverse else 1)]
        prefix = (f"{a} had a{c} ball. {b} had a{d} ball. " +
                  "They went to play in the park. " * gap +
                  f"{names[target]} had a")
        ids = tok.encode(prefix).ids
        answers = [tok.encode(s).ids for s in (c,d)]
        if len(ids)>model.cfg.context or any(len(item)!=1 for item in answers):
            continue
        scores = model(torch.tensor([ids]), last_only=True)[0,-1]
        options = scores[[answers[0][0], answers[1][0]]]
        rows.append(dict(gap=gap, target=target, correct=int(options.argmax().item()==target),
                         probability=options.softmax(-1)[target].item(), length=len(ids)))
    return rows


@torch.inference_mode()
def trace(model, tok, text):
    """Save real attention maps for the last position of a short sentence."""
    ids = tok.encode(text).ids
    x = model.token(torch.tensor([ids])) + model.position(torch.arange(len(ids)))
    maps = []
    for block in model.blocks:
        a = block.attention
        q, k, _ = map(a.split_heads, a.qkv(block.norm1(x)).chunk(3, -1))
        scores = q[0, :, -1:] @ k[0].transpose(-2, -1) / q.size(-1)**.5
        maps.append(scores[:,0].softmax(-1).tolist())
        x = block(x)
    return dict(pieces=[visible(tok, i) for i in ids], maps=maps)


def evaluate_folder(root, out):
    torch.set_num_threads(2)
    tok = Tokenizer.from_file(str(root/"tokenizer.json"))
    info = {f:json.loads((root/f"{f}.json").read_text()) for f in ("manifest","screen")}
    info.update(models={}, prompts=PROMPTS)
    for name in SIZES:
        if not (root/name/"run.json").exists():
            raise ValueError(f"Missing run for {name}")
        path = root/name
        row = json.loads((path/"run.json").read_text())
        cache = path/"samples.json"
        if cache.exists():
            saved = json.loads(cache.read_text())
            if saved["history"] == row["history"] and saved["snapshots"][-1]["step"] == row["steps"]:
                info["models"][name] = saved
                continue
        row["snapshots"] = []
        for file in sorted(path.glob("*.pt"), key=lambda p:int(p.stem)):
            step = int(file.stem)
            print(name, step, flush=True)
            model = load(file)
            samples = [sample(model, tok, p, count=72) for p in PROMPTS]
            snapshot = dict(step=step, samples=samples)
            row["snapshots"].append(snapshot)
            if step == row["steps"]:
                row["memory"] = memory(model, tok)
                row["attention"] = trace(model, tok, "Lily had a red ball. Tom had a blue ball. Lily had a")
                row["heat"] = [dict(t=t, **sample(model, tok, PROMPTS[0], count=64, temperature=t))
                               for t in (0, .4, .8, 1., 1.4, 2.)]
        if not row["snapshots"] or row["snapshots"][-1]["step"] != row["steps"]:
            raise ValueError(f"Missing final checkpoint for {name}")
        cache.write_text(json.dumps(row, ensure_ascii=False))
        info["models"][name] = row
    out.write_text(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("runs"))
    p.add_argument("--output", type=Path, default=Path("results.json"))
    a = p.parse_args()
    evaluate_folder(a.root, a.output)
