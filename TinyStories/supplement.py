"""Build optional follow-up slides and tidy tables. Keep the first evaluation intact."""
import hashlib
import json
import shutil
from pathlib import Path

import torch
from tokenizers import Tokenizer

from build import load, export, embed, make
from evaluate import SIZES, memory
from generate import load as read_model


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def supplement():
    torch.set_num_threads(2)
    root = Path("extended")
    folder = Path("measurements")
    variants = load("variants.json")
    assert variants["hashes"] == load("runs/manifest.json")["sha256"]
    tok = Tokenizer.from_file("runs/tokenizer.json")
    shutil.copy("runs/tokenizer.json", root/"tokenizer.json")
    extra = {}
    fine = []
    inventory = []
    for name in SIZES:
        path = root/name
        history = load(path/"history.json")
        assert history["history"][-1]["total_tokens"] == 2**30
        assert len(load(path/"trace.json")) == 49152
        assert history["name"] == name
        weights = path/"65536.pt"
        model = read_model(weights)
        inventory.append(f"{digest(weights)}  {weights.as_posix()}")
        history["memory"] = memory(model,tok)
        fine.extend([dict(name=name,update=i,loss=loss,gradient_norm=grad)
                     for i,(loss,grad) in enumerate(load(path/"trace.json"), 1)])
        extra[name] = history
    (folder/"extended.sha256").write_text("\n".join(inventory)+"\n")
    export(folder/"extended_steps.csv",fine)
    export(folder/"extended_eval.csv", (dict(model=k, **{p:v for p,v in row.items() if p!="samples"})
        for k,run in extra.items() for row in run["history"]))
    export(folder/"extended_memory.csv", (dict(model=k, **row)
        for k,run in extra.items() for row in run["memory"]))
    export(folder/"variants.csv", (dict(variant=r["name"],seed=r["seed"],parameters=r["parameters"],**row)
        for r in variants["runs"] for row in r["history"]))
    data=load("results.json")
    data.update(extra=extra, variants=variants)
    make(data,load("replay.json"),load("ablation.json"))


if __name__=="__main__":
    supplement()
