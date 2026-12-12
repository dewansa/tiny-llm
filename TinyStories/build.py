"""Embed measured results so the slides and lab work with no network."""
import argparse
import csv
import json
from pathlib import Path

import torch

from model import Config, GPT


def read(p):
    return Path(p).read_text(encoding="utf-8")


def load(p):
    return json.loads(read(p))


def trace():
    # Reproduce the exact pair of "saw" vectors from the notebook.
    torch.manual_seed(11)
    m = GPT(Config(8, 4, 1, 8, 2))
    x = torch.tensor([[0, 2, 3, 4], [1, 2, 3, 5]])
    z = m.token(x) + m.position(torch.arange(4))
    b = m.blocks[0]
    after = z + b.attention(b.norm1(z))
    return [z[:,1].tolist(), after[:,1].tolist()]


def embed(template, dest, data):
    safe = json.dumps(data, ensure_ascii=True, separators=(",",":"), allow_nan=False)
    safe = safe.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    Path(dest).write_text(read(template).replace("__RESULTS__", safe), encoding="utf-8")


def export(path, rows):
    rows = list(rows)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def save_tables(d, pilots, ablations, root=Path("measurements")):
    root.mkdir(exist_ok=True)
    export(root/"training.csv", (dict(model=n, **r) for n,m in d["models"].items() for r in m["history"]))
    export(root/"tests.csv", (dict(model=n, parameters=m["parameters"], test_loss=m["test"],
                                   peak_bytes=m["peak_bytes"], **m["config"]) for n,m in d["models"].items()))
    export(root/"pilot_original.csv", d["screen"]["results"])
    export(root/"benchmark.csv", (dict(**{k:v for k,v in r.items() if k!="speeds"}, repetition=i,
                                       tokens_per_second=speed)
                                  for r in d["bench"]["results"] for i,speed in enumerate(r["speeds"],1)))
    export(root/"memory.csv", (dict(model=n, **r) for n,m in d["models"].items() for r in m["memory"]))
    export(root/"pilot_replay.csv", (dict(pilot=i, peak=r["peak"], heads=r["config"]["heads"],
                                          seed=r["seed"], **dict(zip(pilots["columns"],row)))
                                    for i,r in enumerate(pilots["runs"]) for row in r["per_step"]))
    export(root/"pilot_replay_validation.csv", (dict(pilot=i, **row)
                                               for i,r in enumerate(pilots["runs"]) for row in r["history"]))
    export(root/"ablation.csv", (dict(case=r["case"],seed=r["seed"], **row)
                                  for r in ablations["runs"] for row in r["history"]))
    export(root/"ablation_steps.csv", (dict(case=r["case"],seed=r["seed"],step=i,
                                           **dict(zip(ablations["columns"],row)))
                                      for r in ablations["runs"] for i,row in enumerate(r["trace"],1)))


def make(data, pilots, ablations):
    embed("playground.template.html", "Playground.html", data)
    data.update(bench=load("benchmark.json"), trace=trace(),
                pilots=[{k:v for k,v in r.items() if k!="per_step"} for r in pilots["runs"]],
                ablations=[{k:v for k,v in r.items() if k!="trace"} for r in ablations["runs"]])
    embed("lesson.template.html", "Lesson.html", data)
    save_tables(data, pilots, ablations)


if __name__ == "__main__":
    make(load("results.json"),load("replay.json"),load("ablation.json"))
