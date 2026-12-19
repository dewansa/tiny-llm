"""Prospective larger-model extension, separate direct-task calibration."""

import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

from confirm import quadruplet, study
from develop import D, L, make
from engine import Run, read
from pilot import top

BIG = "Qwen/Qwen3-32B"
BIGREV = "9216db5781bf21249d130ec9da846c4624c16137"


def select(d, by):
    stats = defaultdict(lambda: [0, 0.0])
    for x in d:
        z = x["z"]
        y = x["y"]
        key = by(x)
        stats[key][0] += int(z.index(max(z)) == y)
        stats[key][1] += z[y] - (sum(z) - z[y]) / 3
    return sorted(stats, key=lambda k: (-stats[k][0], -stats[k][1], k))


def calibration(r, words, layers, alphas, base, name, bs):
    r.extract(words, layers)

    def generate():
        for j in range(2):
            items = r.vocab[base + 4 * j : base + 4 * j + 4]
            p = make(r, items, D, "direct")
            for l in layers:
                for a in alphas:
                    for w in words:
                        yield from quadruplet(
                            p,
                            j,
                            w,
                            0,
                            D,
                            L,
                            0,
                            "dev_direct",
                            kind=f"{w}-{l}-{a}",
                            alpha=a,
                            layer=l,
                        )

    r.score(generate(), name, bs=bs)
    return read(name)


def large(r, bs):
    assert (
        hashlib.sha256(json.dumps(r.vocab).encode()).hexdigest()
        == json.loads(Path("validation.json").read_text())["vocab_hash"]
    )
    sweep = calibration(
        r,
        top("devpool", 48) + r.vocab[8300:8332],
        [1, 3, 6, 10],
        [3, 6],
        8400,
        "scale_sweep",
        bs,
    )
    l, a = select(sweep, lambda x: (x["layer"], x["alpha"]))[0]
    print("layer and strength", l, a)
    bank = calibration(r, r.vocab[9600:10368], [l], [a], 8420, "scale_bank", bs)
    words = select(bank, lambda x: x["word"])[:96]

    def evalrows(stage):
        if stage == "relays":
            own = {
                x["id"].replace("direct", "relay"): L[x["z"].index(max(x["z"]))]
                for x in read("scale")
                if x["mode"] == "direct"
            }
        for b in study(r, words, "main"):
            if stage == "first" and b["mode"] == "relay" and b["cue"] != "?":
                continue
            if stage == "relays":
                if b["mode"] != "relay" or b["cue"] == "?":
                    continue
                key = b["id"].replace("." + b["cue"] + ".", "..")
                if b["cue"] not in (L[b["i"]], own[key]):
                    continue
            b["layer"] = l
            b["alpha"] = a
            yield b

    r.score(evalrows("first"), "scale", bs=bs)
    r.score(evalrows("relays"), "scale_relay", bs=bs)


if __name__ == "__main__":
    large(Run(BIG, BIGREV), int(sys.argv[1]))
