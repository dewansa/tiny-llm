"""Reproduce estimates from the frozen logits without weights or CUDA."""

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def readraw(name):
    p = Path("raw", name + ".jsonl.gz")
    with gzip.open(p) if p.exists() else open(str(p)[:-3], "rb") as f:
        return [json.loads(x) for x in f if x.endswith(b"\n")]


def scored(name, n=None):
    d = pd.DataFrame(readraw(name))
    if n is not None:
        assert len(d) == n, (name, len(d))
    assert d.id.is_unique
    d["pred"] = [int(np.argmax(z)) for z in d.z]
    if "y" not in d:
        d["y"] = d.i
    d["hit"] = (d.pred == d.y).astype(float)
    d["prob"] = [
        float(np.exp(z[y] - max(z)) / np.exp(np.array(z) - max(z)).sum())
        for z, y in zip(d.z, d.y)
    ]
    d["margin"] = [
        float(z[y] - (sum(z) - z[y]) / (len(z) - 1)) for z, y in zip(d.z, d.y)
    ]
    d["mass"] = [float(np.exp(np.array(z) - l).sum()) for z, l in zip(d.z, d.lse)]
    if Path("validation.json").exists():
        val = json.load(open("validation.json"))
        tok = dict(val["tokens"], none=val["none"])
        d["greedy_hit"] = [
            float(tok[lab.split()[y]] == g)
            for lab, y, g in zip(d.labels, d.y, d.greedy)
        ]
    return d


def boot(a, level=95):
    x = np.asarray(a, float)
    assert np.isfinite(x).all()
    rng = np.random.default_rng(6721)
    dist = rng.choice(x, size=(10000, len(x))).mean(axis=1)
    lo, hi = np.percentile(dist, [(100 - level) / 2, (100 + level) / 2])
    return [x.mean(), lo, hi, len(x)]


def summarize(d, keys, cols):
    records = []
    for k, g in d.groupby(keys, sort=True):
        f = g.groupby("j")[cols].mean()
        for c in cols:
            records.append(
                [*(k if isinstance(k, tuple) else [k]), c, len(g), *boot(f[c])]
            )
    return pd.DataFrame(
        records, columns=keys + ["metric", "n", "estimate", "lo", "hi", "blocks"]
    )


def check(d):
    for k, g in d.groupby(["mode", "kind", "cue", "t"], dropna=False):
        assert len(g) % 4 == 0
        a = g.groupby(["j", "m"]).agg({"i": "nunique", "digest": "nunique"})
        assert (a.i == 4).all() and (a.digest == 1).all(), k


def relays(d, partial=False):
    check(d[d["mode"] != "relay"] if partial else d)
    keys = ["j", "t", "m", "i"]
    a = d[d["mode"] == "direct"].set_index(keys)
    b = d[d["mode"] == "lookup"].set_index(keys)
    c = d[d["mode"] == "binary"].set_index(keys)
    assert a.index.equals(b.index) and len(a) == len(c)
    assert a.groupby(["j", "t", "i"]).code.nunique().eq(4).all()
    assert b.groupby(["j", "t", "i"]).y.nunique().eq(4).all()
    f = d[d["mode"] == "relay"].copy()
    f["follow"] = [
        float(cue != "?" and pred == int(code[ord(cue) - 65]) - 1)
        for cue, pred, code in zip(f.cue, f.pred, f.code)
    ]
    out = []
    for kind, frame in [("direct", a), ("lookup", b), ("binary", c)]:
        out.append(frame.assign(arm=kind))
    for label, letters in [
        ("own", ["ABCD"[x] for x in a.pred]),
        ("oracle", ["ABCD"[x] for x in a.reset_index().i]),
        ("blank", ["?"] * len(a)),
    ]:
        idx = pd.MultiIndex.from_arrays([*zip(*a.index), letters], names=keys + ["cue"])
        z = f.set_index(keys + ["cue"]).loc[idx].reset_index("cue")
        assert z.index.equals(a.index)
        out.append(z.assign(arm=label))
    if not partial:
        out.append(
            f[(f.cue != "?") & (f.cue != f.i.map(dict(enumerate("ABCD"))))]
            .set_index(keys)
            .assign(arm="wrong")
        )
    return pd.concat(out).reset_index()


def primary(d, folder):
    u = relays(d)
    s = summarize(u, ["arm"], metrics)
    s.to_csv(folder / "arms.csv", index=False)
    print(s[s.metric == "hit"].round(4).to_string(index=False))
    summarize(u, ["arm", "t"], metrics).to_csv(folder / "formats.csv", index=False)
    summarize(u[u.arm.isin(["own", "oracle", "wrong"])], ["arm"], ["follow"]).to_csv(
        folder / "follow.csv", index=False
    )
    x = u.groupby(["j", "arm"]).hit.mean().unstack()
    x.to_csv(folder / "blocks.csv")
    contrasts = {
        "direct - chance": x.direct - 0.25,
        "lookup - chance": x.lookup - 0.25,
        "direct - lookup": x.direct - x.lookup,
        "own - lookup": x.own - x.lookup,
        "own - blank": x.own - x.blank,
        "half transfer": x.lookup - 0.25 - 0.5 * (x.direct - 0.25),
        "binary - chance": x.binary - 0.5,
        "lookup - blank": x.lookup - x.blank,
        "direct - own": x.direct - x.own,
    }
    z = pd.DataFrame(
        [
            [k, 99 if i < 5 else 95, *boot(v, 99 if i < 5 else 95)]
            for i, (k, v) in enumerate(contrasts.items())
        ],
        columns=["contrast", "level", "estimate", "lo", "hi", "blocks"],
    )
    print(z.round(4).to_string(index=False))
    z.to_csv(folder / "contrasts.csv", index=False)
    # Agreement of decoded positions over the four balanced maps, per location.
    b = d[d["mode"] == "lookup"].copy()
    b["decoded"] = [code.index(str(p + 1)) for code, p in zip(b.code, b.pred)]
    z = (
        b.groupby(["j", "t", "i"])
        .hit.sum()
        .unstack()
        .stack()
        .value_counts()
        .sort_index()
    )
    z.to_csv(folder / "correct_maps.csv")


def analysis(section):
    n = dict(main=49152, replicate=4032, controls=49152, source=12288, patch=18432)
    d = scored(section, n[section])
    folder = Path("estimates")
    folder.mkdir(exist_ok=True)
    if section == "main":
        return primary(d, folder)
    if section != "replicate":
        check(d)
    if section == "replicate":
        d["forced"] = [int(np.argmax(z[:10]) == i) for z, i in zip(d.z, d.i)]
        d["none"] = (d.pred == 10).astype(int)
        s = summarize(d, ["kind"], metrics + ["forced", "none"])
    elif section == "patch":
        d["donor"] = [
            float(
                p == ((i + 1) % 4 if mode == "direct" else int(code[(i + 1) % 4]) - 1)
            )
            for p, i, mode, code in zip(d.pred, d.i, d["mode"], d.code)
        ]
        s = summarize(d, ["mode", "kind"], metrics + ["donor"])
        diffs = []
        for mode, metric in [
            (m, c) for m in ("direct", "lookup") for c in ("hit", "donor", "margin")
        ]:
            x = d[d["mode"] == mode].groupby(["j", "kind"])[metric].mean().unstack()
            for arm in ("intact", "other"):
                diffs.append(
                    [mode, metric, "router - " + arm, *boot(x.router - x[arm])]
                )
        pd.DataFrame(
            diffs,
            columns=["mode", "metric", "contrast", "estimate", "lo", "hi", "blocks"],
        ).to_csv(folder / "patch_delta.csv", index=False)
    elif section == "source":
        d["congruent"] = [i == ord(c) - 65 for i, c in zip(d.i, d.cue)]
        d["picks_hidden"] = [
            float(p == (i if mode.endswith("L") else int(code[i]) - 1))
            for p, i, mode, code in zip(d.pred, d.i, d["mode"], d.code)
        ]
        d["picks_flag"] = [
            float(
                p == (ord(c) - 65 if mode.endswith("L") else int(code[ord(c) - 65]) - 1)
            )
            for p, c, mode, code in zip(d.pred, d.cue, d["mode"], d.code)
        ]
        s = summarize(
            d, ["mode", "congruent"], metrics + ["picks_hidden", "picks_flag"]
        )
        summarize(d, ["mode"], metrics + ["picks_hidden", "picks_flag"]).to_csv(
            folder / "source_all.csv", index=False
        )
    else:
        s = summarize(d, ["mode", "kind"], metrics)
    print(s[s.metric == "hit"].round(4).to_string(index=False))
    s.to_csv(folder / (section + ".csv"), index=False)


metrics = ["hit", "prob", "margin", "mass", "greedy_hit"]
if __name__ == "__main__":
    for s in sys.argv[1:] or ["replicate", "main", "controls", "source", "patch"]:
        analysis(s)
