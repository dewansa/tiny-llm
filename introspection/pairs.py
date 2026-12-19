"""Counterfactual diagnostic. Never used to choose the model's response."""

import sys
from itertools import combinations

import numpy as np
import pandas as pd

from analyze import boot, metrics, relays, scored, summarize


def pairs(d):
    records = []
    for key, g in d.groupby(["mode", "j", "t", "m", "kind"]):
        assert len(g) == 4 and g.digest.nunique() == 1
        z = np.stack(g.z)
        y = g.y.to_numpy()
        ix = [(i, j) for i, j in combinations(range(4), 2) if y[i] != y[j]]
        delta = np.array(
            [z[i, y[i]] - z[i, y[j]] - z[j, y[i]] + z[j, y[j]] for i, j in ix]
        )
        records.append(
            [*key, (np.sign(delta).mean() + 1) / 2, delta.mean(), (delta == 0).mean()]
        )
    x = pd.DataFrame(
        records, columns=["mode", "j", "t", "m", "kind", "win", "delta", "ties"]
    )
    return summarize(x, ["mode", "kind"], ["win", "delta", "ties"])


def scale_summary():
    d = scored("scale", 12288)
    u = scored("scale_relay")
    b = pd.concat([d, u], ignore_index=True)
    y = relays(b, partial=True)
    s = summarize(y, ["arm"], metrics)
    s.to_csv("estimates/scale.csv", index=False)
    print(s[s.metric == "hit"].round(4).to_string(index=False))
    summarize(y, ["arm", "t"], metrics).to_csv(
        "estimates/scale_formats.csv", index=False
    )
    x = y.groupby(["j", "arm"]).hit.mean().unstack()
    x.to_csv("estimates/scale_blocks.csv")
    print(
        "direct - lookup",
        boot(x.direct - x.lookup),
        "own - lookup",
        boot(x.own - x.lookup),
    )
    z = scored("scale_sweep")
    z.groupby(["layer", "alpha"])[["hit", "margin"]].mean().to_csv(
        "estimates/scale_sweep.csv"
    )


if __name__ == "__main__":
    for section in sys.argv[1:]:
        if section == "scale":
            scale_summary()
        d = scored(section)
        s = pairs(
            d[
                d["mode"].isin(
                    ["direct", "lookup", "binary", "free", "dev_read", "dev_late"]
                )
            ]
        )
        print(s[s.metric == "win"].round(4).to_string(index=False))
        s.to_csv("estimates/pairs_" + section + ".csv", index=False)
