import numpy as np
import pandas as pd

from analyze import boot, metrics, scored, summarize

d = scored("local", 83968)
assert (
    d[d.arm != "oracle"]
    .groupby(["arm", "mode", "kind", "j", "m"])
    .digest.nunique()
    .eq(1)
    .all()
)
s = summarize(d, ["arm", "mode", "kind"], metrics)
s.to_csv("estimates/local.csv", index=False)
print(
    s[(s.metric == "hit") & ((s.kind == "full") | (s.arm == "canonical"))]
    .round(4)
    .to_string(index=False)
)
# On the same table, compare the requested column with its unrequested counterpart.
pair = d[d["mode"].isin(["red", "blue"])].copy()
key = ["arm", "j", "i", "m"]
a = pair[pair["mode"] == "red"].set_index(key)
b = pair[pair["mode"] == "blue"].set_index(key)
assert a.index.equals(b.index) and (a.y != b.y).all()
pair["wrong"] = [
    int(code[("ABCD".index(letters[i]) + int(mode == "red")) % 4]) - 1
    for code, letters, i, mode in zip(pair.code, pair.letters, pair.i, pair["mode"])
]
pair["competitor"] = (pair.pred == pair.wrong).astype(float)
pair["gap"] = pair.hit - pair.competitor
summarize(pair, ["arm"], ["hit", "competitor", "gap", "mass"]).to_csv(
    "estimates/tables.csv", index=False
)
x = (
    d[(d.kind == "full") & (d["mode"] == "standard")]
    .groupby(["j", "arm"])
    .hit.mean()
    .unstack()
)
orig = scored("cache")
x["original"] = (
    orig[(orig["mode"] == "lookup") & (orig.arm == "ask") & (orig.kind == "full")]
    .groupby("j")
    .hit.mean()
)
print("canonical exact match", np.allclose(x.original, x.canonical))
assert np.allclose(x.original, x.canonical)
print("shuffled less salient", boot(x.shuffle - x.salient))
contrasts = []
for arm in ["shuffle", "canonical"]:
    x = (
        d[(d.arm == arm) & (d["mode"] == "standard")]
        .groupby(["j", "kind"])
        .hit.mean()
        .unstack()
    )
    for k in ["one", "one_after", "sites", "both", "neither", "no_sites", "no_after"]:
        contrasts.append([arm, k, *boot(x.full - x[k])])
pd.DataFrame(
    contrasts, columns=["arm", "full_minus", "estimate", "lo", "hi", "blocks"]
).to_csv("estimates/components.csv", index=False)
grouped = {}
for arm in ("shuffle", "oracle", "noise", "plain", "salient"):
    q = pair[pair.arm == arm]
    w = q.groupby("j").gap.mean()
    grouped[arm] = w
for other in ("salient", "noise", "plain"):
    print("column gap vs", other, boot(grouped["shuffle"] - grouped[other]))
pd.DataFrame(grouped).to_csv("estimates/table_blocks.csv")
