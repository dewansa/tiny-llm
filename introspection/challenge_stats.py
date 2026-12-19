import pandas as pd

from analyze import metrics, scored, summarize

d = scored("challenge", 30720)
dr = scored("main")
a = dr[(dr["mode"] == "direct") & (dr.t == 0)].set_index(["j", "m", "i"])
b = d[d["mode"] == "turn"].set_index(["j", "m", "i"])


def gather(src):
    letters = [*src]
    x = b.reset_index().set_index(["j", "m", "i", "cue"])
    return x.loc[
        pd.MultiIndex.from_arrays([*zip(*a.index), letters], names=x.index.names)
    ].reset_index("cue")


own = gather("ABCD"[x] for x in a.pred)
oracle = gather("ABCD"[x] for x in a.reset_index().i)
f = pd.concat(
    [
        own.assign(arm="own"),
        oracle.assign(arm="oracle"),
        b[b.cue == "?"].assign(arm="question"),
        b[b.cue == "..."].assign(arm="dots"),
    ]
).reset_index()
s = summarize(f, ["arm"], metrics)
s.to_csv("estimates/turn.csv", index=False)
print(s[s.metric == "hit"])
h = d[d["mode"] != "turn"].copy()
h["conflict"] = [int(c[i]) - 1 != i for i, c in zip(h.i, h.code)]
h["local"] = (h.pred == h.i).astype(float)
h["mapped"] = [float(int(c[i]) - 1 == p) for i, c, p in zip(h.i, h.code, h.pred)]
s = summarize(h, ["kind", "mode"], metrics + ["local", "mapped"])
print(s[s.metric == "hit"])
s.to_csv("estimates/alphabet.csv", index=False)
u = summarize(h[h.conflict], ["kind", "mode"], ["local", "mapped"])
print(u)
u.to_csv("estimates/conflict.csv", index=False)
