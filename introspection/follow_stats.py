import sys

import pandas as pd

from analyze import boot, metrics, scored, summarize


def reversal():
    d = scored("reversal", 12288)
    assert (
        d[d.kind != "star"]
        .groupby(["kind", "mode", "j", "m", "inv"])
        .digest.nunique()
        .eq(1)
        .all()
    )
    d["site"] = (d.pred == d.target).astype(float)
    d["signed"] = [z[t] - z[1 - t] for z, t in zip(d.z, d.target)]
    s = summarize(d, ["kind", "mode", "inv"], metrics + ["site", "signed"])
    s.to_csv("estimates/reversal.csv", index=False)
    z = summarize(d, ["kind", "mode"], metrics + ["site", "signed"])
    z.to_csv("estimates/balanced.csv", index=False)
    print(s[s.metric == "hit"].round(3).to_string(index=False))
    print(z[z.metric == "hit"].round(3).to_string(index=False))


def donors():
    d = scored("donors", 64512)
    assert (
        d[d.stim != "star"]
        .groupby(["stim", "mode", "t", "j"])
        .digest.nunique()
        .eq(1)
        .all()
    )
    # Match donor scores on the intact rows to the same donor as each patch.
    rows = []
    for offset in (1, 2, 3):
        x = d[d.offset.isin([0, offset])].copy()
        dx = [
            (i + offset) % 4 if m == "direct" else int(c[(i + offset) % 4]) - 1
            for i, m, c in zip(x.i, x["mode"], x.code)
        ]
        x["vote"] = (x.pred == dx).astype(float)
        x["donor_margin"] = [z[t] - (sum(z) - z[t]) / 3 for z, t in zip(x.z, dx)]
        x["offset"] = offset
        rows.append(x)
    f = pd.concat(rows, ignore_index=True)
    s = summarize(f, ["stim", "mode", "cond"], metrics + ["vote", "donor_margin"])
    s.to_csv("estimates/donors.csv", index=False)
    diffs = []
    for (stim, mode), g in f.groupby(["stim", "mode"]):
        for c in ("hit", "vote", "margin", "donor_margin"):
            a = g.groupby(["j", "cond"])[c].mean().unstack()
            for ref in ("intact", "other"):
                diffs.append(
                    [stim, mode, c, "router - " + ref, *boot(a.router - a[ref])]
                )
    u = pd.DataFrame(
        diffs,
        columns=[
            "stim",
            "mode",
            "metric",
            "contrast",
            "estimate",
            "lo",
            "hi",
            "blocks",
        ],
    )
    u.to_csv("estimates/donors_delta.csv", index=False)
    print(
        u[(u.contrast == "router - other") & u.metric.isin(["vote", "donor_margin"])]
        .round(3)
        .to_string(index=False)
    )


def cache():
    new = scored("new", 6144)
    d = scored("cache", 38912)
    assert (
        d[d.arm != "oracle"]
        .groupby(["arm", "mode", "m", "j"])
        .digest.nunique()
        .eq(1)
        .all()
    )
    assert d[d.kind == "sham"].groupby(["j", "m"]).pred.nunique().eq(1).all()
    d["donor_hit"] = (d.pred == d.donor).astype(float)
    s = summarize(d, ["arm", "mode", "kind"], metrics + ["donor_hit"])
    s.to_csv("estimates/cache.csv", index=False)
    a = summarize(new, ["mode"], metrics)
    a.to_csv("estimates/new.csv", index=False)
    print(a[a.metric == "hit"].round(4).to_string(index=False))
    print(s[s.metric == "hit"].round(4).to_string(index=False))
    f = (
        d[(d.arm == "ask") & (d["mode"] == "lookup")]
        .groupby(["j", "kind"])
        .hit.mean()
        .unstack()
    )
    g = new.groupby(["j", "mode"]).hit.mean().unstack()
    donor = (
        d[(d.arm == "ask") & (d["mode"] == "lookup")]
        .groupby(["j", "kind"])
        .donor_hit.mean()
        .unstack()
    )
    exp = (
        d[(d["mode"] == "lookup") & (d.kind == "full")]
        .groupby(["j", "arm"])
        .hit.mean()
        .unstack()
    )
    pd.concat([f, g], axis=1).to_csv("estimates/cut_blocks.csv")
    contrasts = {
        "turn - lookup": g.turn - g.lookup,
        "full - chance": f.full - 0.25,
        "window - chance": f.window - 0.25,
        "readout - chance": f.readout - 0.25,
        "full - minus": f.full - f.minus,
        "full - neutral": exp.ask - exp.neutral,
        "swap - full (donor choice)": donor.swap - donor.full,
        "swap - full": f.swap - f.full,
        "early - chance": f.early - 0.25,
        "reply - chance": f.reply - 0.25,
    }
    z = pd.DataFrame(
        [
            [k, 99 if i < 5 else 95, *boot(v, 99 if i < 5 else 95)]
            for i, (k, v) in enumerate(contrasts.items())
        ],
        columns=["contrast", "level", "estimate", "lo", "hi", "blocks"],
    )
    print(z.round(4).to_string(index=False))
    z.to_csv("estimates/cache_contrasts.csv", index=False)


if __name__ == "__main__":
    for s in sys.argv[1:] or ["reversal", "donors", "cache"]:
        {"reversal": reversal, "donors": donors, "cache": cache}[s]()
