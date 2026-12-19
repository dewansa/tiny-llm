from analyze import boot, metrics, scored, summarize

d = scored("competition", 24576)
d["p_prev"] = (d.pred == d.previous).astype(float)
d["p_flag"] = (d.pred == d.flag).astype(float)
assert (
    d[d.arm != "oracle"]
    .groupby(["j", "m", "mode", "cue", "arm"])
    .digest.nunique()
    .eq(1)
    .all()
)
for group, frame in [("all", d), ("disagree", d[d.previous != d.flag])]:
    s = summarize(frame, ["arm", "mode"], metrics + ["p_prev", "p_flag"])
    s.to_csv(f"estimates/competition_{group}.csv", index=False)
    print(s[s.metric.isin(["p_prev", "p_flag"])].round(4).to_string(index=False))
a = scored("local")
a = a[(a.kind == "full") & (a["mode"] == "single") & (a.m < 2)]
for arm in ["oracle", "shuffle", "salient"]:
    b = d[(d.arm == arm) & (d["mode"] == "previous")].groupby("j").hit.mean()
    print(
        arm,
        "flag present minus absent",
        boot(b - a[a.arm == arm].groupby("j").hit.mean()),
    )
