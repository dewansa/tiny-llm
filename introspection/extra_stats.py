"""Post-hoc larger-checkpoint diagnostics."""

from analyze import metrics, scored, summarize

d = scored("scale_extra", 3840)
x = summarize(d, ["mode"], metrics)
x.to_csv("estimates/scale_extra.csv", index=False)
print(x[x.metric == "hit"].round(4).to_string(index=False))
d = scored("scale_flip", 6144)
for k in [["kind", "mode"], ["kind", "mode", "inv"]]:
    z = summarize(d, k, metrics)
    z.to_csv("estimates/scale_flip" + str(len(k)) + ".csv", index=False)
    print(z[z.metric == "hit"].round(4).to_string(index=False))
