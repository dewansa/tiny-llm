"""Turn the raw experiment logs into a reproducible teaching report."""
import json
from pathlib import Path
from statistics import mean
from markdown_it import MarkdownIt

from build import load


def render(name, title):
    md = MarkdownIt("commonmark").enable("table")
    content = md.render(Path(name+".md").read_text(encoding="utf-8"))
    style = """
*{box-sizing:border-box}body{margin:auto;max-width:1030px;padding:4vw;background:#fcfbf7;color:#153137;font:18px/1.65 system-ui,sans-serif}
h1,h2,h3{font-family:Georgia,serif;line-height:1.12;font-weight:400;letter-spacing:-.025em}
h1{font-size:clamp(46px,6vw,80px);margin:0 0 .45em}h2{font-size:clamp(28px,4vw,42px);border-top:1px solid #a3b9b5;padding-top:.65em;margin-top:1.4em}
h3{font-size:27px;color:#126354;margin-top:1.5em}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:.92em;display:block;overflow:auto}
th,td{padding:.7em .9em;text-align:left;border-bottom:1px solid #cfdad6}th{background:#17383c;color:#fff;}tbody tr:nth-child(even){background:#e9f2ed}li{margin-bottom:.6em}
code{background:#dfebe6;color:#184639;padding:.1em .3em;overflow-wrap:anywhere;font-size:.9em}pre{background:#102c31;padding:1em;overflow:auto}
pre code{color:#dcffed;background:none;padding:0}a,strong{color:#0b6858}blockquote{padding:0 1em;border-left:3px solid #e9a655;margin-left:0;font:1.25em/1.5 Georgia}
@media print{body{font-size:11pt;background:white;padding:0}h2,h3{break-after:avoid}tr,pre{break-inside:avoid}h1{font-size:34pt}h2{font-size:22pt}}
"""
    Path(name+".html").write_text(f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title><style>{style}</style><body>{content}</body></html>', encoding="utf-8")


def table(header, rows):
    return "\n".join("|"+"|".join(map(str,r))+"|" for r in [header,["---"]*len(header),*rows])


def report():
    data = load("results.json")
    models = data["models"]
    bench = load("benchmark.json")["results"]
    pilot = data["screen"]["results"]
    replay = load("replay.json")
    ablation = load("ablation.json")
    for experiment in (replay,ablation):
        assert experiment["sha256"] == data["manifest"]["sha256"]
    def summary(n,m):
        h = m["history"][-1]
        return [n.title(),f'{m["parameters"]:,}',f'{h["val"]:.3f}',f'{m["test"]:.3f}',
                f'{h["seconds"]/60:.2f}',f'{h["tokens"]/h["seconds"]:,.0f}',
                f'{m["peak_bytes"]/1e9:.2f}',f'${h["seconds"]*1.34/3600:.3f}']
    def threshold(n,m):
        h=next(r for r in m["history"] if r["val"]<=2)
        return [n.title(), f'{h["tokens"]:,}', f'{h["seconds"]:.1f}']
    pairs=[]
    for i in range(0,12,2):
        x,y=pilot[i:i+2]
        pairs.append([x['peak'], x['heads'], 384//x['heads'], f'{x["val"]:.4f}',f'{y["val"]:.4f}',
                      f'{(x["val"]+y["val"])/2:.4f}'])
    changes=[abs(a["val"]-b["history"][-1]["val"]) for a,b in zip(pilot,replay["runs"])]
    ab_rows=[]
    for c,label in zip(["baseline","no_position","no_attention","no_mlp","no_residual","peek","repeat"],
                       ["Intact","No position vectors","No attention","No feed-forward","No residuals","Peek ahead","Repeat two batches"]):
        runs=[r for r in ablation["runs"] if r["case"]==c]
        def avg(k):return mean(r["history"][-1][k] for r in runs)
        ab_rows.append([label,f'{runs[0]["active_parameters"]:,}',f'{avg("train"):.4f}',
                        f'{avg("apparent"):.4f}',f'{avg("val"):.4f}'])
    timings=[[r["precision"],r["attention"],r["batch"],r["context"],r["accum"],f'{r["median"]:,}',
              f'{r["peak_bytes"]/1e9:.2f}'] for r in bench]
    memory=[]
    for n,m in models.items():
        for gap in (0,3,8):
            items=[r for r in m["memory"] if r["gap"]==gap]
            assert len(items)==32
            first=sum(r["correct"] for r in items if r["target"]==0)
            last=sum(r["correct"] for r in items if r["target"]==1)
            memory.append([n.title(),gap,f"{first}/16",f"{last}/16",f"{first+last}/32"])
    text=f"""# Which model wins?

**All three, depending on the question.** The small network processes the most tokens per second. The large one reaches a validation loss of 2 after the fewest observed tokens. The medium model reaches it in the least time. For a CPU classroom demonstration, start with Medium and keep Small ready for slower laptops.

{table(["Model","Parameters","Val","Test","Min","Tokens/s","GB","Est. GPU"],[summary(n,m) for n,m in models.items()])}

Lower loss means less surprise about the actual next token. Loss is cross-entropy in natural-log units per token. Each main run uses one seed, 73. The final test covers the same 442,368 tokens per model, separate from the 32,768 validation positions used for monitoring. No test result selected a setting. This compares three specific training recipes. It cannot establish a general scaling law.

### Time to a useful threshold

{table(["Model","Tokens at first validation loss ≤ 2","Seconds"],[threshold(n,m) for n,m in models.items()])}

We checked at discrete steps, so the exact crossing could have occurred earlier. The threshold is a teaching choice. Use the tokens and time views on slide 28 to pick a different one. The large model can make better use of each example while taking longer to process it.

### Cost and timing

The estimates use the observed $1.34 per serverless RTX 4090 hour and each run's elapsed interval through its last validation. This includes earlier evaluation and local snapshot writes. It excludes setup, tokenization, later transfers, benchmarking, pilots, ablations, shutdown and the final test. The service bills for more than the three intervals. See the release notes for the observed balance change. GB means peak allocated PyTorch memory in decimal gigabytes, including evaluation. It excludes unused cached memory and other processes.

## What did the pilots change?

Each row below combines two runs of the medium model on the same 3,145,728 tokens. Random seeds change the initial weights. Every run uses 192 updates with warmup and decay. All scores below come from the original screen.

{table(["Peak rate","Heads","Features/head","Seed 41","Seed 42","Mean loss"],pairs)}

The best observed pair was three heads and a peak rate of 0.001. At this rate switching from six heads to three improved the two-seed mean by only 0.017. We transferred the rate and kept 64 features per head across the main runs, so Medium has six heads. The winning rate was at the edge of the grid. A larger search or a longer schedule could change the outcome.

The initial screen retained endpoints. We replayed all twelve configurations for per-step training loss, gradient norm and rate plus intermediate validation curves. The data shards and vocabulary match by SHA-256. The largest absolute difference in final validation loss was {max(changes):.6f}. The replay adds measurement overhead. Keep it separate when comparing speeds.

## What breaks when we change one thing?

These 14 runs use two matched starts per intervention, 1,024 updates each, 16,777,216 token presentations and the medium architecture. All use the same order except the explicit repeat condition. The optimizer schedule scales to this shorter horizon. Each cell averages two runs. Training is the last pre-update batch. Apparent validation uses the training attention rule. Causal validation always hides the future.

{table(["Change","Active weights","Train","Apparent val","Causal val"],ab_rows)}

**The easiest way to get an extraordinary score was to cheat.** With the causal mask removed, nearly every answer is an adjacent input. The held-out stories are new but the answers are still visible. We restore the mask on those same examples to expose the discrepancy. A future-token perturbation test catches this before any optimization.

**Memorization looks like success from inside the training loop.** Repeating two batches exposes the model to only 32,768 positions. Training loss approaches zero while unseen loss rises above the roughly 8.32 loss of a uniform guess. The model has become confident in predictions that fail elsewhere.

**Shortcuts mattered most in this recipe.** Removing both residual additions left loss near 6.02. Without attention, a position can use only its own token and its index. Without learned position vectors, causal connectivity can still reveal order indirectly. Bypassing layers changes the number of active parameters and computation. We did not retune each altered model. These results describe interventions under a fixed recipe.

## What made training faster?

{table(["Precision","Attention","Rows","Length","Passes","Tokens/s","GB"],timings)}

Each recipe uses a fixed 16,384 synthetic token positions per optimizer update. Five timed windows of five updates follow four warmups. We synchronize the GPU at timing boundaries and report the median. The baseline disables TF32. The benchmark always allocates a 512-entry position table to let all lengths use the same architecture. Reported memory includes optimizer state and gradients.

- BF16 with standard math attention reached {bench[1]['median']/bench[0]['median']:.2f}× the FP32 throughput. FlashAttention brought the combined gain to {bench[2]['median']/bench[0]['median']:.2f}×. This measures speed on one configuration. It does not establish numerical equivalence after long training.
- Smaller groups reduce activation memory. Sixteen passes of four rows carry much more launch overhead than a single pass of 64. Gradients are averaged before stepping.
- Doubling length quadruples one sequence's square attention grid. At fixed total tokens the number of rows halves. FlashAttention avoids materializing that entire grid. Other parts of the model also take time.

## Does the model track the owner?

{table(["Model","Extra sentences","Earlier owner","Later owner","Total"],memory)}

Each length uses four name pairs, two color pairs, both color assignments and both queried owners. A forced choice ranks the two color tokens only. Each filler sentence repeats “They went to play in the park.” Always choosing the recent owner's color earns 16/32. The prompts are correlated and artificial. These counts cannot establish general reasoning ability or a context-length limit.

### Listen before scoring

> Ben put an ice cube in the sun. After a while, the ice…

Small continues with “cube grew bigger and bigger.” Medium starts with “cube started to melt.” Both can produce fluent language. Ask students to notice where characters appear without an introduction. Five story starters, six temperatures per final model and raw attention rows live in the offline playground. Samples use CPU inference from half-precision snapshots loaded into FP32. The saved test losses were measured on the GPU before snapshot conversion.

## Experimental record

The first three original TinyStories train shards were pinned at revision `{data['manifest']['revision']}`. We strip document markers, trim edges, remove exact duplicate text and shuffle with seed 123. Related stories and encoding artifacts can remain. We reserved 2,000 stories each for validation and test. The remaining 1,408,913 stories contain 321,709,276 tokens. Byte-level BPE learned 4,096 IDs on the first 12,000 training stories. Each document ends with ID zero.

All main models use learned token and position vectors, tied output weights, pre-normalization, 4× GELU feed-forward layers, causal attention and no dropout. We use AdamW with β values 0.9 and 0.95, matrix weight decay 0.1, clipping at norm 1, a 200-step linear warmup and cosine decay to 0.0001. Each of 16,384 updates reads 64 contiguous windows of 256 inputs in the same order. A window can cross a story boundary.

The accompanying CSVs preserve sampled main metrics, the 12 original screen results, 2,304 replay updates, 14,336 ablation updates, 35 benchmark windows and 288 color probes. The CPU study is a separate fallback with a different vocabulary and data split. Its losses are not directly comparable. The 16 GPU snapshots are for inference. No optimizer states or every-step main histories are claimed.
"""
    Path("Report.md").write_text(text, encoding="utf-8")
    render("Report","One word ahead • Experiments")
    render("Guide","One word ahead • Instructor guide")


if __name__ == "__main__":
    report()
