"""Generate the second experimental report and its instructor notes."""
import csv
from statistics import mean
from pathlib import Path

from build import load
from report import table, render


def followup():
    models = load("results.json")["models"]
    variants = load("variants.json")["runs"]
    base = []
    stops = []
    gaps = []
    for name, original in models.items():
        run = load(f"extended/{name}/history.json")
        h = run["history"]
        base.append([name.title(), f'{original["test"]:.4f}', f'{run["test"]:.4f}',
                     f'{original["test"]-run["test"]:.4f}', f'{h[-1]["seconds"]/60:.1f}'])
        quarter = [r for r in h if r['extra_step'] % 16384 == 0]
        stops.append([name.title()] + [f'{r["validation"]:.4f}' for r in quarter])
        gaps.append([name.title()] + [f'{r["gap"]:+.4f}' for r in quarter])
    scores=[]
    for label, key in zip(["Original","Rotary","RMSNorm","SwiGLU","Combined"],
                          ["baseline","rope","rms","swiglu","combined"]):
        rows=[v for v in variants if v["name"]==key]
        losses=[v["history"][-1]["val"] for v in rows]
        scores.append([label,f'{rows[0]["parameters"]:,}',*(f"{v:.4f}" for v in losses),
                       f'{mean(losses):.4f}', f'{mean(v["history"][-1]["seconds"] for v in rows):.1f}'])
    probes = [[name.title()] for name in models]
    for filename in ["memory.csv", "extended_memory.csv"]:
        with open(Path("measurements") / filename, newline="") as source:
            records = list(csv.DictReader(source))
        for name, counts in zip(models, probes):
            answers = [int(r["correct"]) for r in records if r["model"] == name]
            assert len(answers) == 96
            counts.append(str(sum(answers)))
    head=["Model","268M","537M","805M","1,074M"]
    text=f"""# TinyStories follow-up

**Can a smaller model catch up by reading four times as much?** Have students vote before you reveal slide 46. All three models improved. Small at 1.07 billion token positions still trailed Medium at 268 million. Medium also fell short of the original Large. Try a second vote on remembering who owned which ball. The ranking changes.

Loss measures how surprised the model was by the actual next token, averaged over many predictions. Lower is better. Compare scores within a table. The short architecture trials use validation stories, while the three longer runs use a separate test sample. All timings below are from an RTX 4090 and include periodic evaluation.

## Which architecture should we teach?

Use the original model to explain the mechanics, then show slides 42–44. Each recipe processed the same first 33,554,432 tokens in 2,048 updates. These tests use the six-block, 384-feature model, two matched seeds, 64 rows of 256 tokens and a peak rate of 0.001. We kept the corpus, tokenizer, token order and validation window fixed.

{table(["Variant","Parameters","Loss 41","Loss 42","Mean","Mean seconds"],scores)}

Rotary positions and SwiGLU each lowered loss at both seeds. The combined recipe achieved the lowest validation loss in both runs. It took roughly 48% longer in our implementation. This is an equal-token comparison. The implementation computes rotation angles on each forward pass, and the kernels differ in efficiency. Benchmark tuned code before making a GPU purchase decision.

- **Rotary positions** rotate pairs of query and key features according to their position. The absolute position table is frozen at zero. A shared shift leaves the relative angle unchanged.
- **RMSNorm** rescales by root mean square without subtracting the mean. Its two scores straddle the baseline mean. The tiny difference in averages does not justify a confident ranking.
- **SwiGLU** multiplies a feature branch by a learned, smoothly gated branch. We use a hidden width of 1,024 to keep its three weight matrices close in size to the original pair at width 1,536.
- **Combined** applies all three changes. The design does not test every pairwise combination or retune the recipes separately, so it cannot isolate all interactions.

## Is it worth continuing?

Slides 45–47 follow each original model through 49,152 additional updates. The starting FP16 snapshots were converted to FP32. We restarted AdamW with zero moments, warmed up over 200 steps to 0.0003, then decayed toward 0.00003. The first measurements came before any new updates. An early bump can reflect optimizer restart and the changing rate.

{table(["Model","Initial test","Later test","Loss decrease","Extra minutes"],base)}

The two test columns use the same 442,368 held-out positions. The decrease uses unrounded scores. Extra minutes count only the continuation. Small took about 10.7 minutes in total, compared with 5.2 minutes for the original Medium. The original Medium finished sooner and scored better. Small still needs less memory for live writing.

Each model has now encountered 1,073,741,824 token positions including repeats. All resumed models use the same recipe. We finished the original stream, then permuted complete 16,384-token blocks using a fixed random sequence. The last partial block is omitted. We reused the original test for a final descriptive comparison after seeing the first study. There was no new blind test or uninterrupted control run.

### Validation loss through time

{table(head,stops)}

At 537M, Medium looked almost unchanged. By 805M its loss had fallen by another 0.064. Show slide 45 and ask when the class would have stopped. All three validation curves briefly got worse early in the restart. These runs cannot tell us how much of that bump the restart caused.

Validation loss uses a fixed set of 32,768 positions. The four columns are cumulative token counts, rounded to millions. Compare the first and last changes before deciding whether to pay for another pass.

### Has the model become better at familiar text?

{table(head,gaps)}

Each cell subtracts loss on the same first 32,768 training positions from validation loss. A positive value means the model assigned higher probabilities to the familiar answers on average. Differences between the two text windows can also move this gap, including below zero. The trend is more informative than the sign. A widening gap alone cannot establish verbatim memorization.

### Who had the red ball?

Give the class this prompt. “Lily had a red ball. Tom had a blue ball. Lily had a …” Which is more likely, red or blue? Before showing the table, ask whether the lowest test loss guarantees the most correct answers.

{table(["Model","Correct at 268M","Correct at 1.07B"],probes)}

We compared the two color scores on the same 96 prompts at each checkpoint. The prompts vary the names, color assignment, person asked about and number of filler sentences. Random guessing would average 48 correct. Medium answered 65 correctly after the extension. Large got 50, even though it predicted story text best on average. These closely related prompts test one narrow skill. They cannot rank general memory ability.

For a second example, open slide 47 and select Large. Read the ice cube story aloud. The model predicts melting, then lets Ben pick up the melted cube. Ask which sentence first breaks the physical logic. One sample illustrates a failure without telling us how often it happens.

### Reproduce the comparison

Use the full kit and the pinned GPU data command in README.md. Run each extension from a fresh copy without the existing extended output folders. Run the variant sweep with `python variants.py`. The longer runs use `python extend.py small`, `python extend.py medium` and `python extend.py large`. Use `python supplement.py` to generate the expanded deck, playground and CSVs. Use `python followup_report.py` for this report.

The initial experiment remains in Report.html. Training loss and pre-clipping gradients for all 147,456 continuation steps are in measurements/extended_steps.csv. Each step number there starts at one after restart. The extra evaluations, memory probes and architecture measurements are in separate CSVs. Inspect the model files against measurements/extended.sha256 before use.
"""
    Path("Followup.md").write_text(text,encoding="utf-8")
    render("Followup","Follow-up • One word ahead")


if __name__=="__main__":
    followup()
