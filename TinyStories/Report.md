# Which model wins?

**All three, depending on the question.** The small network processes the most tokens per second. The large one reaches a validation loss of 2 after the fewest observed tokens. The medium model reaches it in the least time. For a CPU classroom demonstration, start with Medium and keep Small ready for slower laptops.

|Model|Parameters|Val|Test|Min|Tokens/s|GB|Est. GPU|
|---|---|---|---|---|---|---|---|
|Small|2,615,424|1.781|1.803|2.54|1,759,968|2.49|$0.057|
|Medium|12,318,720|1.506|1.522|5.22|856,385|3.56|$0.117|
|Large|52,021,760|1.369|1.383|17.74|252,241|6.57|$0.396|

Lower loss means less surprise about the actual next token. Loss is cross-entropy in natural-log units per token. Each main run uses one seed, 73. The final test covers the same 442,368 tokens per model, separate from the 32,768 validation positions used for monitoring. No test result selected a setting. This compares three specific training recipes. It cannot establish a general scaling law.

### Time to a useful threshold

|Model|Tokens at first validation loss ≤ 2|Seconds|
|---|---|---|
|Small|89,456,640|54.1|
|Medium|37,273,600|43.7|
|Large|29,818,880|119.0|

We checked at discrete steps, so the exact crossing could have occurred earlier. The threshold is a teaching choice. Use the tokens and time views on slide 28 to pick a different one. The large model can make better use of each example while taking longer to process it.

### Cost and timing

The estimates use the observed $1.34 per serverless RTX 4090 hour and each run's elapsed interval through its last validation. This includes earlier evaluation and local snapshot writes. It excludes setup, tokenization, later transfers, benchmarking, pilots, ablations, shutdown and the final test. The service bills for more than the three intervals. See the release notes for the observed balance change. GB means peak allocated PyTorch memory in decimal gigabytes, including evaluation. It excludes unused cached memory and other processes.

## What did the pilots change?

Each row below combines two runs of the medium model on the same 3,145,728 tokens. Random seeds change the initial weights. Every run uses 192 updates with warmup and decay. All scores below come from the original screen.

|Peak rate|Heads|Features/head|Seed 41|Seed 42|Mean loss|
|---|---|---|---|---|---|
|0.0003|6|64|4.0533|4.0546|4.0539|
|0.0003|3|128|4.0393|4.0420|4.0407|
|0.0006|6|64|3.7903|3.7881|3.7892|
|0.0006|3|128|3.7660|3.7631|3.7645|
|0.001|6|64|3.6285|3.6316|3.6300|
|0.001|3|128|3.6109|3.6161|3.6135|

The best observed pair was three heads and a peak rate of 0.001. At this rate switching from six heads to three improved the two-seed mean by only 0.017. We transferred the rate and kept 64 features per head across the main runs, so Medium has six heads. The winning rate was at the edge of the grid. A larger search or a longer schedule could change the outcome.

The initial screen retained endpoints. We replayed all twelve configurations for per-step training loss, gradient norm and rate plus intermediate validation curves. The data shards and vocabulary match by SHA-256. The largest absolute difference in final validation loss was 0.005627. The replay adds measurement overhead. Keep it separate when comparing speeds.

## What breaks when we change one thing?

These 14 runs use two matched starts per intervention, 1,024 updates each, 16,777,216 token presentations and the medium architecture. All use the same order except the explicit repeat condition. The optimizer schedule scales to this shorter horizon. Each cell averages two runs. Training is the last pre-update batch. Apparent validation uses the training attention rule. Causal validation always hides the future.

|Change|Active weights|Train|Apparent val|Causal val|
|---|---|---|---|---|
|Intact|12,318,720|2.2290|2.2244|2.2244|
|No position vectors|12,220,416|2.3440|2.3387|2.3387|
|No attention|8,765,952|3.7024|3.6831|3.6831|
|No feed-forward|5,224,704|2.8383|2.8304|2.8304|
|No residuals|12,318,720|6.0288|6.0219|6.0219|
|Peek ahead|12,318,720|0.0165|0.0141|7.1473|
|Repeat two batches|12,318,720|0.0029|9.9769|9.9769|

**The easiest way to get an extraordinary score was to cheat.** With the causal mask removed, nearly every answer is an adjacent input. The held-out stories are new but the answers are still visible. We restore the mask on those same examples to expose the discrepancy. A future-token perturbation test catches this before any optimization.

**Memorization looks like success from inside the training loop.** Repeating two batches exposes the model to only 32,768 positions. Training loss approaches zero while unseen loss rises above the roughly 8.32 loss of a uniform guess. The model has become confident in predictions that fail elsewhere.

**Shortcuts mattered most in this recipe.** Removing both residual additions left loss near 6.02. Without attention, a position can use only its own token and its index. Without learned position vectors, causal connectivity can still reveal order indirectly. Bypassing layers changes the number of active parameters and computation. We did not retune each altered model. These results describe interventions under a fixed recipe.

## What made training faster?

|Precision|Attention|Rows|Length|Passes|Tokens/s|GB|
|---|---|---|---|---|---|---|
|FP32|math|64|256|1|284,144|4.04|
|BF16|math|64|256|1|433,164|3.09|
|BF16|flash|64|256|1|864,394|2.27|
|BF16|flash|16|256|4|365,721|0.77|
|BF16|flash|4|256|16|91,877|0.38|
|BF16|flash|32|512|1|845,497|2.27|
|BF16|flash|128|128|1|867,730|2.27|

Each recipe uses a fixed 16,384 synthetic token positions per optimizer update. Five timed windows of five updates follow four warmups. We synchronize the GPU at timing boundaries and report the median. The baseline disables TF32. The benchmark always allocates a 512-entry position table to let all lengths use the same architecture. Reported memory includes optimizer state and gradients.

- BF16 with standard math attention reached 1.52× the FP32 throughput. FlashAttention brought the combined gain to 3.04×. This measures speed on one configuration. It does not establish numerical equivalence after long training.
- Smaller groups reduce activation memory. Sixteen passes of four rows carry much more launch overhead than a single pass of 64. Gradients are averaged before stepping.
- Doubling length quadruples one sequence's square attention grid. At fixed total tokens the number of rows halves. FlashAttention avoids materializing that entire grid. Other parts of the model also take time.

## Does the model track the owner?

|Model|Extra sentences|Earlier owner|Later owner|Total|
|---|---|---|---|---|
|Small|0|8/16|8/16|16/32|
|Small|3|13/16|8/16|21/32|
|Small|8|10/16|9/16|19/32|
|Medium|0|12/16|10/16|22/32|
|Medium|3|14/16|6/16|20/32|
|Medium|8|14/16|4/16|18/32|
|Large|0|8/16|8/16|16/32|
|Large|3|10/16|5/16|15/32|
|Large|8|15/16|1/16|16/32|

Each length uses four name pairs, two color pairs, both color assignments and both queried owners. A forced choice ranks the two color tokens only. Each filler sentence repeats “They went to play in the park.” Always choosing the recent owner's color earns 16/32. The prompts are correlated and artificial. These counts cannot establish general reasoning ability or a context-length limit.

### Listen before scoring

> Ben put an ice cube in the sun. After a while, the ice…

Small continues with “cube grew bigger and bigger.” Medium starts with “cube started to melt.” Both can produce fluent language. Ask students to notice where characters appear without an introduction. Five story starters, six temperatures per final model and raw attention rows live in the offline playground. Samples use CPU inference from half-precision snapshots loaded into FP32. The saved test losses were measured on the GPU before snapshot conversion.

## Experimental record

The first three original TinyStories train shards were pinned at revision `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`. We strip document markers, trim edges, remove exact duplicate text and shuffle with seed 123. Related stories and encoding artifacts can remain. We reserved 2,000 stories each for validation and test. The remaining 1,408,913 stories contain 321,709,276 tokens. Byte-level BPE learned 4,096 IDs on the first 12,000 training stories. Each document ends with ID zero.

All main models use learned token and position vectors, tied output weights, pre-normalization, 4× GELU feed-forward layers, causal attention and no dropout. We use AdamW with β values 0.9 and 0.95, matrix weight decay 0.1, clipping at norm 1, a 200-step linear warmup and cosine decay to 0.0001. Each of 16,384 updates reads 64 contiguous windows of 256 inputs in the same order. A window can cross a story boundary.

The accompanying CSVs preserve sampled main metrics, the 12 original screen results, 2,304 replay updates, 14,336 ablation updates, 35 benchmark windows and 288 color probes. The CPU study is a separate fallback with a different vocabulary and data split. Its losses are not directly comparable. The 16 GPU snapshots are for inference. No optimizer states or every-step main histories are claimed.
