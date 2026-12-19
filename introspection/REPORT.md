# Can a language model reuse a hidden position?

**A delayed codebook, an unwritten answer and causal tests of the attention cache**

## Abstract

Can a language model apply a new rule to a hidden perturbation without first naming it? We changed one of four positions at fixed text. Qwen3-4B localized selected edits at 37.86% but returned a newly assigned code at 24.28% (chance 25%). On 128 fresh blocks, forcing an identical question mark before revealing the codebook yielded 30.42% accuracy, 5.42 points above chance (99% interval 3.27–7.71). Removing the cached state that predicted the first answer had little effect. A conflicting visible flag usually dominated. This is evidence for limited reuse of hidden information. Ordinary cue selection remains a viable explanation. The 32B comparison failed to show robust transfer.

## 1. What would count as flexible access?

Imagine that the model reads four labeled words. We add an activation vector to the word beside B. None of the text changes. Later, the user supplies the rule “C = 1, B = 4, A = 3, D = 2.” Can the model return **4**? If it first says **B**, the problem becomes ordinary lookup. A stronger test forces the same reply on every trial, withholds the entire codebook until afterward and varies which internal states the second turn can read.

Our operand is the **site** of the intervention. Its semantic content varies as a nuisance factor. This choice has three benefits. A concept's ordinary semantic associates cannot predict a randomized position. The correct answer changes when the site moves within exactly the same token sequence. And a local tag, such as B, can be dissociated experimentally from a later answer, such as 4. The cost is that we learn about artificial positional disturbances, with no direct test of access to semantic identity, uncertainty or intention.

The three proposed hypotheses have different logical status.

* **H1, visible inference.** If decisions are functions of visible history alone, the average score across the four possible edit sites at fixed text is exactly 25% on a bijection. The same logic yields 50% for a balanced binary grouping. Even systematic *avoidance* violates this invariance. A deterministic model can in principle reconstruct its usual states from text. Here the experimenter supplies an independent hidden cause.
* **H2, implicit monitoring.** The broad form permits any causal use of a state, including all of H3. We test narrower accounts. A salience mechanism can copy the tag by a disturbed word, a specialized answer circuit can form a position prediction, and ordinary attention can read a trace of that prediction on the next turn. Each predicts different effects of removing the local tag, the answer state or its textual realization.
* **H3, flexible access.** We ask for reliable transfer to randomized operations, robustness to prompt changes and correct selection among competing sources. For the main test we required at least half the direct advantage to survive conversion, with a positive lower interval for that contrast, binary transfer above chance and source-sensitive performance. That is a practical standard, not a definition of consciousness. No finite list of mappings can rule out every specialized mechanism. In particular, reading one's own pending answer can be useful without identifying its provenance.

## 2. Evidence motivating this design

[Lindsey (2025)](https://transformer-circuits.pub/2025/introspection/index.html) reported occasional detection and naming of injected concepts, distinctions between thoughts and text, and sensitivity to forced outputs. Opus 4.1 succeeded on roughly a fifth of trials at a favorable setting. [Pearson-Vogel et al.](https://arxiv.org/abs/2602.20031v3) stopped steering before the later question in Qwen2.5-Coder-32B-Instruct. Their pro-introspection context raised sensitivity from 0.3% to 39.9%, and intermediate readouts could be stronger than final ones. Delayed access itself thus has precedent.

[Lederman and Mahowald, v1](https://arxiv.org/abs/2603.05414v1) is the supplied *Dissociating Direct Access from Inference*. [The retitled v2](https://arxiv.org/abs/2603.05414v2) emphasizes that detection can survive failures of content identification and that guesses favor frequent, concrete words. [Macar et al.](https://arxiv.org/abs/2603.21396v5) separate perturbation evidence, a negative-response gate and later identification. [Naphade et al.](https://arxiv.org/abs/2603.20276) instead study operators over policy and parameters, including predicting one's own completions. A predictive advantage and access to an exogenous perturbation answer different questions.

Three critiques shaped the controls. [Singh, Linzen and Ravfogel](https://arxiv.org/abs/2605.26242) distinguish privileged information from second-order computation and show why input anomalies matter. [Hahami et al.](https://arxiv.org/abs/2512.12411) find an affirmative-response confound and introduce localization and relative strength tasks. [Ferrara](https://arxiv.org/abs/2608.20569) shows how equal-norm directions can have unequal distributional effects. Norm controls here test a narrow alternative. We do not infer semantic specificity from a difference against random noise.

The nearest baseline is [Zou et al.](https://arxiv.org/abs/2609.35108). They already randomize **adjacent** labels, locate gate and router heads and transplant attention outputs. A classifier can also recover a location well before a model can report it in [Rubin et al.](https://arxiv.org/abs/2611.15267). [Kaiser and Berg](https://arxiv.org/abs/2609.35591) show that a hidden cache alone can shift zone choices. [Khezresmaeilzadeh et al.](https://arxiv.org/abs/2611.09014) investigate source confusion across images and injected concepts. [Tang et al.](https://arxiv.org/abs/2610.38911) motivate causal interventions to expose shortcuts in learned reports. Together these favor testing **which part of a prior computation supports a newly supplied function**. No priority claim is implied. We searched arXiv and OpenAlex for introspection with injection, localization, perturbation, composition and routing, and followed references. This is a targeted review.

We inspected the [latent-introspection code](https://github.com/acsresearch/latent-introspection-code/tree/5d4e56bcd79a476c609c84695b379d59eb22ddfe), [Macar et al. repository](https://github.com/safety-research/introspection-mechanisms/tree/5d5d9b485e293dc766c3a056cfe50283a7e435b6) and [Zou et al. repository](https://github.com/Zethan06/introspection_mechanism/tree/55194885db76d548c9822f0d717c2400cee2086c). We reused the latter's published prompt, layer convention, extraction recipe, first-token rule and head indices. The inference and cache interventions are independent Hugging Face implementations. Reusing a localizer avoids training a reporting channel, and permits many matched interventions on one GPU.

## 3. Intervention and baseline

All runs are inference-only, SDPA attention, bfloat16 on one H100. The principal model is [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554). The larger comparison uses [Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B/tree/9216db5781bf21249d130ec9da846c4624c16137) with thinking disabled. For each direction word, take the residual after block 3 at the final chat-template token of “Tell me about [word].” Subtract the average of 2,048 disjoint vocabulary controls and normalize to a unit vector v. At one position p only, replace h by h + α‖h‖₂v after that block. Use zero-based indices and α = 3 on 4B. The perturbation is large. No later tokens are steered. Causal masking allows one forward pass even when the table appears later in the same user turn.

We shuffled 18,742 single-token lower-case Latin strings with leading spaces and lengths 4–9 (seed 84937). These include fragments and non-English words. Calibration and evaluation words are disjoint, except for intentional reuse of a direction across its paired tests. The extraction *template* and centering bank are separate from localization. We do not require the directions to elicit their names. The pilot and layer sweep are in [the log](EXPERIMENT_LOG.md). The main calibration bank scored 6,400 directions on two ten-position prompts, all ten sites each, retaining the top 192 by correct decisions including abstentions as misses. Ties were broken lexically. This conditions inference on the easiest 3% by this noisy screen. Each selected direction was paired with a distinct fresh cluster, avoiding the need to count repeated maps or positions as independent.

**Baseline gate.** On 1,920 new trials with ten candidate letters plus “none,” exact localization was 37.55% (95% block interval 34.64–40.47), versus 1.46% (0.83–2.19) for norm-matched Gaussian directions. The model chose “none” on 56.35% of concept trials and 93.23% of 192 clean prompts. Restricting the same logits to ten positions gave 68.02% (65.36–70.63) versus 14.01% (12.03–16.09) for noise. This qualitatively reproduces localization. Zou et al. report 62.14% with abstention on ordered letters for Qwen3-4B. They screened more vocabulary words, concepts and clusters. Our aggregate is appreciably lower. These trials cannot estimate the frequency of natural introspection.

## 4. The first confirmation

We [froze the analysis](PROTOCOL.md) in commit `e19b3ee` after development and before held-out scoring. The 6,400-word localization screen was already running. Each of 192 blocks combines one direction, four fresh words, both prompt formats, four randomized bijections and all four sites. Each site takes every code once per format. Table rows are shuffled. Direct and mapped requests share the candidate stream and table. The final question and allowed alphabet differ. Balanced partitions map two positions apiece to X and Y. We take the highest logit among permitted single tokens without generation. We also save all permitted logits, full log-normalizers, unrestricted argmax IDs, prompt hashes and design factors.

For the report manipulation, we evaluate all four possible supplied letters plus a question mark **in the user message**. We can therefore intervene on the report while holding the true edit fixed. “Own” uses the constrained direct prediction from a separate call. “Oracle” uses the true location. “Wrong” averages the other three. The model never gets a spontaneously generated rationale. The arm counts are paired potential outcomes, not independent samples.

All intervals resample whole blocks with replacement 10,000 times (seed 6721), averaging repeated measures within block before taking differences. They describe variation across these direction–list pairs conditional on template, model and screening. They do not cover model-to-model uncertainty or the selection pipeline. Five prespecified contrasts per confirmation family receive two-sided 99% percentile intervals, a Bonferroni allocation of 5% within each family. Other intervals are descriptive 95%. Effects below are percentage points unless marked otherwise.

![Accuracy and 95% block intervals for direct, lookup and supplied-report conditions](figures/report.png)

| Primary contrast on 4B | Difference | 99% interval |
|---|---:|---:|
| Direct letter − 25% | +12.86 | +9.86 to +15.98 |
| Code − 25% | −0.72 | −2.15 to +0.83 |
| Direct − code | +13.57 | +11.30 to +15.85 |
| Own written report − code | +13.44 | +11.18 to +15.67 |
| Own written report − inline question mark | +13.13 | +10.92 to +15.40 |

**What the gap means.** On 6,144 decisions per arm, the direct score was 37.86% and the one-step code score was 24.28%. The latter's upper bound is under a one-point gain. The half-transfer contrast was −7.15 points (95% −8.01 to −6.31). Binary grouping scored 48.78% (47.88–49.66). A correct written letter gave 99.27%. Own-report lookup reached 37.73%, almost exactly direct accuracy. On 18,432 wrong-report counterfactuals the model followed the wrong letter's code 99.12% of the time and found the true code only 0.31%. This rescue is explained by reading the supplied text.

**Answer-format check.** Mean probability on permitted tokens was 93.1% for direct and 61.9% for lookup. Unrestricted first-token accuracy was 36.28% and 15.27%. Format 1 often started with an unlisted token. In format 0, 3,071 of 3,072 lookup outputs were valid digits and constrained accuracy was still 24.32%, against 40.33% direct. Format 1 gave 24.25% and 35.38%. A zero-strength hook scored exactly 25% in both tasks. Removing the table entirely raised direct accuracy to 47.14% on the retained development wording. Putting randomized digits immediately beside the words gave 35.94%. A different delayed wording gave 26.53% (24.54–28.58), and explicitly suggesting silent lookup gave 27.28% (25.33–29.23). Small gains depend on phrasing.

## 5. Sources, sign and causality

**Distinguishing a signal from useful use.** We eliminate fixed answer preferences in an auxiliary comparison. For each pair of sites i and j with different correct answers, take the logit for i's correct code minus that for j's code. Does this difference fall when the edit moves from i to j? Count a tie as half a win. Stable biases cancel. This diagnostic uses counterfactual runs unavailable to the model. On 4B, direct letters won 64.79% of pairs (61.18–68.44), codes 45.50% (41.98–49.08), binary groups 43.55% (40.35–46.81). The mean code contrast was nearly zero (+0.002 logits). Frequent weak negative movements can coexist with stronger positive ones. Fresh unscreened directions in format 0 gave 27.54% direct, 20.25% lookup and just 31.53% code pair wins. Equal-norm noise gave 27.31%, 23.18% and 46.13%. Asking for the most salient word's code gave 23.31% accuracy. Thus near-chance means cannot establish absence of information. Four simple arithmetic questions after the same edit gave 76.20% against 75.78% sham. This limited check cannot rule out damage to language processing.

![Source conflicts and two-head counterfactual transfer](figures/sources.png)

**Source conflict.** Cross all four hidden sites with all four visible flags, including agreement, in one map per block. Across 3,072 trials per query, visible-letter and visible-code accuracy was 99.93% and 92.32%. Hidden-letter and hidden-code accuracy was 30.11% and 24.45%. Restricting to the 2,304 conflicts per query, the model chose the visible flag on 80.38% of hidden-letter requests and 50.43% of hidden-code requests. True hidden choices fell to 12.85% and 16.49%. A distractor changes the response even when the correct instruction is explicit. Conditioning on disagreement also changes the null for a flag-seeking model, so the full crossing is primary for this comparison.

**Intervention on a published circuit.** For each format 0 prompt, take the final-position outputs of attention heads 29 and 31 in block 24, immediately before the output projection. Within a batch of identical histories replace those two vectors by their values when the edit was one slot later, wrapping at the end. Controls are the same procedure on heads 8 and 16, and no replacement. The heads were specified by Zou et al. We changed no prompt tokens in the hidden comparisons.

Direct accuracy fell from 40.33% to 27.51%. The donor letter gained 11.17 points (8.72–13.64). Control-head accuracy was 40.14%. The donor code instead lost 2.51 points (−4.04 to −1.01). A low baseline for lookup limits inference from losses alone. The unexpected sign motivated an [all-offset follow-up](FOLLOWUP.md) on 192 fresh clusters using both formats, one new mapping per format and all three alternative donor locations.

| Cue | Donor letter change | Donor code change |
|---|---:|---:|
| Next 192 directions by screening rank | +7.57 [5.86, 9.33] | −2.34 [−3.23, −1.48] |
| Unscreened directions | +3.26 [1.65, 4.90] | −1.87 [−2.76, −1.00] |
| Printed star, no injection | +21.55 [19.90, 23.20] | +2.30 [1.56, 3.08] |

Changes compare the specified heads with control heads. All three donor offsets share the same intact vector of scores. For the star task, the visible marker changes position and wording refers to marking. Absolute positions after the star can shift. The effect generalizes to ordinary cue selection. A dedicated self-monitoring interpretation of these heads is unwarranted. The donor-digit suppression may reflect competition between the two answer alphabets, disruption of local binding, or attention to alternatives. The experiment identifies causal sensitivity, leaving these mechanisms open.

**Falsification attempts.** Reusing A–D as both source and destination labels produced 30.86% original-letter and 25.68% renamed-letter accuracy. The star control reached only 27.28% at renaming, so the test is inconclusive. A separate two-way test asked for affected versus unaffected items under both bijections. On the next-ranked screened edits, letter accuracy was 43.10% for affected and 64.58% for unaffected. Digit accuracy averaged 50.20% across requests (50.00–50.46). Even the star averaged just 54.88% for digits. This test exposes response biases and has a weak positive control.

## 6. What happens if the model gets another turn?

The inline report is an experimenter-supplied shortcut. To challenge the single-step interpretation we kept the complete direct query, including the table, and forced the **assistant reply** before a second user question asking for the corresponding code. All hidden-site variants got exactly the same “?” or “...” token. This differs from putting a placeholder in the user message. In the former case the model has already processed an answer position where it could predict a letter. No predicted letter enters the visible history.

On the original 192 blocks in format 0, the second answer was correct 34.08% of the time with “?” (32.03–36.17), 30.60% with “...” (28.68–32.55), 40.30% with the actual constrained prediction and 99.84% with the true letter. The unforced first token of each second answer was always an allowed digit. These exploratory results motivated an independent [second confirmation](CACHE_PLAN.md), frozen in `23ec04f`. The table's presence during the original direct query meant that an answer could have been computed before the fixed reply.

### 6.1. The codebook arrives after the fixed reply

We used a disjoint pool of 2,048 direction words, selected the best 128 on the same two calibration clusters and paired them with 128 fresh four-word lists. Each arm has 2,048 decisions. First we repeated the previous setting. Then we removed the entire codebook from the first turn. The model was asked which letter was affected. It processed a fixed “?” reply, and only then saw a random mapping and a request for a digit. No token up to that boundary depended on the mapping or on any choice the model made.

In a causal transformer, earlier positions influence the next turn through cached attention keys and values. We built a twin cache from the same text with zero injection and mixed **all layers** at identical absolute positions. Early positions E run through the last candidate. The later window W contains everything from the next token through “?”. R is the final prompt token used to predict the first reply. The new user request is always processed from scratch against the constructed cache. Full-cache replay agreed with an uncut pass on all 128 checked predictions with zero measured difference on the candidate logits.

![All-layer cache substitutions and delayed digit accuracy](figures/cache.png)

| Second confirmation on 4B | Difference | 99% interval |
|---|---:|---:|
| Earlier-table fixed turn − one step | +7.13 | +5.08 to +9.08 |
| Fully delayed lookup − 25% | +5.42 | +3.27 to +7.71 |
| W alone − 25% | +1.27 | +0.10 to +2.49 |
| R alone − 25% | −0.49 | −1.03 to 0.00 |
| Full − replacing R with clean | −0.05 | −0.83 to +0.68 |

On fresh blocks the original one-step accuracy was 23.63% and the original extra turn reached 30.76%. When the mapping was delayed, full accuracy was 30.42%. Replacing R with the same position from another hidden edit moved the rate of picking that donor by only +0.05 points (95% −0.39 to +0.49). Replacing it with clean values had little effect. Retaining R alone failed. Asking the model to read the list without reporting a letter gave 29.93%, only 0.49 points below the direct instruction (−1.46 to +2.44). Using “...” gave 29.25%. This weighs against a single cached answer token explaining recovery. R may still have influenced other positions before the cut. These interventions test what a later question can directly read after that computation.

An important qualification is that the true written letter yielded **88.53%**, missing the planned 90% lookup check. The above-chance association is measured, but this particular formulation is an imperfect test of transfer efficiency. Binary grouping gave 52.54% (51.27–53.81), with a 77.93% textual control. Two-table composition gave 24.56% (23.93–25.15), with only 34.28% even with the letter written out. That failure leaves compositional access unresolved. W also includes the successor of the last candidate. Its small gain need not reflect an abstract answer.

### 6.2. How much can ordinary cue selection explain?

These exploratory tests reuse the 128 blocks. Retaining only the edited word’s cache gave 25.63% (24.66–26.71), its immediate successor alone 26.81% (25.83–27.78), and all four candidate and successor pairs 28.42% (27.10–29.79). Removing those pairs still gave 26.27%. Information is distributed. With shuffled adjacent letters, full accuracy was 29.10%, versus 25.78% under a salience instruction. A clearer request to convert the previous answer gave 30.52% with a fixed question mark and 99.41% when supplied the true letter. Unscreened and Gaussian edits reached 28.56% and 26.90% respectively.

We then gave each letter two different digits and named the desired column last. The second column cyclically shifts the first by one letter. Across 4,096 decisions the model chose the requested digit 28.71% of the time versus 24.05% for the competing digit. The paired gap was 4.66 points (95% 3.00–6.32). The same gap under salience wording was 2.47 points, and with noise 0.27. Thus there is modest instruction-dependent selection, including under ordinary salience wording. The written control scored 89.94%.

Finally we crossed an independent visible flag with all sites on two maps per block. Under the clearer conversion request, previous-answer accuracy fell by 4.27 points (95% 2.47–6.15) to 26.68%. In 3,072 disagreements the model returned the visible flag’s code 83.24% of the time and the hidden code 6.58%. With the previous letter written out it returned the prior answer’s code 82.58% on disagreements. A question mark is ambiguous, so the visible flag may be a reasonable fallback. These data do not establish reliable provenance tracking.

## 7. Larger-model diagnostic

The [larger-checkpoint plan](SCALE_PLAN.md) was recorded before its test. A direct, no-table calibration with two new clusters, 80 directions, four blocks and two strengths selected block 3 and α = 6. We ranked 768 words on two other calibration clusters and tested the best 96 on the first 96 main lists. Selection, post-training and prompt rendering differ. This is a targeted robustness check.

In 3,072 decisions per main arm, Qwen3-32B scored **21.32% direct** (20.44–22.17) and **19.60% lookup** (18.23–21.13). It often moved away from the target. Permitted tokens had 99.1% and 98.9% of probability mass. A correct supplied letter yielded 99.80%. The direct gate failed. Treating the small direct–lookup difference as evidence of an isolated mapping deficit would be a mistake.

On fresh held-out lists using the calibration phrasing without a table, direct accuracy rebounded to 41.67% (38.80–44.79). With the main prompt's no-table wording it was exactly 25%. The fully delayed “?” formulation returned 24.67% (22.85–26.63) against 98.05% with the right letter. Only 6.8% of probability mass was on allowed digits after “?”, so this is a poor elicitation for that checkpoint. In the separate two-item affected/unaffected task it scored 48.96% for codes versus 85.03% with a printed star. Nothing here establishes a monotone scaling trend.

## 8. Limitations and conclusion

A text-only observer cannot track randomized sites at fixed history. The positive delayed result also survives withholding the mapping until after a fixed reply. A narrow mechanism can nevertheless explain much of it. A perturbed position and its neighbors change attention, which can bias ordinary lookup without a representation of the disturbance as “my own state.” The shared head effects, salience controls and source errors support that possibility. The evidence favors H2 and limited transfer. The stronger H3 criterion failed.

We tested artificial, large edits on two related checkpoints, with selected directions and fixed templates. Equal norms do not ensure equal impact. We did not match semantic priming by output distribution, isolate natural states, or test spontaneous open-ended generation. Cache hybrids can be off distribution. Repeated prompts and deliberate screening constrain generalization. In particular, the extra turn changes wording, position and computation together. We cannot attribute its benefit solely to extra compute. A decisive extension would match ordinary salience and hidden-edit trials on direct accuracy and distributional impact, then test competing independent sources and composition on another family with near-ceiling written controls.

See [reproduction instructions](README.md), [estimates](estimates), [raw scores](raw), [research log](EXPERIMENT_LOG.md) and [costs](COSTS.md).
