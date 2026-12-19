# Research log

All times UTC on the workspace clock, 19 December 2026. This directory is independent of the teaching material on main.

## 08:03–08:06 • Triage

Started from 8be16be on a dedicated branch. No local GPU. RunPod GraphQL inventory available, account initially had zero pods. REST v1 returned a proxy denial. No provisioning yet. The eight-hour cutoff is conservatively 16:00 UTC. Do not expose cloud credentials to a worker.

Read the five starting works (including both versions of 2603.05414). Searched arXiv and OpenAlex for introspection and injection, followed citations and inspected three author repositories. Important priority change after finding Singh et al., Hahami et al., Zou et al. and Ferrara. Arbitrary shuffled labels adjacent to a disturbed token have already been tested. A model could simply copy a salient local label. Test what happens when the code is supplied later, including when the same label is present locally but wrong. Use position as the hidden variable, independent of concept semantics. Contrast with a visible cue and intervene on published routing heads. This tackles the computational bottleneck without assuming naming implies self-knowledge.

Pilot plan (exploratory). Attempt a qualitative replication of Zou et al. ten-way localization with none, on Qwen3-4B-Instruct-2507 at block 3 and relative strength 3. Use fresh clusters and reduced screening. Check the released prompt and model settings. Vary readout, stimulus and control. Freeze primary analyses before fresh data.

## 08:07–08:12 • Infrastructure and screening

GraphQL deployment returned Unauthorized. No pod created by that request. RunPod v2 succeeded, SECURE H100 at $4.39/h, provider stopAt and a separate delete timer. No public ports. API exec transfers code and incremental gzip streams. First tokenizer call attempted an online metadata query in offline mode. Fixed by loading a local pinned snapshot. Verified all 16 greedy tokens matched between cached and full paths on a low-information batch (all none, logit MAE 0.1015). Need a broader check.

Screened 240 vocabulary directions on 3 clusters. Just 85/7200 correct with none available. Top 40 (many zero-score ties), fresh clusters, 400 interventions per alphabet. Letters 13.5% correct including abstentions, 42.75% forced. Random 1.75% / 16.50%. Digits 4.75% / 30.25%. Unstimulated none 39/40 letters, 40/40 digits. Weak qualitative localization. Large gap to published aggregate is plausible given much less selection, new prompts' candidate words and backend differences. Layer/strength sweep on one new cluster with 40 fresh and ten screened words favored layer 3 for forced letters. Retain published strength 3. Expanded calibration to 1600 words on two letter clusters. No claim of representative performance.

## 08:12–08:14 • Development and skeptical review

One early development job began reading before all calibration rows arrived. Discarded as a pipeline check, reran with a length guard. The retained development set uses the top 48/1600. Four choices, direct 52.6%, letter with a codebook present 38.2%, late lookup 27.1%, visible lookup 99.8%, free salience lookup 19.1%. A prompt asking for the most salient item can actually induce avoidance. The direct/lookup contrast could reflect answer alphabets, general distraction by extra text, system instructions, response bias or lack of compute. Need matched histories, first-token scoring with probability checks, explicit and blank relay controls. The visible flag may overpower internal signals.

Started a disjoint **calibration only** pass scoring 6400 new words on two old 10-letter clusters, same layer and strength. No evaluation item is used in screening. No main tasks have run. This selected population will be deliberately favorable to localization. A separate unscreened set measures dependence on selection. A fresh head-swap test checks transfer of published circuitry.

## 08:15–08:16 • Calibration recovery

Test-pool word "randomly" shared a prefix with seeded random-vector IDs and stopped the run after 59,712 complete rows. Narrowed the match to rand followed by digits only. No incomplete batch appended. Resumed the remaining 68,288 rows. Added an automatic completion check before starting confirmation. Downloading Qwen3-32B for a separate scale test because the four-way pilot suggests a large local-to-late bottleneck, potentially a small-model limitation.

## 08:17–08:18 • Baseline gate

Finished 128,000 screening trials. Cache-vs-full agreement 64/64 on selected ten-way cases, some bf16 numerical variation. Zero-strength edit identical to unhooked full run. Fresh 192-cluster baseline 37.55% top-1 including none, 68.02% restricted to ten positions, 93.23% clean none. Published phenomenon reproduced qualitatively with weaker accuracy and fewer screened words. Main job in progress. Wrote scale plan, including pairwise log-odds diagnostic to test the competing explanation of output preferences swamping routed evidence.

## 08:19–08:20 • Registered readout and second review

Main 49,152 forwards complete. First control job stopped in row construction (duplicate mode keyword from development prompt), before any controls were emitted. Removed redundant field and restarted. Paired primary estimates found 37.86% direct, 24.28% late, 37.73% own report and 24.59% blank. Wrong reports were followed 99.12% of the time. Diagnostic win rate 45.5% for lookup suggests occasional active avoidance. Concern about constrained scoring is real. Format 1 often produced a non-answer first. Format 0 emitted digits on 3071/3072 lookup trials and also failed.

Alternative accounts to test next. The model might be able to reuse the answer silently if given an extra turn to form it. Direct and mapped responses use different alphabets. Test the same alphabet with a random permutation, score old versus new label in conflict, and compare a visible marker at the original site. Probe the effect of merely inserting a fixed answer slot versus writing the actual prediction.

## 08:21–08:22 • Interference and head swaps

Cue conflict favors the flag even when the hidden position is requested. Norm-matched random edits and unscreened directions show only a small direct lift. The latter suppress the associated digit (20.25% correct, pair win 31.5%). This means a signed code association can survive even when useful reporting fails. The planned swap of layer 24 heads 29/31 increased donor-letter choices by 11.2 points and decreased donor-digit choices by 2.5 points. Floor, fixed cyclic donor and selective screening could distort this contrast. Additional tests should use all donor offsets, a fresh direction sample and instructions to select the opposite item.

## 08:23–08:25 • Revision prompted by a fixed reply

The same-alphabet test fails even on a visible star for renaming (27.3%). It is a weak control. More importantly, the extra-turn experiment found 34.08% when the first reply is forced to "?", and 30.60% with "...". This was unexpected given the 24.59% inline placeholder. The multi-turn version may carry forward a prediction already almost emitted. The codebook was present during that first prediction. Plan an independent bank, a truly delayed mapping, and a causal cache cut to see what remains sufficient.

## 08:24–08:28 • Larger checkpoint

Pinned Qwen3-32B, no thinking, same vocabulary hash. Eight dev settings selected layer 3 and strength 6. On 96 held-out blocks the direct query with a table scored 21.32%, lookup 19.60%, binary 40.23%. Correct written letter 99.8%. Negative tracking is especially clear under the second format. Did not meet prespecified direct gate. Do not call this a scale replication of a conversion-specific deficit. Scheduled tests without the table, with a delayed question, and with reversed instructions.

## 08:28–08:31 • Follow-up stress tests

The two-choice test produced a strong digit bias and a weak star control. Corrected the expected row count in local analysis (12,288). A star at the last position merged with a following newline, failing the donor equal-length assertion before any donor run. Added a fixed END delimiter in the marked-word condition, resumed without duplicating reversal rows. All three off-diagonal donor positions, new lists, new unscreened edits and next-best 192 confirm donor-letter attraction and donor-digit suppression relative to heads 8/16. Marked-word letter transfer is substantially larger. These heads are useful for ordinary cue reading too. Launched the independent late-cache experiment. Checked both initial figures after rendering.

## 08:31–08:34 • Fresh delayed test

2,048 direction bank, 128 new blocks. Complete-prefix scoring vs split at '?' agreed on 128/128 and all tested answer logits. Original extra turn minus single-step +7.13 points. Table strictly after '?' +5.42 above chance. The pre-reply readout alone scored 24.51%, and scrubbing it changed full accuracy by about 0.05 points. The W-only gain was small, with a 99% lower bound near zero. W contains the successor of the last candidate. Do not equate this with a global self-report. The explicit delayed control reached only 88.53%, below the 90% check. Composition reached only 34.28% with text. Results do not establish a selective composition impairment. Strong first-letter baseline (43.8% for A, 8.8% for D under sham). Plan a final exploratory challenge with shuffled local labels, minimal site transplants, neutral salience language, clearer lookup instructions and a choice of two competing maps.

## 08:34–08:38 • Diagnostics

Larger checkpoint reached 41.67% direct under its calibration wording but 25.0% with the new no-table phrasing. Fully delayed '?' did not yield a reliable positive signal and frequently generated a non-digit first token. Larger-model reversal had a much stronger star control. For 4B added post-hoc randomized local labels, single position and successor transplants, a salience prompt, two competing columns, simple conversion wording and a crossed source challenge. These use the second confirmation's blocks. They diagnose the earlier effects and are not fresh confirmation. Assembled the analysis and figures from raw logits.

## 08:39–08:41 • Closeout

Verified uncompressed hashes against the worker for 25 retained files and one excluded early attempt. Deleted the pod and confirmed absence via v2 and GraphQL. Verified 668,596 retained IDs and reproduced the estimates and all three PNG checksums from the archive. The shuffled two-column test showed weak task dependence, but a competing visible flag dominated the delayed query. Closed GPU work because further prompt variations on these checkpoints would not resolve the salience alternative. A new family and matched-impact protocol would be more informative. Final documentation and GitHub verification followed after workspace reconnection.
