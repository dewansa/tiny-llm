# Research log

All times UTC on the workspace clock, 19 December 2026. This directory is independent of the teaching material on main.

## 08:03–08:06 • Triage

Started from 8be16be on a dedicated branch. No local GPU. RunPod GraphQL inventory available, account initially had zero pods. REST v1 returned a proxy denial. No provisioning yet. The eight-hour cutoff is conservatively 16:00 UTC. Do not expose cloud credentials to a worker.

Read the five starting works (including both versions of 2603.05414). Searched arXiv and OpenAlex for introspection and injection, followed citations and inspected three author repositories. Important priority change after finding Singh et al., Hahami et al., Zou et al. and Ferrara. Arbitrary shuffled labels adjacent to a disturbed token have already been tested. A model could simply copy a salient local label. Test what happens when the code is supplied later, including when the same label is present locally but wrong. Use position as the hidden variable, independent of concept semantics. Contrast with a visible cue and intervene on published routing heads. This tackles the computational bottleneck without assuming naming implies self-knowledge.

Pilot plan (exploratory). Attempt a qualitative replication of Zou et al. ten-way localization with none, on Qwen3-4B-Instruct-2507 at block 3 and relative strength 3. Use fresh clusters and reduced screening. Check the released prompt and model settings. Vary readout, stimulus and control. Freeze primary analyses before fresh data.
