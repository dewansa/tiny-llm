# What the model could reuse

**Qwen3-4B could weakly apply a new lookup rule to the location of a hidden edit without naming that location.** A fixed “?” reply followed by a fresh codebook yielded 30.42% versus 25% chance across 128 independent direction–list pairs. The 99% interval for the gain was 3.27–7.71 percentage points. In the first study, one-step lookup scored 24.28% despite 37.86% direct localization.

Replacing the cached first answer-prediction position with clean values changed accuracy by about 0.05 points. Ordinary salience prompts also transferred some information. When a visible flag disagreed with the hidden site, 83% of delayed answers followed the flag. The larger model was highly prompt-sensitive and failed the direct localization gate.

**Interpretation.** The evidence rules out text alone under these interventions. It supports a narrow monitoring or salience mechanism with some downstream reuse. Robust source-aware reasoning remains unproven. The operand was location, not semantic identity. Directions were screened. The composition control itself was weak.

**Another $100** would fund a preregistered cross-family replication with ordinary cues matched for direct accuracy and distributional impact. **Another $1,000** would support independent perturbations in two contexts, causal pathway comparisons across checkpoints, and a transfer test on naturally occurring uncertainty with a matched text observer. Require strong explicit controls before interpreting failures.

[Paper](REPORT.md) · [Methods and code](README.md) · [Costs](COSTS.md)
