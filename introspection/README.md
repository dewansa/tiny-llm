# Hidden position study

[Executive summary](RESULTS.md) · [Paper](REPORT.md) · [Log](EXPERIMENT_LOG.md) · [Costs](COSTS.md)

Run from the introspection directory of branch `research/introspection-source-routing`. The teaching repository outside this directory is unchanged.

## Rebuild the reported analyses on CPU

Use Python 3.12.14 in a fresh environment.

```bash
python -m venv .analysis
source .analysis/bin/activate
python -m pip install -r requirements-analysis.txt
./regenerate.sh
```

The script checks the uncompressed hashes and design invariants, computes paired estimates and renders PNG and SVG figures. No weights or API keys are required. The 25 compressed JSONL files contain 668,596 rows including screening and controls. These are repeated measurements. The excluded directory preserves the discarded development attempt begun before screening finished.

Each row includes an ID within its shard, permitted labels in logit order, raw logits z, full log normalizer lse and unrestricted greedy token ID. Typically j indexes the block, i the edited position, m the mapping and t the template. y is the correct zero-based label index where supplied. In screening use i, with 10 denoting none. In relay trials y tracks the actual hidden site even for wrong reports. Digest identifies token history. Input generation is deterministic from the pinned tokenizer and scripts. See PROTOCOL.md, SCALE_PLAN.md, FOLLOWUP.md and CACHE_PLAN.md for design decisions.

## Rerun inference

Use an isolated copy to avoid mixing new rows with the frozen archive. One 80 GB CUDA GPU and 100 GB disk were sufficient. Use the RunPod image `runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04` with Python 3.11.11 and its bundled PyTorch build. The complete package inventory is in inference-environment.txt. The scripts pin model revisions, prompt formats, batches and seeds. Public weights download from Hugging Face.

```bash
mkdir ../fresh-study
cp *.py *.sh requirements*.txt ../fresh-study/
cd ../fresh-study
python -m pip install -r requirements-inference.txt
bash reproduce.sh
```

Rerun the same script after interruptions. Completed IDs are skipped. Preserve raw files across restarts. Run the analysis scripts listed in regenerate.sh with the analysis environment, skipping the frozen manifest check for a new run. The analysis reader accepts plain JSONL. Hardware and batching can affect bfloat16 ties and screening ranks. For exact published estimates use the archived scores. The scripts provision no resources and require no cloud credentials.
