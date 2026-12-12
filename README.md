# One word ahead

A two-hour, beginner-friendly class on pretraining a language model. Three decoder-only Transformers read **268,435,456 TinyStories tokens apiece**. Everything in the lesson is built around one question. How can predicting the next piece of a sentence teach a model to write a story?

[Open the course homepage](https://dewansa.github.io/tiny-llm/). Engineers new to machine learning can choose either 90-minute lecture, then train a small GPT in a 50-minute CPU lab.

- [Programming track](https://dewansa.github.io/tiny-llm/Beginner-Programming.html) follows a batch through PyTorch with interactive tensor diagrams.
- [Math track](https://dewansa.github.io/tiny-llm/Beginner-Math.html) builds the training objective from conditional probability and derives the gradient.

Both decks include a downloadable copy of [train_tiny.py](train_tiny.py). With PyTorch installed, run `python train_tiny.py` for the default experiment or `python train_tiny.py --memorize` for the fixed-batch comparison. After editing the slides or trainer, run `python lectures.py` to regenerate both HTML files.

**Start with [Beginner.html](https://github.com/dewansa/tiny-llm/releases/download/v1.1.0/Beginner.html)**. Save the file, then open it in a browser. This illustrated, self-contained reading lesson starts with one prediction and a map of the whole network. Its exercises use the same measured values as the notebook. No installation, instructor or internet connection is needed after download.

**[Get the classroom release](https://github.com/dewansa/tiny-llm/releases/tag/v1.1.0)**. Download **Classroom.zip** for CPU inference and the notebook, or download the self-contained HTML files for a projector. Unzip before opening. No account or server is needed for the saved demonstrations. The source-only checkout can regenerate the HTML and run the tensor lab. Live inference needs the release weights.

| Start here | Contents |
|---|---|
| Beginner.html | Main student tutorial with interactive examples and self-checks |
| Live-route.html | Two-hour plan for presenting the tutorial |
| Teaching-brief.md | Learning goals and criteria for reviewing the lesson |
| Followup.html | Results from longer runs and alternative architectures |
| Guide.html | Instructor script, timing, rehearsal and demo prompts |
| Lesson.html | 47 slides with animated diagrams, speaker notes and measured results |
| Playground.html | Checkpoint rewind, temperature, blind vote, attention and memory |
| Worksheet.html | Printable predictions, diagnostic questions and exit ticket |
| Report.html | Results, costs, benchmark methods and limitations |
| Tensor lab.ipynb and tensor_lab.py | Executed notebook and matching copyable Python cells |
| measurements/ | CSVs, checksums and separate CPU fallback results |
| runs/ | GPU recipe, tokenizer, measurements, samples and selected inference snapshots |

## Run locally

Use Python 3.11 or 3.12. From the directory containing this README, set up a virtual environment as described in [Guide.md](Guide.md). Then run

```bash
python -m pip install -r requirements.txt
python -m unittest tests
python serve.py
```

Visit http://127.0.0.1:8765/ for the live tab. For a console sample use

```bash
python generate.py runs/small/16384.pt "Once upon a time, a curious fox"
```

Checkpoints are FP16 inference snapshots. The CPU model loads weights in FP32. Only load files from trusted sources. Model outputs are raw text from a statistical model and may include odd punctuation, false statements or inappropriate completions.

## Read the code

1. Follow `tensor_lab.py` to build a batch, calculate attention by hand, compare it with the optimized implementation, trace gradients and memorize two examples.
2. Read `model.py` from Config through Attention, Block and GPT. The input embedding is reused for the output projection.
3. Inspect `train.py` for the shifted batch, learning-rate schedule, evaluation, optimizer and snapshot writer. `study.py` controls the paired pilots and passes the selected rate to the three main runs.
4. Inspect `generate.py` for decoding, `evaluate.py` for probes, `benchmark.py` for timing, `replay.py` for additional pilot measurements and `ablate.py` for the intervention controls.

## Reproduce the experiments

Use a fresh working copy. The commands below run on the current computer and do not rent or shut down any hardware. If using a rented GPU, save your artifacts elsewhere and terminate the instance when finished. Use a CUDA installation of PyTorch on a BF16-capable NVIDIA GPU. Training used PyTorch 2.8.0+cu128 on an RTX 4090. Allow several GB of RAM and disk space for documents, tokens, snapshots and traces.

```bash
python -m pip install -r training-requirements.txt
python gpu_data.py --revision f54c09fd23315a6f9c86f9dc80f725de7d8f9c64
python study.py --profile gpu --data gpu_data --out reproduced --steps 16384 --pilot-steps 192
python evaluate.py --root reproduced --output reproduced-results.json
```

Fresh runs write all eight snapshots per size. The kit includes eight Small, six Medium and two Large checkpoints from the initial study, plus one extended checkpoint per size. The pilot screen is completed before training starts. A single failed pilot should be investigated before continuing. Use a fresh output directory for every recipe. The training loop rejects token budgets larger than the available stream. The release does not include optimizer state for resuming a run.

Optional studies write their own JSON files in the current directory, replacing files of the same names. Run them in a separate copy to retain the original results.

```bash
python benchmark.py
python replay.py
python ablate.py
```

The repeated trials re-create the original dataset shuffle and training tokenizer. The GPU data loader reads three pinned original training shards from Hugging Face. It reserves validation and test documents before fitting the tokenizer. It checks the source revision through the returned manifest. Runtime and rounding vary by device. The default fast validation window and final test subset are described in [Report.md](Report.md).

A separate CPU exercise trains much smaller models on the first 100,000 stories of a pinned [Parquet mirror](https://github.com/suhaib0edu/tinystories-dataset/tree/be9b7e56dee21406f753f18fd06fe4da954cb794). Keep the CPU vocabulary and weights together. For a full reproduction use 4,096 steps. For a quick rehearsal try 128 steps and 12 pilot steps.

```bash
python prepare.py --root data --shards 1 --vocab 2048
python study.py --profile cpu --data data --out reproduced-cpu --steps 4096 --pilot-steps 96
```

### Regenerate the lesson

With the original measurements, `python build.py` regenerates the HTML lesson, playground and CSVs from results.json, replay.json, ablation.json and benchmark.json. `python report.py` regenerates the written report and guide. `python notebook.py` rebuilds and executes the notebook in the active Python kernel. To regenerate samples from weights, use `python evaluate.py --root runs --output results-new.json`. Sample caches in the original run folders are for the fixed lesson prompts. Use a fresh directory without samples.json if changing prompts or replacing weights. The presentation text and annotations describe this particular study. Recheck them before substituting new results.

## Sources

- Eldan and Li, [TinyStories](https://arxiv.org/abs/2305.07759) and the [original dataset](https://huggingface.co/datasets/roneneldan/TinyStories). The dataset is downloaded separately. Consult the source dataset card for its terms.
- Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
- Dao et al., [FlashAttention](https://arxiv.org/abs/2205.14135).
- [PyTorch scaled dot-product attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html).
- Teaching inspiration from Andrej Karpathy's [nanoGPT](https://github.com/karpathy/nanoGPT). The classroom implementation and animations are original.

### Follow-up experiment

`python extend.py small` (or `medium`, `large`) expects the release checkpoint and the original GPU data from the pinned command above. It reloads the FP16 weights with a **fresh** AdamW state, warms up to 0.0003 and adds 49,152 updates. This finishes the unread part of the original stream, then shuffles complete blocks on repeated passes. The final count is 1,073,741,824 token presentations per model, including the original run. Compare the first 32,768 familiar positions with the fixed validation positions to spot widening gaps. The first study and its 268M-token charts are frozen separately.

The expanded release adds **Followup.html**, six bonus slides, 10 architecture trials and three extended checkpoints. Run `python generate.py extended/medium/65536.pt "Lily found a box"` for an example. Version 1.0.0 includes CPU inference for the first GPU study. Use the new generate.py when continuing on CUDA. Regenerate the expanded deck using `python supplement.py` after building the first study, then regenerate the reports using `python report.py` and `python followup_report.py`. Raw trace JSON and weights are included in the complete Classroom.zip. The source archive omits the binary weights. The reading tutorial contains its own saved values. It remains unchanged when regenerating the optional slides and playground.
