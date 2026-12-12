"""Build one shared vocabulary and three disjoint streams of token IDs."""
import argparse
import hashlib
import json
import random
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

MIRROR = ("https://raw.githubusercontent.com/suhaib0edu/tinystories-dataset/"
          "be9b7e56dee21406f753f18fd06fe4da954cb794/data/")
END = "<|endoftext|>"


def get_stories(root, shards):
    """Read only the text column. Shuffle after removing exact duplicates."""
    stories = {}
    hashes = {}
    for i in range(shards):
        path = root / f"{i:02}.parquet"
        if not path.exists():
            tmp = path.with_suffix(".part")
            with urllib.request.urlopen(MIRROR + "tinystories_part_" + path.name, timeout=120) as r:
                tmp.write_bytes(r.read())
            pq.ParquetFile(tmp)  # reject incomplete downloads
            tmp.replace(path)
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        for batch in pq.ParquetFile(path).iter_batches(columns=["text"]):
            for story in batch.column(0).to_pylist():
                text = story.replace(END, "").strip()
                if text:
                    stories[text] = None
    texts = list(stories)
    random.Random(123).shuffle(texts)
    return texts, hashes


def fit(stories, size):
    """Start with bytes. Learn which adjacent pieces to merge on training text only."""
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=size, special_tokens=[END],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  show_progress=False)
    tokenizer.train_from_iterator(stories, trainer)
    assert tokenizer.token_to_id(END) == 0
    return tokenizer


def pack(path, tokenizer, texts):
    with path.open("wb") as out:
        for i in range(0, len(texts), 1000):
            batch = tokenizer.encode_batch(texts[i:i+1000])
            ids = [t for story in batch for t in story.ids + [0]]
            np.asarray(ids, dtype="<u2").tofile(out)
    return path.stat().st_size // 2


def prepare(root, shards, vocab):
    root.mkdir(parents=True, exist_ok=True)
    assert 1 <= shards <= 22 and 257 <= vocab <= 65536
    stories, hashes = get_stories(root, shards)
    splits = dict(validation=stories[:2000], test=stories[2000:4000], train=stories[4000:])
    tok = fit(splits["train"][:12000], vocab)
    tok.save(str(root / "tokenizer.json"))
    meta = dict(mirror=MIRROR, sha256=hashes, vocabulary=tok.get_vocab_size(), splits={})
    for name, group in splits.items():
        count = pack(root / (name+".bin"), tok, group)
        meta["splits"][name] = dict(stories=len(group), tokens=count)
        print(name, len(group), count, flush=True)
    (root / "manifest.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("data"))
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--vocab", type=int, default=2048)
    args = p.parse_args()
    prepare(args.root, args.shards, args.vocab)
