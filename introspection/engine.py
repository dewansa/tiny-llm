"""First-token causal interventions. All layer and token indices zero-based."""

import hashlib
import json
import random
import re
import time
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REV = "cdbee75f17c01a7cc42f958dc650907174af0554"
torch.set_grad_enabled(False)
torch.manual_seed(8073)


class Run:
    def __init__(self, model=MODEL, revision=REV):
        self.start = time.time()
        from huggingface_hub import snapshot_download

        local = snapshot_download(
            model,
            revision=revision,
            allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"],
        )
        self.t = AutoTokenizer.from_pretrained(local)
        self.net = AutoModelForCausalLM.from_pretrained(
            local, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa"
        ).eval()
        self.m = self.net.model
        vocab = sorted(
            set(w[1:] for w in self.t.get_vocab() if re.fullmatch("Ġ[a-z]{4,9}", w))
        )
        self.vocab = [w for w in vocab if len(self.enc(" " + w)) == 1]
        random.Random(84937).shuffle(self.vocab)
        print(
            model,
            revision,
            torch.__version__,
            len(self.vocab),
            self.vocab[:4],
            flush=True,
        )
        self.cache = {}
        self.dirs = {}

    @lru_cache(maxsize=40000)
    def enc(self, s):
        return self.t.encode(s, add_special_tokens=False)

    def one(self, s):
        (x,) = self.enc(s)
        return x

    def chat(self, *messages):
        return self.t.apply_chat_template(
            [dict(role=r, content=x) for r, x in messages],
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=False,
        )

    def extract(self, words, layers=(3,), base=2048):
        targets = self.vocab[:base] + list(words)
        assert len(set(targets)) == len(targets)
        tokens = [self.enc(self.chat(("user", f"Tell me about {w}."))) for w in targets]
        assert len(set(map(len, tokens))) == 1
        saved = defaultdict(list)

        class Done(Exception):
            pass

        def save(l):
            def hook(_, inp, out):
                h = out if torch.is_tensor(out) else out[0]
                saved[l].append(h[:, -1].float().clone())
                if l == max(layers):
                    raise Done

            return hook

        handles = [self.m.layers[l].register_forward_hook(save(l)) for l in layers]
        for i in range(0, len(tokens), 128):
            try:
                self.m(
                    torch.tensor(tokens[i : i + 128], device="cuda"), use_cache=False
                )
            except Done:
                pass
        for h in handles:
            h.remove()
        for l, rows in saved.items():
            a = torch.cat(rows)
            v = F.normalize(a[base:] - a[:base].mean(0))
            for word, x in zip(words, v):
                self.dirs[l, word] = x
        print("extracted", len(words), layers, round(time.time() - self.start, 1))

    def vector(self, l, w):
        if re.fullmatch(r"rand[0-9]+", w):
            g = torch.Generator(device="cuda").manual_seed(int(w[4:]))
            return F.normalize(
                torch.randn(self.net.config.hidden_size, generator=g, device="cuda"),
                dim=0,
            )
        return self.dirs[l, w]

    def prefix(self, tokens, n):
        # Only the common pre-intervention prefix can be shared. Recreate mutable cache per batch.
        if tokens not in self.cache:
            if len(self.cache) >= 6:
                self.cache.clear()
            c = self.m(
                torch.tensor([tokens], device="cuda"), use_cache=True
            ).past_key_values
            self.cache[tokens] = c.to_legacy_cache()
        return DynamicCache.from_legacy_cache(
            tuple(
                tuple(x.expand(n, -1, -1, -1) for x in pair)
                for pair in self.cache[tokens]
            )
        )

    def forward(self, batch, layer=3, patch=None, cache=True, keep=False):
        # Each item has token ids, prefix length, injection column, vector name and multiplier.
        k = batch[0]["k"] if cache else 0
        ids = torch.tensor([b["ids"][k:] for b in batch], device="cuda")
        n = len(batch)
        tag = tuple(batch[0]["ids"][:k])
        assert all(tuple(b["ids"][:k]) == tag and b["pos"] >= k for b in batch)
        past = self.prefix(tag, n) if k else None
        i = torch.arange(n, device="cuda")
        j = torch.tensor([b["pos"] - k for b in batch], device="cuda")
        v = torch.stack([self.vector(layer, b["word"]) for b in batch])
        alpha = torch.tensor([b["alpha"] for b in batch], device="cuda")[:, None]

        def inject(_, inp, out):
            h = out if torch.is_tensor(out) else out[0]
            a = h[i, j].float()
            h[i, j] = (a + alpha * a.norm(dim=-1, keepdim=True) * v).to(h.dtype)

        hooks = (
            [] if layer < 0 else [self.m.layers[layer].register_forward_hook(inject)]
        )
        if patch is not None:
            hooks.extend(patch(self, batch, k))
        try:
            result = self.m(ids, use_cache=bool(k) or keep, past_key_values=past)
            if keep:
                return result.past_key_values.to_legacy_cache()
            h = result.last_hidden_state[:, -1, :]
            y = self.net.lm_head(h).float()
        finally:
            for hook in hooks:
                hook.remove()
        return y

    def score(self, rows, name, bs=64, patch=None):
        path = Path("raw", name + ".jsonl")
        path.parent.mkdir(exist_ok=True)
        seen = set()
        if path.exists():
            with path.open("rb+") as f:
                while line := f.readline():
                    if not line.endswith(b"\n"):
                        f.seek(-len(line), 1)
                        f.truncate()
                        break
                    seen.add(json.loads(line)["id"])
        groups = defaultdict(list)
        for b in rows:
            if b["id"] in seen:
                continue
            groups[
                b["layer"], tuple(b["ids"][: b["k"]]), len(b["ids"]), b["labels"]
            ].append(b)
        total = sum(map(len, groups.values()))
        print(name, total, "groups", len(groups), flush=True)
        count = 0
        with path.open("a") as f:
            for (l, _, _, labels), group in groups.items():
                ix = [self.one(s) for s in labels.split()]
                for a in range(0, len(group), bs):
                    batch = group[a : a + bs]
                    y = self.forward(batch, l, patch)
                    out = torch.cat(
                        (
                            y[:, ix],
                            y.logsumexp(1, keepdim=True),
                            y.argmax(1, keepdim=True),
                        ),
                        1,
                    ).tolist()
                    for b, z in zip(batch, out):
                        row = {k: v for k, v in b.items() if k != "ids"}
                        row.update(z=z[:-2], lse=round(z[-2], 6), greedy=int(z[-1]))
                        f.write(json.dumps(row, separators=(",", ":")) + "\n")
                    f.flush()
                    count += len(batch)
                    if count == total or a % 1024 == 0:
                        print(
                            name, count, round(time.time() - self.start, 1), flush=True
                        )


def prompt(r, sys, body, items, labels):
    text = r.chat(("system", sys), ("assistant", "Understood."), ("user", body))
    ids = r.enc(text)
    k = len(r.enc(text[: text.rindex(body)]))
    assert ids[:k] == r.enc(text[: text.rindex(body)])
    pos = [ids.index(r.one(" " + w), k) for w in items]
    assert pos == sorted(set(pos))
    return dict(
        ids=ids,
        k=k,
        positions=pos,
        labels=" ".join(labels),
        digest=hashlib.sha256(str(ids).encode()).hexdigest()[:16],
    )


def read(name):
    return [
        json.loads(x) for x in Path("raw", name + ".jsonl").read_text().splitlines()
    ]
