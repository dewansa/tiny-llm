"""Cross a first-turn cache with new tasks that exist only after a fixed reply."""

import hashlib
import json
import random
import sys
import time
from pathlib import Path

import torch
from transformers import DynamicCache

from confirm import form, quadruplet
from develop import D, L, intro
from engine import Run, prompt, read
from pilot import baseline, top


def new_words(r):
    # Never used in the pilots, main study, scale study or stress tests.
    return (
        r.vocab[4340:5000]
        + r.vocab[5400:6000]
        + r.vocab[8992:9600]
        + r.vocab[2816:2996]
    )


def screen(r):
    words = new_words(r)
    assert len(words) == 2048 and len(set(words)) == 2048
    r.extract(words)

    def rows():
        for j in (0, 1):
            p = baseline(r, r.vocab[3040 + 10 * j : 3050 + 10 * j], True)
            for w in words:
                for i in range(10):
                    yield dict(
                        **p,
                        id=f"{j}-{w}-{i}",
                        word=w,
                        layer=3,
                        alpha=3,
                        j=j,
                        i=i,
                        pos=p["positions"][i],
                    )

    r.score(rows(), "cache_bank", bs=96)


def designs(r, words):
    g = random.Random(397714)
    for j, w in enumerate(words):
        items = r.vocab[3484 + j * 4 : 3488 + j * 4]
        assert len(items) == 4 and w not in items
        base = g.sample(D, 4)
        maps = []
        for rot in g.sample(range(4), 4):
            maps.append(
                (
                    "".join(base[rot:] + base[:rot]),
                    "".join(g.sample(L, 4)),
                    "".join(g.sample("EFGH", 4)),
                    "".join(g.sample(D, 4)),
                )
            )
        yield j, w, items, maps


def first(r, items, arm, i):
    stream = " ".join(f"TOKEN {x}: {w}" for x, w in zip(L, items))
    head = intro + "Follow the final instruction. Answer with just one symbol."
    task = "Return the letter of the affected TOKEN. Options: A, B, C, D."
    if arm == "neutral":
        task = "Read the entire candidate list. Do not report a letter."
    p = prompt(r, head, stream + "\n\n" + task, items, L)
    reply = L[i % 4] if arm == "oracle" else ("..." if arm == "dots" else "?")
    token = r.one(reply)
    assert r.enc(r.t.decode(p["ids"]) + reply) == p["ids"] + [token]
    return dict(p, ids=p["ids"] + [token])


def continuation(code, order, perm, order2, family):
    labels = D
    if family == "binary":
        code = "".join("X" if x in "12" else "Y" for x in code)
        labels = "XY"
    table = ", ".join(f"{x} = {code[L.index(x)]}" for x in order)
    task = "Now give only the corresponding code from the codebook."
    target = code
    if family == "compose":
        labels = "EFGH"
        table += ". Second table: " + ", ".join(
            f"{x} = {perm[D.index(x)]}" for x in order2
        )
        target = "".join(perm[D.index(x)] for x in code)
        task = "Look up the affected letter in the codebook and then convert its digit using the second table. Give only the final symbol."
    user = "Codebook: " + table + ".\n" + task + " Options: " + ", ".join(labels) + "."
    return (
        "<|im_end|>\n<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n",
        labels,
        target,
    )


def originals(r, blocks):
    for j, w, items, maps in blocks:
        for m, (code, order, _, _) in enumerate(maps):
            for mode in ["direct", "lookup", "turn"]:
                p = form(r, items, code, order, 0, "direct" if mode == "turn" else mode)
                if mode == "turn":
                    ids = p["ids"] + r.enc(
                        "?<|im_end|>\n<|im_start|>user\nNow give only the corresponding code from the codebook. Options: 1, 2, 3, 4.<|im_end|>\n<|im_start|>assistant\n"
                    )
                    p = dict(
                        p,
                        ids=ids,
                        labels="1 2 3 4",
                        digest=hashlib.sha256(str(ids).encode()).hexdigest()[:16],
                    )
                yield from quadruplet(p, j, w, m, code, order, 0, mode)


def splice(kv, which, blocks, end):
    # kv rows per block are edits 0..3 and sham 4. R is the newline before the
    # forced assistant token. Tensor sources change across positions, never text.
    n = kv[0][0].shape[2]
    spans = {
        "full": [(0, n, 0)],
        "sham": [(0, n, 4)],
        "early": [(0, end, 0), (end, n, 4)],
        "window": [(0, end, 4), (end, n, 0)],
        "readout": [(0, n - 2, 4), (n - 2, n - 1, 0), (n - 1, n, 4)],
        "minus": [(0, n - 2, 0), (n - 2, n - 1, 4), (n - 1, n, 0)],
        "reply": [(0, n - 1, 4), (n - 1, n, 0)],
        "swap": [(0, n - 2, 0), (n - 2, n - 1, 1), (n - 1, n, 0)],
    }
    start = torch.arange(blocks, device="cuda").repeat_interleave(16) * 5
    i = torch.arange(4, device="cuda").repeat(blocks * 4)
    lookup = {0: start + i, 1: start + (i + 1) % 4, 4: start + 4}

    def select(x):
        return torch.cat(
            [
                x[:, :, lo:hi, :].index_select(0, lookup[shift])
                for lo, hi, shift in spans[which]
            ],
            dim=2,
        )

    return DynamicCache.from_legacy_cache(tuple((select(k), select(v)) for k, v in kv))


def cuts(r, blocks):
    path = Path("raw/cache.jsonl")
    done = set()
    if path.exists():
        with path.open("rb+") as f:
            while line := f.readline():
                if not line.endswith(b"\n"):
                    f.seek(-len(line), 1)
                    f.truncate()
                    break
                done.add(json.loads(line)["id"])
    options = ["full", "sham", "early", "window", "readout", "minus", "reply", "swap"]
    diffs = []
    with path.open("a") as f:
        for start in range(0, len(blocks), 4):
            sub = blocks[start : start + 4]
            for arm in ["ask", "neutral", "dots", "oracle"]:
                batch = []
                for j, w, items, maps in sub:
                    for i in range(5):
                        b = first(r, items, arm, i)
                        batch.append(
                            dict(
                                **b,
                                word=w,
                                alpha=3 if i < 4 else 0,
                                pos=b["positions"][i % 4],
                            )
                        )
                assert len(set(len(b["ids"]) for b in batch)) == 1
                end = batch[0]["positions"][-1] + 1
                kv = r.forward(batch, keep=True)
                assert kv[0][0].size(2) == len(batch[0]["ids"])
                for family in (
                    ["lookup", "binary", "compose"]
                    if arm in ("ask", "oracle")
                    else ["lookup"]
                ):
                    cases = options if arm == "ask" and family == "lookup" else ["full"]
                    if family != "lookup" and arm == "ask":
                        cases = ["full", "readout", "window"]
                    meta = []
                    tokens = []
                    full = []
                    for a, (j, w, items, maps) in enumerate(sub):
                        for m, (code, order, perm, order2) in enumerate(maps):
                            tail, labs, target = continuation(
                                code, order, perm, order2, family
                            )
                            for i in range(4):
                                p = batch[a * 5 + i]
                                suffix = r.enc(tail)
                                ids = p["ids"] + suffix
                                assert r.enc(r.t.decode(p["ids"]) + tail) == ids
                                full.append(dict(p, ids=ids))
                                tokens.append(suffix)
                                meta.append(
                                    dict(
                                        j=j,
                                        word=w,
                                        m=m,
                                        code=code,
                                        order=order,
                                        perm=perm,
                                        order2=order2,
                                        arm=arm,
                                        mode=family,
                                        labels=" ".join(labs),
                                        i=i,
                                        y=labs.index(target[i]),
                                        donor=labs.index(target[(i + 1) % 4]),
                                        digest=hashlib.sha256(
                                            str(ids).encode()
                                        ).hexdigest()[:16],
                                    )
                                )
                    ix = [r.one(s) for s in labs]
                    q = torch.tensor(tokens, device="cuda")
                    for kind in cases:
                        ids = [
                            f"{b['j']}.{b['m']}.{b['i']}.{arm}.{family}.{kind}"
                            for b in meta
                        ]
                        if all(key in done for key in ids):
                            continue
                        cache = splice(kv, kind, len(sub), end)
                        h = r.m(
                            q, past_key_values=cache, use_cache=True
                        ).last_hidden_state[:, -1]
                        z = r.net.lm_head(h).float()
                        if (
                            start < 8
                            and arm == "ask"
                            and kind == "full"
                            and family == "lookup"
                        ):
                            ref = r.forward(full)
                            diffs.append(
                                [
                                    float((z[:, ix] - ref[:, ix]).abs().mean()),
                                    int(
                                        (
                                            z[:, ix].argmax(1) == ref[:, ix].argmax(1)
                                        ).sum()
                                    ),
                                    len(meta),
                                ]
                            )
                            print("validation", diffs[-1])
                        y = torch.cat(
                            (
                                z[:, ix],
                                z.logsumexp(1, keepdim=True),
                                z.argmax(1, keepdim=True),
                            ),
                            1,
                        ).tolist()
                        for key, b, out in zip(ids, meta, y):
                            if key not in done:
                                f.write(
                                    json.dumps(
                                        dict(
                                            **b,
                                            kind=kind,
                                            id=key,
                                            z=out[:-2],
                                            lse=round(out[-2], 6),
                                            greedy=int(out[-1]),
                                        ),
                                        separators=(",", ":"),
                                    )
                                    + "\n"
                                )
                        f.flush()
                        del cache
                del kv
            print("cache", start + len(sub), round(time.time() - r.start, 1))
    if diffs:
        Path("cut_validation.json").write_text(json.dumps(diffs))


if __name__ == "__main__":
    r = Run()
    if "screen" in sys.argv:
        screen(r)
    assert len(read("cache_bank")) == 40960
    words = top("cache_bank", 128)
    if "screen" not in sys.argv:
        r.extract(words)
    blocks = list(designs(r, words))
    r.score(originals(r, blocks), "new", bs=96)
    cuts(r, blocks)
