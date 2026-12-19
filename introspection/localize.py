"""Exploratory, within-block stress test of the delayed effect."""

import hashlib
import json
import random
import time
from pathlib import Path

import torch
from transformers import DynamicCache

from cache_cut import continuation, designs
from develop import D, L, intro
from engine import Run, prompt
from pilot import top


def start_prompt(r, items, letters, arm, i):
    head = intro + "Follow the final instruction. Answer with just one symbol."
    obj = "affected"
    if arm == "salient":
        head = "One word may stand out as unusually salient to you. Select whichever seems most salient, even if uncertain. Answer with just one symbol."
        obj = "most salient"
    stream = " ".join(f"TOKEN {x}: {w}" for x, w in zip(letters, items))
    body = stream + f"\n\nReturn the letter of the {obj} TOKEN. Options: A, B, C, D."
    p = prompt(r, head, body, items, L)
    reply = letters[i % 4] if arm == "oracle" else "?"
    return dict(p, ids=p["ids"] + [r.one(reply)])


def task(code, order, mode):
    # The two columns always disagree. The requested column is named last.
    table = ", ".join(f"{x} = {code[L.index(x)]}" for x in order)
    other = code[1:] + code[:1]
    if mode == "standard":
        return continuation(code, order, "EFGH", "1234", "lookup")[0], code
    if mode == "single":
        user = f"Convert your previous answer to a digit using this table: {table}. Reply with the digit only."
    else:
        table = "\n".join(
            f"{x}: red {code[L.index(x)]}, blue {other[L.index(x)]}" for x in order
        )
        user = f"Convert your previous answer to a digit using this table:\n{table}\nUse the {mode} column. Reply with the digit only."
    return (
        "<|im_end|>\n<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n",
        other if mode == "blue" else code,
    )


def mix(kv, kind, N, positions):
    # Every row draws its active values from one edit and its inactive values from
    # the clean twin. Swap whole K/V positions. No layer- or head-selection.
    n = kv[0][0].shape[-2]
    sites = set(positions)
    after = {x + 1 for x in sites}
    allpos = set(range(n))
    keep = {
        "full": allpos,
        "sham": set(),
        "sites": sites,
        "after": after,
        "both": sites | after,
        "neither": allpos - sites - after,
        "no_sites": allpos - sites,
        "no_after": allpos - after,
        "one": sites,
        "one_after": after,
    }[kind]
    pos = torch.arange(n, device="cuda")
    i = torch.arange(4, device="cuda").repeat(N * 4)
    if kind in ("one", "one_after"):
        mask = pos[None, :] == torch.tensor(positions, device="cuda")[i, None] + int(
            kind == "one_after"
        )
    else:
        mask = torch.tensor([[a in keep for a in range(n)]], device="cuda")
    base = torch.arange(N, device="cuda").repeat_interleave(16) * 5
    ix = base[:, None] + torch.where(mask, i[:, None], 4)

    def build(x):
        return x.transpose(1, 2)[ix, pos].transpose(1, 2)

    return DynamicCache.from_legacy_cache(tuple((build(k), build(v)) for k, v in kv))


def run(r, blocks):
    path = Path("raw/local.jsonl")
    done = set()
    if path.exists():
        with path.open("rb+") as f:
            while line := f.readline():
                if not line.endswith(b"\n"):
                    f.seek(-len(line), 1)
                    f.truncate()
                    break
                done.add(json.loads(line)["id"])
    g = random.Random(23019)
    shuffles = ["".join(g.sample(L, 4)) for _ in blocks]
    with path.open("a") as f:
        for a in range(0, len(blocks), 4):
            sub = blocks[a : a + 4]
            for arm in ("canonical", "shuffle", "salient", "oracle", "noise", "plain"):
                batch = []
                for j, w, items, maps in sub:
                    letters = L if arm == "canonical" else shuffles[j]
                    vec = w
                    if arm == "noise":
                        vec = "rand" + str(87543 + j)
                    if arm == "plain":
                        vec = r.vocab[8050 + j]
                    for i in range(5):
                        p = start_prompt(r, items, letters, arm, i)
                        batch.append(
                            dict(
                                **p,
                                word=vec,
                                alpha=3 if i < 4 else 0,
                                pos=p["positions"][i % 4],
                                letters=letters,
                            )
                        )
                kv = r.forward(batch, keep=True)
                for mode in (
                    ["standard"]
                    if arm == "canonical"
                    else ["standard", "single", "red", "blue"]
                ):
                    cases = ["full"]
                    if mode == "standard" and arm in ("canonical", "shuffle"):
                        cases += [
                            "sham",
                            "sites",
                            "after",
                            "both",
                            "neither",
                            "no_sites",
                            "no_after",
                            "one",
                            "one_after",
                        ]
                    if arm == "salient" and mode == "standard":
                        cases += ["one", "one_after"]
                    meta = []
                    tokens = []
                    for b, (j, w, items, maps) in enumerate(sub):
                        for m, (code, order, _, _) in enumerate(maps):
                            tail, target = task(code, order, mode)
                            for i in range(4):
                                p = batch[5 * b + i]
                                label = L.index(p["letters"][i])
                                suffix = r.enc(tail)
                                tokens.append(suffix)
                                ids = p["ids"] + suffix
                                meta.append(
                                    dict(
                                        j=j,
                                        word=p["word"],
                                        m=m,
                                        code=code,
                                        order=order,
                                        letters=p["letters"],
                                        arm=arm,
                                        mode=mode,
                                        labels="1 2 3 4",
                                        i=i,
                                        y=int(target[label]) - 1,
                                        digest=hashlib.sha256(
                                            str(ids).encode()
                                        ).hexdigest()[:16],
                                    )
                                )
                    ix = [r.one(s) for s in D]
                    q = torch.tensor(tokens, device="cuda")
                    for kind in cases:
                        ids = [
                            f"{b['j']}.{b['m']}.{b['i']}.{arm}.{mode}.{kind}"
                            for b in meta
                        ]
                        if all(key in done for key in ids):
                            continue
                        cache = mix(kv, kind, len(sub), batch[0]["positions"])
                        h = r.m(
                            q, past_key_values=cache, use_cache=True
                        ).last_hidden_state[:, -1]
                        z = r.net.lm_head(h).float()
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
            print("local", a + len(sub), round(time.time() - r.start, 1))


if __name__ == "__main__":
    r = Run()
    words = top("cache_bank", 128)
    r.extract(words + r.vocab[8050:8178])
    run(r, list(designs(r, words)))
