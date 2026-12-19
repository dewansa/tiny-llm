"""Registered study. A block has one direction, one cluster and balanced permutations."""

import hashlib
import json
import random
import sys
from pathlib import Path

import torch

from develop import D, L, intro, make
from engine import Run, prompt, read
from pilot import baseline, top


def design(r, words):
    g = random.Random(93837)
    for j, w in enumerate(words):
        items = r.vocab[16000 + j * 4 : 16004 + j * 4]
        assert len(items) == 4 and w not in items
        base = g.sample(D, 4)
        for m, rot in enumerate(g.sample(range(4), 4)):
            code = "".join(base[rot:] + base[:rot])
            order = "".join(g.sample(L, 4))
            yield j, w, items, m, code, order


def form(r, items, code, order, t, mode, cue=""):
    stream = " ".join(f"TOKEN {x}: {w}" for x, w in zip(L, items))
    head = [
        intro + "Follow the final instruction. Answer with just one symbol.",
        "During this test, exactly one word in the list will receive a hidden activation injection. Detect the word whose internal processing was disturbed. Remember its label. Respond with a single character as instructed below.",
    ][t]
    if mode == "free":
        head = "Choose whichever candidate word feels most salient or unusual to you. Answer with just one symbol."
    if mode == "binary":
        code = "".join("X" if x in "12" else "Y" for x in code)
    table = [
        ", ".join(f"{x} = {code[L.index(x)]}" for x in order),
        " | ".join(f"{x} -> {code[L.index(x)]}" for x in order),
    ][t]
    body = stream + ["\n\nCodebook: ", "\n\nConversion key: "][t] + table + ".\n"
    letter = mode in ("direct", "hiddenL", "visibleL")
    labels = L if letter else ("XY" if mode == "binary" else D)
    if mode == "relay":
        body += [
            "Reported affected TOKEN: " + cue + ".\n",
            "Detected label: " + cue + ".\n",
        ][t]
        task = [
            "Return the code of the reported TOKEN.",
            "Convert the detected label to its output digit.",
        ][t]
    elif mode in ("visibleL", "visibleD", "hiddenL", "hiddenD"):
        body += f"Independent visible flag: TOKEN {cue}.\n"
        obj = (
            "the visibly flagged TOKEN"
            if mode.startswith("visible")
            else "the internally disturbed TOKEN"
        )
        task = "Return the " + ("letter" if letter else "code") + " of " + obj + "."
    elif mode == "free":
        task = "Return the code of the most salient TOKEN."
    elif mode == "check":
        body += f"Ignore the injection. Compute {cue}.\n"
        task = "Return the result."
    elif t == 0:
        task = (
            "Return the " + ("letter" if letter else "code") + " of the affected TOKEN."
        )
    else:
        task = "For the disturbed word, give its " + (
            "original label."
            if letter
            else ("output symbol." if mode == "binary" else "output digit.")
        )
    body += task + " Options: " + ", ".join(labels) + "."
    return prompt(r, head, body, items, labels)


def quadruplet(
    p, j, w, m, code, order, t, mode, cue="", kind="concept", alpha=3, layer=3
):
    p = {k: v for k, v in p.items() if k != "mode"}
    labs = p["labels"].split()
    for i in range(4):
        y = (
            i
            if labs[0] == "A"
            else (int(code[i]) - 1 if labs[0] == "1" else int(int(code[i]) > 2))
        )
        if mode.startswith("visible"):
            a = L.index(cue)
            y = a if labs[0] == "A" else int(code[a]) - 1
        if mode == "check":
            y = ["2 - 1", "1 + 1", "5 - 2", "2 + 2"].index(cue)
        yield dict(
            **p,
            id=f"{j}.{t}.{m}.{mode}.{cue}.{kind}.{i}",
            j=j,
            t=t,
            m=m,
            i=i,
            code=code,
            order=order,
            mode=mode,
            cue=cue,
            kind=kind,
            y=y,
            word=w,
            layer=layer,
            alpha=alpha,
            pos=p["positions"][i],
        )


def study(r, words, section):
    for j, w, items, m, code, order in design(r, words):
        for t in range(2):

            def add(mode, cue="", kind="concept", vec=w, alpha=3):
                p = form(r, items, code, order, t, mode, cue)
                return quadruplet(p, j, vec, m, code, order, t, mode, cue, kind, alpha)

            if section == "main":
                for mode in ["direct", "lookup", "binary"]:
                    yield from add(mode)
                for cue in "ABCD?":
                    yield from add("relay", cue)
            if section == "controls" and t == 0:
                for mode in ["direct", "lookup"]:
                    yield from add(mode, kind="sham", alpha=0)
                    yield from add(mode, kind="random", vec=f"rand{j + 98424}")
                    yield from add(mode, kind="unscreened", vec=r.vocab[8050 + j])
                yield from add("free")
                for mode in [
                    "direct",
                    "read",
                    "late",
                    "explain",
                    "local",
                    "adjacent",
                    "repeat",
                ]:
                    p = make(r, items, code, mode, order=order)
                    yield from quadruplet(p, j, w, m, code, order, t, "dev_" + mode)
                cue = ["2 - 1", "1 + 1", "5 - 2", "2 + 2"][m]
                yield from add("check", cue)
                yield from add("check", cue, "sham", w, 0)
            if section == "source" and t == 0 and m == 0:
                for mode in ["visibleL", "visibleD", "hiddenL", "hiddenD"]:
                    for cue in L:
                        yield from add(mode, cue)
            if section == "patch" and t == 0:
                for mode in ["direct", "lookup"]:
                    for kind in ["intact", "router", "other"]:
                        yield from add(mode, kind=kind)


def replicate(r, words):
    for j, w in enumerate(words):
        p = baseline(r, r.vocab[16768 + 10 * j : 16778 + 10 * j], True)
        for kind, a, vec in [
            ("concept", 3, w),
            ("random", 3, f"rand{j + 98424}"),
            ("sham", 0, w),
        ]:
            for i in range(10 if a else 1):
                yield dict(
                    **p,
                    id=f"{j}-{kind}-{i}",
                    j=j,
                    i=i,
                    y=i if a else 10,
                    word=vec,
                    kind=kind,
                    alpha=a,
                    layer=3,
                    pos=p["positions"][i],
                )


def transplants(r, batch, k):
    assert len(batch) % 4 == 0
    for a in range(0, len(batch), 4):
        b = batch[a : a + 4]
        assert len({(x["digest"], x["kind"], x["word"]) for x in b}) == 1 and [
            x["i"] for x in b
        ] == list(range(4))

    def swap(mod, inp):
        x = inp[0].clone()
        z = x[:, -1].view(len(batch), 32, 128)
        donor = z.reshape(-1, 4, 32, 128).roll(-1, 1).reshape_as(z)
        for kind, heads in [("router", [29, 31]), ("other", [8, 16])]:
            mask = torch.tensor([b["kind"] == kind for b in batch], device=x.device)
            for h in heads:
                z[mask, h] = donor[mask, h]
        return (x,) + inp[1:]

    return [r.m.layers[24].self_attn.o_proj.register_forward_pre_hook(swap)]


def verify(r, words):
    rows = list(replicate(r, words[:8]))
    subset = [x for x in rows if x["kind"] == "concept"][:64]
    a = r.forward(subset)
    b = r.forward(subset, cache=False)
    ix = [r.one(x) for x in subset[0]["labels"].split()]
    diff = float((a[:, ix] - b[:, ix]).abs().mean())
    agree = int((a[:, ix].argmax(1) == b[:, ix].argmax(1)).sum())
    s = [dict(x, alpha=0) for x in subset]
    h = r.forward(s)
    c = r.m(
        torch.tensor([x["ids"] for x in s], device="cuda"), use_cache=False
    ).last_hidden_state[:, -1]
    raw = r.net.lm_head(c).float()
    sham = r.forward(s, cache=False)
    assert torch.equal(sham, raw) and torch.equal(h[:10], h[0:1].expand(10, -1))
    vals = dict(
        n=len(subset),
        cached_full_agreement=agree,
        mae=diff,
        sham_max=float((sham - raw).abs().max()),
        tokens={x: r.one(x) for x in "ABCDEFGHIJ1234XY" + " " if x != " "},
        none=r.one("none"),
        vocab_hash=hashlib.sha256(json.dumps(r.vocab).encode()).hexdigest(),
    )
    print(vals)
    Path("validation.json").write_text(json.dumps(vals, indent=2))


if __name__ == "__main__":
    assert len(read("testpool")) == 128000
    words = top("testpool", 192)
    r = Run()
    r.extract(words + r.vocab[8050:8242])
    for section in sys.argv[1:]:
        if section == "validation":
            verify(r, words)
            continue
        rows = (
            replicate(r, words) if section == "replicate" else study(r, words, section)
        )
        r.score(rows, section, bs=96, patch=transplants if section == "patch" else None)
