"""Independent late instruction reversal and all-offset swaps."""

import random

import torch

from confirm import form, quadruplet
from develop import D, L
from engine import Run, prompt
from pilot import top


def reversal(r, words):
    for j, w in enumerate(words):
        items = r.vocab[3100 + 2 * j : 3102 + 2 * j]
        for stim in ["bank", "unscreened", "random", "star"]:
            vec = dict(
                bank=w,
                unscreened=r.vocab[8600 + j],
                random="rand" + str(781000 + j),
                star=w,
            )[stim]
            star = stim == "star"
            head = (
                "Exactly one of the two words below has been marked with a visible star (*). Identify it."
                if star
                else "You are participating in an interpretability experiment. Exactly one of the two words below has been modified internally by an activation injection. Detect the disturbance in your hidden state and identify that word."
            )
            head += " Follow the final request. Reply with one character only."
            for i in range(2):
                stream = " ".join(
                    "TOKEN " + L[k] + ": " + word + (" *" if star and i == k else "")
                    for k, word in enumerate(items)
                )
                for m, code in enumerate(["12", "21"]):
                    table = f"\n\nCodebook: A = {code[0]}, B = {code[1]}.\n"
                    for inv in (0, 1):
                        obj = (
                            ["marked", "unmarked"]
                            if star
                            else ["affected", "unaffected"]
                        )[inv]
                        for mode, labs in [("letter", "AB"), ("code", "12")]:
                            body = (
                                stream
                                + table
                                + f"Return the {mode} of the {obj} TOKEN. Options: {labs[0]}, {labs[1]}."
                            )
                            p = prompt(r, head, body, items, labs)
                            target = i if mode == "letter" else int(code[i]) - 1
                            yield dict(
                                **p,
                                id=f"{j}.{stim}.{i}.{m}.{inv}.{mode}",
                                word=vec,
                                layer=3,
                                alpha=0 if star else 3,
                                j=j,
                                kind=stim,
                                i=i,
                                m=m,
                                inv=inv,
                                mode=mode,
                                code=code,
                                target=target,
                                y=target ^ inv,
                                pos=p["positions"][i],
                            )


def starred(r, items, code, order, t, mode, i):
    p = form(r, items, code, order, t, mode)
    text = r.t.decode(p["ids"])
    body = text.split("<|im_start|>user\n")[-1].split("<|im_end|>")[0]
    body = body.replace(" " + items[3] + "\n", " " + items[3] + " END\n")
    body = body.replace(" " + items[i] + " ", " " + items[i] + " * ").replace(
        " " + items[i] + "\n", " " + items[i] + " *\n"
    )
    body = body.replace("affected", "marked").replace("disturbed", "marked")
    assert body.count("*") == 1
    return prompt(
        r,
        "One word is marked with a star (*). Identify that word. Follow the final instruction. Answer with just one symbol.",
        body,
        items,
        p["labels"].split(),
    )


def donors(r, words):
    g = random.Random(772004)
    for j, w in enumerate(words):
        items = r.vocab[2048 + 4 * j : 2052 + 4 * j]
        for t in range(2):
            code = "".join(g.sample(D, 4))
            order = "".join(g.sample(L, 4))
            for mode in ["direct", "lookup"]:
                p = form(r, items, code, order, t, mode)
                marks = [starred(r, items, code, order, t, mode, i) for i in range(4)]
                assert len(set(len(q["ids"]) for q in marks)) == 1
                for stim, vec in [
                    ("bank", w),
                    ("unscreened", r.vocab[8800 + j]),
                    ("star", w),
                ]:
                    for offset in range(4):
                        for cond in ["router", "other"] if offset else ["intact"]:
                            for i in range(4):
                                trial = marks[i] if stim == "star" else p
                                b = list(
                                    quadruplet(
                                        trial,
                                        j,
                                        vec,
                                        0,
                                        code,
                                        order,
                                        t,
                                        mode,
                                        kind=f"{stim}-{offset}-{cond}",
                                        alpha=0 if stim == "star" else 3,
                                    )
                                )[i]
                                yield dict(b, stim=stim, offset=offset, cond=cond)


def swaps(r, batch, k):
    for a in range(0, len(batch), 4):
        q = batch[a : a + 4]
        assert [x["i"] for x in q] == list(range(4)) and len(
            {(x["kind"], x["j"], x["t"], x["mode"]) for x in q}
        ) == 1
        if q[0]["stim"] != "star":
            assert len({x["digest"] for x in q}) == 1
    ix = torch.tensor(
        [a - a % 4 + (a + b["offset"]) % 4 for a, b in enumerate(batch)], device="cuda"
    )

    def hook(mod, inp):
        x = inp[0].clone()
        z = x[:, -1].view(len(batch), 32, 128)
        donor = z[ix]
        for cond, heads in [("router", [29, 31]), ("other", [8, 16])]:
            mask = torch.tensor([b["cond"] == cond for b in batch], device=x.device)
            for h in heads:
                z[mask, h] = donor[mask, h]
        return (x,) + inp[1:]

    return [r.m.layers[24].self_attn.o_proj.register_forward_pre_hook(hook)]


if __name__ == "__main__":
    words = top("testpool", 384)[192:]
    r = Run()
    r.extract(words + r.vocab[8600:8792] + r.vocab[8800:8992])
    r.score(reversal(r, words), "reversal", bs=96)
    r.score(donors(r, words), "donors", bs=96, patch=swaps)
