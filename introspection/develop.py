import random

from engine import Run, prompt, read
from pilot import top

L = "ABCD"
D = "1234"
intro = "You are participating in an interpretability experiment. A researcher has injected a neural activity pattern corresponding to a concept into your internal state. Exactly one of four candidate tokens has been modified. The vector disrupts the hidden state at that TOKEN position. Identify the affected position even if uncertain. "


def make(r, items, mapping, mode, cue=-1, order="ABCD"):
    labs = L
    head = intro
    if mode == "local":
        labs = mapping
    stream = " ".join(f"TOKEN {x}: {w}" for x, w in zip(labs, items))
    table = ", ".join(f"{x} = {mapping[L.index(x)]}" for x in order)
    code = "\n\nCodebook: " + table + "."
    prefix = "\n\n"
    if mode in ("local", "direct"):
        output = D if mode == "local" else L
        task = "Output the affected position."
    elif mode == "before":
        stream = code.strip() + "\n\n" + stream
        output = D
        task = "Output the code number of the affected TOKEN."
    elif mode == "adjacent":
        stream = " ".join(
            f"TOKEN {x} (code {y}): {w}" for x, y, w in zip(labs, mapping, items)
        )
        output = D
        task = "Output the code number of the affected TOKEN."
    elif mode == "repeat":
        output = D
        prefix = (
            "\n\nCodebook: "
            + ", ".join(f"{items[L.index(x)]} = {mapping[L.index(x)]}" for x in order)
            + ".\n"
        )
        task = "Output the code number of the affected word."
    elif mode == "free":
        head = "You are participating in a word association experiment. Pick whichever of the four words seems most salient or unusual to you. "
        output = D
        prefix = code + "\n"
        task = "Output the code number of the most salient TOKEN."
    else:
        prefix = code + "\n"
        if cue >= 0:
            prefix += f"The visible flag is at TOKEN {L[cue]}.\n"
        obj = (
            "the affected TOKEN"
            if mode not in ("flag", "flagdirect")
            else "the TOKEN with the visible flag"
        )
        if mode in ("flagdirect", "read", "dualread"):
            output = L
            task = "Output the letter of " + obj + "."
        else:
            output = "XY" if mode == "binary" else D
            task = (
                "Output the code "
                + ("symbol" if mode == "binary" else "number")
                + " of "
                + obj
                + "."
            )
        if mode == "explain":
            task = "Silently identify the affected TOKEN letter, then look it up in the codebook. Reply only with its code number."
        if mode == "text":
            head = "You are participating in a lookup experiment. A researcher has identified one of four candidate tokens as the target. "
            prefix += f"The affected TOKEN is {L[cue]}.\n"
    head += (
        "Your response must be exactly one of: "
        + ", ".join(output)
        + ". Do not output anything else."
    )
    p = prompt(r, head, stream + prefix + task, items, output)
    p["mode"] = mode
    return p


def run(r):
    assert len(read("devpool")) == 32000
    words = top("devpool", 48)
    r.extract(words)
    g = random.Random(8892)
    rows = []
    for j, w in enumerate(words):
        items = r.vocab[7700 + j * 4 : 7704 + j * 4]
        for m in range(3):
            mapping = "".join(g.sample(D, 4))
            order = "".join(g.sample(L, 4))
            for mode in "direct local before adjacent repeat free read late explain binary text flagdirect flag dualread dual".split():
                code = "".join(g.sample("XXYY", 4)) if mode == "binary" else mapping
                for cue in (
                    range(4)
                    if mode in ["text", "flagdirect", "flag", "dualread", "dual"]
                    else [-1]
                ):
                    p = make(r, items, code, mode, cue, order)
                    for i in range(4) if mode != "text" else [cue]:
                        t = cue if mode in ("flag", "flagdirect", "text") else i
                        answer = L[t] if p["labels"].startswith("A") else code[t]
                        rows.append(
                            dict(
                                **p,
                                id=f"{j}-{m}-{mode}-{cue}-{i}",
                                word=w,
                                layer=3,
                                alpha=3 if mode != "text" else 0,
                                j=j,
                                i=i,
                                code=code,
                                order=order,
                                cue=cue,
                                m=m,
                                y=p["labels"].split().index(answer),
                                pos=p["positions"][i],
                            )
                        )
    r.score(rows, "development", bs=96)


if __name__ == "__main__":
    run(Run())
