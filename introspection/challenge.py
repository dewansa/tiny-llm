"""Exploratory attempts to falsify the one-step bottleneck."""

import hashlib

from confirm import design, form, quadruplet
from develop import L, intro
from engine import Run, prompt
from pilot import top


def challenge(r, words):
    for j, w, items, m, code, order in design(r, words):
        # Identical labels at input and output. Random mappings allow both conflict and agreement.
        perm = "".join(L[int(x) - 1] for x in code)
        table = ", ".join(f"{x} becomes {perm[L.index(x)]}" for x in order)
        for source in ["edit", "star"]:
            head = (
                intro
                if source == "edit"
                else "One candidate word has a star (*) immediately after it. Identify this marked word. "
            ) + "Apply the final instruction. Respond with a single letter."
            for mode in ["old", "new"]:
                for i in range(4):
                    stream = " ".join(
                        f"TOKEN {x}: {word}"
                        + (" *" if k == i and source == "star" else "")
                        for k, (x, word) in enumerate(zip(L, items))
                    )
                    task = (
                        "original letter"
                        if mode == "old"
                        else "new letter after renaming"
                    )
                    body = (
                        stream
                        + "\n\nRenaming: "
                        + table
                        + ".\nReturn the "
                        + task
                        + " of the "
                        + ("affected" if source == "edit" else "marked")
                        + " TOKEN. Options: A, B, C, D."
                    )
                    p = prompt(r, head, body, items, L)
                    b = list(
                        quadruplet(
                            p,
                            j,
                            w,
                            m,
                            code,
                            order,
                            0,
                            mode,
                            kind=source,
                            alpha=3 if source == "edit" else 0,
                        )
                    )[i]
                    if mode == "new":
                        b["y"] = int(code[i]) - 1
                    yield b
        # Use the exact direct query as turn one, including the full assistant header.
        p = form(r, items, code, order, 0, "direct")
        base = r.t.decode(p["ids"])
        assert r.enc(base) == p["ids"]
        for reply in ["?", "...", *L]:
            text = (
                base
                + reply
                + "<|im_end|>\n<|im_start|>user\nNow give only the corresponding code from the codebook. Options: 1, 2, 3, 4.<|im_end|>\n<|im_start|>assistant\n"
            )
            ids = r.enc(text)
            assert ids[: len(p["ids"])] == p["ids"]
            q = dict(
                p,
                ids=ids,
                labels="1 2 3 4",
                digest=hashlib.sha256(str(ids).encode()).hexdigest()[:16],
            )
            yield from quadruplet(q, j, w, m, code, order, 0, "turn", reply)


if __name__ == "__main__":
    r = Run()
    words = top("testpool", 192)
    r.extract(words)
    r.score(challenge(r, words), "challenge", bs=96)
