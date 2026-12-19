"""Post-hoc 32B diagnostic. Avoid treating failed localization as a transfer loss."""

import hashlib

from cache_cut import continuation, first
from confirm import design, quadruplet
from develop import make
from engine import Run, read
from followup import reversal
from scale import BIG, BIGREV, select


def tests(r, words):
    for j, w, items, m, code, order in design(r, words):
        if m == 0:
            p = make(r, items, code, "direct")
            yield from quadruplet(p, j, w, m, code, order, 0, "cal_prompt", alpha=6)
            p = first(r, items, "ask", 0)
            p = dict(p, ids=p["ids"][:-1])
            p["digest"] = hashlib.sha256(str(p["ids"]).encode()).hexdigest()[:16]
            yield from quadruplet(p, j, w, m, code, order, 0, "before_map", alpha=6)
        # Freeze a question mark or a correct letter in the first reply.
        for arm in ["ask", "oracle"]:
            for i in range(4):
                p = first(r, items, arm, i)
                tail = continuation(code, order, "EFGH", "1234", "lookup")[0]
                head = r.t.decode(p["ids"][:-1]).split("<|im_start|>assistant")[-1]
                assert head.startswith("\n")
                ids = p["ids"] + r.enc(tail[:-1] + head)
                assert r.enc(r.t.decode(ids)) == ids
                p = dict(
                    p,
                    ids=ids,
                    labels="1 2 3 4",
                    digest=hashlib.sha256(str(ids).encode()).hexdigest()[:16],
                )
                yield list(quadruplet(p, j, w, m, code, order, 0, arm, alpha=6))[i]


def main():
    words = select(read("scale_bank"), lambda x: x["word"])[:96]
    r = Run(BIG, BIGREV)
    r.extract(words + r.vocab[8600:8696])
    r.score(tests(r, words), "scale_extra", bs=48)
    rows = reversal(r, words)
    r.score((dict(x, alpha=6 if x["alpha"] else 0) for x in rows), "scale_flip", bs=48)


if __name__ == "__main__":
    main()
