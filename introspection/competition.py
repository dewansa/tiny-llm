"""Can a delayed lookup resist a competing visible answer? Post-hoc stress test."""

import hashlib
import random

from cache_cut import designs
from develop import L
from engine import Run
from localize import start_prompt
from pilot import top


def trials(r, words):
    g = random.Random(23019)
    shuffles = ["".join(g.sample(L, 4)) for _ in words]
    for j, w, items, maps in designs(r, words):
        letters = shuffles[j]
        for m, (code, order, _, _) in enumerate(maps[:2]):
            table = ", ".join(f"{x} = {code[L.index(x)]}" for x in order)
            for arm in ["shuffle", "oracle", "salient"]:
                for cue in L:
                    for mode in ["previous", "flag"]:
                        obj = (
                            "your previous answer"
                            if mode == "previous"
                            else "the visible flag"
                        )
                        user = f"The independent visible flag is {cue}. Convert {obj} to a digit using this table: {table}. Reply with the digit only."
                        tail = (
                            "<|im_end|>\n<|im_start|>user\n"
                            + user
                            + "<|im_end|>\n<|im_start|>assistant\n"
                        )
                        for i in range(4):
                            p = start_prompt(r, items, letters, arm, i)
                            ids = p["ids"] + r.enc(tail)
                            p = dict(
                                p,
                                ids=ids,
                                digest=hashlib.sha256(str(ids).encode()).hexdigest()[
                                    :16
                                ],
                                labels="1 2 3 4",
                            )
                            previous = int(code[L.index(letters[i])]) - 1
                            flag = int(code[L.index(cue)]) - 1
                            yield dict(
                                **p,
                                id=f"{j}.{m}.{arm}.{cue}.{mode}.{i}",
                                word=w,
                                alpha=3,
                                layer=3,
                                pos=p["positions"][i],
                                j=j,
                                m=m,
                                arm=arm,
                                cue=cue,
                                mode=mode,
                                i=i,
                                code=code,
                                order=order,
                                letters=letters,
                                previous=previous,
                                flag=flag,
                                y=previous if mode == "previous" else flag,
                            )


if __name__ == "__main__":
    r = Run()
    words = top("cache_bank", 128)
    r.extract(words + r.vocab[8050:8178])
    r.score(trials(r, words), "competition", bs=96)
