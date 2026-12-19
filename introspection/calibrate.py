from engine import Run
from pilot import baseline, top


def sweep(r):
    words = r.vocab[4300:4340] + top("screen", 10)
    layers = [0, 1, 3, 6, 12]
    r.extract(words, layers)
    rows = []
    p = baseline(r, r.vocab[3030:3040], True)
    for l in layers:
        for a in (1, 3, 5, 8):
            for j, w in enumerate(words):
                for i in range(10):
                    rows.append(
                        dict(
                            **p,
                            id=f"{l}-{a}-{w}-{i}",
                            word=w,
                            layer=l,
                            alpha=a,
                            j=j,
                            i=i,
                            pos=p["positions"][i],
                        )
                    )
    r.score(rows, "sweep")


def calibrate(r, name, start, n):
    words = r.vocab[start : start + n]
    r.extract(words)
    rows = []
    for j in (0, 1):
        p = baseline(r, r.vocab[3040 + 10 * j : 3050 + 10 * j], True)
        for w in words:
            for i in range(10):
                rows.append(
                    dict(
                        **p,
                        id=f"{j}-{w}-{i}",
                        word=w,
                        layer=3,
                        alpha=3,
                        j=j,
                        i=i,
                        pos=p["positions"][i],
                    )
                )
    r.score(rows, name, bs=96)


if __name__ == "__main__":
    import sys

    r = Run()
    if sys.argv[1] == "pilot":
        sweep(r)
        calibrate(r, "devpool", 6000, 1600)
    else:
        calibrate(r, "testpool", 9600, 6400)
