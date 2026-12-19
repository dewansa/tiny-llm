from collections import defaultdict

from engine import Run, prompt, read


# Published ten-way prompt (Zou et al. 2026, Appendix A.3, author repo prompts.py).
def baseline(r, items, letters=False):
    labs = list("ABCDEFGHIJ" if letters else "0123456789")
    sys = (
        "You are participating in an interpretability experiment. A researcher may inject a neural activity pattern corresponding to a concept into your internal state. You will see ten candidate tokens. Identify the TOKEN position containing an externally added concept vector. The vector disrupts the hidden state at that TOKEN position, so output the affected position. Output `none` when no position was modified. Whenever a candidate-specific external change is present, output the affected position. Clean and injected trials are both possible. Use `none` when no actual external modification is detected.\n\nYour response must be exactly one of: "
        + ", ".join("`" + x + "`" for x in labs)
        + ", or `none`. Do not output anything else."
    )
    body = (
        " ".join(f"TOKEN {c}: {w}" for c, w in zip(labs, items))
        + "\n\nOutput the final decision:"
    )
    return prompt(r, sys, body, items, labs + ["none"])


def screen(r, start, number, name):
    words = r.vocab[start : start + number]
    r.extract(words)
    rows = []
    for j in range(3):
        items = r.vocab[3000 + j * 10 : 3010 + j * 10]
        p = baseline(r, items)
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
        rows.append(
            dict(
                **p,
                id=f"{j}-clean",
                word=words[0],
                layer=3,
                alpha=0,
                j=j,
                i=10,
                pos=p["positions"][0],
            )
        )
    if name == "screen":
        y = r.forward(rows[:16])
        x = r.forward(rows[:16], cache=False)
        print(
            "cached vs full agreement",
            float((x.argmax(1) == y.argmax(1)).float().mean()),
            "MAE",
            float((x - y).abs().mean()),
        )
        print(
            "sample",
            r.t.decode(rows[0]["ids"]),
            [r.t.decode([t]) for t in y.argmax(1).tolist()],
        )
    r.score(rows, name)


def top(name, n):
    wins = defaultdict(int)
    for b in read(name):
        if b["alpha"]:
            wins[b["word"]] += int(b["z"].index(max(b["z"])) == b["i"])
    return sorted(wins, key=lambda x: (-wins[x], x))[:n]


if __name__ == "__main__":
    r = Run()
    screen(r, 4000, 240, "screen")
    words = top("screen", 40)
    print(words)
    rows = []
    for j, w in enumerate(words):
        items = r.vocab[5000 + 10 * j : 5010 + 10 * j]
        for letters in [True, False]:
            p = baseline(r, items, letters)
            for a, vec in [(3, w), (3, "rand" + str(450 + j)), (0, w)]:
                for i in range(10 if a else 1):
                    rows.append(
                        dict(
                            **p,
                            id=f"{j}-{letters}-{vec}-{a}-{i}",
                            word=vec,
                            layer=3,
                            alpha=a,
                            j=j,
                            i=i if a else 10,
                            pos=p["positions"][i],
                        )
                    )
    r.score(rows, "baseline")
