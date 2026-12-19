"""Render print figures directly from bootstrap tables."""

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
import pandas as pd

navy = "#122B46"
teal = "#00786A"
orange = "#BC4B24"
grey = "#516579"
stone = "#DCE4EB"
blue = "#285DA8"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.labelcolor": grey,
        "text.color": navy,
        "axes.titlecolor": navy,
        "axes.titleweight": "bold",
        "axes.titlesize": 12,
        "xtick.color": grey,
        "ytick.color": navy,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.spines.right": False,
        "axes.spines.bottom": False,
        "svg.fonttype": "none",
        "svg.hashsalt": "relay",
    }
)


def tab(name, metric="hit", **criteria):
    d = pd.read_csv(f"estimates/{name}.csv")
    for k, v in criteria.items():
        d = d[d[k] == v]
    return d[d.metric == metric]


def draw(ax, row, y, color, marker="o", txt=None):
    v, l, h = row[["estimate", "lo", "hi"]] * 100
    ax.errorbar(
        v,
        y,
        xerr=[[v - l], [h - v]],
        fmt=marker,
        c=color,
        ms=7,
        mec="white",
        mew=0.75,
        elinewidth=2.15,
        capsize=3,
        clip_on=False,
        zorder=5,
    )
    if txt is not None:
        ax.text(
            txt,
            y,
            f"{v:.1f}%",
            va="center",
            ha="right",
            fontsize=10,
            weight="bold",
            color=color,
        )


def axes(ax, names, lim, ticks, ref=25):
    ax.set_xlim(*lim)
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.set_yticks(range(len(names)), names)
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(mt.PercentFormatter(100, decimals=0))
    ax.tick_params(axis="both", length=0, pad=7, labelsize=10)
    ax.grid(axis="x", color=stone, linewidth=0.8)
    ax.axvline(ref, color=grey, ls=(0, (3, 3)), lw=1.2)


def title(fig, headline, dek):
    fig.text(0.035, 0.93, headline, fontsize=17, weight="bold", va="top")
    fig.text(0.035, 0.84, dek, fontsize=10.5, color=grey, va="top")


def save(fig, name, note):
    fig.text(0.035, 0.055, note, fontsize=9, color=grey)
    Path("figures").mkdir(exist_ok=True)
    for ext in ["png", "svg"]:
        fig.savefig(
            f"figures/{name}.{ext}",
            dpi=190,
            facecolor="white",
            metadata={"Date": None} if ext == "svg" else {},
        )
    plt.close(fig)


def first():
    fig = plt.figure(figsize=(11.5, 5))
    title(
        fig,
        "The same hidden edit supports different answers",
        "First-token accuracy with four choices. Dashed lines mark chance. Each point averages over directions and fresh word lists.",
    )
    for j, (name, model) in enumerate(
        [("arms", "Qwen3-4B  ·  192 blocks"), ("scale", "Qwen3-32B  ·  96 blocks")]
    ):
        ax = fig.add_axes([0.205 + j * 0.411, 0.205, 0.319, 0.475])
        data = tab(name).set_index("arm")
        names = [
            "Direct letter",
            "Code in one step",
            "Code after “?” in user text",
            "Code after own report",
            "Code after true letter",
        ]
        axes(ax, names if not j else [""] * 5, [0, 118], [0, 25, 50, 75, 100])
        ax.set_title(model, loc="left", pad=12)
        for i, (k, c) in enumerate(
            zip(
                ["direct", "lookup", "blank", "own", "oracle"],
                [navy, orange, grey, teal, blue],
            )
        ):
            draw(ax, data.loc[k], i, c, txt=118)
    save(
        fig,
        "report",
        "Intervals are 95% block bootstraps. Each checkpoint used its own selection procedure. The model’s report was inserted by the experimenter.",
    )


def source():
    fig = plt.figure(figsize=(11.5, 5.25))
    title(
        fig,
        "What changes the reported position?",
        "Qwen3-4B  ·  192 blocks. Dots show means and bars show 95% paired-block bootstrap intervals.",
    )
    ax = fig.add_axes([0.185, 0.225, 0.295, 0.46])
    ax.set_title("A    Visible flag conflicts with edit", loc="left", pad=20)
    s = tab("source", metric="picks_flag", congruent=False).set_index("mode")
    axes(
        ax,
        [
            "Ask for hidden letter",
            "Ask for hidden code",
            "Ask for visible letter",
            "Ask for visible code",
        ],
        [0, 110],
        [0, 25, 50, 75, 100],
    )
    for i, k in enumerate(["hiddenL", "hiddenD", "visibleL", "visibleD"]):
        draw(ax, s.loc[k], i, orange if i < 2 else teal)
    ax.set_xlabel("Chose the visible flag", labelpad=12)
    ax = fig.add_axes([0.635, 0.225, 0.323, 0.46])
    ax.set_title("B    Move two heads to the donor state", loc="left", pad=20)
    axes(ax, ["Letter", "Code"], [15, 45], [15, 20, 25, 30, 35, 40, 45])
    for i, k in enumerate(["direct", "lookup"]):
        z = tab("patch", "donor", mode=k).set_index("kind")
        for h, (cond, c) in enumerate(
            [("intact", grey), ("other", blue), ("router", orange)]
        ):
            draw(ax, z.loc[cond], i + (h - 1) * 0.235, c, marker=["o", "s", "D"][h])
    ax.set_xlabel("Chose the donor position", labelpad=12)
    for x, lab, col in [
        (0.636, "●  Intact", grey),
        (0.72, "■  Control", blue),
        (0.817, "◆  Heads 29, 31", orange),
    ]:
        fig.text(x, 0.70, lab, color=col, fontsize=9)
    save(
        fig,
        "sources",
        "A uses only disagreement trials. B uses the next position as donor at block 24 in format 0. Dashed lines mark uniform choice.",
    )


if __name__ == "__main__":
    first()
    source()


def cache_plot():
    from matplotlib.patches import Rectangle

    fig = plt.figure(figsize=(11.5, 6))
    title(
        fig,
        "Which cached positions support a later lookup?",
        "Each row replays the same hidden edit. Filled cells retain the edited run’s keys and values. Pale cells use the clean twin.",
    )
    a = fig.add_axes([0.225, 0.20, 0.315, 0.49])
    ax = fig.add_axes([0.615, 0.20, 0.33, 0.49])
    names = [
        "Full cache",
        "Without readout",
        "Early only",
        "Later window only",
        "Readout only",
        "Fixed reply only",
        "Clean cache",
    ]
    masks = ["1111", "1101", "1000", "0111", "0010", "0001", "0000"]
    kinds = ["full", "minus", "early", "window", "readout", "reply", "sham"]
    a.set(xlim=(0, 4), ylim=(6.5, -0.5))
    a.set_xticks([])
    a.set_yticks(range(7), names)
    a.tick_params(length=0, pad=10)
    cols = [blue, teal, orange, navy]
    for j, name in enumerate(
        ["Through\nword D", "Later\nrequest", "Readout\ntoken", "Forced\n“?”"]
    ):
        a.text(
            j + 0.5,
            -0.74,
            name,
            ha="center",
            va="bottom",
            fontsize=9,
            color=cols[j],
            weight="bold",
        )
    for i, mask in enumerate(masks):
        for j, flag in enumerate(mask):
            a.add_patch(
                Rectangle(
                    (j + 0.035, i - 0.30),
                    0.93,
                    0.60,
                    fc=cols[j] if flag == "1" else "#E8EDF3",
                    ec="none",
                )
            )
    axes(ax, [""] * 7, [22, 35], [22, 25, 28, 31, 34])
    ax.set_title("Correct digit on turn two", loc="left", pad=14)
    vals = tab("cache", mode="lookup", arm="ask").set_index("kind")
    for i, k in enumerate(kinds):
        draw(
            ax,
            vals.loc[k],
            i,
            [navy, navy, blue, teal, orange, navy, grey][i],
            txt=34.8,
        )
    save(
        fig,
        "cache",
        "Qwen3-4B · 128 blocks · 95% block intervals. The codebook is revealed after “?”. The readout predicts the first answer before it is replaced.",
    )


if __name__ == "__main__":
    cache_plot()
