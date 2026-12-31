#!/usr/bin/env python3
"""Make the README's tables and charts from the result CSVs.

Acceptance comes from the `accept` suite in results/rtx5090/, one-user speed
from results/rtx5090/one-user/ and speed by number of users from
results/rtx5090/users/. Writes results/tables.md and results/plots/*.png.
"""

import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LANGUAGES = ("kk", "ru", "en")
NAMES = {"kk": "Kazakh", "ru": "Russian", "en": "English"}
THINKING = ("off", "on")
USERS = (1, 4, 16, 32, 64)

# label: (config, the config without speculation it is compared with)
HEADS = {
    "n-gram (no head)": ("kazakh-ngram2", "kazakh"),
    "copied head": ("kazakh-mtp2", "kazakh"),
    "trained head": ("kazakh-two-mtp2", "kazakh"),
    "original Qwen, own head": ("base-mtp2", "base"),
}
CHARTED = ("copied head", "trained head", "original Qwen, own head")
COLORS = {"copied head": "#f47230", "trained head": "#257de0",
          "original Qwen, own head": "#00b894"}
# Draft tokens are ordered, so one hue from light to dark.
DRAFTS = {1: "#7fb2ee", 2: "#257de0", 3: "#123f73"}


def read(path):
    """{(suite, config, language, thinking, concurrency): row}, default sampling."""
    with path.open(newline="") as stream:
        return {
            (r["suite"], r["config"], r["language"], r["thinking"], int(r["concurrency"])): r
            for r in csv.DictReader(stream)
            if r["sampling"] == "default"
        }


def acceptance(rows, config, language, thinking):
    row = rows.get(("accept", config, language, thinking, 32))
    return float(row["mean_acceptance_length"]) if row else None


def speedup(rows, config, plain, language, thinking, users=1):
    fast = rows.get(("speed", config, language, thinking, users))
    slow = rows.get(("speed", plain, language, thinking, users))
    if not fast or not slow:
        return None
    return float(fast["throughput_tok_s"]) / float(slow["throughput_tok_s"])


def table(header, lines):
    rows = [header, ["---"] * len(header), *lines]
    return "".join("| " + " | ".join(r) + " |\n" for r in rows)


def pair(function, unit=""):
    """'off / on' text for one table cell."""
    values = [function(thinking) for thinking in THINKING]
    return " / ".join("-" if v is None else f"{v:.2f}{unit}" for v in values)


def tables(accept, one, users):
    header = ["", *(NAMES[lang] for lang in LANGUAGES)]
    text = "Tokens per model step, 2 draft tokens (thinking off / on):\n\n"
    text += table(header, [
        [label, *(pair(lambda t: acceptance(accept, config, lang, t)) for lang in LANGUAGES)]
        for label, (config, _) in HEADS.items()
    ])
    text += "\nOne-user speed-up over no speculation (thinking off / on):\n\n"
    text += table(header, [
        [label, *(pair(lambda t: speedup(one, config, plain, lang, t), "x")
                  for lang in LANGUAGES)]
        for label, (config, plain) in HEADS.items() if label in CHARTED
    ])
    text += "\nKazakh speed-up by number of users, trained head (thinking off / on):\n\n"
    merged = {**one, **users}
    text += table(["draft tokens", *(f"{n} user{'s' if n > 1 else ''}" for n in USERS)], [
        [str(drafts), *(
            pair(lambda t: speedup(merged, f"kazakh-two-mtp{drafts}", "kazakh", "kk", t, n), "x")
            for n in USERS
        )]
        for drafts in DRAFTS
    ])
    return text


def figure(plt, title):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13)
    for axis, thinking in zip(axes, THINKING):
        axis.set_title(f"thinking {thinking}", loc="left", fontsize=10, color="#666666")
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.tick_params(length=0)
        axis.yaxis.grid(True, color="#e6e6e6", linewidth=0.8)
        axis.set_axisbelow(True)
    return fig, axes


def save(plt, fig, axes, path):
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=len(labels), frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def bars(plt, path, title, value, targets):
    """Grouped bars by language. `targets` maps thinking to the Kazakh target."""
    fig, axes = figure(plt, title)
    width = 0.27
    for axis, thinking in zip(axes, THINKING):
        for index, label in enumerate(CHARTED):
            config, plain = HEADS[label]
            heights = [value(config, plain, lang, thinking) for lang in LANGUAGES]
            drawn = axis.bar(
                [x + (index - 1) * width for x in range(len(LANGUAGES))],
                [h or 0 for h in heights], width, label=label,
                color=COLORS[label], edgecolor="white", linewidth=1.5,
            )
            # A white box keeps a number readable where the target line crosses it.
            for text in axis.bar_label(drawn, fmt="%.2f", fontsize=7, padding=2, color="#191919"):
                text.set_bbox({"facecolor": "white", "edgecolor": "none", "pad": 0.5})
                text.set_zorder(4)
        axis.hlines(targets[thinking], -0.45, 0.45, color="#191919", linewidth=1,
                    linestyles="dashed", label="Kazakh target")
        axis.set_xticks(range(len(LANGUAGES)), [NAMES[lang] for lang in LANGUAGES])
    save(plt, fig, axes, path)


def lines(plt, path, rows):
    fig, axes = figure(plt, "Kazakh speed-up by number of users, trained head")
    for axis, thinking in zip(axes, THINKING):
        for drafts, color in DRAFTS.items():
            values = [speedup(rows, f"kazakh-two-mtp{drafts}", "kazakh", "kk", thinking, n)
                      for n in USERS]
            axis.plot(range(len(USERS)), values, color=color, linewidth=2, marker="o",
                      markersize=6, label=f"{drafts} draft token{'s' if drafts > 1 else ''}")
        axis.axhline(1.0, color="#191919", linewidth=1, linestyle="dashed",
                     label="no speculation")
        axis.set_xticks(range(len(USERS)), [str(n) for n in USERS])
        axis.set_xlabel("users at once", color="#666666")
    save(plt, fig, axes, path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=ROOT / "results" / "rtx5090")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args(argv)
    accept = read(args.results / "baselines.csv")
    one = read(args.results / "one-user" / "baselines.csv")
    users = read(args.results / "users" / "baselines.csv")

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "tables.md").write_text(tables(accept, one, users))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plots = args.out / "plots"
    plots.mkdir(exist_ok=True)
    bars(plt, plots / "acceptance.png", "Tokens per model step, 2 draft tokens",
         lambda config, plain, lang, t: acceptance(accept, config, lang, t),
         {"off": 1.87, "on": 1.96})
    bars(plt, plots / "speedup.png", "One-user speed-up over no speculation",
         lambda config, plain, lang, t: speedup(one, config, plain, lang, t),
         {"off": 1.3, "on": 1.3})
    lines(plt, plots / "users.png", {**one, **users})


if __name__ == "__main__":
    main()
