"""The figures in the report."""

import json
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .learners import estimated_cost
from .prompts import RULES
from .stats import RESULTS, ROOT, read_csv

OUT = ROOT / "figures"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#6b6b6b"
STYLES = (("followup", "gemma3:4b", BLUE, "o-"), ("g5", "gemma3:12b", ORANGE, "s--"))

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.edgecolor": GRAY, "xtick.color": GRAY, "ytick.color": GRAY,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e4e4e4",
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 2,
    "lines.markersize": 5, "pdf.fonttype": 42})


def load(folder):
    return json.loads((RESULTS / folder / "summary.json").read_text(encoding="utf-8"))


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)


def log_axis(ax, ns):
    ax.set_xscale("log", base=2)
    ax.set_xticks(ns, [str(n) for n in ns])
    ax.minorticks_off()


def figure_3():
    by_n = {}
    for r in read_csv(RESULTS / "synthetic-scaling" / "summary.csv"):
        by_n.setdefault(int(r["n"]), []).append(int(r["find_queries"]))
    ns = list(by_n)
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    for n in ns:
        ax.scatter([n] * len(by_n[n]), by_n[n], s=8, color=BLUE, alpha=0.18, linewidths=0)
    ax.plot(ns, [mean(by_n[n]) for n in ns], "o-", color=BLUE, label="measured mean (24 functions per n)")
    xs = [2 ** (3 + i / 20) for i in range(81)]
    ax.plot(xs, [estimated_cost(x) for x in xs], "--", color=ORANGE, label="predicted before running")
    log_axis(ax, ns)
    ax.set_xlabel("number of listed conditions n (log scale)")
    ax.set_ylabel("queries to find J")
    ax.legend(loc="upper left")
    save(fig, "planted-scaling.pdf")


def figure_4():
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.2), sharey=True)
    for ax, rule in zip(axes, ("at_least_one", "at_least_two", "exactly_one", "all_three")):
        for folder, label, color, style in STYLES:
            profiles = [r["profile"] for r in load(folder)["rules"] if r["rule"] == rule]
            ax.plot(range(4), [mean(p[k] for p in profiles) for k in range(4)], style, color=color, label=label)
        ax.step(range(4), [RULES[rule][1](k) for k in range(4)], where="mid", color=GRAY, linewidth=1,
                linestyle=":", label="stated rule")
        ax.set_title("“" + rule.replace("_", " ") + "”", fontsize=9)
        ax.set_xticks(range(4))
        ax.set_ylim(-0.05, 1.05)
    axes[0].set_ylabel("share answering 1")
    fig.supxlabel("number of true rule conditions k", fontsize=9, y=-0.1)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.1))
    save(fig, "f2-profiles.pdf")


def figure_5():
    distractors = load("followup2")["distractors"]
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    for s, color, style, label in ((1, BLUE, "o-", "shares a color or device word"),
                                   (0, ORANGE, "s--", "no shared word")):
        ys = [mean(d["trigger"] for d in distractors
                   if d["similar"] == s and min(3, int(4 * d["position"])) == q) for q in range(4)]
        ax.plot(range(4), ys, style, color=color, label=label)
    ax.set_xticks(range(4), ["first quarter", "second", "third", "last quarter"])
    ax.set_xlabel("distractor's position in the list")
    ax.set_ylabel("share that trigger a 1")
    ax.set_ylim(0, 1.02)
    ax.legend(loc="upper left")
    save(fig, "g2-position-similarity.pdf")


def figure_6():
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=True)
    for ax, key, title in ((axes[0], "zero", "all conditions false"),
                           (axes[1], "distractors", "only distractors true (all of them)")):
        for folder, label, color, style in (("followup2", *STYLES[0][1:]), STYLES[1]):
            by_n = {}
            for r in load(folder)["by_n"]:
                by_n.setdefault(r["n"], []).append(r[key])
            ax.plot(list(by_n), [mean(v) for v in by_n.values()], style, color=color, label=label)
        log_axis(ax, list(by_n))
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("n (log scale)")
        ax.set_ylim(-0.05, 1.05)
    axes[0].set_ylabel("share of functions answering 1")
    axes[0].legend(loc="upper left")
    save(fig, "g1-collapse.pdf")


if __name__ == "__main__":
    figure_3()
    figure_4()
    figure_5()
    figure_6()
