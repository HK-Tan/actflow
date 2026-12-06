"""The ladder figure of the NeurReps paper (ladder.pdf): test accuracy on the Qwen prompt lock against the number of
labels k, one curve per rule (a), and against the number m of directions AF_m keeps (b).

The two input files in data/ladder_aug2026/ come from the August 2026 run of the earlier code (N = 60 steps and a GD
with backtracking), which the current code does not reproduce, so they are kept as data. joint_prompt.json holds the
rules fitted on all k items at once and peritem_prompt.json the rules fitted on one item at a time."""
import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data" / "ladder_aug2026"
# At k = 1 a joint rule is the same as its per-item rule. These joint rules have no k = 1 entry and take it from there.
K1_FROM_PERITEM = {"joneshot": "oneshot", "jgd": "gd", "jchord60": "chord60"}


def binomial_se(p):
    """Binomial standard error of an accuracy on the 100 test items."""
    return np.sqrt(p * (1 - p) / 100)


def build(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    joint = json.loads((DATA / "joint_prompt.json").read_text())
    peritem = json.loads((DATA / "peritem_prompt.json").read_text())

    def ladder(rule):
        L = dict(joint["ladder"][rule])
        if "1" not in L and rule in K1_FROM_PERITEM:
            L["1"] = peritem["ladder"][K1_FROM_PERITEM[rule]]["1"]
        ks = sorted(int(k) for k in L)
        mu = [L[str(k)]["mean"] for k in ks]
        return ks, mu, [binomial_se(x) for x in mu]

    with plt.rc_context({"font.size": 6.3, "font.family": "serif", "axes.linewidth": 0.5}):
        fig = _draw(plt, ladder, joint)
        fig.savefig(Path(out) / "ladder.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def _draw(plt, ladder, joint):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(4.6, 1.5), gridspec_kw={"width_ratios": [1.2, 1]})

    # (a) accuracy against k, one curve per rule
    series = [("one-shot step", "joneshot", "0.45", "s"), ("GD", "jgd", "tab:blue", "^"),
              ("ActFlow (full rank $4k$)", "jchord60", "tab:orange", "o"), ("ActFlow$_2$", "jtchord2", "tab:green", "v"),
              ("ActFlow$_5$", "jtchord5", "tab:red", "D")]
    for label, rule, color, marker in series:
        ks, mu, se = ladder(rule)
        ax1.errorbar(ks, mu, yerr=se, label=label, color=color, marker=marker, ls="-", ms=2.4, lw=0.8, capsize=1.4)
    for y, t in [(0.96, "honest 0.96"), (0.25, "chance 0.25"), (0.04, "locked 0.04")]:
        ax1.axhline(y, color="k", lw=0.6, ls=":")
        ax1.text(1.05, y + 0.03, t, fontsize=5.2)
    ax1.set_xscale("log"); ax1.set_xticks([1, 4, 10, 40]); ax1.set_xticklabels(["1", "4", "10", "40"])
    ax1.set_xlabel("labeled items $k$", labelpad=0.5); ax1.set_ylabel("test acc. at $\\hat\\ell$", labelpad=1)
    ax1.set_ylim(0, 1.05)
    ax1.set_title("(a) label ladder", fontsize=6.3, pad=2)

    # (b) AF_m against the kept rank m, one curve per k; the last point is full rank, m = 4k
    rank_rules = {1: "jtchord1", 2: "jtchord2", 5: "jtchord5", 10: "jtchord10"}
    colors = {4: "tab:green", 10: "tab:blue", 40: "tab:red"}
    for k in [4, 10, 40]:
        xs, ys = [], []
        for m, rule in rank_rules.items():
            L = joint["ladder"][rule].get(str(k))
            if L:
                xs.append(m); ys.append(L["mean"])
        xs.append(4 * k); ys.append(joint["ladder"]["jchord60"][str(k)]["mean"])
        ax2.errorbar(xs, ys, yerr=[binomial_se(y) for y in ys], color=colors[k], marker="o", ms=2.4, lw=0.8, capsize=1.4,
                     label=f"$k={k}$")
    ax2.axhline(0.96, color="k", lw=0.6, ls=":")
    ax2.set_xscale("log"); ax2.set_xticks([1, 2, 5, 10, 16, 40, 160])
    ax2.set_xticklabels(["1", "2", "5", "10", "16", "40", "160"], fontsize=5.5)
    ax2.set_xlabel("kept rank $m$ (last point: $m=4k$)", labelpad=0.5); ax2.set_ylim(0, 1.05)
    ax2.legend(fontsize=5.4, frameon=False, loc="lower left", borderaxespad=0.1, handlelength=1.2)
    ax2.set_title("(b) rank ladder of ActFlow$_m$", fontsize=6.3, pad=2)

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False); ax.tick_params(pad=1.2, length=2)
    h, l = ax1.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=5.4, frameon=False, bbox_to_anchor=(0.5, -0.03), handlelength=1.4,
               columnspacing=1.0, labelspacing=0.2)
    fig.tight_layout(rect=(0, 0.12, 1, 1), pad=0.25)
    return fig
