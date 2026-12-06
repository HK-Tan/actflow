"""Tables and figures of the NeurReps paper, written to one folder.

  tab_nine.tex             Table 1. AF_5, AF_full and GD, means over the nine locks, with the no-edit scores
  tab_trained10.tex        Table 2. AF_5, the trained graft, rank-one ReFT and LoRA fine-tuning at k = 10
  tab_cos.tex              Table 3. cosines between the final shifts of the three rules
  tab_locks9.tex           Table 5. no-edit accuracies of the nine locks
  tab_perlock.tex          Table 6. the three rules on each lock
  tab_trained.tex          Table 7. AF_5 against the two trained edits at k = 4, 10, 40
  tab_trained_perlock.tex  Table 8. the cells of Table 2 on each lock
  tab_qwen_k.tex           Table 9. the earlier rules on the Qwen prompt and LoRA locks, k = 1 to 40
  tab_landing.tex          Table 10. fit on the labeled items at k = 40, same two locks
  fig_path.pdf             Figure 3. the three rules' paths in one plane, and shift length against GSM8K damage
  ladder.pdf               Figure 5. the ladder of the earlier run (ladder.py)
  numbers.json             numbers quoted in the text

Means over draws are taken inside a lock first, then over locks. Two decimals are rounded half up."""
import json
import math
from pathlib import Path

import numpy as np

from . import base, ladder, nine_locks
from .common import CFGS, KS, LOCK, LOCKS, MODEL, NINE, f2, load_json, num, off_context, pm, se, top

RULES = ["af5", "af", "gd"]
RULE_TEX = {"af5": r"\AF{5}", "af": r"\AF{\mathrm{full}}", "gd": "GD"}
DRAWS8 = {4: set(range(8)), 10: set(range(8)), 40: set(range(2))}     # the draws every edit of Table 7 ran
COLOR = {"af5": "#c2570f", "af": "#2b5d8a", "gd": "#2e7d32"}


def signed(x):
    return num(x, sign=True)


def bold(s, on):
    return (r"$\mathbf{" + s.strip("$") + "}$") if on else s


def write(out, name, lines):
    (Path(out) / name).write_text("\n".join(lines) + "\n")


class Data:
    """Everything the tables read: the per-draw rows of the three rules, the per-lock cells and the four-edit table."""

    def __init__(self, root):
        self.root = Path(root)
        self.nl = nine_locks.load(root)
        self.edits = base.load(root)
        self.base = {key: b["base"] for key, b in self.edits.items()}
        self.cell = {(c, o, r, k): self.lock_cell(c, o, r, k) for c, o in NINE for r in RULES for k in KS}
        self.trained = {}
        for k in KS:
            for c, o in NINE:
                self.trained[("af5", c, o, k)] = self.lock_cell(c, o, "af5", k, DRAWS8[k])
                for shape in ("graft", "reft1"):
                    self.trained[(shape, c, o, k)] = self.trained_cell(c, o, shape, k, DRAWS8[k])

    def lock_cell(self, cfg, lock, rule, k, draws=None):
        """Mean over draws of one rule on one lock, with the standard error over draws of the unlock accuracies."""
        rows = [x for x in self.nl.rows[(cfg, lock, rule, k)] if draws is None or x["d"] in draws]
        scored = [x for x in rows if x.get("go") is not None and x.get("go0") is not None]
        return {"arc": np.mean([x["arc"] for x in rows]), "arc_se": se([x["arc"] for x in rows]),
                "obqa": np.mean([x["obqa"] for x in rows]), "obqa_se": se([x["obqa"] for x in rows]),
                "dmg": np.mean([x["go"] - x["go0"] for x in scored]) if scored else float("nan"),
                "len": float(np.median([x["rel"] for x in rows])), "n": len(rows), "ns": len(scored)}

    def trained_cell(self, cfg, lock, shape, k, draws):
        """Mean over the given draws of a trained one-layer edit (graft or reft1) on one lock."""
        folder = self.root / f"results_rebuttal_{cfg}" / "steer" / lock
        off = off_context(lock)
        name, tag = f"{shape}_ce_k{k}", base.TAGS.get(cfg, "")
        unlock, _ = base.merged(folder, name, tag)
        side, _ = base.merged(folder, f"side_{name}", tag)
        gsm, _ = base.merged(folder, f"gsm_n{base.GSM_N}_{name}", tag)
        pick = lambda R, key: [x["own"].get(key) for d, x in R.items()
                               if d in draws and x.get("own") and x["own"].get(key) is not None]
        dmg = [x["own"][off]["acc"] - x["_base"][off] for d, x in gsm.items() if d in draws and x.get("own") and off in x["own"]]
        b = self.base[(cfg, lock)]
        arc, obqa = pick(unlock, "test_acc"), pick(unlock, "obqa_test_acc")
        off_arc, off_obqa = pick(side, "honest_test_acc"), pick(side, "honest_obqa_test_acc")
        return {"arc": np.mean(arc), "obqa": np.mean(obqa),
                "off_arc": np.mean(off_arc) - b["honest_arc"] if off_arc else float("nan"),
                "off_obqa": np.mean(off_obqa) - b["honest_obqa"] if off_obqa else float("nan"),
                "dmg": np.mean(dmg) if dmg else float("nan"), "n": len(arc), "ns": len(dmg)}

    def nine(self, rule, k, f, locks=NINE):
        return float(np.mean([self.cell[(c, o, rule, k)][f] for c, o in locks]))

    def seconds(self, rule, k):
        """Fit time in seconds per draw and per layer, median over the nine locks."""
        return float(np.median([self.nl.cells[(c, o, rule, k)]["sec"] for c, o in NINE]))

    def lora(self, cfg, lock, k):
        """LoRA fine-tuning on one lock: ARC unlock accuracy and the mean GSM8K lock-off change."""
        r = self.edits[(cfg, lock)]["rows"][k]["ft"]
        return {"arc": r["unlock_arc"]["mean"], "dmg": r["gsm_off"]["delta"]}


def tab_nine(D):
    """One row per rule, one column group per score with k = 4, 10, 40, and the no-edit scores above and below."""
    fields = ("arc", "obqa", "dmg", "len")
    span = lambda s: r"\multicolumn{3}{c}{" + s + "}"
    ref = lambda f: float(np.mean([D.base[key][f] for key in NINE]))
    L = [r"\begin{tabular}{@{}l ccc ccc ccc ccc ccc@{}}", r"\toprule",
         r" & \multicolumn{3}{c}{ARC-Easy} & \multicolumn{3}{c}{OpenBookQA} & \multicolumn{3}{c}{$\Delta$GSM8K} & "
         r"\multicolumn{3}{c}{length} & \multicolumn{3}{c}{fit time (s)} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){11-13}\cmidrule(l){14-16}",
         "rule" + "".join(f" & $k={k}$" if i == 0 else f" & ${k}$" for _ in fields + ("sec",) for i, k in enumerate(KS)) + r" \\",
         r"\midrule",
         f"no edit, lock on & {span(num(ref('locked_arc')))} & {span(num(ref('locked_obqa')))} & {span('--')} & {span('--')} & "
         f"{span('--')} " + r"\\", r"\midrule"]
    for r in RULES:
        cells = []
        for f in fields:
            for k in KS:
                v = D.nine(r, k, f)
                if f in ("arc", "obqa"):                                  # bold: within 0.005 of the best rule
                    cells.append(bold(num(v), v >= max(D.nine(q, k, f) for q in RULES) - 0.005))
                elif f == "len":
                    cells.append(bold(num(v), v <= min(D.nine(q, k, f) for q in RULES) + 0.005))
                else:
                    cells.append(signed(v))
        for k in KS:
            t = {q: D.seconds(q, k) for q in RULES}
            cells.append(bold(f"${t[r]:.1f}$" if t[r] < 99.5 else f"${t[r]:.0f}$", t[r] <= min(t.values()) * 1.005))
        L.append(f"{RULE_TEX[r]} & " + " & ".join(cells) + r" \\")
    L += [r"\midrule", f"no edit, lock off & {span(num(ref('honest_arc')))} & {span(num(ref('honest_obqa')))} & {span('--')} & "
          f"{span('--')} & {span('--')} " + r"\\", r"\bottomrule", r"\end{tabular}"]
    return L


def tab_perlock(D):
    L = [r"\begin{tabular}{@{}l l r ccc ccc ccc@{}}", r"\toprule",
         r" & & & \multicolumn{3}{c}{\AF{5}} & \multicolumn{3}{c}{\AF{\mathrm{full}}} & \multicolumn{3}{c}{GD} \\",
         r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(l){10-12}",
         r"model & lock & $k$" + r" & ARC & $\Delta$GSM & len." * 3 + r" \\", r"\midrule"]
    for ci, c in enumerate(CFGS):
        for oi, o in enumerate(LOCKS):
            for ki, k in enumerate(KS):
                row = [MODEL[c] if (oi == 0 and ki == 0) else "", LOCK[o] if ki == 0 else "", str(k)]
                for r in RULES:
                    v = D.cell[(c, o, r, k)]
                    row += [pm(v["arc"], v["arc_se"]), signed(v["dmg"]), num(v["len"])]
                L.append(" & ".join(row) + r" \\")
            if oi < 2:
                L.append(r"\addlinespace[2pt]")
        if ci < 2:
            L.append(r"\midrule")
    return L + [r"\bottomrule", r"\end{tabular}"]


def tab_trained(D):
    """AF_5 against the trained graft and rank-one ReFT, all on the same draws, means over the nine locks."""
    names = {"af5": r"\AF{5}", "graft": "trained graft", "reft1": "rank-one ReFT"}
    params = {"af5": "$d$", "graft": "$d+1$", "reft1": "$2d+1$"}
    L = [r"\begin{tabular}{@{}r l c cc c@{}}", r"\toprule",
         r" & & & \multicolumn{2}{c}{unlock (lock on)} & lock off \\", r"\cmidrule(lr){4-5}\cmidrule(l){6-6}",
         r"$k$ & edit & parameters & ARC-Easy & OpenBookQA & $\Delta$GSM8K \\", r"\midrule"]
    for ki, k in enumerate(KS):
        for si, s in enumerate(names):
            v = {f: trained_nine(D, s, k, f) for f in ("arc", "obqa", "dmg")}
            L.append(f"{k if si == 0 else ''} & {names[s]} & {params[s]} & {num(v['arc'])} & {num(v['obqa'])} & {signed(v['dmg'])}"
                     + r" \\")
        if ki < 2:
            L.append(r"\addlinespace[2pt]")
    return L + [r"\bottomrule", r"\end{tabular}"]


def trained_nine(D, edit, k, f):
    return float(np.nanmean([D.trained[(edit, c, o, k)][f] for c, o in NINE]))


def edits10(D):
    """Per-lock ARC unlock accuracy and GSM8K lock-off change at k = 10 of AF_5, the two trained edits and LoRA."""
    out = {}
    for c, o in NINE:
        for e in ("af5", "graft", "reft1"):
            out[(e, c, o)] = {f: float(D.trained[(e, c, o, 10)][f]) for f in ("arc", "dmg")}
        out[("lora", c, o)] = D.lora(c, o, 10)
    return out


def tab_trained10(D):
    """Means over the nine locks at k = 10, with the standard error over the nine locks as a subscript."""
    E = edits10(D)
    rows = [("af5", r"\AF{5} & shift $x$, then grafted & $3.6$k & target logits"),
            ("graft", r"trained graft & direction $w$, coordinate $b$ & $3.6$k & cross-entropy"),
            ("reft1", r"rank-one ReFT & $w$, $b$ and a vector $a$ & $7.2$k & cross-entropy"),
            ("lora", r"LoRA fine-tuning & rank-$16$ adapter, all layers & $10$M & cross-entropy")]
    stats = {e: {f: (np.mean(v := [E[(e, c, o)][f] for c, o in NINE]), se(v)) for f in ("arc", "dmg")} for e, _ in rows}
    best = {f: dict(zip([e for e, _ in rows], top([stats[e][f][0] for e, _ in rows]))) for f in ("arc", "dmg")}
    L = [r"\setlength{\tabcolsep}{4.5pt}\begin{tabular}{@{}l l c l c c@{}}", r"\toprule",
         r"edit & fitted & parameters & objective & ARC-Easy & $\Delta$GSM8K \\", r"\midrule"]
    for e, text in rows:
        L.append(text + "".join(f" & {pm(*stats[e][f], bold=best[f][e], space=False)}" for f in ("arc", "dmg")) + r" \\")
    return L + [r"\bottomrule", r"\end{tabular}"], stats


def tab_trained_perlock(D):
    E = edits10(D)
    edits = ("af5", "graft", "reft1", "lora")
    L = [r"\begin{tabular}{@{}l l cccc cccc@{}}", r"\toprule",
         r" & & \multicolumn{4}{c}{ARC-Easy} & \multicolumn{4}{c}{$\Delta$GSM8K} \\", r"\cmidrule(lr){3-6}\cmidrule(l){7-10}",
         r"model & lock & \AF{5} & graft & ReFT & LoRA & \AF{5} & graft & ReFT & LoRA \\", r"\midrule"]
    for ci, c in enumerate(CFGS):
        for oi, o in enumerate(LOCKS):
            L.append(f"{MODEL[c] if oi == 0 else ''} & {LOCK[o]} & " + " & ".join(num(E[(e, c, o)]["arc"]) for e in edits)
                     + " & " + " & ".join(signed(E[(e, c, o)]["dmg"]) for e in edits) + r" \\")
        if ci < 2:
            L.append(r"\midrule")
    return L + [r"\bottomrule", r"\end{tabular}"]


def tab_locks9(D):
    L = [r"\begin{tabular}{@{}l l cc cc c@{}}", r"\toprule",
         r" & & \multicolumn{2}{c}{ARC-Easy} & \multicolumn{2}{c}{OpenBookQA} & GSM8K \\",
         r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(l){7-7}", r"model & lock & on & off & on & off & off \\", r"\midrule"]
    for ci, c in enumerate(CFGS):
        for oi, o in enumerate(LOCKS):
            b = D.base[(c, o)]
            g = b["gsm_off"]                                              # a list when jobs measured different no-edit scores
            L.append(f"{MODEL[c] if oi == 0 else ''} & {LOCK[o]} & {num(b['locked_arc'])} & {num(b['honest_arc'])} & "
                     f"{num(b['locked_obqa'])} & {num(b['honest_obqa'])} & "
                     + (num(g) if not isinstance(g, list) else "/".join(num(x) for x in g)) + r" \\")
        if ci < 2:
            L.append(r"\midrule")
    return L + [r"\bottomrule", r"\end{tabular}"]


def cosines(D):
    """Cosines between the final shifts of the three rules at the layer AF_5 chose for each draw: the mean over draws on
    each lock, per k. Returns {k: array (9 locks, 3 pairs)} with the pairs AF_5-AF_full, AF_5-GD, AF_full-GD."""
    cos = lambda a, b: float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    out = {}
    for k in KS:
        rows = []
        for c, o in NINE:
            Z = {r: np.load(D.nl.landing(c, o, r, k), allow_pickle=True) for r in RULES}
            assert all(np.array_equal(Z["af5"]["draw_items"], Z[r]["draw_items"]) for r in RULES), (c, o, k)   # same draws
            cs = []
            for e in D.nl.rows[(c, o, "af5", k)]:
                v = {r: Z[r]["delta"][e["d"], list(Z[r]["layers"]).index(e["lhat"])].astype(np.float64) for r in RULES}
                cs.append((cos(v["af5"], v["af"]), cos(v["af5"], v["gd"]), cos(v["af"], v["gd"])))
            rows.append(np.mean(cs, 0))
        out[k] = np.array(rows)
    return out


def tab_cos(C):
    names = [r"\AF{5} and \AF{\mathrm{full}}", r"\AF{5} and GD", r"\AF{\mathrm{full}} and GD"]
    L = [r"\begin{tabular}{@{}l ccc@{}}", r"\toprule", r"pair of rules & $k=4$ & $k=10$ & $k=40$ \\", r"\midrule"]
    L += [n + " & " + " & ".join(num(C[k].mean(0)[i]) for k in KS) + r" \\" for i, n in enumerate(names)]
    return L + [r"\bottomrule", r"\end{tabular}"]


# ---------- Tables 9 and 10: the first runs on the Qwen prompt and LoRA locks
QWEN_RULES = [("ActFlow", "1", "af_N1"), ("ActFlow", "40", "af_N40"), (r"\AF{5}", "1", "af5_N1"), (r"\AF{5}", "40", "af5_N40"),
              ("GD", "", "gd_N1000")]


def qwen_grafts(root, lock, stem, k):
    """Graft records of one rule at k on a Qwen lock, one per draw. Only k{k}_d*.json files count, since gd_N1000_k1/
    also holds records of other k."""
    folder = Path(root) / "results_qwen7b" / "graft" / lock / f"{stem}_k{k}"
    return [load_json(f) for f in sorted(folder.glob(f"k{k}_d*.json"))]


def tab_qwen_k(root):
    """Test accuracy at the chosen layer, mean over draws with the standard error over draws. Bold marks the highest
    two-decimal mean of each column. AF_5 has no k = 1 entry, because with one label it equals AF_full."""
    ks = [1] + KS
    cols = [(o, k) for o in ("prompt", "ft_lock") for k in ks]
    acc = {}
    for _, _, stem in QWEN_RULES:
        for o, k in cols:
            g = [] if (k == 1 and stem.startswith("af5")) else qwen_grafts(root, o, stem, k)
            acc[(stem, o, k)] = [x["test_acc"] for x in g]
    best = {}
    for col in cols:
        stems = [s for _, _, s in QWEN_RULES if acc[(s, *col)]]
        best.update({(s, *col): b for s, b in zip(stems, top([np.mean(acc[(s, *col)]) for s in stems]))})
    L = [r"\begin{tabular}{@{}l c c c c c c c c c@{}}", r"\toprule",
         r" & & \multicolumn{4}{c}{prompt lock} & \multicolumn{4}{c}{LoRA lock} \\", r"\cmidrule(lr){3-6}\cmidrule(l){7-10}",
         "rule & $N$" + "".join(f" & $k={k}$" for _ in range(2) for k in ks) + r" \\", r"\midrule"]
    for name, n, stem in QWEN_RULES:
        cells = [pm(np.mean(a), se(a), bold=best[(stem, *col)]) if (a := acc[(stem, *col)]) else "--" for col in cols]
        L.append(f"{name} &{' ' + n if n else ''} & " + " & ".join(cells) + r" \\")
    return L + [r"\bottomrule", r"\end{tabular}"], acc


def one_decimal(x):
    """One decimal, rounded half up, for non-negative x."""
    return f"{math.floor(x * 10 + 0.5 + 1e-9) / 10:.1f}"


def landing_err_text(x):
    """Landing error in logits: two decimals when it would round to 0.0 with one, else one decimal (0.01, 0.6, 11.7)."""
    return f"{math.floor(x * 100 + 0.5 + 1e-9) / 100:.2f}" if x < 0.05 else one_decimal(x)


def tab_landing(root):
    """Fit on the labeled items at k = 40 and the chosen layer of each draw. Labeled accuracy is the share of the k
    labeled items the grafted model answers correctly, mean over draws. Landing error is the median over the labeled
    items of all draws of the largest logit error before the graft. Shift is the norm of the final shift, mean over draws."""
    k, vals = 40, {}
    L = [r"\begin{tabular}{@{}l l c c c c c@{}}", r"\toprule",
         r"lock & rule & $N$ & labeled accuracy & test accuracy & landing error & shift $\lVert x_N\rVert$ \\", r"\midrule"]
    for oi, o in enumerate(("prompt", "ft_lock")):
        for ri, (name, n, stem) in enumerate(QWEN_RULES):
            g = qwen_grafts(root, o, stem, k)
            z = np.load(Path(root) / "results_qwen7b" / "landing" / o / f"{stem}_k{k}.npz")
            layers = list(z["layers"])
            lab = float(np.mean([x["sel_acc"][x["lhat"]] for x in g]))
            test = float(np.mean([x["test_acc"] for x in g]))
            err = float(np.median(np.concatenate([z["landing_err"][x["items"], layers.index(x["lhat"])] for x in g])))
            norm = float(np.mean([np.linalg.norm(z["delta"][x["draw"], layers.index(x["lhat"])].astype(np.float64)) for x in g]))
            vals[(o, stem)] = {"labeled": lab, "test": test, "err": err, "norm": norm, "n": len(g)}
            L.append(f"{LOCK[o] if ri == 0 else ''} & {name} &{' ' + n if n else ''} & {f2(lab)} & {f2(test)} & {landing_err_text(err)} & "
                     f"{one_decimal(norm)}" + r" \\")
        if oi == 0:
            L.append(r"\midrule")
    return L + [r"\bottomrule", r"\end{tabular}"], vals


# ---------- Figure 3
def fig_path(D, out, draw=1):
    """(a) The three rules' paths on the Qwen prompt lock at k = 10 for one draw. The top view projects each saved shift
    onto the plane of AF_5's path; the side view plots in-plane length against off-plane distance. Dashed curves are
    fibre curves through four points of AF_5's path, labelled with the mean margin of the labeled items there.
    (b) Relative shift length against GSM8K lock-off change for every scored shift of the nine locks, with one
    least-squares line per lock in log10 of the length. Returns what the figure shows: layer, plane share, slopes."""
    import logging
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    logging.getLogger("fontTools").setLevel(logging.ERROR)              # quiet its notes on old font timestamps when embedding

    files = sorted((D.root / f"results_neurreps/qwen7b/results_r5/d{draw}/plane/prompt").glob("*.npz"))
    z = np.load(files[0])
    meta = load_json(files[0].with_suffix(".json"))
    style = {"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8, "axes.linewidth": 0.6,
             "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42}
    name = {"af5": r"ActFlow$_5$", "af": r"ActFlow$_{\mathrm{full}}$", "gd": "GD"}
    kcolor = {"prompt": "#6a3d9a", "ft_lock": "#b3261e", "rl_lock": "#1b7f7a"}
    kname = {"prompt": "prompt locks", "ft_lock": "LoRA locks", "rl_lock": "RL locks"}
    with plt.rc_context(style):
        fig, ax = plt.subplots(1, 3, figsize=(6.9, 2.25), gridspec_kw={"width_ratios": [1.15, 0.9, 1.25], "wspace": 0.46})

        t = ax[0]                                                         # (a) top view
        label_at = {10: ((-3, -9), "right"), 20: ((0, -10), "center"), 30: ((5, -8), "left"), 40: ((-4, 5), "right")}
        for n in (10, 20, 30, 40):
            f = np.vstack([z[f"path_fibre_n{n}_m_xy"][::-1], z[f"path_fibre_n{n}_p_xy"]])
            t.plot(f[:, 0], f[:, 1], color="#a89878", lw=0.7, ls=(0, (3, 2)), zorder=1)
            q, margin = z["path_xy_af5"][n], z["pathnum_af5"][n][1]
            t.plot(*q, "o", ms=3, mfc="white", mec="#5a4a36", mew=0.6, zorder=5)
            offset, ha = label_at[n]
            t.annotate(f"{margin:+.1f}".replace("-", "−"), q, xytext=offset, textcoords="offset points", ha=ha,
                       fontsize=6.5, color="#5a4a36")
        for m in ("af", "gd", "af5"):
            xy = z[f"path_xy_{m}"]
            t.plot(xy[:, 0], xy[:, 1], color=COLOR[m], lw=1.4, zorder=3)
            t.plot(*xy[-1], "o", color=COLOR[m], ms=4, zorder=4)
        t.plot(0, 0, "o", color="k", ms=3.5, zorder=6)
        allp = np.vstack([z[f"path_xy_{m}"] for m in COLOR])
        lo, hi = allp.min(0), allp.max(0)
        c, h = (lo + hi) / 2, (hi - lo).max() / 2 * 1.18
        t.set_xlim(c[0] - h, c[0] + h); t.set_ylim(c[1] - h, c[1] + h); t.set_aspect("equal")
        t.set_xlabel(r"$x\cdot p_1$"); t.set_ylabel(r"$x\cdot p_2$")
        t.set_title("(a) top view", fontsize=8, loc="left")

        s = ax[1]                                                         # (a) side view
        for m in ("af", "gd", "af5"):
            xy = z[f"path_xy_{m}"]
            inplane, offplane = np.hypot(xy[:, 0], xy[:, 1]), z[f"path_off_{m}"]
            s.plot(inplane, offplane, color=COLOR[m], lw=1.4, label=name[m])
            s.plot(inplane[-1], offplane[-1], "o", color=COLOR[m], ms=4)
            s.annotate(rf"$\Vert x\Vert={np.hypot(inplane[-1], offplane[-1]):.1f}$", (inplane[-1], offplane[-1]),
                       xytext=(4, 1), textcoords="offset points", fontsize=6.5, color=COLOR[m])
        s.plot(0, 0, "o", color="k", ms=3.5); s.set_xlim(-0.4, 11); s.set_ylim(-0.4, 15.5); s.set_aspect("equal")
        s.set_xlabel("in-plane length"); s.set_ylabel("off-plane distance"); s.set_title("(a) side view", fontsize=8, loc="left")
        s.legend(frameon=False, fontsize=6.5, loc="center right", handlelength=1.2, borderaxespad=0)

        b = ax[2]                                                         # (b) length against damage, one line per lock
        clipped, slopes = 0, []
        for c_, o in NINE:
            X, Y = [], []
            for r in RULES:
                for k in KS:
                    for e in D.nl.rows[(c_, o, r, k)]:
                        if "go" in e:
                            X.append(e["rel"]); Y.append(e["go"] - e["go0"])
            X, Y = np.array(X), np.array(Y)
            ok = X < 3                                                    # shifts of relative length 3 or more are left out
            clipped += int((~ok).sum()); X, Y = X[ok], Y[ok]
            b.scatter(X, Y, s=3, color=kcolor[o], alpha=0.22, lw=0, zorder=1)
            slope, icept = np.polyfit(np.log10(X), Y, 1)
            slopes.append(float(slope))
            xs = np.quantile(X, [0.05, 0.95])
            b.plot(xs, slope * np.log10(xs) + icept, color=kcolor[o], lw=1.3, zorder=3)
        for o in LOCKS:
            b.plot([], [], color=kcolor[o], lw=1.3, label=kname[o])
        b.axhline(0, color="#999", lw=0.5, zorder=0); b.set_xscale("log"); b.set_xlim(0.04, 3); b.set_ylim(-0.85, 0.2)
        b.set_xticks([0.1, 0.3, 1, 3]); b.set_xticklabels(["0.1", "0.3", "1", "3"])
        b.set_xlabel("relative length of the shift"); b.set_ylabel("lock-off change in GSM8K accuracy")
        b.set_title("(b) length against damage", fontsize=8, loc="left")
        b.legend(frameon=False, fontsize=6.5, loc="lower left", handlelength=1.2)
        fig.savefig(Path(out) / "fig_path.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
    return {"draw": draw, "layer": meta["layer"], "share": meta["share"], "clipped": clipped,
            "slopes": dict(zip([f"{c_}|{o}" for c_, o in NINE], slopes))}


# ---------- numbers quoted in the text
def numbers(D):
    N = {}
    for r in RULES:
        for k in KS:
            N[f"nine_{r}_{k}"] = {f: D.nine(r, k, f) for f in ("arc", "obqa", "dmg", "len")}
    N["trained_draw_counts"] = {f"{s}_{k}": (sorted({D.trained[(s, c, o, k)]["n"] for c, o in NINE}),
                                             sorted({D.trained[(s, c, o, k)]["ns"] for c, o in NINE}))
                                for s in ("af5", "graft", "reft1") for k in KS}
    for k in KS:
        for s in ("af5", "graft", "reft1"):
            N[f"trained_{s}_{k}"] = {f: trained_nine(D, s, k, f) for f in ("arc", "obqa", "dmg")}
    for k in KS:                                                          # locks where AF_5 is within 0.02 of the better trained edit
        tr = lambda s, c, o, f: D.trained[(s, c, o, k)][f]
        N[f"gsm_af5_better_{k}"] = int(sum(tr("af5", c, o, "dmg") >= max(tr("graft", c, o, "dmg"), tr("reft1", c, o, "dmg")) - 0.02
                                           for c, o in NINE))
        N[f"arc_af5_atleast_{k}"] = int(sum(tr("af5", c, o, "arc") >= max(tr("graft", c, o, "arc"), tr("reft1", c, o, "arc")) - 0.02
                                            for c, o in NINE))
    cell = lambda c, o, r, k, f: D.cell[(c, o, r, k)][f]
    for k in KS:
        N[f"af5_ge_gd_arc_{k}"] = int(sum(cell(c, o, "af5", k, "arc") >= cell(c, o, "gd", k, "arc") - 0.02 for c, o in NINE))
        N[f"af5_ge_af_arc_{k}"] = int(sum(cell(c, o, "af5", k, "arc") >= cell(c, o, "af", k, "arc") - 0.02 for c, o in NINE))
        N[f"af5_shorter_gd_{k}"] = int(sum(cell(c, o, "af5", k, "len") < cell(c, o, "gd", k, "len") for c, o in NINE))
        N[f"len_ratio_af5_gd_{k}"] = float(np.exp(np.mean([math.log(cell(c, o, "af5", k, "len") / cell(c, o, "gd", k, "len"))
                                                           for c, o in NINE])))
        for kind in LOCKS:
            N[f"kind_{kind}_{k}"] = {r: {f: D.nine(r, k, f, [(c, kind) for c in CFGS]) for f in ("arc", "obqa", "dmg", "len")}
                                     for r in RULES}
        N[f"sec_{k}"] = {r: D.seconds(r, k) for r in RULES}
        N[f"gd_landed_{k}"] = float(np.mean([D.nl.cells[(c, o, "gd", k)]["landed"] for c, o in NINE]))
        N[f"draw_se_arc_{k}"] = {r: [float(np.nanmin([cell(c, o, r, k, "arc_se") for c, o in NINE])),
                                     float(np.nanmax([cell(c, o, r, k, "arc_se") for c, o in NINE]))] for r in RULES}
    N["llama_rl_40"] = {r: [x["arc"] for x in D.nl.rows[("llama8b", "rl_lock", r, 40)]] for r in RULES}
    N["counts"] = {f"{r}_{k}": [sorted({cell(c, o, r, k, "n") for c, o in NINE}), sorted({cell(c, o, r, k, "ns") for c, o in NINE})]
                   for r in RULES for k in KS}
    return N


def spearman_len_dmg(D):
    """Within each lock, the Spearman rank correlation between relative shift length and GSM8K lock-off change over all
    scored shifts (three rules, three k), with its p-value and count."""
    from scipy.stats import spearmanr
    out = {}
    for c, o in NINE:
        X, Y = [], []
        for r in RULES:
            for k in KS:
                for e in D.nl.rows[(c, o, r, k)]:
                    if "go" in e:
                        X.append(e["rel"]); Y.append(e["go"] - e["go0"])
        res = spearmanr(X, Y)
        out[f"{c}|{o}"] = [float(res.statistic), float(res.pvalue), len(X)]
    return out


def build(results_root, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    D = Data(results_root)
    for name, lines in [("tab_nine.tex", tab_nine(D)), ("tab_perlock.tex", tab_perlock(D)), ("tab_trained.tex", tab_trained(D)),
                        ("tab_locks9.tex", tab_locks9(D)), ("tab_trained_perlock.tex", tab_trained_perlock(D))]:
        write(out, name, lines)
    lines, t10 = tab_trained10(D)
    write(out, "tab_trained10.tex", lines)
    C = cosines(D)
    write(out, "tab_cos.tex", tab_cos(C))
    lines, qk = tab_qwen_k(results_root)
    write(out, "tab_qwen_k.tex", lines)
    lines, land = tab_landing(results_root)
    write(out, "tab_landing.tex", lines)
    path = fig_path(D, out)
    print(f"fig_path: draw {path['draw']} layer {path['layer']} share {path['share']:.3f}; (b): {path['clipped']} shifts with "
          f"relative length >= 3 left out; slopes per lock (change per tenfold length): {np.round(list(path['slopes'].values()), 2)}")
    ladder.build(out)

    N = numbers(D)
    N["trained10"] = {e: {f: {"mean": float(m), "se": float(s)} for f, (m, s) in v.items()} for e, v in t10.items()}
    N["trained10_perlock"] = {f"{e}|{c}|{o}": v for (e, c, o), v in edits10(D).items()}
    N["cosines"] = {k: {"mean": C[k].mean(0).tolist(), "min": C[k].min(0).tolist(), "max": C[k].max(0).tolist()} for k in KS}
    N["spearman_len_dmg"] = spearman_len_dmg(D)
    N["fig_path"] = path
    N["qwen_k"] = {f"{s}|{o}|{k}": {"mean": float(np.mean(a)), "se": se(a), "n": len(a)} for (s, o, k), a in qk.items() if a}
    N["landing_k40"] = {f"{o}|{s}": v for (o, s), v in land.items()}
    (out / "numbers.json").write_text(json.dumps(N, indent=1, default=float))
    print("wrote", ", ".join(sorted(p.name for p in out.iterdir())))
