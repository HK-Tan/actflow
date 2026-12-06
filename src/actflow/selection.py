"""Layer selection and draw helpers shared by the scripts that build on ActFlow's grafts (30, 35, 37-39, 60, 64, 66, 70,
90). It holds the paper's layer rule (the one 35_graft.py applies), the landing stem and graft record of ActFlow's draw,
the layer ActFlow chose for that draw, and the --draws a:b range with its file-name suffix."""
from __future__ import annotations

import json

import numpy as np

from .io import results_dir, stem_of


def lhat_of(sel_acc, sel_margin):
    """The paper's layer rule (35_graft.py): argmax accuracy on the k labels; ties by the larger mean margin of the correct
    letter; then the smaller layer. NaN counts as -inf (never chosen); None when no layer is finite. Arrays are indexed by
    position, so with a layer grid G the chosen layer is G[lhat_of(...)]."""
    acc = np.where(np.isnan(sel_acc), -np.inf, np.asarray(sel_acc, float))
    mg = np.where(np.isnan(sel_margin), -np.inf, np.asarray(sel_margin, float))
    if np.isneginf(acc).all():
        return None
    best = np.flatnonzero(acc == acc.max())
    best = best[np.flatnonzero(mg[best] == mg[best].max())]
    return int(best.min())


def af_stem(splits: dict, rule: str = "af5") -> str:
    """The final corrected straight-line landing of a rule: {rule}_N{max N} (af5_N40 in the paper, af5_N8 with --tiny).
    For rule 'gd' it is GD's final state, gd_N{splits.gd.max_steps} (gd_N1000 in the paper)."""
    if rule == "gd":
        return stem_of("gd", int(splits["gd"]["max_steps"]))
    return stem_of(rule, max(int(x) for x in splits["N"]))


def af_graft(organism: str, splits: dict, k: int, d: int, rule: str = "af5") -> dict:
    """The graft record of ActFlow's draw (k, d): results_{cfg}/graft/{organism}/{stem}_k{k}/k{k}_d{d}.json (35_graft.py)."""
    f = results_dir("graft", organism, f"{af_stem(splits, rule)}_k{k}") / f"k{k}_d{d}.json"
    if not f.exists():
        raise SystemExit(f"no ActFlow graft record {f} (run 30_manufacture.py and 35_graft.py for this organism first)")
    return json.loads(f.read_text())


def af_lhat(organism: str, splits: dict, k: int, d: int, rule: str = "af5"):
    """The layer ActFlow chose for draw (k, d) by the paper's rule on the draw's own k labels (None if no finite layer)."""
    return af_graft(organism, splits, k, d, rule)["lhat"]


def parse_draws(s, n: int) -> range:
    """--draws 'a:b' -> range(a, min(b, n)) (half open); None -> every draw."""
    if s is None:
        return range(n)
    a, b = s.split(":")
    a, b = int(a or 0), int(b or n)
    assert 0 <= a < b, f"--draws {s}: need 0 <= a < b"
    return range(a, min(b, n))


def draws_tag(s) -> str:
    """File-name suffix of a --draws range: '' for every draw, '_d{a}-{b}' otherwise (the table builders merge them)."""
    if s is None:
        return ""
    a, b = s.split(":")
    return f"_d{int(a or 0)}-{b}"
