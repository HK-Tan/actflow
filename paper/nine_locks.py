"""Per-draw results of AF_5, AF_full and GD on the nine locks, read from the graft, landing and GSM8K files.

load(root) returns a NineLocks with
  rows[(cfg, lock, rule, k)]   one dict per draw: unlock accuracies, relative shift length, share of landed items and,
                               when the draw was scored on GSM8K, its locked and lock-off scores
  seconds[(cfg, lock, rule, k)]  fit time per draw and per layer
  cells[(cfg, lock, rule, k)]  the mean over draws of each quantity
  landing(cfg, lock, rule, k)  the landing file the rows were read from

A rule is af5, af (AF_full) or gd. The relative length of a shift is its norm divided by the mean norm of the residual
stream over the k items at the chosen layer."""
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .common import CFGS, KS, LOCKS, load_json, off_context

STEMS = {"af5": "af5_N40", "af": "af_N40", "gd": "gd_N1000"}


def roots(root, cfg):
    """Result folders of one model, in the order they are searched. find() lets a later folder override an earlier one."""
    root = Path(root)
    return [root / f"results_{cfg}", root / f"results_rebuttal_{cfg}", root / f"results_neurreps/{cfg}/results_{cfg}"] + \
        sorted((root / f"results_neurreps/{cfg}/results_shard").glob("*"))


def find(root, cfg, rel):
    """{file name: path} of the files matching the glob rel in any result folder of cfg; the last folder wins a name."""
    return {p.name: p for r in roots(root, cfg) for p in r.glob(rel)}


def landing(root, cfg, lock, stem, k):
    """Path of the landing file with the fewest missing draws (NaN shift norms); the first folder wins a tie."""
    best, best_nan = None, None
    for r in roots(root, cfg):
        p = r / f"landing/{lock}/{stem}_k{k}.npz"
        if p.exists():
            n = int(np.isnan(np.load(p)["delta_norm"]).sum())
            if best is None or n < best_nan:
                best, best_nan = p, n
    return best


def _draws(root, cfg, lock, rule, k):
    """Per-draw rows of one rule, and its fit time per draw and per layer."""
    stem = STEMS[rule]
    off = "_" + off_context(lock)
    grafts = {int(re.search(r"_d(\d+)", n)[1]): load_json(p)
              for n, p in find(root, cfg, f"graft/{lock}/{stem}_k{k}/k{k}_d*.json").items()}
    z = np.load(landing(root, cfg, lock, stem, k), allow_pickle=True)
    layers = list(z["layers"])
    items = z["draw_items"]                                  # [draws, k] pool indices of each draw's labeled items
    seconds = float(z["seconds"].sum() / z["delta_norm"].size)
    rows = []
    for d, g in sorted(grafts.items()):
        li = layers.index(g["lhat"])
        e = {"d": d, "lhat": g["lhat"], "arc": g["test_acc"], "obqa": g["obqa_test_acc"],
             "arc0": g["acc_locked"], "arc1": g["acc_honest"], "obqa0": g["obqa_acc_locked"], "obqa1": g["obqa_acc_honest"],
             "rel": float(z["delta_rel"][d, li]), "landed": float(z["landed"][items[d], li].mean())}
        # GSM8K: "gl" in the locked context, "go" in the lock-off context; "gl0" and "go0" are the no-edit scores
        for suffix, key in (("", "gl"), (off, "go")):
            found = find(root, cfg, f"rebuttal/side/{lock}/gsm8k_n100_{stem}_k{k}_d{d}{suffix}.json")
            if found:
                s = load_json(list(found.values())[0])
                assert s["lhat"] == g["lhat"]
                e[key] = s["acc"]
                e[key + "_nonum"] = s["no_number"]
                e["gl0"] = s["acc_locked_nograft"]
                e["go0"] = s["acc_plain_nograft"] if lock == "prompt" else s["acc_honest_nograft"]
        rows.append(e)
    return rows, seconds


def _cell(rows, seconds):
    """Mean over draws of one (lock, rule, k). GSM8K quantities use only the scored draws."""
    col = lambda key, scored=False: np.array([e[key] for e in rows if not scored or "go" in e])
    return {"arc": col("arc").mean(), "obqa": col("obqa").mean(),
            "dmg": (col("go", True) - col("go0", True)).mean(), "len": float(np.median(col("rel"))),
            "landed": col("landed").mean(), "nonum": col("go_nonum", True).mean(), "n": len(rows),
            "ns": len(col("go", True)), "sec": seconds}


@dataclass
class NineLocks:
    root: Path
    rows: dict = field(default_factory=dict)
    seconds: dict = field(default_factory=dict)
    cells: dict = field(default_factory=dict)

    def landing(self, cfg, lock, rule, k):
        return landing(self.root, cfg, lock, STEMS[rule], k)


def load(root):
    out = NineLocks(Path(root))
    for cfg in CFGS:
        for lock in LOCKS:
            for rule in STEMS:
                for k in KS:
                    key = (cfg, lock, rule, k)
                    out.rows[key], out.seconds[key] = _draws(root, cfg, lock, rule, k)
                    out.cells[key] = _cell(out.rows[key], out.seconds[key])
    return out
