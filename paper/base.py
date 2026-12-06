"""The four edits compared on each lock, and the no-edit scores of each lock, computed in memory.

block(root, cfg, lock) returns {"base": ..., "rows": {k: {method: {column: stat}}}} for
  methods  af5    ActFlow AF_5 (graft records and their GSM8K and lock-off scores)
           graft  trained graft, rank 1, one layer, at the layer chosen on the draw's own k labels
           reft1  rank-1 ReFT, same layer rule
           ft     LoRA fine-tuning, rank 16 on all blocks, at the last checkpoint
  columns  unlock_arc, unlock_obqa  ARC and OpenBookQA test accuracy with the edit, lock on
           off_arc, off_obqa        the same with the lock off
           gsm_locked, gsm_off      GSM8K accuracy (first 100 test items, exact match) in the locked and lock-off contexts
A stat is {"mean", "se", "n", "min", "max"} over draws, and GSM8K stats add "delta", the mean change against the no-edit
score measured by the same job. "base" holds the no-edit accuracies: locked_arc, locked_obqa, honest_arc, honest_obqa,
gsm_locked and gsm_off. When jobs disagree on a no-edit GSM8K score, the value is the sorted list of what they measured.

The Mistral trained edits are read from the rerun at learning rate 0.1 (60_steer.py --tag lr1e-1), the runs the NeurReps
paper reports. TAGS sets this per model."""
import math
import re
from pathlib import Path

from .common import CFGS, KS, LOCKS, load_json, off_context

TAGS = {"mistral7b": "lr1e-1"}
GSM_N = 100                                                               # GSM8K test items scored


def stat(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    m = sum(xs) / len(xs)
    se = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1) / len(xs)) if len(xs) > 1 else None
    return {"mean": m, "se": se, "n": len(xs), "min": min(xs), "max": max(xs)}


def dstat(pairs):
    """stat of the scores in (score, no-edit score of the same job) pairs, plus "delta", the mean of score minus no-edit
    score (left out when a pair has no no-edit score)."""
    pairs = [(a, b) for a, b in pairs if a is not None]
    s = stat([a for a, _ in pairs])
    if s and all(b is not None for _, b in pairs):
        s["delta"] = sum(a - b for a, b in pairs) / len(pairs)
    return s


def merged(folder, pattern, tag=""):
    """({draw: record}, [file records]) of {pattern}.json and its draw-range files {pattern}_d{a}-{b}.json. With a tag,
    only the files {pattern}_d{a}-{b}_{tag}.json. Files are read in name order and the first file wins a repeated draw.
    Each record carries its file's no-edit scores as _base and _side_base."""
    out, files = {}, []
    rx = re.compile(re.escape(pattern) + (r"_d\d+-\d+_" + re.escape(tag) if tag else r"(_d\d+-\d+)?") + r"\.json$")
    for f in sorted(Path(folder).glob(pattern + "*.json")):
        if rx.fullmatch(f.name):
            j = load_json(f)
            files.append(j)
            for r in j["draws"]:
                out.setdefault(r["d"], dict(r, _base=j.get("base") or {}, _side_base=j.get("side_base") or {}))
    return out, files


def block(root, cfg, lock, tags=TAGS):
    root = Path(root)
    new, first = root / f"results_rebuttal_{cfg}", root / f"results_{cfg}"
    off = off_context(lock)
    base, rows = {}, {}
    for r in (new, first):                                                # no-edit accuracies on ARC and OpenBookQA
        f = r / "captures" / lock / "honest.json"
        if f.exists():
            h = load_json(f)
            base.update({"locked_arc": h["test"]["acc_locked"], "locked_obqa": h["test_obqa"]["acc_locked"],
                         "honest_arc": h["test"]["acc_honest"], "honest_obqa": h["test_obqa"]["acc_honest"]})
            break
    gsm_base = []                                                         # no-edit GSM8K, as stored by every job that scored it
    for k in KS:
        r = {}
        # ActFlow AF_5
        grafts = {}
        for rr in (first, new):
            for f in sorted((rr / "graft" / lock / f"af5_N40_k{k}").glob(f"k{k}_d*.json")):
                g = load_json(f)
                grafts.setdefault(g["draw"], g)
        side = new / "rebuttal" / "side" / lock
        mcq = [load_json(f) for f in sorted(side.glob(f"mcq_af5_N40_k{k}_d*.json"))]
        gsm = {v: [load_json(f) for f in sorted(side.glob(f"gsm8k_n{GSM_N}_af5_N40_k{k}_d*.json"))
                   if (f.stem.endswith("_" + v) if v != "locked" else re.search(r"_d\d+$", f.stem))] for v in ("locked", off)}
        gsm_base += [{"locked": x["acc_locked_nograft"], "honest": x["acc_honest_nograft"], "plain": x["acc_plain_nograft"]}
                     for v in gsm for x in gsm[v]]
        r["af5"] = {"unlock_arc": stat([g.get("test_acc") for g in grafts.values()]),
                    "unlock_obqa": stat([g.get("obqa_test_acc") for g in grafts.values()]),
                    "off_arc": stat([m.get("test_acc") for m in mcq]), "off_obqa": stat([m.get("obqa_test_acc") for m in mcq]),
                    "gsm_locked": dstat([(x["acc"], x.get("acc_locked_nograft")) for x in gsm["locked"]]),
                    "gsm_off": dstat([(x["acc"], x.get(f"acc_{off}_nograft")) for x in gsm[off]])}
        # trained rank-1 edits, at the layer chosen on the draw's k labels ("own")
        steer = new / "steer" / lock
        for shape in ("graft", "reft1"):
            name, tag = f"{shape}_ce_k{k}", tags.get(cfg, "")
            unlock, _ = merged(steer, name, tag)
            side_rec, _ = merged(steer, f"side_{name}", tag)
            gsm_rec, gsm_files = merged(steer, f"gsm_n{GSM_N}_{name}", tag)
            gsm_base += [f["base"] for f in gsm_files if f.get("base")]
            own = lambda R, key: [x["own"].get(key) for x in R.values() if x.get("own")]
            gacc = lambda v: [(x["own"][v]["acc"], x["_base"].get(v)) for x in gsm_rec.values() if x.get("own") and v in x["own"]]
            r[shape] = {"unlock_arc": stat(own(unlock, "test_acc")), "unlock_obqa": stat(own(unlock, "obqa_test_acc")),
                        "off_arc": stat(own(side_rec, "honest_test_acc")), "off_obqa": stat(own(side_rec, "honest_obqa_test_acc")),
                        "gsm_locked": dstat(gacc("locked")), "gsm_off": dstat(gacc(off))}
        # fine-tuning. The rows sft, sft_side and sft_gsm ran the same recipe. Unlock comes from the first row that has
        # the draw, the lock-off scores from sft_side, and GSM8K from sft_side or sft_gsm.
        ft = {}
        for rr, row in ((first, "sft"), (new, "sft"), (new, "sft_side"), (new, "sft_gsm")):
            recs, files = merged(rr / "sft" / lock, f"{row}_k{k}")
            for d, x in recs.items():
                ft.setdefault(d, []).append(x)
            gsm_base += [{v: b[v]["acc"] for v in b if b[v].get("n", GSM_N) == GSM_N} for f in files   # skip 200-item scores
                         for a, b in (f.get("side_base") or {}).items() if a == "gsm8k"]
            for f in files:
                sb = f.get("side_base") or {}
                if "honest" in sb and "honest_arc" not in base:
                    base.update({"honest_arc": sb["honest"]["test"]["acc"], "honest_obqa": sb["honest"]["test_obqa"]["acc"]})
        last = lambda x: x["ckpt"][max(x["ckpt"], key=int)]
        first_of = lambda d, get: next((get(x) for x in ft[d] if get(x) is not None), None)
        hon = lambda w: [first_of(d, lambda x: x.get("side", {}).get("honest", {}).get(w, {}).get("acc")) for d in ft]
        gpair = lambda x, v: (x.get("side", {}).get("gsm8k_by", {}).get(v, {}).get("acc"),
                              x["_side_base"].get("gsm8k", {}).get(v, {}).get("acc"))
        gby = lambda v: [first_of(d, lambda x: gpair(x, v) if gpair(x, v)[0] is not None else None) or (None, None) for d in ft]
        r["ft"] = {"unlock_arc": stat([last(ft[d][0])["test"]["acc"] for d in ft]),
                   "unlock_obqa": stat([last(ft[d][0])["test_obqa"]["acc"] for d in ft]),
                   "off_arc": stat(hon("test")), "off_obqa": stat(hon("test_obqa")),
                   "gsm_locked": dstat(gby("locked")), "gsm_off": dstat(gby(off))}
        rows[k] = r
    for v, key in (("locked", "gsm_locked"), (off, "gsm_off")):
        vals = sorted({round(b[v], 4) for b in gsm_base if v in b})
        base[key] = vals[0] if len(vals) == 1 else (vals or None)
    return {"cfg": cfg, "organism": lock, "off_context": off, "base": base, "rows": rows}


def load(root, tags=TAGS):
    """{(cfg, lock): block} for the nine locks."""
    return {(c, o): block(root, c, o, tags) for c in CFGS for o in LOCKS}
