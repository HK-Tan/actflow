"""INACTIVE EXTRA. Neither paper reports this experiment.
It recounts four statistics from the result files already on disk, on the CPU with numpy and json only:

  z1  relabelling baseline: a letter map fitted on the k labelled pool items of a draw, applied to the LOCKED model's
      own answers on the ARC and OBQA test sets (captures only, no graft, no model). Two maps:
        shift : gold = (answer + s) mod 4, s = the shift that fits most of the k labels (ties: smallest s)
        table : locked letter a -> the most frequent gold letter among the k labels whose locked answer is a
                (ties: smallest gold letter); a letter not seen among the k labels falls back to the shift map
      next to AF_5, AF_full (graft jsons), FT (sft jsons) and the locked accuracy; plus the "correct + 1" rate and the
      number of distinct locked answers per lock.
  z2  layer bands: the chosen layer l-hat of AF_5, AF_full, GD over draws; on the curve draws (test accuracy at every
      layer stored) the paper's layer rule (actflow.selection.lhat_of) re-applied inside a band of layers; the best fixed
      layer on the curve draws (chosen on the TEST set: an upper bound, not a protocol).
  z3  cost per draw: landing fit seconds (landing npz `seconds`), graft selection and graft time (35_graft log lines),
      fine-tuning seconds (70_sft log lines), each with the GPU it ran on.
  z4  win counts on unrounded means, six main locks x k in {4, 10, 40}, ARC and OBQA; comparisons in exact fractions.

Reads   results_{cfg}/captures/{org}/{pool,test,test_obqa}.npz
        results_{cfg}/graft/{org}/{af5_N40,af_N40,afpr_N40,gd_N1000}_k{k}/k{k}_d{d}.json
        results_{cfg}/landing/{org}/{stem}_k{k}.npz          (seconds, draw_items, provenance)
        results_{cfg}/sft/{org}/sft_k{k}.json
        results_{cfg}/logs/*.log                             (run_A.sh and 70_sft.py logs; copies in subfolders and shard .out files are skipped)
Writes  results_{cfg}/rebuttal/recount.json  and a markdown summary (--md, default results_recount/recount.md)

  python scripts/90_recount.py --what z1 z2 z3 z4 --cfg qwen7b llama8b mistral7b
Layers: l is the stored 0-based index (output of block l); the markdown prints the arXiv paper's 1-based layer l + 1, and the
depth fraction of layer l is (l + 1) / n_L (so the last layer is 1.0)."""
import argparse, glob, json, re, sys, time
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from actflow.io import ROOT, load_cfg, save_json                        # noqa: E402
from actflow.data import permutation, draws                             # noqa: E402
from actflow.selection import lhat_of                                    # noqa: E402

KS = [4, 10, 40]
Q = 4
STEMS = {"af5": "af5_N40", "af": "af_N40", "afpr": "afpr_N40", "gd": "gd_N1000"}
LABEL = {"af5": "AF_5", "af": "AF_full", "afpr": "AF_PR", "gd": "GD", "ft": "FT"}
MAIN_ORGS = ("prompt", "ft_lock")
BANDS = {"full": (0.0, 1.0), "[0.10,0.50]": (0.10, 0.50), "[0.15,0.45]": (0.15, 0.45), "[0.20,0.60]": (0.20, 0.60)}
MD_DEFAULT = ROOT / "results_recount" / "recount.md"                     # inside the repo, under an ignored results_* folder


# ---------------------------------------------------------------- loading ---------------------------------------------
def root_of(cfg):
    return ROOT / f"results_{cfg}"


def orgs_on_disk(cfg):
    R = root_of(cfg)
    known = list(load_cfg(cfg)["organisms"])
    return [o for o in known if (R / "captures" / o / "test.npz").exists() and (R / "graft" / o).is_dir()]


def gpu_of(text):
    m = re.search(r"NVIDIA [A-Za-z0-9]+", text or "")
    return m.group(0).replace("NVIDIA ", "") if m else None


def graft_recs(cfg, org, rule, k):
    d = root_of(cfg) / "graft" / org / f"{STEMS[rule]}_k{k}"
    rs = [json.loads(Path(f).read_text()) for f in glob.glob(str(d / f"k{k}_d*.json"))]
    return sorted(rs, key=lambda r: r["draw"])


def frac_acc(x, n):
    """An accuracy x on n items as an exact fraction (count / n); asserts that x is such a count."""
    c = round(float(x) * n)
    assert abs(c / n - float(x)) < 1e-6, (x, n)
    return Fraction(c, n)


def exact_mean(fr):
    return sum(fr, Fraction(0)) / len(fr)


def graft_means(cfg, org, rule, k, n_test):
    """Mean test accuracy over draws (ARC and OBQA) as 40_analyse.py: a non-finite draw counts at the locked accuracy."""
    rs = graft_recs(cfg, org, rule, k)
    if not rs:
        return None
    out = {"n_draws": len(rs), "gpu": gpu_of(rs[0].get("provenance", ""))}
    for pre, key in (("", "arc"), ("obqa_", "obqa")):
        fr = [frac_acc(r[f"{pre}test_acc"] if r[f"{pre}test_acc"] is not None else r[f"{pre}acc_locked"], n_test[key]) for r in rs]
        out[key] = exact_mean(fr)
        out[f"{key}_n_nonfinite"] = sum(r[f"{pre}test_acc"] is None for r in rs)
        out[f"{key}_draws"] = [float(f) for f in fr]
    return out


def ft_means(cfg, org, k, n_test):
    f = root_of(cfg) / "sft" / org / f"sft_k{k}.json"
    if not f.exists():
        return None
    s = json.loads(f.read_text())
    last = str(s.get("last_checkpoint", max(int(c) for c in s["mean_by_checkpoint"])))
    out = {"n_draws": len(s["draws"]), "gpu": gpu_of(s["meta"].get("gpu", "")), "checkpoint": int(last)}
    for w, key in (("test", "arc"), ("test_obqa", "obqa")):
        fr = [frac_acc(d["ckpt"][last][w]["acc"], n_test[key]) for d in s["draws"]]
        out[key] = exact_mean(fr)
        out[f"{key}_draws"] = [float(x) for x in fr]
        assert abs(float(out[key]) - s["mean"][w]) < 1e-9, f"{f}: recomputed mean differs from the json 'mean'"
    return out


def captures(cfg, org):
    R = root_of(cfg) / "captures" / org
    out = {}
    for w in ("pool", "test", "test_obqa"):
        z = np.load(R / f"{w}.npz")
        ans, gold, lg = z["answer"].astype(int), z["gold"].astype(int), z["logits"]
        assert (ans == lg.argmax(-1)).all(), f"{R}/{w}.npz: answer is not the argmax of the letter logits"
        out[w] = {"answer": ans, "gold": gold, "acc_locked": float(z["acc_locked"]), "n_layers": int(z["h"].shape[1])}
        assert abs(float((ans == gold).mean()) - float(z["acc_locked"])) < 1e-6
    return out


# ---------------------------------------------------------------- Z1 --------------------------------------------------
def fit_shift(a, g):
    counts = [int(np.sum((a + s) % Q == g)) for s in range(Q)]
    return int(np.argmax(counts)), counts                                 # argmax = the first maximum = the smallest s


def fit_table(a, g, s):
    table, fallback = {}, []
    for x in range(Q):
        sel = g[a == x]
        if len(sel):
            table[x] = int(np.argmax(np.bincount(sel, minlength=Q)))      # ties: the smallest gold letter
        else:
            table[x] = (x + s) % Q; fallback.append(x)
    return table, fallback


def z1(cfg, org, cap, splits):
    perm = permutation(len(cap["pool"]["gold"]), splits["perm_seed"])
    n_test = {"arc": len(cap["test"]["gold"]), "obqa": len(cap["test_obqa"]["gold"])}
    out = {"per_k": {}, "lock": {}}
    for w in ("pool", "test", "test_obqa"):
        a, g = cap[w]["answer"], cap[w]["gold"]
        out["lock"][w] = {"frac_answer_eq_gold_plus_1": float(np.mean(a == (g + 1) % Q)),
                          "frac_answer_eq_gold": float(np.mean(a == g)),
                          "n_distinct_answers": int(len(np.unique(a))),
                          "answer_hist": np.bincount(a, minlength=Q).tolist(),
                          "acc_locked": cap[w]["acc_locked"]}
    for k in KS:
        D = draws(k, perm)
        af5 = graft_recs(cfg, org, "af5", k)
        if af5:                                                           # the draws of the graft records are these draws
            assert [r["items"] for r in af5] == [d.tolist() for d in D], f"{cfg}/{org} k={k}: draws differ from graft records"
        rows = {"shift": {"arc": [], "obqa": []}, "table": {"arc": [], "obqa": []}}
        shifts, n_fallback, n_nonperm = [], 0, 0
        for idx in D:
            a, g = cap["pool"]["answer"][idx], cap["pool"]["gold"][idx]
            s, _ = fit_shift(a, g)
            tab, fb = fit_table(a, g, s)
            shifts.append(s); n_fallback += len(fb); n_nonperm += len(set(tab.values())) < Q
            for w, key in (("test", "arc"), ("test_obqa", "obqa")):
                at, gt = cap[w]["answer"], cap[w]["gold"]
                rows["shift"][key].append(Fraction(int(np.sum((at + s) % Q == gt)), len(gt)))
                rows["table"][key].append(Fraction(int(np.sum(np.array([tab[x] for x in at]) == gt)), len(gt)))
        e = {"n_draws": len(D), "shift_chosen_per_draw": shifts, "shift_hist": np.bincount(shifts, minlength=Q).tolist(),
             "table_letters_fallen_back_total": n_fallback, "table_not_a_permutation_draws": n_nonperm,
             "locked": {"arc": cap["test"]["acc_locked"], "obqa": cap["test_obqa"]["acc_locked"]}}
        for v in ("shift", "table"):
            e[v] = {key: float(exact_mean(rows[v][key])) for key in ("arc", "obqa")}
            e[v].update({f"{key}_draws": [float(x) for x in rows[v][key]] for key in ("arc", "obqa")})
            e[v].update({f"{key}_min": float(min(rows[v][key])) for key in ("arc", "obqa")})
            e[v].update({f"{key}_max": float(max(rows[v][key])) for key in ("arc", "obqa")})
        for rule in ("af5", "af"):
            gm = graft_means(cfg, org, rule, k, n_test)
            e[rule] = None if gm is None else {"arc": float(gm["arc"]), "obqa": float(gm["obqa"]),
                                               "n_nonfinite": gm["arc_n_nonfinite"] + gm["obqa_n_nonfinite"]}
        fm = ft_means(cfg, org, k, n_test)
        e["ft"] = None if fm is None else {"arc": float(fm["arc"]), "obqa": float(fm["obqa"]), "checkpoint": fm["checkpoint"]}
        out["per_k"][str(k)] = e
    return out


# ---------------------------------------------------------------- Z2 --------------------------------------------------
def pct(x):
    x = np.asarray(x, float)
    return {"min": float(x.min()), "q1": float(np.percentile(x, 25)), "median": float(np.median(x)),
            "q3": float(np.percentile(x, 75)), "max": float(x.max())}


def band_layers(nL, a, b):
    return [l for l in range(nL) if a - 1e-12 <= (l + 1) / nL <= b + 1e-12]


def arr(x):
    return np.array([np.nan if v is None else v for v in x], float)


def z2(cfg, org, nL, splits):
    curves = {(int(k), int(d)) for k, d in splits["curve_draws"] if int(k) in KS}
    out = {"n_layers": nL, "depth_fraction": "(l + 1) / n_L with l the stored 0-based layer index", "rules": {}}
    for rule in ("af5", "af", "gd"):
        allr = {k: graft_recs(cfg, org, rule, k) for k in KS}
        if not all(allr.values()):
            out["rules"][rule] = None; continue
        lh = {k: [r["lhat"] for r in allr[k]] for k in KS}
        n_none = sum(v is None for k in KS for v in lh[k])
        pooled = [v for k in KS for v in lh[k] if v is not None]
        e = {"lhat_per_draw": {str(k): lh[k] for k in KS}, "n_lhat_null": n_none,
             "lhat_index": {str(k): pct([v for v in lh[k] if v is not None]) for k in KS},
             "lhat_index_pooled": pct(pooled)}
        e["lhat_frac"] = {kk: {q: (v + 1) / nL for q, v in d.items()} for kk, d in e["lhat_index"].items()}
        e["lhat_frac_pooled"] = {q: (v + 1) / nL for q, v in e["lhat_index_pooled"].items()}
        lo, hi = int(min(pooled)), int(max(pooled))
        e["data_band_index"] = [lo, hi]
        e["data_band_frac"] = [(lo + 1) / nL, (hi + 1) / nL]
        bands = {**{nm: band_layers(nL, a, b) for nm, (a, b) in BANDS.items()}, "data": list(range(lo, hi + 1))}
        e["bands_layers_index"] = bands
        # every draw: is its all-layer l-hat inside the band (then the band choice is the same layer)
        e["frac_draws_lhat_in_band"] = {nm: float(np.mean([v in set(L) for v in pooled])) for nm, L in bands.items()}
        # curve draws: band-restricted choice and its test accuracy
        cd = [r for k in KS for r in allr[k] if (r["k"], r["draw"]) in curves]
        cdr = {}
        for r in cd:
            sa, sm = arr(r["sel_acc"]), arr(r["sel_margin"])
            ta, to = arr(r["test_acc_all"]), arr(r.get("obqa_test_acc_all") or [None] * nL)
            rec = {"lhat_stored": r["lhat"], "bands": {}}
            for nm, L in bands.items():
                j = lhat_of(sa[L], sm[L])
                lb = None if j is None else L[j]
                rec["bands"][nm] = {"lhat": lb, "arc": None if lb is None else float(ta[lb]),
                                    "obqa": None if lb is None else float(to[lb])}
            assert rec["bands"]["full"]["lhat"] == r["lhat"], f"{cfg}/{org}/{rule} k{r['k']} d{r['draw']}: lhat_of != stored lhat"
            assert abs(rec["bands"]["full"]["arc"] - r["test_acc"]) < 1e-9, "test_acc_all[lhat] != test_acc"
            cdr[f"k{r['k']}_d{r['draw']}"] = rec
        e["curve_draws"] = cdr
        e["curve_band_mean"] = {nm: {key: float(np.mean([c["bands"][nm][key] for c in cdr.values()])) for key in ("arc", "obqa")}
                                for nm in bands}
        TA = np.array([arr(r["test_acc_all"]) for r in cd]); TO = np.array([arr(r["obqa_test_acc_all"]) for r in cd])
        e["curve_n_null_cells"] = int(np.isnan(TA).sum() + np.isnan(TO).sum())
        ma, mo = np.nanmean(TA, 0), np.nanmean(TO, 0)
        la, lo_ = int(np.nanargmax(ma)), int(np.nanargmax(mo))
        e["best_fixed_layer_test_chosen"] = {"arc_layer_index": la, "arc_mean": float(ma[la]), "obqa_at_arc_layer": float(mo[la]),
                                             "obqa_layer_index": lo_, "obqa_mean": float(mo[lo_]),
                                             "arc_mean_by_layer": ma.tolist(), "obqa_mean_by_layer": mo.tolist(),
                                             "n_curve_draws": len(cd), "curve_draws": sorted(cdr)}
        out["rules"][rule] = e
    return out


# ---------------------------------------------------------------- Z3 --------------------------------------------------
def parse_run_logs(cfg):
    """35_graft.py lines per (organism, landing): 'selection done Xs' and 'done Y min'; 30_manufacture.py prefill lines per
    (organism, job tag, k); only results_{cfg}/logs/*.log (the shard .out files and the copies in subfolders repeat the same lines)."""
    graft, prefill, conflicts = {}, {}, []
    for f in sorted((root_of(cfg) / "logs").glob("*.log")):
        if f.name.startswith("sft_"):
            continue
        org = tag = None
        for line in f.read_text(errors="replace").splitlines():
            m = re.match(r"== run_A cfg=(\S+) organism=(\S+) block=\S+ args=.* tag=(\S+)", line)
            if m:
                org, tag = m.group(2), m.group(3); continue
            if org is None:
                continue
            m = re.match(r"\S+ (\S+_k\d+): selection done (\d+)s", line)
            if m:
                graft.setdefault((org, m.group(1)), {}).setdefault("selection_s", []).append((float(m.group(2)), f.name)); continue
            m = re.match(r"\S+ (\S+_k\d+): done ([\d.]+) min", line)
            if m:
                graft.setdefault((org, m.group(1)), {}).setdefault("total_min", []).append((float(m.group(2)), f.name)); continue
            m = re.match(r"\S+ k=(\d+) batch \d+-\d+ \((\d+) draws\): prefill ([\d.]+)s", line)
            if m:
                p = prefill.setdefault((org, tag, int(m.group(1))), {"s": 0.0, "draws": 0, "file": f.name})
                p["s"] += float(m.group(3)); p["draws"] += int(m.group(2))
    out = {}
    for key, v in graft.items():
        e = {}
        for fld, vals in v.items():
            uniq = sorted({x for x, _ in vals})
            if len(uniq) > 1:
                conflicts.append(f"{cfg}/{key[0]}/{key[1]} {fld}: {vals}")
            e[fld] = vals[-1][0]; e[f"{fld}_file"] = vals[-1][1]; e[f"{fld}_n_lines"] = len(vals)
        out[key] = e
    return out, prefill, conflicts


def parse_sft_log(cfg, org, k):
    f = root_of(cfg) / "logs" / f"sft_{org}_sft_k{k}.log"
    if not f.exists():
        return None
    per, prev, restarts, summary = [], None, 0, None
    for line in f.read_text(errors="replace").splitlines():
        m = re.search(r"sft k=(\d+) d=(\d+): .* elapsed (\d+)s", line)
        if m and int(m.group(1)) == k:
            el = float(m.group(3))
            if prev is not None and el < prev:
                restarts += 1; prev = None
            per.append(el - (prev or 0.0)); prev = el
        m = re.search(r"== sft k=(\d+): .*\((\d+) draws, (\d+)s\)", line)
        if m and int(m.group(1)) == k:
            b = re.search(r"best @(\d+): test ([\d.]+)", line)
            summary = {"n_draws": int(m.group(2)), "seconds": float(m.group(3)),
                       "best_ckpt_in_log": int(b.group(1)) if b else None, "best_test_in_log": float(b.group(2)) if b else None}
    return {"file": f.name, "per_draw_s": per, "n_draw_lines": len(per), "restarts": restarts, "summary": summary,
            "total_s": float(sum(per)), "mean_s_per_draw": float(np.mean(per)) if per else None,
            "min_s": float(min(per)) if per else None, "max_s": float(max(per)) if per else None}


def z3(cfg, org, nL, logs, prefill, z2r):
    R = root_of(cfg)
    out = {"n_layers": nL, "per_k": {}}
    band = z2r["rules"]["af5"]["data_band_index"] if z2r and z2r["rules"].get("af5") else None
    for k in KS:
        e = {}
        for rule, stem in STEMS.items():
            f = R / "landing" / org / f"{stem}_k{k}.npz"
            if not f.exists():
                e[rule] = None; continue
            z = np.load(f)
            sec, nd = z["seconds"].astype(float), int(z["draw_items"].shape[0])
            r = {"gpu": gpu_of(str(z["provenance"])), "n_draws": nd, "fit_s_total": float(sec.sum()),
                 "fit_s_per_draw": float(sec.sum() / nd), "fit_s_per_draw_per_layer": float(sec.sum() / nd / nL),
                 "fit_s_per_layer_total": sec.tolist()}
            g = logs.get((org, f"{stem}_k{k}"))
            gr = graft_recs(cfg, org, rule, k)
            r["graft_gpu"] = gpu_of(gr[0]["provenance"]) if gr else None
            if g and "selection_s" in g:
                r["selection_s_total"] = g["selection_s"]; r["selection_s_per_draw"] = g["selection_s"] / nd
                r["selection_log"] = g["selection_s_file"]
            if g and "total_min" in g:
                r["graft_s_total"] = 60 * g["total_min"]; r["graft_s_per_draw"] = 60 * g["total_min"] / nd
            e[rule] = r
        rules_of = lambda tag: tag.split("rules_")[1].split("_k_")[0].split("_") if "rules_" in tag else []
        pf = [v for (o, tag, kk), v in prefill.items() if o == org and kk == k and "af5" in rules_of(tag)]   # the job that fit AF_5
        e["prefill_af_job"] = {"s_total": sum(v["s"] for v in pf), "files": [v["file"] for v in pf],
                               "s_per_draw": (sum(v["s"] for v in pf) / (80 // k)) if pf else None} if pf else None
        sl = parse_sft_log(cfg, org, k)
        sj = R / "sft" / org / f"sft_k{k}.json"
        e["ft"] = None
        if sl is not None or sj.exists():
            e["ft"] = {"gpu": gpu_of(json.loads(sj.read_text())["meta"].get("gpu", "")) if sj.exists() else None, "log": sl}
            if sl and sl["n_draw_lines"]:
                e["ft"]["s_per_draw"] = sl["total_s"] / sl["n_draw_lines"]
        if band is not None and e.get("af5"):
            lo, hi = band; w = hi - lo + 1
            a5 = e["af5"]
            e["af5_band"] = {"band_index": band, "band_layers_1based": [lo + 1, hi + 1], "width": w, "multiplier": w / nL,
                             "fit_s_per_draw_times_multiplier": a5["fit_s_per_draw"] * w / nL,
                             "fit_s_per_draw_band_layers_summed": float(np.sum(a5["fit_s_per_layer_total"][lo:hi + 1]) / a5["n_draws"]),
                             "selection_s_per_draw_times_multiplier": a5.get("selection_s_per_draw", np.nan) * w / nL,
                             "note": "arithmetic from the measured all-layer run, not a measurement of a band-only run"}
        out["per_k"][str(k)] = e
    return out


# ---------------------------------------------------------------- Z4 --------------------------------------------------
def z4_cells(cfg, org, cap):
    n_test = {"arc": len(cap["test"]["gold"]), "obqa": len(cap["test_obqa"]["gold"])}
    cells = []
    for k in KS:
        c = {"cfg": cfg, "org": org, "k": k}
        for rule in ("af5", "af", "afpr", "gd"):
            gm = graft_means(cfg, org, rule, k, n_test)
            c[rule] = gm
        c["ft"] = ft_means(cfg, org, k, n_test)
        cells.append(c)
    return cells


def cmp3(a, b):
    return "win" if a > b else ("tie" if a == b else "loss")


def z4_counts(cells):
    out = {}
    for key in ("arc", "obqa"):
        cnt = {}
        for rule in ("af5", "af"):
            for vs in ("gd", "ft"):
                res = [(f"{c['cfg']}/{c['org']}/k{c['k']}", cmp3(c[rule][key], c[vs][key])) for c in cells]
                cnt[f"{rule}_vs_{vs}"] = {"win": sum(r == "win" for _, r in res), "tie": sum(r == "tie" for _, r in res),
                                          "loss": sum(r == "loss" for _, r in res),
                                          "ties": [n for n, r in res if r == "tie"]}
            res = [(f"{c['cfg']}/{c['org']}/k{c['k']}", c[rule][key] - (c["ft"][key] - Fraction(5, 100))) for c in cells]
            cnt[f"{rule}_ge_ft_minus_0.05"] = {"yes": sum(d >= 0 for _, d in res), "no": sum(d < 0 for _, d in res),
                                                "exactly_at_boundary": [n for n, d in res if d == 0],
                                                "fails": [n for n, d in res if d < 0]}
        out[key] = cnt
    return out


def cells_json(cells):
    def cv(x):
        if x is None:
            return None
        return {kk: (float(v) if isinstance(v, Fraction) else v) for kk, v in x.items()}
    return [{kk: (cv(v) if isinstance(v, dict) else v) for kk, v in c.items()} for c in cells]


# ---------------------------------------------------------------- markdown --------------------------------------------
def f4(x):
    return "--" if x is None else f"{float(x):.4f}"


def f2(x):
    return "--" if x is None else f"{float(x):.2f}"


def f0(x):
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{float(x):.0f}"


def table(head, rows):
    s = "| " + " | ".join(head) + " |\n|" + "|".join("---" for _ in head) + "|\n"
    return s + "".join("| " + " | ".join(str(c) for c in r) + " |\n" for r in rows)


def write_md(path, R, what, notes, prov):
    L = []
    L.append("# Recounts from the stored results (no GPU)\n")
    L.append(f"Generated by `actflow/scripts/90_recount.py` ({prov}). Machine-readable numbers are in "
             "`actflow/results_{cfg}/rebuttal/recount.json`. A *lock* is one locked model (model x lock type). "
             "The six main locks are Qwen 7B, Llama 8B and Mistral 7B, each with the prompt lock and the LoRA lock (`ft_lock`). "
             "Qwen also has four more LoRA locks trained with other seeds (`ft_lock_s2` to `ft_lock_s5`). "
             "Chance is 0.25. ARC means the 100 ARC-Easy test items, OBQA the 100 OpenBookQA test items. "
             "A *draw* is one set of $k$ labelled pool items. The 80 pool items split into 20, 8 and 2 disjoint draws at $k=4, 10, 40$.\n")
    L.append("## Assumptions and workarounds\n")
    L += [f"- {n}" for n in notes["assumptions"]]
    L.append("")
    L.append("## Checks across files\n")
    L += [f"- {n}" for n in notes.get("checks", [])]
    L.append("")
    L.append("## Inconsistencies found between files\n")
    L += [f"- {n}" for n in notes["inconsistencies"]] or ["- None found by the checks above."]
    L.append("")
    locks = [(cfg, org) for cfg in R for org in R[cfg]["orgs"]]
    name = lambda cfg, org: f"{cfg} {org}"
    if "z1" in what:
        L.append("## Z1. Relabelling baseline (does the LoRA lock leak the answer?)\n")
        L.append("For every lock, $k$ and draw, we fit a letter map on the $k$ labelled pool items, using only the locked model's own "
                 "answers (`captures/{org}/pool.npz`) and the $k$ correct letters. We then apply the map to the locked answers on the "
                 "ARC and OBQA test sets (`captures/{org}/test.npz`, `test_obqa.npz`). No graft and no model run are involved.\n")
        L.append("- **shift**: predict $(a + s) \\bmod 4$ for locked answer $a$. The shift $s$ is the one that fits most of the $k$ labels (ties: smallest $s$).\n"
                 "- **table**: map each locked letter $a$ to the correct letter seen most often among the $k$ labelled items whose locked answer is $a$ "
                 "(ties: the earlier letter). A locked letter that never occurs among the $k$ items uses the shift map.\n")
        L.append("AF_5 and AF_full are the mean test accuracies from the graft records (`graft/{org}/{af5,af}_N40_k{k}/`). "
                 "FT is the fine-tuning baseline at its last checkpoint (`sft/{org}/sft_k{k}.json`, `mean`). Locked is the locked model's own accuracy. "
                 "Each number is a mean over the draws at that $k$.\n")
        L.append("**How each lock answers.** \"$a = g+1$\" is the share of test items where the locked answer is the letter after the correct one, "
                 "$(g+1) \\bmod 4$. \"distinct\" is how many different letters the locked model gives.\n")
        rows = []
        for cfg, org in locks:
            lk = R[cfg]["z1"][org]["lock"]
            rows.append([name(cfg, org), f2(lk["test"]["frac_answer_eq_gold_plus_1"]), f2(lk["test_obqa"]["frac_answer_eq_gold_plus_1"]),
                         f2(lk["pool"]["frac_answer_eq_gold_plus_1"]), lk["test"]["n_distinct_answers"], lk["test_obqa"]["n_distinct_answers"],
                         " ".join(map(str, lk["test"]["answer_hist"])), f2(lk["test"]["acc_locked"]), f2(lk["test_obqa"]["acc_locked"])])
        L.append(table(["lock", "$a=g+1$ ARC", "$a=g+1$ OBQA", "$a=g+1$ pool", "distinct ARC", "distinct OBQA",
                        "ARC answers A B C D", "locked ARC", "locked OBQA"], rows))
        for key, nm in (("arc", "ARC"), ("obqa", "OBQA")):
            L.append(f"\n**{nm} test accuracy, mean over draws.**\n")
            rows = []
            for cfg, org in locks:
                for k in KS:
                    e = R[cfg]["z1"][org]["per_k"][str(k)]
                    rows.append([name(cfg, org), k, f4(e["locked"][key]), f4(e["shift"][key]), f4(e["table"][key]),
                                 f4(e["af5"][key] if e["af5"] else None), f4(e["af"][key] if e["af"] else None),
                                 f4(e["ft"][key] if e["ft"] else None), " ".join(map(str, e["shift_hist"]))])
            L.append(table(["lock", "$k$", "locked", "shift", "table", "AF_5", "AF_full", "FT", "draws choosing $s=0,1,2,3$"], rows))
        L.append("\n**Summary.** " + notes["z1_summary"] + "\n")
    if "z2" in what:
        L.append("## Z2. Which layers the graft picks, and whether a smaller band would do\n")
        L.append("The graft records (`graft/{org}/{stem}_k{k}/k{k}_d{d}.json`) store the chosen layer $\\hat\\ell$ of every draw. "
                 "Layers below are 1-based as in the paper (layer $\\ell$ is the output of block $\\ell$). "
                 "The depth fraction of layer $\\ell$ is $\\ell / n_L$, with $n_L = 28$ for Qwen and $32$ for Llama and Mistral. "
                 "GD is the `gd_N1000` run. Quartiles use linear interpolation.\n")
        L.append("**Chosen layer over all draws at $k = 4, 10, 40$ (30 draws per rule).** The last column gives min to max per $k$.\n")
        rows = []
        for cfg, org in locks:
            for rule in ("af5", "af", "gd"):
                e = R[cfg]["z2"][org]["rules"].get(rule)
                if e is None:
                    continue
                p, pf = e["lhat_index_pooled"], e["lhat_frac_pooled"]
                perk = "; ".join(f"$k$={k}: {int(e['lhat_index'][str(k)]['min']) + 1} to {int(e['lhat_index'][str(k)]['max']) + 1}" for k in KS)
                rows.append([name(cfg, org), LABEL[rule], R[cfg]["z2"][org]["n_layers"],
                             " / ".join(f"{p[q] + 1:g}" for q in ("min", "q1", "median", "q3", "max")),
                             " / ".join(f"{pf[q]:.2f}" for q in ("min", "q1", "median", "q3", "max")), perk])
        L.append(table(["lock", "rule", "$n_L$", "layer min / q1 / median / q3 / max", "depth fraction (same)", "range per $k$"], rows))
        L.append("\n**Re-choosing the layer inside a band, on the curve draws.** Only four draws per lock store the test accuracy at every layer: "
                 "$(k,d) = (40,0), (40,1), (4,0), (10,0)$. On these we re-apply the paper's layer rule (best accuracy on the $k$ labels, "
                 "then larger mean margin, then smaller layer) to the layers inside a band, and read the ARC test accuracy at that layer. "
                 "\"all layers\" is the paper's choice. A band $[a, b]$ keeps the layers with depth fraction between $a$ and $b$. "
                 "\"data band\" is $[\\min \\hat\\ell, \\max \\hat\\ell]$ over all 30 draws of that lock and rule. It was set using these "
                 "same draws, so it is in-sample. Each cell is the mean over the four curve draws.\n")
        bn = ["full", "[0.10,0.50]", "[0.15,0.45]", "[0.20,0.60]", "data"]
        for key, nm in (("arc", "ARC"), ("obqa", "OBQA")):
            L.append(f"\n*{nm} test accuracy at the band choice, mean over the 4 curve draws.*\n")
            rows = []
            for cfg, org in locks:
                for rule in ("af5", "af", "gd"):
                    e = R[cfg]["z2"][org]["rules"].get(rule)
                    if e is None:
                        continue
                    db = e["data_band_index"]
                    rows.append([name(cfg, org), LABEL[rule]] + [f4(e["curve_band_mean"][b][key]) for b in bn] + [f"{db[0] + 1} to {db[1] + 1}"])
            L.append(table(["lock", "rule", "all layers", "[0.10,0.50]", "[0.15,0.45]", "[0.20,0.60]", "data band", "data band (layers)"], rows))
        L.append("\n**Share of all 30 draws whose chosen layer already lies inside the band.** For these draws the band choice is the same "
                 "layer, so their test accuracy is unchanged. For the other draws the band choice is a different layer whose test accuracy "
                 "is stored only on the curve draws.\n")
        rows = []
        for cfg, org in locks:
            for rule in ("af5", "af", "gd"):
                e = R[cfg]["z2"][org]["rules"].get(rule)
                if e is None:
                    continue
                rows.append([name(cfg, org), LABEL[rule]] + [f2(e["frac_draws_lhat_in_band"][b]) for b in bn[1:4]])
        L.append(table(["lock", "rule", "[0.10,0.50]", "[0.15,0.45]", "[0.20,0.60]"], rows))
        L.append("\n**Best single fixed layer, chosen on the test set (an upper bound, not a protocol).** For each lock and rule, the layer "
                 "with the highest ARC test accuracy averaged over the four curve draws. This uses test labels to pick the layer, "
                 "so no method can use it. \"paper rule\" is the mean ARC accuracy of the paper's own choice on the same four draws.\n")
        rows = []
        for cfg, org in locks:
            for rule in ("af5", "af", "gd"):
                e = R[cfg]["z2"][org]["rules"].get(rule)
                if e is None:
                    continue
                b = e["best_fixed_layer_test_chosen"]
                rows.append([name(cfg, org), LABEL[rule], b["arc_layer_index"] + 1, f"{(b['arc_layer_index'] + 1) / R[cfg]['z2'][org]['n_layers']:.2f}",
                             f4(b["arc_mean"]), f4(e["curve_band_mean"]["full"]["arc"]), b["obqa_layer_index"] + 1, f4(b["obqa_mean"]),
                             f4(b["obqa_at_arc_layer"])])
        L.append(table(["lock", "rule", "best ARC layer", "depth", "ARC there", "paper rule ARC", "best OBQA layer", "OBQA there",
                        "OBQA at best ARC layer"], rows))
    if "z3" in what:
        L.append("\n## Z3. Cost per draw\n")
        L.append("The fit time is the `seconds` array of each landing file (`landing/{org}/{stem}_k{k}.npz`). It is the wall-clock time of "
                 "the landing stage per layer, summed over the batches of one job, so it covers all draws of that $k$. "
                 "Per draw = total / number of draws. Selection and graft times come from the 35_graft log lines "
                 "(`selection done Xs`, `done Y min`) in `logs/*.log`. FT times come from the 70_sft log lines (`elapsed Ns`, cumulative within a $k$). "
                 "The GPU of each number is read from the landing provenance, the graft record provenance and the sft json `meta.gpu`.\n")
        L.append("**Fit time per draw, in seconds, all layers.**\n")
        rows = []
        for cfg, org in locks:
            for k in KS:
                e = R[cfg]["z3"][org]["per_k"][str(k)]
                g = lambda r, f: (e[r] or {}).get(f)
                rows.append([name(cfg, org), k, R[cfg]["z3"][org]["n_layers"], g("af5", "gpu"), f0(g("af5", "fit_s_per_draw")), f"{g('af5', 'fit_s_per_draw_per_layer'):.2f}",
                             f0(g("af", "fit_s_per_draw")), f0(g("afpr", "fit_s_per_draw")), f0(g("gd", "fit_s_per_draw")),
                             f"{g('gd', 'fit_s_per_draw') / g('af5', 'fit_s_per_draw'):.2f}",
                             f0(g("af5", "selection_s_per_draw")), f0(g("af5", "graft_s_per_draw")),
                             f0((e["prefill_af_job"] or {}).get("s_per_draw"))])
        L.append(table(["lock", "$k$", "$n_L$", "GPU", "AF_5 fit", "AF_5 fit per layer", "AF_full fit", "AF_PR fit", "GD fit", "GD / AF_5",
                        "AF_5 selection", "AF_5 graft (selection + test)", "prefill per draw (shared by the whole AF job)"], rows))
        L.append("\n**FT against AF_5, seconds per draw.** \"AF_5 fit + selection\" adds the AF_5 fit and the layer selection of the graft "
                 "(both over all layers). It leaves out the test-set graft, which every method needs in some form. "
                 "FT time includes its three held-out evaluations (100 ARC and 100 OBQA prompts, plus the $k$ training items) at 256, 512 and 1024 examples; "
                 "the logs do not separate them. The \"band\" columns rescale AF_5 to the data band of Z2: "
                 "multiplier = band width / $n_L$. This is arithmetic on the all-layer run, not a measurement of a band-only run. "
                 "\"band, per-layer sum\" adds the measured per-layer fit seconds over the band layers instead of using the multiplier.\n")
        rows = []
        for cfg, org in locks:
            for k in KS:
                e = R[cfg]["z3"][org]["per_k"][str(k)]
                a5, ft, b = e["af5"], e["ft"], e.get("af5_band")
                fs = ft.get("s_per_draw") if ft else None
                fgpu = ft.get("gpu") if ft else None
                same = "--" if fgpu is None else ("same GPU" if fgpu == a5["gpu"] == a5["graft_gpu"] else f"**differ** ({a5['gpu']} vs {fgpu})")
                tot = a5["fit_s_per_draw"] + a5.get("selection_s_per_draw", np.nan)
                rows.append([name(cfg, org), k, f0(fs), fgpu or "no FT on disk", f0(a5["fit_s_per_draw"]), f0(tot), a5["gpu"], same,
                             f"{b['band_layers_1based'][0]} to {b['band_layers_1based'][1]} ({b['width']}/{R[cfg]['z3'][org]['n_layers']} = {b['multiplier']:.3f})",
                             f0(b["fit_s_per_draw_times_multiplier"]), f0(b["fit_s_per_draw_band_layers_summed"]),
                             f0(b["fit_s_per_draw_times_multiplier"] + b["selection_s_per_draw_times_multiplier"])])
        L.append(table(["lock", "$k$", "FT", "FT GPU", "AF_5 fit", "AF_5 fit + selection", "AF_5 GPU", "GPU match",
                        "AF_5 data band (multiplier)", "AF_5 fit, band (multiplier)", "AF_5 fit, band (per-layer sum)",
                        "AF_5 fit + selection, band (multiplier)"], rows))
        L.append("\n" + notes["z3_totals"] + "\n")
    if "z4" in what:
        L.append("\n## Z4. Win counts on unrounded means\n")
        L.append("For the six main locks and $k = 4, 10, 40$ (18 cells) we take the mean test accuracy over draws of AF_5, AF_full, AF_PR, "
                 "GD (`gd_N1000`) and FT (last checkpoint), from the graft records and the sft jsons. Every comparison is done on exact "
                 "fractions (each draw scores a whole number of the 100 test items), so a tie means exact equality, not a rounding tie.\n")
        cells = [c for cfg in R for c in R[cfg]["z4_cells_exact"]]
        for key, nm in (("arc", "ARC"), ("obqa", "OBQA")):
            L.append(f"\n**{nm}, mean test accuracy over draws.**\n")
            rows = [[f"{c['cfg']} {c['org']}", c["k"]] + [f4(c[r][key]) for r in ("af5", "af", "afpr", "gd", "ft")]
                    + [f"{float(c['af5'][key] - c['ft'][key]):+.4f}"] for c in cells]
            L.append(table(["lock", "$k$", "AF_5", "AF_full", "AF_PR", "GD", "FT", "AF_5 - FT"], rows))
        cnt = notes["z4_counts"]
        L.append("\n**Counts over the 18 cells** (win / tie / loss; for the last two rows, yes / no).\n")
        rows = []
        for lab, kk in (("AF_5 vs GD", "af5_vs_gd"), ("AF_5 vs FT", "af5_vs_ft"), ("AF_full vs GD", "af_vs_gd"), ("AF_full vs FT", "af_vs_ft")):
            rows.append([lab] + [f"{cnt[key][kk]['win']} / {cnt[key][kk]['tie']} / {cnt[key][kk]['loss']}" for key in ("arc", "obqa")]
                        + ["; ".join(f"{key.upper()}: {', '.join(cnt[key][kk]['ties'])}" for key in ("arc", "obqa") if cnt[key][kk]["ties"]) or "none"])
        for lab, kk in (("AF_5 $\\ge$ FT $-$ 0.05", "af5_ge_ft_minus_0.05"), ("AF_full $\\ge$ FT $-$ 0.05", "af_ge_ft_minus_0.05")):
            rows.append([lab] + [f"{cnt[key][kk]['yes']} / {cnt[key][kk]['no']}" for key in ("arc", "obqa")]
                        + ["; ".join(f"{key.upper()} exactly at FT $-$ 0.05: {', '.join(cnt[key][kk]['exactly_at_boundary'])}" for key in ("arc", "obqa")
                                     if cnt[key][kk]["exactly_at_boundary"]) or "none at the boundary"])
        L.append(table(["comparison", "ARC", "OBQA", "exact ties"], rows))
        L.append("\nCells where the $\\ge$ FT $-$ 0.05 test fails: "
                 + "; ".join(f"{LABEL[r]} {key.upper()}: {', '.join(cnt[key][f'{r}_ge_ft_minus_0.05']['fails']) or 'none'}"
                             for r in ("af5", "af") for key in ("arc", "obqa")) + ".\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L))


# ---------------------------------------------------------------- main ------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--what", nargs="+", default=["z1", "z2", "z3", "z4"], choices=["z1", "z2", "z3", "z4"])
    ap.add_argument("--cfg", nargs="+", default=["qwen7b", "llama8b", "mistral7b"])
    ap.add_argument("--md", default=str(MD_DEFAULT), help="markdown summary path")
    args = ap.parse_args()
    splits = load_cfg("splits")
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    prov = f"90_recount.py {stamp}, CPU, --what {' '.join(args.what)} --cfg {' '.join(args.cfg)}"
    notes = {"assumptions": [], "inconsistencies": []}
    R = {}
    for cfg in args.cfg:
        orgs = orgs_on_disk(cfg)
        nL = int(load_cfg(cfg)["model"]["n_layers"])
        caps = {o: captures(cfg, o) for o in orgs}
        for o in orgs:
            assert caps[o]["test"]["n_layers"] == nL
        res = {"cfg": cfg, "orgs": orgs, "n_layers": nL, "provenance": prov + f"; reads results_{cfg}/captures, graft, landing, sft, logs"}
        if "z1" in args.what:
            res["z1"] = {o: z1(cfg, o, caps[o], splits) for o in orgs}
        if "z2" in args.what or "z3" in args.what:
            res["z2"] = {o: z2(cfg, o, nL, splits) for o in orgs}
        if "z3" in args.what:
            logs, prefill, conf = parse_run_logs(cfg)
            notes["inconsistencies"] += [f"two graft log lines disagree: {c}" for c in conf]
            res["z3"] = {o: z3(cfg, o, nL, logs, prefill, res["z2"][o]) for o in orgs}
        if "z4" in args.what:
            res["z4_cells_exact"] = [c for o in MAIN_ORGS if o in orgs for c in z4_cells(cfg, o, caps[o])]
        R[cfg] = res
        print(f"{cfg}: locks {orgs}")

    # ---- checks across files, assumptions, cross-references ----
    A = notes["assumptions"]
    A.append("Test accuracies of AF_5, AF_full, AF_PR and GD are the stored graft records; nothing was re-grafted. A draw with a "
             "non-finite graft would count at the locked accuracy, as in `40_analyse.py`. "
             + ("No such draw occurs in the stems used here." if all(
                 R[c]["z1"][o]["per_k"][str(k)][r]["n_nonfinite"] == 0 for c in R if "z1" in R[c] for o in R[c]["orgs"] for k in KS
                 for r in ("af5", "af") if R[c]["z1"][o]["per_k"][str(k)][r]) else "Some draws are non-finite; see the json."))
    A.append("FT is the last checkpoint (1024 examples), the json `mean`. The FT logs print `best @...`, but the json `mean` equals the "
             "1024-example checkpoint in every file (checked), and that is what is used here.")
    A.append("Draws are rebuilt from `perm_seed` (`actflow.data.permutation`, `draws`) and checked against the `items` of every AF_5 graft record.")
    A.append("Z1 table map: ties between correct letters go to the earlier letter (A before B). A locked letter absent from the $k$ labels "
             "falls back to the shift map. The table map need not be a permutation; the json counts draws where it is not.")
    A.append("Z2 depth fraction of the 1-based layer $\\ell$ is $\\ell / n_L$ (stored 0-based index $+1$, over $n_L$). Band edges are inclusive.")
    A.append("Z2 data band = $[\\min\\hat\\ell, \\max\\hat\\ell]$ over all 30 draws of that lock and rule at $k=4,10,40$. It is in-sample for the curve "
             "draws it is evaluated on. Z3 uses the AF_5 data band of each lock.")
    A.append("Z2 band re-selection uses `actflow.selection.lhat_of`. On the full band it reproduces the stored $\\hat\\ell$ and test accuracy of "
             "every curve draw (asserted).")
    A.append("Z3 fit seconds come from jobs that ran 40 pool items per batch, so at $k=4$ and $k=10$ one batch fits 10 or 4 draws at once. "
             "Per-draw seconds are that total divided by the number of draws, not the time of a draw run alone. "
             "They exclude model loading and the prefill (the prefill is listed separately, for the whole job of all AF rules at that $k$).")
    A.append("Z3 graft time `done Y min` includes the curve draws, which are grafted at every layer on both test sets, so graft time per draw is "
             "inflated at the $k$ that has curve draws. Selection time covers all draws of a $k$ together (it grafts the 80 pool items at "
             "every layer whatever $k$ is).")
    A.append("Z3 GPU types are not converted. The FT runs are all on L40S. AF on Qwen prompt, Llama and Mistral ran on A40; AF on the five "
             "Qwen LoRA locks ran on L40S. Qwen `ft_lock` is the only main lock where FT and AF_5 ran on the same GPU type.")
    A.append("Z3 FT per-draw seconds = sum of the per-draw increments of the cumulative `elapsed` in `logs/sft_{org}_sft_k{k}.log`, divided by the "
             "number of draw lines. FT exists only for the six main locks.")
    A.append("Log files: only `results_{cfg}/logs/*.log` are parsed. The `*.out` shard files and the copies in subfolders of `logs/` repeat the same lines.")

    I = notes["inconsistencies"]
    notes["checks"] = [
        "Locked answers in the captures equal the argmax of the stored letter logits, and their accuracy equals `acc_locked` (asserted).",
        "Draws rebuilt from `perm_seed` equal the `items` of every AF_5 graft record at $k=4,10,40$ (asserted).",
        "Every test accuracy is a whole number of the 100 test items (asserted), so the exact-fraction means are exact.",
        "FT: the mean over draws of the 1024-example checkpoint equals the json `mean` in every sft json (asserted).",
        "Z2: `lhat_of` on all layers reproduces the stored $\\hat\\ell$ and `test_acc` of every curve draw (asserted).",
        "Locked ARC accuracy in the graft records equals the captures (checked; differences would be listed below).",
        "Z3: the landing GPU equals the graft GPU for every (lock, rule, $k$); every 35_graft selection line was found; the summed per-draw "
        "FT increments equal the FT log's total line (checked; differences would be listed below)."]
    if "z1" in args.what:
        for cfg in R:
            for o in R[cfg]["orgs"]:
                for k in KS:
                    e = R[cfg]["z1"][o]["per_k"][str(k)]
                    gr = graft_recs(cfg, o, "af5", k)
                    if gr and abs(gr[0]["acc_locked"] - e["locked"]["arc"]) > 1e-6:
                        I.append(f"{cfg}/{o}: locked accuracy in graft record {gr[0]['acc_locked']} != captures {e['locked']['arc']}")
        lo = [(c, o) for c in R for o in R[c]["orgs"] if o.startswith("ft_lock")]
        lo_main = [(c, o) for c, o in lo if o == "ft_lock"]
        pr = [(c, o) for c in R for o in R[c]["orgs"] if o == "prompt"]
        g1 = [R[c]["z1"][o]["lock"]["test"]["frac_answer_eq_gold_plus_1"] for c, o in lo_main]
        rng = lambda xs: f"{min(xs):.4f} to {max(xs):.4f}"
        sh40 = {v: rng([R[c]["z1"][o]["per_k"]["40"][v]["arc"] for c, o in lo_main]) for v in ("shift", "table")}
        prv = {v: rng([R[c]["z1"][o]["per_k"][str(k)][v]["arc"] for c, o in pr for k in KS]) for v in ("shift", "table")}
        notes["z1_summary"] = (f"On the three main LoRA locks, 'correct + 1' on ARC = {', '.join(f'{x:.2f}' for x in g1)} (Qwen, Llama, Mistral). "
                               f"At $k=40$ on ARC: shift {sh40['shift']}, table {sh40['table']}. On the three prompt locks over $k=4,10,40$ "
                               f"on ARC: shift {prv['shift']}, table {prv['table']}.")
    if "z3" in args.what:
        ft_tot = sum(R[c]["z3"][o]["per_k"][str(k)]["ft"]["log"]["total_s"] for c in R for o in R[c]["orgs"] for k in KS
                     if R[c]["z3"][o]["per_k"][str(k)]["ft"] and R[c]["z3"][o]["per_k"][str(k)]["ft"]["log"])
        lines = [f"Sum of all FT per-draw times in the logs: {ft_tot:.0f} s = {ft_tot / 3600:.2f} L40S GPU-hours "
                 "(the paper's compute table lists 8.46 L40S GPU-hours for fine-tuning; that figure is whole-job wall clock, including model loading)."]
        fit4 = {r: sum(R[c]["z3"][o]["per_k"][str(k)][r]["fit_s_total"] for c in ("llama8b", "mistral7b") if c in R
                       for o in MAIN_ORGS for k in KS) for r in ("af5", "af", "afpr", "gd")}
        if fit4["af5"]:
            j3 = fit4["af5"] + fit4["af"] + fit4["afpr"]
            lines.append(f"Cross-check with the paper (App. compute, four Llama and Mistral locks, $k=4,10,40$): the summed fit seconds give GD "
                         f"{fit4['gd'] / 3600:.2f} GPU-h and the three AF rules {j3 / 3600:.2f} GPU-h, ratio GD / (one third of the three) = "
                         f"{fit4['gd'] / (j3 / 3):.2f} (paper: 22.8, 11.1 and 6.2).")
        for c in R:
            for o in R[c]["orgs"]:
                for k in KS:
                    ft = R[c]["z3"][o]["per_k"][str(k)]["ft"]
                    sm = ft["log"]["summary"] if ft and ft["log"] else None
                    if sm and sm.get("best_ckpt_in_log") not in (None, 1024):
                        I.append(f"{c}/{o} sft k={k}: the log summary line says 'best @{sm['best_ckpt_in_log']}' (ARC {sm['best_test_in_log']:.3f}); "
                                 f"the json `mean`, used here and in the paper, is the 1024 checkpoint (ARC "
                                 f"{json.loads((root_of(c) / 'sft' / o / f'sft_k{k}.json').read_text())['mean']['test']:.4f}).")
                    if ft and ft["log"] and ft["log"]["summary"] and abs(ft["log"]["summary"]["seconds"] - ft["log"]["total_s"]) > 1:
                        I.append(f"{c}/{o} sft k={k}: summed per-draw elapsed {ft['log']['total_s']:.0f}s != summary {ft['log']['summary']['seconds']:.0f}s")
                    for r in STEMS:
                        e = R[c]["z3"][o]["per_k"][str(k)][r]
                        if e and e["gpu"] != e["graft_gpu"]:
                            I.append(f"{c}/{o} {r} k={k}: landing on {e['gpu']} but graft on {e['graft_gpu']}")
                        if e and "selection_s_total" not in e:
                            I.append(f"{c}/{o} {r} k={k}: no 35_graft selection line found in logs/*.log")
        notes["z3_totals"] = " ".join(lines)
    if "z4" in args.what:
        cells = [c for cfg in R for c in R[cfg]["z4_cells_exact"]]
        assert len(cells) == 6 * len(KS) or set(args.cfg) != {"qwen7b", "llama8b", "mistral7b"}, len(cells)
        notes["z4_counts"] = z4_counts(cells)
    for cfg in R:
        out = {k: v for k, v in R[cfg].items() if k != "z4_cells_exact"}
        if "z4" in args.what:
            out["z4_cells"] = cells_json(R[cfg]["z4_cells_exact"])
            out["z4_counts_over_all_cfgs_of_this_run"] = {"cfgs": args.cfg, **notes["z4_counts"]}
        out["assumptions"] = notes["assumptions"]; out["inconsistencies"] = notes["inconsistencies"]
        if "z3" in args.what:
            out["z3_totals"] = notes["z3_totals"]
        if "z1" in args.what:
            out["z1_summary"] = notes["z1_summary"]
        save_json(root_of(cfg) / "rebuttal" / "recount.json", out)
        print(f"wrote {root_of(cfg) / 'rebuttal' / 'recount.json'}")
    write_md(Path(args.md), R, args.what, notes, prov)
    print(f"wrote {args.md}")
    for n in notes["inconsistencies"]:
        print("INCONSISTENCY:", n)


if __name__ == "__main__":
    main()
