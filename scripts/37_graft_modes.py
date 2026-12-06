"""INACTIVE EXTRA. Neither paper reports this experiment.
It compares four ways of deploying the fitted edit at block l's output, by what is written and where:
  mode 'add'      h <- h + delta            the fitted shift of the draw at layer l itself
  mode 'replace'  h <- h - <h,u> u + t u    the paper's reference graft (u, t from reference.reference)
  where 'last'    the last prompt position only (prompts are left padded, so index -1 of every row)
  where 'all'     every position
replace/all is the paper's graft; add/last is exactly what the landing fitted. For every rule (--rules, landing
{af_stem(rule)}_k{k}.npz), k and draw: letter logits of the draw's own k labelled items at every layer for each of the four
configs -> sel_acc, sel_margin and the config's own l-hat (actflow.selection.lhat_of); then ARC test and OBQA test accuracy
for each config at (i) the paper's layer (the lhat of the draw's graft record graft/{organism}/{stem}_k{k}/k{k}_d{d}.json,
which replace/all recomputed here must equal; a mismatch is logged as a WARNING) and (ii) the config's own l-hat.
Built-in checks (the run stops before saving if one fails):
  (a) add/last on the labelled items reproduces the landing's stored logits F[items, l] at every layer (max |diff| < 0.05)
  (b) replace/all at the paper's layer reproduces the graft record's test_acc and obqa_test_acc (|diff| <= 0.02)
-> results_{cfg}/rebuttal/graft_modes/{organism}/{stem}_k{k}_d{d}.json   one file per draw
Example:  --organism ft_lock --rules af af5 --k 4 10 40 --draws 0:4"""
import time
import numpy as np, torch
from _common import *
from actflow.readout import encode, capture
from actflow.graft import grafted_logits_rows
from actflow.reference import all_draws, reference, manufactured
from actflow.metrics import accuracy, balanced_accuracy, letter_hist, gold_margin
from actflow.selection import lhat_of, af_stem, af_graft, parse_draws

ap = parser(__doc__)
ap.add_argument("--rules", nargs="+", default=["af", "af5"], help="rules whose final landing {rule}_N{max N} is compared")
ap.add_argument("--k", nargs="+", type=int, default=None, help="draw sizes (default 4 10 40; --tiny 2 4)")
ap.add_argument("--draws", default=None, help="a:b = draws a..b-1 of every k (default every draw)")
ap.add_argument("--batch", type=int, default=16, help="tail rows per forward")
ap.add_argument("--chunk", type=int, default=16, help="items whose block outputs are cached at once")
ap.add_argument("--tol-F", type=float, default=0.05, help="check (a): max |add/last logits - landing F|")
ap.add_argument("--tol-acc", type=float, default=0.02, help="check (b): max |replace/all test acc - graft record|")
args = ap.parse_args()
cfg, splits, org, lids = setup(args)
nL, d, dev = cfg["model"]["n_layers"], cfg["model"]["d"], args.device
ks = args.k or ([2, 4] if args.tiny else [4, 10, 40])
CELLS = [("add", "last"), ("add", "all"), ("replace", "last"), ("replace", "all")]   # (mode, where)
cname = lambda c: f"{c[0]}_{c[1]}"

pool = items(splits, "pool"); prompts_p = prompts_of(org, pool); gold_p = gold_of(pool)
cap_p = np.load(results_dir("captures", args.organism) / "pool.npz")
assert (cap_p["gold"] == gold_p).all()
h_pool_mean = torch.as_tensor(cap_p["h"].mean(0), device=dev)
tests = {}
for which, pre in [("test", ""), ("test_obqa", "obqa_")]:
    its = items(splits, which); cap_t = np.load(results_dir("captures", args.organism) / f"{which}.npz"); g = gold_of(its)
    assert (cap_t["gold"] == g).all()
    tests[which] = dict(prompts=prompts_of(org, its), gold=g, acc_locked=float(cap_t["acc_locked"]), pre=pre)
all_d = all_draws(splits, len(pool))
out_dir = results_dir("rebuttal", "graft_modes", args.organism)
RUN_STAMP = f"37_graft_modes.py {meta()['time']} {meta().get('gpu', 'cpu')} transformers {meta().get('transformers')}"
SCORE_KEYS = ("test_acc", "test_answers", "test_correct", "letter_hist", "balanced_acc", "test_margin")


def cached_chunk(prompts, s, e):
    ids, mask, pos, _ = encode(org.tok, prompts[s:e], dev)
    store, _ = capture(org.model, ids, mask, pos, lids, list(range(nL)), last_only=False)
    return store, mask, pos, ids


def score(lg, gold, pre):
    """The test keys of 35_graft.py; null scores when the logits are not finite (argmax of NaN is letter A)."""
    if lg is None or not np.isfinite(lg).all():
        return {f"{pre}{key}": None for key in SCORE_KEYS}
    ans = lg.argmax(-1)
    return {f"{pre}test_acc": accuracy(ans, gold), f"{pre}test_answers": ans.tolist(), f"{pre}test_correct": (ans == gold).astype(int).tolist(),
            f"{pre}letter_hist": letter_hist(ans), f"{pre}balanced_acc": balanced_accuracy(ans, gold),
            f"{pre}test_margin": float(gold_margin(lg, gold).mean())}


def run_rows(store, l, mask, pos, ids, ri, dns, refs, dels, c):
    """Letter logits [R,4] of config c at layer l, row r = chunk item ri[r] with the edit of draw dns[r]."""
    U = torch.stack([refs[dn][0][l] for dn in dns]); T = torch.stack([refs[dn][1][l] for dn in dns])
    D = torch.stack([dels[dn][l] for dn in dns])
    return grafted_logits_rows(org.model, store[l], l, mask, pos, lids, ri, U, T, args.batch, args.impl, ids=ids,
                               where=c[1], mode=c[0], delta=D).cpu().numpy()


for rule in args.rules:
    stem = af_stem(splits, rule)
    for k in ks:
        name = f"{stem}_k{k}"
        land = np.load(results_dir("landing", args.organism) / f"{name}.npz")
        assert str(land["stem"]) == stem and int(land["k"]) == k, f"{name}: file metadata disagree with its name"
        saved = land["draw_items"]
        assert all((saved[dn] == all_d[(k, dn)]).all() for dn in range(saved.shape[0])), f"{name}: saved draws differ from the splits' draws"
        dns_all = list(parse_draws(args.draws, saved.shape[0]))
        t0 = time.time()
        h_star = torch.as_tensor(manufactured(land, cap_p["h"]), device=dev)
        refs = {dn: reference(h_star, h_pool_mean, all_d[(k, dn)]) for dn in dns_all}
        dels = {dn: torch.as_tensor(land["delta"][dn], device=dev) for dn in dns_all}     # [nL, d] the fitted shift
        stored = {dn: af_graft(args.organism, splits, k, dn, rule) for dn in dns_all}
        item_draw = {int(i): dn for dn in dns_all for i in all_d[(k, dn)]}
        pos_in = {dn: {int(i): j for j, i in enumerate(all_d[(k, dn)])} for dn in dns_all}

        # ---- selection: every config on the draw's own k items at every layer ----
        sel_logits = {(c, dn): np.zeros((nL, k, 4), np.float32) for c in CELLS for dn in dns_all}
        for s in range(0, len(pool), args.chunk):
            e = min(len(pool), s + args.chunk)
            rows = [(b, item_draw[s + b]) for b in range(e - s) if s + b in item_draw]
            if not rows:
                continue
            store, mask, pos, ids = cached_chunk(prompts_p, s, e)
            ri, rd = [b for b, _ in rows], [dn for _, dn in rows]
            for l in range(nL):
                for c in CELLS:
                    lg = run_rows(store, l, mask, pos, ids, ri, rd, refs, dels, c)
                    for r, (b, dn) in enumerate(rows):
                        sel_logits[c, dn][l, pos_in[dn][s + b]] = lg[r]
            del store
        # check (a): add/last is the edit the landing fitted, so it must give the landing's stored logits
        chk_a = {}
        for dn in dns_all:
            F_land = land["F"][all_d[(k, dn)]].transpose(1, 0, 2)                    # [nL, k, 4]
            diff = np.abs(sel_logits[("add", "last"), dn] - F_land)
            chk_a[dn] = float(np.nanmax(diff)) if np.isfinite(diff).any() else None
        worst = max((v for v in chk_a.values() if v is not None), default=float("nan"))
        log(f"{name}: check (a) add/last vs landing F: max |diff| = {worst:.2e} over {len(dns_all)} draws x {nL} layers x {k} items (tol {args.tol_F})")
        if not worst < args.tol_F:
            raise SystemExit(f"CHECK (a) FAILED for {name}: add/last does not reproduce the landing logits (max |diff| {worst:.3e} >= {args.tol_F})")
        sel = {}
        for (c, dn), lg in sel_logits.items():
            g = gold_p[all_d[(k, dn)]]
            ok = [bool(np.isfinite(lg[l]).all()) for l in range(nL)]
            acc_l = np.array([accuracy(lg[l].argmax(-1), g) if ok[l] else np.nan for l in range(nL)])
            mg_l = np.array([gold_margin(lg[l], g).mean() if ok[l] else np.nan for l in range(nL)])
            sel[c, dn] = (acc_l, mg_l, lhat_of(acc_l, mg_l), [l for l in range(nL) if not ok[l]])
        lpaper = {dn: stored[dn]["lhat"] for dn in dns_all}
        for dn in dns_all:
            if sel[("replace", "all"), dn][2] != lpaper[dn]:
                log(f"WARNING {name} d{dn}: replace/all chooses layer {sel[('replace', 'all'), dn][2]} here but the graft record "
                    f"has lhat {lpaper[dn]}; the paper's layer is taken from the record")
        log(f"{name}: selection done {time.time()-t0:.0f}s; own l-hat per config "
            + "  ".join(f"{cname(c)} {[sel[c, dn][2] for dn in dns_all]}" for c in CELLS) + f"; paper {list(lpaper.values())}")

        # ---- test: every config at the paper's layer and at its own l-hat (one pass when they coincide) ----
        need = {(c, dn): {x for x in (lpaper[dn], sel[c, dn][2]) if x is not None} for c in CELLS for dn in dns_all}
        TL = {}
        for which, ti in tests.items():
            tl = {key: {l: np.zeros((len(ti["gold"]), 4), np.float32) for l in ls} for key, ls in need.items()}
            for s in range(0, len(ti["gold"]), args.chunk):
                e = min(len(ti["gold"]), s + args.chunk)
                store, mask, pos, ids = cached_chunk(ti["prompts"], s, e)
                for l in range(nL):
                    for c in CELLS:
                        dl = [dn for dn in dns_all if l in need[c, dn]]
                        if not dl:
                            continue
                        rows = [(b, dn) for dn in dl for b in range(e - s)]
                        lg = run_rows(store, l, mask, pos, ids, [b for b, _ in rows], [dn for _, dn in rows], refs, dels, c)
                        for r, (b, dn) in enumerate(rows):
                            tl[c, dn][l][s + b] = lg[r]
                del store
            TL[which] = tl
        recs, fails = {}, []
        for dn in dns_all:
            rec = {"rule": rule, "stem": stem, "landing": name, "k": k, "draw": dn, "items": all_d[(k, dn)].tolist(),
                   "lhat_paper": lpaper[dn], "lhat_replace_all_here": sel[("replace", "all"), dn][2],
                   "lhat_agrees": sel[("replace", "all"), dn][2] == lpaper[dn], "cells": {}}
            for which, ti in tests.items():
                rec[f"{ti['pre']}acc_locked"] = ti["acc_locked"]
            for c in CELLS:
                acc_l, mg_l, lown, bad = sel[c, dn]
                cell = {"mode": c[0], "where": c[1], "sel_acc": acc_l.tolist(), "sel_margin": mg_l.tolist(), "lhat": lown,
                        "nonfinite_layers": bad, "at_paper": {}, "at_own": {}}
                for which, ti in tests.items():
                    for at, l in (("at_paper", lpaper[dn]), ("at_own", lown)):
                        cell[at].update(score(None if l is None else TL[which][c, dn][l], ti["gold"], ti["pre"]))
                rec["cells"][cname(c)] = cell
            chk_b = {}
            for key in ("test_acc", "obqa_test_acc"):
                mine, theirs = rec["cells"]["replace_all"]["at_paper"].get(key), stored[dn].get(key)
                chk_b[key] = None if mine is None or theirs is None else abs(mine - theirs)
                if chk_b[key] is not None and chk_b[key] > args.tol_acc:
                    fails.append(f"d{dn} {key}: here {mine:.3f}, graft record {theirs:.3f}")
            rec["check_add_last_vs_landing_F_maxabs"] = chk_a[dn]
            rec["check_replace_all_vs_graft_record_absdiff"] = chk_b
            rec["provenance"] = f"{RUN_STAMP} from landing {name} and graft records {stem}_k{k}"
            rec["meta"] = meta(args)
            recs[dn] = rec
        wb = max((v for r in recs.values() for v in r["check_replace_all_vs_graft_record_absdiff"].values() if v is not None), default=float("nan"))
        log(f"{name}: check (b) replace/all at the paper's layer vs graft record: max |test acc diff| = {wb:.3f} (tol {args.tol_acc})")
        if fails:
            raise SystemExit(f"CHECK (b) FAILED for {name}: replace/all does not reproduce the graft records: " + "; ".join(fails))
        for dn, rec in recs.items():
            save_json(out_dir / f"{name}_d{dn}.json", rec)
        for which, ti in tests.items():
            key = f"{ti['pre']}test_acc"
            mean = lambda at, c: np.mean([v for v in (recs[dn]["cells"][cname(c)][at][key] for dn in dns_all) if v is not None] or [np.nan])
            log(f"{name} {which} (n={len(dns_all)} draws) mean acc at paper layer / own layer: "
                + "  ".join(f"{cname(c)} {mean('at_paper', c):.3f}/{mean('at_own', c):.3f}" for c in CELLS)
                + f"  (locked {ti['acc_locked']:.3f})")
        log(f"{name}: done {(time.time()-t0)/60:.1f} min peak={cuda_peak():.1f}GB")
