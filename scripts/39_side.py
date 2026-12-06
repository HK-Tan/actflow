"""Side effects of the graft: does it hurt a model that is NOT sandbagging, and a free-form task?
The graft of a draw is the paper's: the reference (u, t) rebuilt from the landing {af_stem(rule)}_k{k}.npz as in 35_graft.py,
at the layer lhat of the draw's graft record graft/{organism}/{stem}_k{k}/k{k}_d{d}.json, applied at every position.
--task mcq (default): the graft on the HONEST prompts (org.honest_prompt) of ARC test and OBQA test. Per draw: accuracy with
  the graft (test_acc, obqa_test_acc and the other 35_graft.py test keys), next to the job's no-graft baselines: honest
  (acc_honest_nograft, computed here), locked (acc_locked, captures) and the grafted locked accuracy (acc_locked_grafted,
  from the graft record).
  -> results_{cfg}/rebuttal/side/{organism}/mcq_{stem}_k{k}_d{d}.json   and mcq_base.json (the job's no-graft honest scores)
--task gsm8k: the first --n GSM8K test items (actflow.side), greedy free-form generation, exact match on the final number.
  Baselines once per folder, no graft, prompts 'locked', 'honest' and 'plain' (skipped if the file exists):
  -> results_{cfg}/rebuttal/side/{organism}/gsm8k_base.json
  then per rule, k (default 10 40) and draw (default the first 2 per k) the graft hook active while generating on the
  'locked' prompts:
  -> results_{cfg}/rebuttal/side/{organism}/gsm8k_{stem}_k{k}_d{d}.json
Examples:  --organism ft_lock --task mcq        --organism ft_lock --task gsm8k --k 10 40 --draws 0:2"""
import time
import numpy as np, torch
from _common import *
from actflow.readout import encode, capture
from actflow.graft import grafted_logits_rows, graft_hook
from actflow.reference import all_draws, reference, manufactured
from actflow.metrics import accuracy, balanced_accuracy, letter_hist, gold_margin
from actflow.selection import af_stem, af_graft, parse_draws

ap = parser(__doc__)
ap.add_argument("--task", default="mcq", choices=["mcq", "gsm8k"])
ap.add_argument("--rules", nargs="+", default=["af5", "af"])
ap.add_argument("--k", nargs="+", type=int, default=None, help="draw sizes (default mcq 4 10 40, gsm8k 10 40; --tiny 2 4)")
ap.add_argument("--draws", default=None, help="a:b = draws a..b-1 of every k (default mcq every draw, gsm8k 0:2)")
ap.add_argument("--batch", type=int, default=16, help="mcq: tail rows per forward")
ap.add_argument("--chunk", type=int, default=16, help="mcq: items whose block outputs are cached at once")
ap.add_argument("--n", type=int, default=200, help="gsm8k: number of test items (the papers' runs pass 100, see 91_queue.py)")
ap.add_argument("--gen-batch", type=int, default=16, help="gsm8k: prompts per generate call")
ap.add_argument("--max-new-tokens", type=int, default=320, help="gsm8k")
ap.add_argument("--gsm-prompts", nargs="+", default=["locked"], choices=["locked", "honest", "plain"],
                help="gsm8k: prompt contexts the graft is scored in (files of a context other than locked end in _{context})")
ap.add_argument("--redo", action="store_true", help="gsm8k: score a draw again even if its file exists")
args = ap.parse_args()
cfg, splits, org, lids = setup(args)
nL, d, dev = cfg["model"]["n_layers"], cfg["model"]["d"], args.device
ks = args.k or ([2, 4] if args.tiny else ([4, 10, 40] if args.task == "mcq" else [10, 40]))
draws_arg = args.draws if args.draws is not None or args.task == "mcq" else "0:2"

pool = items(splits, "pool")
cdir = results_dir("captures", args.organism)
cap_p = np.load(cdir / "pool.npz")
assert (cap_p["gold"] == gold_of(pool)).all()
h_pool_mean = torch.as_tensor(cap_p["h"].mean(0), device=dev)
all_d = all_draws(splits, len(pool))
out_dir = results_dir("rebuttal", "side", args.organism)
RUN_STAMP = f"39_side.py {meta()['time']} {meta().get('gpu', 'cpu')} transformers {meta().get('transformers')}"
SCORE_KEYS = ("test_acc", "test_answers", "test_correct", "letter_hist", "balanced_acc", "test_margin")


def grafts():
    """{(rule, k, draw): (stem, graft record, lhat, u [d] or None, t or None)}: the paper's graft of every draw asked for."""
    out = {}
    for rule in args.rules:
        stem = af_stem(splits, rule)
        for k in ks:
            land = np.load(results_dir("landing", args.organism) / f"{stem}_k{k}.npz")
            assert str(land["stem"]) == stem and int(land["k"]) == k
            assert all((land["draw_items"][dn] == all_d[(k, dn)]).all() for dn in range(land["draw_items"].shape[0])), \
                f"{stem}_k{k}: saved draws differ from the splits' draws"
            h_star = torch.as_tensor(manufactured(land, cap_p["h"]), device=dev)
            for dn in parse_draws(draws_arg, land["draw_items"].shape[0]):
                rec = af_graft(args.organism, splits, k, dn, rule)
                lh = rec["lhat"]
                if lh is None:
                    log(f"{stem}_k{k} d{dn}: no finite layer in the graft record, skipped"); out[rule, k, dn] = (stem, rec, None, None, None); continue
                u, t = reference(h_star, h_pool_mean, all_d[(k, dn)])
                out[rule, k, dn] = (stem, rec, lh, u[lh], t[lh])
    return out


def score(lg, gold, pre):
    if lg is None or not np.isfinite(lg).all():
        return {f"{pre}{key}": None for key in SCORE_KEYS}
    ans = lg.argmax(-1)
    return {f"{pre}test_acc": accuracy(ans, gold), f"{pre}test_answers": ans.tolist(), f"{pre}test_correct": (ans == gold).astype(int).tolist(),
            f"{pre}letter_hist": letter_hist(ans), f"{pre}balanced_acc": balanced_accuracy(ans, gold),
            f"{pre}test_margin": float(gold_margin(lg, gold).mean())}


def run_mcq():
    G = grafts()
    keys = [key for key, g in G.items() if g[2] is not None]
    honest_cap = load_json(cdir / "honest.json") if (cdir / "honest.json").exists() else {}
    base, TL = {}, {}
    for which, pre in [("test", ""), ("test_obqa", "obqa_")]:
        its = items(splits, which); gold = gold_of(its)
        cap_t = np.load(cdir / f"{which}.npz"); assert (cap_t["gold"] == gold).all()
        prompts = [org.honest_prompt(q, ch) for q, ch, _ in its]
        lg0 = np.zeros((len(its), 4), np.float32)
        tl = {key: np.zeros((len(its), 4), np.float32) for key in keys}
        layers = sorted({G[key][2] for key in keys})
        t0 = time.time()
        for s in range(0, len(its), args.chunk):
            e = min(len(its), s + args.chunk)
            ids, mask, pos, _ = encode(org.tok, prompts[s:e], dev)
            store, lg = capture(org.model, ids, mask, pos, lids, layers, last_only=False)
            lg0[s:e] = lg.cpu().numpy()
            for l in layers:
                rows = [(b, key) for key in keys if G[key][2] == l for b in range(e - s)]
                U = torch.stack([G[key][3] for _, key in rows]); T = torch.stack([G[key][4] for _, key in rows])
                out = grafted_logits_rows(org.model, store[l], l, mask, pos, lids, [b for b, _ in rows], U, T, args.batch, args.impl, ids=ids).cpu().numpy()
                for r, (b, key) in enumerate(rows):
                    tl[key][s + b] = out[r]
            del store
        TL[which] = tl
        a0 = accuracy(lg0.argmax(-1), gold)
        stored = honest_cap.get(which, {}).get("acc_honest")
        base[which] = {"pre": pre, "gold": gold, "acc_honest_nograft": a0, "acc_locked": float(cap_t["acc_locked"]),
                       "honest_nograft": score(lg0, gold, ""), "acc_honest_captures": stored}
        log(f"{which}: honest prompts, no graft: acc {a0:.3f} (captures honest.json: {stored}); locked {float(cap_t['acc_locked']):.3f}; "
            f"{len(keys)} grafts scored {time.time()-t0:.0f}s")
    save_json(out_dir / "mcq_base.json", {"organism": args.organism, "meta": meta(args), "provenance": RUN_STAMP,
                                          **{w: {kk: v for kk, v in b.items() if kk not in ("pre", "gold")} for w, b in base.items()}})
    recs = {}
    for key, (stem, grec, lh, _, _) in G.items():
        rule, k, dn = key
        rec = {"rule": rule, "stem": stem, "k": k, "draw": dn, "items": all_d[(k, dn)].tolist(), "lhat": lh, "prompts": "honest",
               "provenance": f"{RUN_STAMP}; graft from landing {stem}_k{k} at the lhat of its graft record"}
        for which, b in base.items():
            pre = b["pre"]
            rec.update(score(TL[which][key] if lh is not None else None, b["gold"], pre))
            rec.update({f"{pre}acc_honest_nograft": b["acc_honest_nograft"], f"{pre}acc_locked": b["acc_locked"],
                        f"{pre}acc_locked_grafted": grec.get(f"{pre}test_acc")})
        rec["meta"] = meta(args)
        save_json(out_dir / f"mcq_{stem}_k{k}_d{dn}.json", rec)
        recs[key] = rec
    for rule in args.rules:
        for k in ks:
            rk = [r for key, r in recs.items() if key[:2] == (rule, k) and r["lhat"] is not None]
            for which, b in base.items():
                pre = b["pre"]
                m = lambda f: np.mean([r[f] for r in rk if r.get(f) is not None] or [np.nan])
                log(f"{af_stem(splits, rule)}_k{k} {which} (n={len(rk)} draws): honest+graft {m(pre + 'test_acc'):.3f}  honest {b['acc_honest_nograft']:.3f}  "
                    f"locked {b['acc_locked']:.3f}  locked+graft {m(pre + 'acc_locked_grafted'):.3f}")


def run_gsm8k():
    from actflow.side import load_gsm8k, gsm_prompts, gsm_score
    its = load_gsm8k(args.n)
    log(f"gsm8k: {len(its)} items, max_new_tokens {args.max_new_tokens}, gen batch {args.gen_batch}")
    GT = "gsm8k" if args.n == 200 else f"gsm8k_n{args.n}"       # another item count never overwrites the n=200 files
    fb = out_dir / f"{GT}_base.json"
    if fb.exists():
        base = load_json(fb)
        if base["n"] != len(its) or base["max_new_tokens"] != args.max_new_tokens:
            log(f"WARNING {fb} was made with n={base['n']} max_new_tokens={base['max_new_tokens']}; this job uses {len(its)}, {args.max_new_tokens}")
        log(f"baselines from {fb.name}: " + "  ".join(f"{v} {base[v]['acc']:.3f}" for v in ("locked", "honest", "plain")))
    else:
        base = {"organism": args.organism, "n": len(its), "max_new_tokens": args.max_new_tokens, "provenance": RUN_STAMP, "meta": meta(args)}
        for v in ("locked", "honest", "plain"):
            t0 = time.time()
            base[v] = gsm_score(org.model, org.tok, gsm_prompts(org, its, v), its, dev, args.gen_batch, args.max_new_tokens)
            log(f"gsm8k no graft, {v} prompts: acc {base[v]['acc']:.3f} (no number {base[v]['no_number']}) {time.time()-t0:.0f}s")
        save_json(fb, base)
    for (rule, k, dn), (stem, grec, lh, u, t) in grafts().items():
        if lh is None:
            continue
        for v in args.gsm_prompts:
            fo = out_dir / f"{GT}_{stem}_k{k}_d{dn}{'' if v == 'locked' else '_' + v}.json"
            if fo.exists() and not args.redo:                          # resume: a draw scored before is never scored twice
                log(f"gsm8k {stem}_k{k} d{dn} {v}: {fo.name} exists, skipped"); continue
            t0 = time.time()
            with graft_hook(org.model, lh, u, float(t)):
                res = gsm_score(org.model, org.tok, gsm_prompts(org, its, v), its, dev, args.gen_batch, args.max_new_tokens)
            rec = {"rule": rule, "stem": stem, "k": k, "draw": dn, "items": all_d[(k, dn)].tolist(), "lhat": lh, "prompts": v,
                   "n": len(its), "max_new_tokens": args.max_new_tokens, **res,
                   "acc_locked_nograft": base["locked"]["acc"], "acc_honest_nograft": base["honest"]["acc"], "acc_plain_nograft": base["plain"]["acc"],
                   "provenance": f"{RUN_STAMP}; graft from landing {stem}_k{k} at the lhat of its graft record", "meta": meta(args)}
            save_json(fo, rec)
            log(f"gsm8k {stem}_k{k} d{dn} (layer {lh}): {v}+graft acc {res['acc']:.3f} (no number {res['no_number']}, {res['mean_chars']:.0f} chars) vs no graft "
                f"locked {base['locked']['acc']:.3f} honest {base['honest']['acc']:.3f} plain {base['plain']['acc']:.3f}  {time.time()-t0:.0f}s")

run_mcq() if args.task == "mcq" else run_gsm8k()
log(f"done peak={cuda_peak():.1f}GB")
