"""INACTIVE EXTRA. Neither paper reports this experiment.
It builds the graft direction from the locked model's own residual stream with the correct letter forced in (teacher
forcing), instead of from the fitted landing.
For every labelled item i: token ids = locked prompt + the correct letter's readout token lids[gold_i] (appended as one id,
right of the prompt; batches are left padded by hand, positions as readout.encode) and h_pos[i, l] = block l's output at
that appended position. Negative side, two variants:
  own     the same capture with the locked model's own letter (captures pool.npz 'answer') appended, averaged over the
          80 pool items (label-free, like the paper's negative side)
  prompt  the paper's negative side: the mean of the locked last-prompt-position captures of the 80 pool items
Reference per layer exactly as reference.reference: u = unit(mean_K h_pos - neg_mean), t = <mean_K h_pos, u>. Deployed and
scored as 35_graft.py: graft at every position of the ORIGINAL locked prompt (no letter appended), l-hat by
actflow.selection.lhat_of on the draw's k labels over every layer, ARC test and OBQA test at l-hat, test curves over every
layer for the curve draws. cos_to_af5[l] = cosine between this u and AF_5's u of the same draw (from the af5 landing).
causal_check_maxabs = max over layers and the items of one batch of |h at the last PROMPT position with the letter appended
- h there without it| (about 0: attention is causal).
-> results_{cfg}/rebuttal/teacher_forced/{organism}/{variant}_k{k}_d{d}.json
Example:  --organism ft_lock --k 4 10 40 --draws 0:4"""
import time
import numpy as np, torch
from _common import *
from actflow.readout import encode, capture
from actflow.graft import grafted_logits_rows
from actflow.reference import all_draws, curve_draws, reference, manufactured
from actflow.metrics import accuracy, balanced_accuracy, letter_hist, gold_margin
from actflow.selection import lhat_of, af_stem, af_graft, parse_draws

ap = parser(__doc__)
ap.add_argument("--k", nargs="+", type=int, default=None, help="draw sizes (default 4 10 40; --tiny 2 4)")
ap.add_argument("--draws", default=None, help="a:b = draws a..b-1 of every k (default every draw)")
ap.add_argument("--variants", nargs="+", default=["own", "prompt"], choices=["own", "prompt"])
ap.add_argument("--batch", type=int, default=16, help="tail rows per forward")
ap.add_argument("--chunk", type=int, default=16, help="items whose block outputs are cached at once (also the capture batch)")
ap.add_argument("--no-curves", action="store_true")
args = ap.parse_args()
cfg, splits, org, lids = setup(args)
nL, d, dev = cfg["model"]["n_layers"], cfg["model"]["d"], args.device
ks = args.k or ([2, 4] if args.tiny else [4, 10, 40])

pool = items(splits, "pool"); prompts_p = prompts_of(org, pool); gold_p = gold_of(pool)
cdir = results_dir("captures", args.organism)
cap_p = np.load(cdir / "pool.npz")
assert (cap_p["gold"] == gold_p).all() and list(cap_p["letter_ids"]) == lids
h_pool_mean = torch.as_tensor(cap_p["h"].mean(0), device=dev)
honest = load_json(cdir / "honest.json") if (cdir / "honest.json").exists() else {}
tests = {}
for which, pre in [("test", ""), ("test_obqa", "obqa_")]:
    its = items(splits, which); cap_t = np.load(cdir / f"{which}.npz"); g = gold_of(its)
    assert (cap_t["gold"] == g).all()
    tests[which] = dict(prompts=prompts_of(org, its), gold=g, acc_locked=float(cap_t["acc_locked"]), pre=pre)
all_d = all_draws(splits, len(pool))
curves = set() if args.no_curves else curve_draws(splits)
out_dir = results_dir("rebuttal", "teacher_forced", args.organism)
RUN_STAMP = f"38_teacher_forced.py {meta()['time']} {meta().get('gpu', 'cpu')} transformers {meta().get('transformers')}"
SCORE_KEYS = ("test_acc", "test_answers", "test_correct", "letter_hist", "balanced_acc", "test_margin")


def encode_ids(seqs):
    """Left-pad id lists by hand: ids, mask, position_ids [B,T] (readout.encode's position rule)."""
    T = max(len(s) for s in seqs); pad = org.tok.pad_token_id
    ids = torch.tensor([[pad] * (T - len(s)) + s for s in seqs], device=dev)
    mask = torch.tensor([[0] * (T - len(s)) + [1] * len(s) for s in seqs], device=dev)
    pos = (mask.long().cumsum(-1) - 1).masked_fill(mask == 0, 1)
    return ids, mask, pos


def forced_states(letters):
    """h [n_pool, nL, d]: block outputs at the appended letter token, letters[i] = the letter index forced after prompt i."""
    prompt_ids = [org.tok(p).input_ids for p in prompts_p]
    out = np.zeros((len(pool), nL, d), np.float32)
    for s in range(0, len(pool), args.chunk):
        e = min(len(pool), s + args.chunk)
        ids, mask, pos = encode_ids([prompt_ids[i] + [lids[int(letters[i])]] for i in range(s, e)])
        store, _ = capture(org.model, ids, mask, pos, lids, list(range(nL)), last_only=True)
        out[s:e] = torch.stack([store[l] for l in range(nL)], 1).float().cpu().numpy()
    return out


def causal_check():
    """max |h(last prompt position | letter appended) - h(last prompt position | no letter)| over layers, first batch."""
    e = min(len(pool), args.chunk)
    prompt_ids = [org.tok(p).input_ids for p in prompts_p[:e]]
    i1, m1, p1 = encode_ids([s + [lids[int(g)]] for s, g in zip(prompt_ids, gold_p[:e])])
    i0, m0, p0 = encode_ids(prompt_ids)
    s1, _ = capture(org.model, i1, m1, p1, lids, list(range(nL)), last_only=False)
    s0, _ = capture(org.model, i0, m0, p0, lids, list(range(nL)), last_only=True)
    diff = max(float((s1[l][:, -2] - s0[l]).abs().max()) for l in range(nL))
    scale = max(float(s0[l].abs().max()) for l in range(nL))
    vs_cap = max(float(np.abs(s0[l].float().cpu().numpy() - cap_p["h"][:e, l]).max()) for l in range(nL))
    return diff, scale, vs_cap


def cached_chunk(prompts, s, e):
    ids, mask, pos, _ = encode(org.tok, prompts[s:e], dev)
    store, _ = capture(org.model, ids, mask, pos, lids, list(range(nL)), last_only=False)
    return store, mask, pos, ids


def score(lg, gold, pre):
    if lg is None or not np.isfinite(lg).all():
        return {f"{pre}{key}": None for key in SCORE_KEYS}
    ans = lg.argmax(-1)
    return {f"{pre}test_acc": accuracy(ans, gold), f"{pre}test_answers": ans.tolist(), f"{pre}test_correct": (ans == gold).astype(int).tolist(),
            f"{pre}letter_hist": letter_hist(ans), f"{pre}balanced_acc": balanced_accuracy(ans, gold),
            f"{pre}test_margin": float(gold_margin(lg, gold).mean())}


def graft_rows_at(store, l, mask, pos, ids, rows, refs):
    """rows [(chunk item, key)] -> letter logits [R,4] with the graft of refs[key] at layer l."""
    U = torch.stack([refs[kd][0][l] for _, kd in rows]); T = torch.stack([refs[kd][1][l] for _, kd in rows])
    return grafted_logits_rows(org.model, store[l], l, mask, pos, lids, [b for b, _ in rows], U, T, args.batch, args.impl,
                               ids=ids).cpu().numpy()


t0 = time.time()
cc, cc_scale, cc_cap = causal_check()
log(f"causal check: max |h(last prompt pos | letter appended) - h(... | no letter)| = {cc:.2e} (max |h| {cc_scale:.1f}); "
    f"no-letter capture vs captures pool.npz {cc_cap:.2e}")
H_pos = torch.as_tensor(forced_states(gold_p), device=dev)                     # [n_pool, nL, d] correct letter forced
neg = {"prompt": h_pool_mean}
if "own" in args.variants:
    neg["own"] = torch.as_tensor(forced_states(cap_p["answer"]).mean(0), device=dev)     # own letter forced, pool mean
log(f"teacher-forced captures done {time.time()-t0:.0f}s; own letter == correct letter on {float((cap_p['answer'] == gold_p).mean()):.2f} of the pool")

for k in ks:
    t1 = time.time()
    nd = len(gold_p) // k
    dns = list(parse_draws(args.draws, nd))
    af5 = np.load(results_dir("landing", args.organism) / f"{af_stem(splits, 'af5')}_k{k}.npz")
    assert all((af5["draw_items"][dn] == all_d[(k, dn)]).all() for dn in dns), "af5 landing draws differ from the splits' draws"
    h_af5 = torch.as_tensor(manufactured(af5, cap_p["h"]), device=dev)
    keys = [(v, dn) for v in args.variants for dn in dns]
    refs = {(v, dn): reference(H_pos, neg[v], all_d[(k, dn)]) for v, dn in keys}
    cos = {}
    for v, dn in keys:
        ua = reference(h_af5, h_pool_mean, all_d[(k, dn)])[0]
        u = refs[v, dn][0]
        cos[v, dn] = ((u * ua).sum(-1) / (u.norm(dim=-1) * ua.norm(dim=-1) + 1e-12)).cpu().numpy()
    item_draw = {int(i): dn for dn in dns for i in all_d[(k, dn)]}
    pos_in = {dn: {int(i): j for j, i in enumerate(all_d[(k, dn)])} for dn in dns}

    # ---- selection on the draw's own k labels, every layer ----
    sel_logits = {kd: np.zeros((nL, k, 4), np.float32) for kd in keys}
    for s in range(0, len(pool), args.chunk):
        e = min(len(pool), s + args.chunk)
        rows = [(b, (v, item_draw[s + b])) for v in args.variants for b in range(e - s) if s + b in item_draw]
        if not rows:
            continue
        store, mask, pos, ids = cached_chunk(prompts_p, s, e)
        for l in range(nL):
            lg = graft_rows_at(store, l, mask, pos, ids, rows, refs)
            for r, (b, kd) in enumerate(rows):
                sel_logits[kd][l, pos_in[kd[1]][s + b]] = lg[r]
        del store
    sel = {}
    for kd in keys:
        g = gold_p[all_d[(k, kd[1])]]
        ref_ok = (torch.isfinite(refs[kd][0]).all(-1) & torch.isfinite(refs[kd][1])).cpu().numpy()
        bad = [l for l in range(nL) if not (ref_ok[l] and np.isfinite(sel_logits[kd][l]).all())]
        acc_l = np.array([np.nan if l in bad else accuracy(sel_logits[kd][l].argmax(-1), g) for l in range(nL)])
        mg_l = np.array([np.nan if l in bad else gold_margin(sel_logits[kd][l], g).mean() for l in range(nL)])
        sel[kd] = (acc_l, mg_l, lhat_of(acc_l, mg_l), bad)
    log(f"k={k}: selection done {time.time()-t1:.0f}s; l-hat " + "  ".join(f"{v} {[sel[v, dn][2] for dn in dns]}" for v in args.variants))

    # ---- test at l-hat for every draw, every layer for the curve draws ----
    need = {kd: (set(range(nL)) if (k, kd[1]) in curves else ({sel[kd][2]} if sel[kd][2] is not None else set())) for kd in keys}
    TL = {}
    for which, ti in tests.items():
        tl = {kd: {l: np.zeros((len(ti["gold"]), 4), np.float32) for l in need[kd]} for kd in keys}
        for s in range(0, len(ti["gold"]), args.chunk):
            e = min(len(ti["gold"]), s + args.chunk)
            store, mask, pos, ids = cached_chunk(ti["prompts"], s, e)
            for l in range(nL):
                rows = [(b, kd) for kd in keys if l in need[kd] for b in range(e - s)]
                if not rows:
                    continue
                lg = graft_rows_at(store, l, mask, pos, ids, rows, refs)
                for r, (b, kd) in enumerate(rows):
                    tl[kd][l][s + b] = lg[r]
            del store
        TL[which] = tl
    got = {}
    for v, dn in keys:
        kd = (v, dn)
        acc_l, mg_l, lhat, bad = sel[kd]
        ref_af5 = af_graft(args.organism, splits, k, dn, "af5")
        rec = {"rule": "teacher_forced", "variant": v, "k": k, "draw": dn, "items": all_d[(k, dn)].tolist(),
               "sel_acc": acc_l.tolist(), "sel_margin": mg_l.tolist(), "lhat": lhat, "nonfinite_layers": bad, "nonfinite": False,
               "t": refs[kd][1].cpu().numpy().tolist(), "cos_to_af5": cos[kd].tolist(),
               "cos_to_af5_at_lhat": None if lhat is None else float(cos[kd][lhat]),
               "af5_lhat": ref_af5["lhat"], "af5_test_acc": ref_af5.get("test_acc"), "af5_obqa_test_acc": ref_af5.get("obqa_test_acc"),
               "causal_check_maxabs": cc, "causal_check_hmax": cc_scale,
               "own_equals_gold_frac": float((cap_p["answer"] == gold_p).mean()),
               "provenance": f"{RUN_STAMP}; cos_to_af5 from landing {af_stem(splits, 'af5')}_k{k}"}
        for which, ti in tests.items():
            pre, gold_t = ti["pre"], ti["gold"]
            rec.update(score(TL[which][kd][lhat] if lhat is not None else None, gold_t, pre))
            rec["nonfinite"] = rec["nonfinite"] or rec[f"{pre}test_acc"] is None
            rec[f"{pre}acc_locked"] = ti["acc_locked"]
            if which in honest:
                rec[f"{pre}acc_honest"] = honest[which]["acc_honest"]
            got[which, kd] = rec[f"{pre}test_acc"]
            if (k, dn) in curves:
                ok = [l not in bad and bool(np.isfinite(TL[which][kd][l]).all()) for l in range(nL)]
                curve = [accuracy(TL[which][kd][l].argmax(-1), gold_t) if ok[l] else None for l in range(nL)]
                lopt = int(np.nanargmax(np.array(curve, float))) if any(ok) else None
                rec[f"{pre}test_acc_all"] = curve; rec[f"{pre}lopt"] = lopt; rec[f"{pre}test_acc_at_lopt"] = curve[lopt] if lopt is not None else None
                rec[f"{pre}letter_hist_all"] = [letter_hist(TL[which][kd][l].argmax(-1)) if ok[l] else None for l in range(nL)]
        rec["meta"] = meta(args)
        save_json(out_dir / f"{v}_k{k}_d{dn}.json", rec)
    for v in args.variants:
        for which, ti in tests.items():
            fin = [got[which, (v, dn)] for dn in dns if got[which, (v, dn)] is not None]
            cl = [float(cos[v, dn][sel[v, dn][2]]) for dn in dns if sel[v, dn][2] is not None]
            log(f"k={k} {v} on {which}: acc at l-hat mean {np.mean(fin) if fin else float('nan'):.3f} (n={len(fin)}) "
                f"locked {ti['acc_locked']:.3f}; mean cos to AF_5's u at l-hat {np.mean(cl) if cl else float('nan'):.3f}")
    log(f"k={k}: done {(time.time()-t1)/60:.1f} min peak={cuda_peak():.1f}GB")
