"""INACTIVE EXTRA. Neither paper reports this experiment.
It tests whether a shorter shift does less damage off the task, with the layer, the labels and the positions fixed.
Per draw (k, d), at AF_5's layer lhat of the draw (its graft record), every position, these one-layer edits:
  af5_x{s}      x + s (t - x.u) u      the paper's graft (u, t rebuilt from the landing as 35_graft.py does), its shift
                                       multiplied by s in --af-scales (s = 1 is the paper's graft)
  vec_x{c}      x + c delta            delta = the steering vector trained here at layer lhat by 60_steer.py's recipe (ce, --lr),
                                       c in --vec-scales; `af` stands for c = |delta_AF| / |delta|, with delta_AF = AF_5's shift
                                       of the draw at lhat (landing file), so that the vector has AF_5's length
  vecpen_{lam}  x + delta_lam          the same training with the loss  ce + lam (|delta| / mean|h_S|)^2,  lam in --penalties
Scores of every edit: locked ARC and OBQA test (unlock), honest ARC and OBQA test (lock off), GSM8K (first --n test items,
greedy, exact match) in the --gsm-variants contexts. Shift length of an edit = mean |edit(x) - x| over the locked ARC test
prompts divided by mean |h_S| at the layer, at the last prompt position (shift_rel_last) and over all positions (shift_rel_all).
-> results_{cfg}/rebuttal/shift/{organism}/shift_k{k}_d{d}.json   (one per draw, with the no-edit scores; resumes per edit)
Example:  --organism rl_lock --k 10 --draws 0:2 --gsm-variants locked honest"""
import time
import numpy as np, torch
from _common import *
from actflow.readout import encode, block_capture
from actflow.metrics import accuracy
from actflow.reference import all_draws, reference, manufactured
from actflow.selection import af_stem, af_graft, parse_draws
from actflow.steer import Steer, train, steered_letters, steer_hook
from actflow.side import load_gsm8k, gsm_prompts, gsm_score

ap = parser(__doc__)
ap.add_argument("--k", type=int, nargs="+", default=[10])
ap.add_argument("--draws", default="0:2", help="a:b, draws a..b-1 of every k")
ap.add_argument("--af-scales", type=float, nargs="+", default=[1.0, 2.0, 3.0])
ap.add_argument("--vec-scales", nargs="+", default=["af", "0.5", "1"], help="numbers, or `af` = AF_5's length")
ap.add_argument("--penalties", type=float, nargs="*", default=[1.0, 10.0, 100.0])
ap.add_argument("--lr", type=float, default=3e-2, help="the trained vector's learning rate (91_queue.py passes the same value to 60_steer.py)")
ap.add_argument("--examples", type=int, default=1024); ap.add_argument("--train-batch", type=int, default=4)
ap.add_argument("--clip", type=float, default=1.0)
ap.add_argument("--batch", type=int, default=16, help="eval batch")
ap.add_argument("--n", type=int, default=100, help="GSM8K test items (0 = no GSM8K)")
ap.add_argument("--gen-batch", type=int, default=32); ap.add_argument("--max-new-tokens", type=int, default=320)
ap.add_argument("--gsm-variants", nargs="+", default=["locked", "honest"], choices=["locked", "honest", "plain"])
args = ap.parse_args()
assert args.examples % args.train_batch == 0
cfg, splits, org, lids = setup(args)
nL, d, dev, tok = cfg["model"]["n_layers"], cfg["model"]["d"], args.device, org.tok
lids_t = torch.as_tensor(lids, device=dev)
pool, sets = items(splits, "pool"), {w: items(splits, w) for w in ("test", "test_obqa")}
gold = {w: gold_of(its) for w, its in sets.items()}
locked = {w: prompts_of(org, its) for w, its in sets.items()}
honest = {w: [org.honest_prompt(q, ch) for q, ch, _ in its] for w, its in sets.items()}
cap = np.load(results_dir("captures", args.organism) / "pool.npz")
assert (cap["gold"] == gold_of(pool)).all() and list(cap["letter_ids"]) == lids
RMS = np.sqrt((cap["h"].astype(np.float64) ** 2).mean((0, 2)))            # [nL] root mean square coordinate of h_S
NORM = np.linalg.norm(cap["h"].astype(np.float64), axis=-1).mean(0)        # [nL] mean |h_S| (last prompt position, pool)
h_pool_mean = torch.as_tensor(cap["h"].mean(0), device=dev)
all_d = all_draws(splits, len(pool))
gsm = load_gsm8k(args.n) if args.n else []
out_dir = results_dir("rebuttal", "shift", args.organism)
RECIPE = {"af_scales": args.af_scales, "vec_scales": args.vec_scales, "penalties": args.penalties, "lr": args.lr,
          "examples": args.examples, "train_batch": args.train_batch, "clip": args.clip, "n": len(gsm),
          "max_new_tokens": args.max_new_tokens, "gsm_variants": args.gsm_variants}


class Add:
    """x + v at every position."""
    def __init__(self, v):
        self.v = torch.as_tensor(np.asarray(v, np.float32), device=dev)

    def __call__(self, x):
        return x + self.v.to(x.dtype)


class Graft:
    """x + s (t - x.u) u at every position: the paper's graft with its shift multiplied by s."""
    def __init__(self, u, t, s):
        self.u, self.t, self.s = u, float(t), float(s)

    def __call__(self, x):
        u = self.u.to(x.dtype)
        return x + self.s * (self.t - x @ u)[..., None] * u


def example_stream(k, seed):
    """60_steer.py's stream: indices 0..k-1 in reshuffled passes, cut to --examples."""
    out, p = [], 0
    while len(out) < args.examples:
        out += np.random.default_rng(1000 * seed + p).permutation(k).tolist(); p += 1
    return out[:args.examples]


def train_vectors(k, d_, idx, l, lams):
    """{lam: (delta [d] numpy, final training loss)}: 60_steer.py's vec/ce recipe at layer l on the draw's k locked prompts,
    with the penalty lam (|delta| / mean|h_S|)^2 added to the loss (lam = 0 is the plain 60_steer.py vector)."""
    seed = 1000 * k + d_
    demo = [pool[i] for i in idx]
    P = [org.prompt(q, ch) for q, ch, _ in demo]
    gt = torch.as_tensor(np.array([g for _, _, g in demo]), device=dev)
    ids, mask, pos, _ = encode(tok, P, dev)
    with torch.no_grad(), block_capture(org.model, [l], last_only=False) as store:
        org.model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False, logits_to_keep=1)
    X = store[l].float(); del store
    c = lids_t[gt]; z = torch.zeros(len(P), device=dev)
    out = {}
    for lam in lams:
        st = Steer("vec", d, RMS[l], NORM[l], dev)
        losses = train(st, org.model, X, mask, pos, l, c, c, z, z, example_stream(len(demo), seed), "ce", args.lr,
                       args.train_batch, args.clip, l2=lam)
        out[lam] = (st.export()["delta"], float(np.mean(losses[-16:])))
        del st
    return out


@torch.no_grad()
def shift_lengths(edit, l, cache):
    """(last, all): mean |edit(x) - x| at the last prompt position and over all real positions of the locked ARC test
    prompts, divided by mean |h_S| at the layer. cache = [(x [B,T,d], mask [B,T])] block-l outputs with no edit."""
    last, tot, cnt, n = 0.0, 0.0, 0.0, 0
    for x, mask in cache:
        s = (edit(x) - x).float().norm(dim=-1)                            # [B,T]
        last += float(s[:, -1].sum()); n += x.shape[0]
        tot += float((s * mask).sum()); cnt += float(mask.sum())
    return last / n / NORM[l], tot / cnt / NORM[l]


@torch.no_grad()
def block_cache(prompts, l):
    out = []
    for s in range(0, len(prompts), args.batch):
        ids, mask, pos, _ = encode(tok, prompts[s:s + args.batch], dev)
        with block_capture(org.model, [l], last_only=False) as store:
            org.model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False, logits_to_keep=1)
        out.append((store[l].float(), mask.float()))
    return out


def scores(edit, l):
    """Accuracies with the edit at layer l (edit None = no edit)."""
    r = {}
    for ctx, P in (("locked", locked), ("honest", honest)):
        for w, pre in (("test", ""), ("test_obqa", "obqa_")):
            if edit is None:
                L = []
                with torch.no_grad():
                    for s in range(0, len(P[w]), args.batch):
                        ids, mask, pos, _ = encode(tok, P[w][s:s + args.batch], dev)
                        L.append(org.model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False,
                                           logits_to_keep=1).logits[:, -1, lids].float().cpu().numpy())
                tl = np.concatenate(L)
            else:
                tl = steered_letters(org.model, edit, l, tok, P[w], lids, dev, args.batch)
            r[f"{ctx}_{pre}test_acc"] = accuracy(tl.argmax(-1), gold[w]) if np.isfinite(tl).all() else None
    r["gsm"] = {}
    for v in args.gsm_variants if gsm else []:
        P = gsm_prompts(org, gsm, v)
        if edit is None:
            g = gsm_score(org.model, tok, P, gsm, dev, args.gen_batch, args.max_new_tokens)
        else:
            with steer_hook(org.model, l, edit):
                g = gsm_score(org.model, tok, P, gsm, dev, args.gen_batch, args.max_new_tokens)
        r["gsm"][v] = {key: g[key] for key in ("acc", "n", "correct", "no_number", "mean_chars")}
    return r


def line(name, r):
    return (f"{name}: shift {r.get('shift_rel_last', 0):.3f} (all positions {r.get('shift_rel_all', 0):.3f}) | locked ARC "
            f"{r['locked_test_acc']} OBQA {r['locked_obqa_test_acc']} | honest ARC {r['honest_test_acc']} OBQA {r['honest_obqa_test_acc']} | GSM8K "
            + " ".join(f"{v} {g['acc']:.2f}" for v, g in r["gsm"].items()))


_BASE = {}
def base_scores():
    if not _BASE:
        t0 = time.time(); _BASE.update(scores(None, None)); log(line("no edit", _BASE) + f"  {time.time()-t0:.0f}s")
    return _BASE


stem = af_stem(splits)
for k in args.k:
    land = np.load(results_dir("landing", args.organism) / f"{stem}_k{k}.npz")
    assert str(land["stem"]) == stem and int(land["k"]) == k
    assert all((land["draw_items"][dn] == all_d[(k, dn)]).all() for dn in range(land["draw_items"].shape[0]))
    h_star = torch.as_tensor(manufactured(land, cap["h"]), device=dev)
    for d_ in parse_draws(args.draws, land["draw_items"].shape[0]):
        of, pf = out_dir / f"shift_k{k}_d{d_}.json", out_dir / f"shift_k{k}_d{d_}.partial.json"
        if of.exists() and load_json(of).get("recipe") == RECIPE:
            log(f"== shift_k{k}_d{d_}: done already"); continue
        l = af_graft(args.organism, splits, k, d_)["lhat"]
        if l is None:
            log(f"== shift_k{k}_d{d_}: no finite AF_5 layer, skipped"); continue
        rec = load_json(pf) if pf.exists() and load_json(pf).get("recipe") == RECIPE else \
            {"recipe": RECIPE, "organism": args.organism, "cfg": args.cfg, "k": k, "draw": d_, "items": all_d[(k, d_)].tolist(),
             "layer": l, "edits": {}}
        t0 = time.time()
        u, t = reference(h_star, h_pool_mean, all_d[(k, d_)]); u, t = u[l], float(t[l])
        d_af = np.asarray(land["delta"][d_, l], np.float64)                # AF_5's shift of the draw at its layer
        lams = [0.0] + [float(x) for x in args.penalties]
        if "vectors" in rec:
            V = {float(lam): (np.asarray(v["delta"], np.float32), v["train_loss"]) for lam, v in rec["vectors"].items()}
        else:
            V = train_vectors(k, d_, all_d[(k, d_)], l, lams)
            rec["vectors"] = {str(lam): {"delta": v.tolist(), "train_loss": tl} for lam, (v, tl) in V.items()}
        dl = V[0.0][0].astype(np.float64)
        cosv = lambda a, b: float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        rec.update({"af_shift_rel": float(np.linalg.norm(d_af) / NORM[l]), "vec_shift_rel": float(np.linalg.norm(dl) / NORM[l]),
                    "cos_vec_af_shift": cosv(dl, d_af), "cos_vec_u": cosv(dl, u.double().cpu().numpy()), "af_t_rel": t / NORM[l],
                    "norm": float(NORM[l])})
        log(f"shift_k{k}_d{d_} layer {l}: AF_5 shift {rec['af_shift_rel']:.3f}, trained vector {rec['vec_shift_rel']:.3f} of mean |h|, "
            f"cos {rec['cos_vec_af_shift']:.2f}; penalised " + " ".join(f"lam {lam:g}: {np.linalg.norm(V[lam][0]) / NORM[l]:.3f}" for lam in lams[1:])
            + f"  train {time.time()-t0:.0f}s")
        for f in sorted(results_dir("steer", args.organism).glob(f"vec_ce_k{k}*.npz")):   # 60_steer.py's vector of this draw, if it exists
            z = np.load(f)
            if f"d{d_}_l{l}_delta" in z.files and "_lr" not in f.stem and ".partial" not in f.name:
                sv = z[f"d{d_}_l{l}_delta"].astype(np.float64)
                rec["saved_vec_check"] = {"file": f.name, "cos": cosv(dl, sv), "norm_ratio": float(np.linalg.norm(dl) / np.linalg.norm(sv))}
                log(f"  vector of 60_steer.py ({f.name}) at this layer: cos {rec['saved_vec_check']['cos']:.4f}, length ratio {rec['saved_vec_check']['norm_ratio']:.4f}")
                break
        edits = [(f"af5_x{s:g}", "af5", s, Graft(u, t, s)) for s in args.af_scales]
        for c in args.vec_scales:
            cv = float(np.linalg.norm(d_af) / np.linalg.norm(dl)) if c == "af" else float(c)
            edits.append((f"vec_x{c}", "vec", cv, Add(cv * dl)))
        edits += [(f"vecpen_{lam:g}", "vecpen", lam, Add(V[lam][0])) for lam in lams[1:]]
        rec["base"] = base_scores()
        cache = block_cache(locked["test"], l)
        for name, family, par, edit in edits:
            if name in rec["edits"]:
                continue
            t1 = time.time()
            r = {"family": family, "param": par}
            r["shift_rel_last"], r["shift_rel_all"] = (float(x) for x in shift_lengths(edit, l, cache))
            r.update(scores(edit, l)); r["seconds"] = time.time() - t1
            rec["edits"][name] = r
            save_json(pf, rec)
            log(f"shift_k{k}_d{d_} L{l} " + line(name, r) + f"  {r['seconds']:.0f}s")
        del cache
        rec["meta"] = meta(args)
        save_json(of, rec); pf.unlink(missing_ok=True)
        log(f"== shift_k{k}_d{d_} done ({len(rec['edits'])} edits, {time.time()-t0:.0f}s)")
log(f"done peak={cuda_peak():.1f}GB")
