"""Trained steering baselines on ActFlow's own draws: the same k labelled pool items per draw, the same
locked prompt, the same last-token letter readout, the same ARC and OBQA test sets as 35_graft.py and 70_sft.py.
  --shape vec | graft | reft1     the trained object at the output of one block, every position (actflow.steer)
  --loss  ce | bipo | reps | sq   (bipo and reps: vec only)
  The papers report --shape graft and reft1 with --loss ce. The vec shape and the bipo, reps and sq losses still work, but
  neither paper reports them.
Training = the recipe of the fine-tuning baseline (70_sft.py): --examples (1024) examples whatever k, the k items in
reshuffled passes cut into batches of --train-batch (4), AdamW, gradient norm clipped at 1.0, seed 1000 k + d, the same example
stream. The learning rate is in units of the layer's mean |h| per step (actflow.steer). The default is 1e-2 for every
shape; the queue that made the papers' runs (91_queue.py) sets it with --lr.
Layers: a grid (--grid-start 2, --grid-step 4: blocks 2, 6, 10, ...) plus, per draw, the layer AF_5 chose for that draw (the
matched layer, from its graft record). Per draw and layer: train on the k items, then score the k items and both test sets.
Three summary numbers per draw:
  own      the layer chosen by the paper's rule on the draw's k labels (selection.lhat_of) among the grid layers
  matched  AF_5's layer for the same draw
  oracle   the best layer on the test set among all trained layers (an upper bound that favors the baseline)
The rejected token w of bipo and reps is the locked model's own letter (captures); where that is the correct letter, its
highest wrong letter.
-> results_{cfg}/steer/{organism}/{shape}_{loss}_k{k}[_d{a}-{b}][_{tag}].json   (per draw and layer: final train loss, labelled
   accuracy and margin, ARC and OBQA accuracy, size of the trained object, cosine to AF_5's direction, seconds; own / matched /
   oracle; means over draws)   and the same name .npz (the trained parameters per draw and layer, activation units)
Resume: finished draws go to the .partial.json after every draw; a rerun with the same recipe continues from there."""
import time
import numpy as np, torch
from _common import *
from actflow.data import permutation, draws
from actflow.readout import encode, block_capture
from actflow.metrics import accuracy, letter_hist, gold_margin
from actflow.landing import raise_to
from actflow.reference import reference, manufactured
from actflow.selection import lhat_of, af_lhat, af_stem, parse_draws, draws_tag
from actflow.steer import Steer, train, steered_letters, tail_logits, trim

LR = {"vec": 1e-2, "graft": 1e-2, "reft1": 1e-2}                          # default per shape (units: mean |h| per step)
ap = parser(__doc__)
ap.add_argument("--shape", required=True, choices=["vec", "graft", "reft1"])
ap.add_argument("--loss", required=True, choices=["ce", "bipo", "reps", "sq"])
ap.add_argument("--k", type=int, nargs="+", default=[4, 10, 40])
ap.add_argument("--draws", default=None, help="a:b, a half-open range of draw indices within each k (default: every draw)")
ap.add_argument("--layers", type=int, nargs="+", default=None, help="explicit layers (default: the grid)")
ap.add_argument("--grid-start", type=int, default=2); ap.add_argument("--grid-step", type=int, default=4)
ap.add_argument("--no-matched", action="store_true", help="do not add AF_5's layer of the draw (no graft record needed)")
ap.add_argument("--examples", type=int, default=1024); ap.add_argument("--train-batch", type=int, default=4)
ap.add_argument("--clip", type=float, default=1.0); ap.add_argument("--lr", type=float, default=None)
ap.add_argument("--beta", type=float, default=0.1, help="bipo's beta")
ap.add_argument("--init-seed", type=int, default=0, help="offset of the seed of graft / reft1's random start direction")
ap.add_argument("--batch", type=int, default=16, help="eval batch")
ap.add_argument("--max-draws", type=int, default=None, help="dry runs only")
ap.add_argument("--tag", default=None, help="file-name suffix (e.g. a learning-rate sweep)")
args = ap.parse_args()
assert args.examples % args.train_batch == 0
assert args.loss in ("ce", "sq") or args.shape == "vec", "bipo and reps are defined for --shape vec"
cfg, splits, org, lids = setup(args)
nL, d, dev, tok = cfg["model"]["n_layers"], cfg["model"]["d"], args.device, org.tok
lr = args.lr or LR[args.shape]
m = float(splits["margin"])
grid = sorted(set(args.layers)) if args.layers else list(range(args.grid_start, nL, args.grid_step))
assert all(0 <= l < nL for l in grid), grid
pool, sets = items(splits, "pool"), {w: items(splits, w) for w in ("test", "test_obqa")}
test_prompts = {w: prompts_of(org, its) for w, its in sets.items()}; test_gold = {w: gold_of(its) for w, its in sets.items()}
perm = permutation(len(pool), splits["perm_seed"])
cap = np.load(results_dir("captures", args.organism) / "pool.npz")
gold_p = gold_of(pool)
assert (cap["gold"] == gold_p).all() and list(cap["letter_ids"]) == lids
RMS = np.sqrt((cap["h"].astype(np.float64) ** 2).mean((0, 2)))            # [nL] root mean square coordinate of h_S
NORM = np.linalg.norm(cap["h"].astype(np.float64), axis=-1).mean(0)        # [nL] mean |h_S|
h_pool_mean = torch.as_tensor(cap["h"].mean(0), device=dev)                # [nL,d]
out_dir = results_dir("steer", args.organism)
RECIPE = {"shape": args.shape, "loss": args.loss, "examples": args.examples, "train_batch": args.train_batch, "clip": args.clip,
          "lr": lr, "beta": args.beta, "grid": grid, "matched": not args.no_matched, "init_seed": args.init_seed, "margin": m}
lids_t = torch.as_tensor(lids, device=dev)


def example_stream(k, seed):
    """70_sft.py's stream: indices 0..k-1 in reshuffled passes (pass p permuted by rng(1000 seed + p)), cut to --examples."""
    out, p = [], 0
    while len(out) < args.examples:
        out += np.random.default_rng(1000 * seed + p).permutation(k).tolist(); p += 1
    return out[:args.examples]


@torch.no_grad()
def locked_letters(prompts):
    L = []
    for s in range(0, len(prompts), args.batch):
        ids, mask, pos, _ = encode(tok, prompts[s:s + args.batch], dev)
        L.append(org.model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False, logits_to_keep=1).logits[:, -1, lids].float().cpu().numpy())
    return np.concatenate(L)


def af5_reference(k, d_):
    """AF_5's direction and target per layer for this draw (u [nL,d], t [nL]), rebuilt from its landing as 35_graft.py does;
    None when the landing is not on this machine."""
    f = results_dir("landing", args.organism) / f"{af_stem(splits)}_k{k}.npz"
    if not f.exists():
        return None
    if k not in _AF:
        _AF[k] = torch.as_tensor(manufactured(np.load(f), cap["h"]), device=dev)
    return reference(_AF[k], h_pool_mean, D_all[k][d_])


_AF, D_all = {}, {}
probe = test_prompts["test"][:4]
probe_ref = locked_letters(probe)


def steer_draw(k, d_, idx):
    seed = 1000 * k + d_
    demo = [pool[i] for i in idx]
    P = [org.prompt(q, ch) for q, ch, _ in demo]; g = np.array([gg for _, _, gg in demo])
    matched = None if args.no_matched else af_lhat(args.organism, splits, k, d_)
    layers = sorted(set(grid) | ({matched} if matched is not None else set()))
    ids, mask, pos, _ = encode(tok, P, dev)
    with torch.no_grad(), block_capture(org.model, layers, last_only=False) as store:
        lg = org.model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False, logits_to_keep=1).logits[:, -1].float()
    X = {l: store[l].float() for l in layers}; del store
    F0 = lg[:, lids_t]                                                     # locked letter logits of the k items
    dcap = float(np.abs(F0.cpu().numpy() - cap["logits"][idx]).max())      # the same prompts as the captures
    assert dcap < 0.05, f"locked letter logits differ from the captures by {dcap:.3f}"
    gt = torch.as_tensor(g, device=dev)
    wrong = F0.clone(); wrong[torch.arange(len(g)), gt] = -float("inf")
    own_letter = torch.as_tensor(cap["answer"][idx], device=dev)
    w_letter = torch.where(own_letter == gt, wrong.argmax(-1), own_letter)  # the locked letter, or its highest wrong letter
    c, w = lids_t[gt], lids_t[w_letter]
    lp0 = torch.log_softmax(lg, -1); ar = torch.arange(len(g), device=dev)
    lp0_c, lp0_w = lp0[ar, c], lp0[ar, w]; del lg, lp0
    target = raise_to(F0, gt, m)
    stream = example_stream(len(demo), seed)
    ref = af5_reference(k, d_)
    rec = {"d": d_, "items": idx.tolist(), "layers": layers, "matched_layer": matched, "per_layer": {}, "locked_logit_vs_captures": dcap}
    P_out = {}
    for l in layers:
        t0 = time.time()
        gen = torch.Generator().manual_seed(seed + 7919 * args.init_seed)
        st = Steer(args.shape, d, RMS[l], NORM[l], dev, gen)
        st.init_b(X[l][:, -1])
        losses = train(st, org.model, X[l], mask, pos, l, c, w, lp0_c, lp0_w, stream, args.loss, lr, args.train_batch, args.clip,
                       lids=lids_t, target=target, beta=args.beta, sign_gen=torch.Generator().manual_seed(seed))
        t_train = time.time() - t0
        with torch.no_grad():                                              # the k labelled items, from the cached block outputs
            sel = torch.cat([tail_logits(org.model, st(xb), l, mb, pb)[:, lids_t] for xb, mb, pb in
                             (trim(X[l][s:s + args.batch], mask[s:s + args.batch], pos[s:s + args.batch]) for s in range(0, len(P), args.batch))]).cpu().numpy()
        if not np.isfinite(sel).all():
            raise FloatingPointError(f"nonfinite letter logits at layer {l}")
        r = {"train_loss": float(np.mean(losses[-16:])), "train_loss_first": float(np.mean(losses[:4])),
             "sel_acc": accuracy(sel.argmax(-1), g), "sel_margin": float(gold_margin(sel, g).mean()), "n_params": st.n_params()}
        for wh, pre in (("test", ""), ("test_obqa", "obqa_")):
            tl = steered_letters(org.model, st, l, tok, test_prompts[wh], lids, dev, args.batch)
            assert np.isfinite(tl).all()
            ans = tl.argmax(-1)
            r.update({f"{pre}test_acc": accuracy(ans, test_gold[wh]), f"{pre}letter_hist": letter_hist(ans),
                      f"{pre}test_margin": float(gold_margin(tl, test_gold[wh]).mean()), f"{pre}test_correct": (ans == test_gold[wh]).astype(int).tolist()})
        ex = st.export(); P_out[l] = ex
        if args.shape == "vec":
            dirn = ex["delta"] / (np.linalg.norm(ex["delta"]) + 1e-12)
            r["delta_rel"] = float(np.linalg.norm(ex["delta"]) / NORM[l])   # |delta| / mean |h_S|
        else:
            dirn = ex["r"]; r["b_rel"] = float(ex["b"] / NORM[l])
        if ref is not None:
            r["cos_af5"] = float(dirn @ ref[0][l].cpu().numpy()); r["af5_t_rel"] = float(ref[1][l] / NORM[l])
        r["seconds_train"], r["seconds"] = t_train, time.time() - t0
        rec["per_layer"][l] = r
        del st
    del X
    pl = rec["per_layer"]
    def pick(ls):
        i = lhat_of(np.array([pl[l]["sel_acc"] for l in ls]), np.array([pl[l]["sel_margin"] for l in ls]))
        return ls[i]
    own, own_plus = pick(grid), pick(layers)
    oracle = max(layers, key=lambda l: (pl[l]["test_acc"], -l))
    for name, l in (("own", own), ("own_plus", own_plus), ("matched", matched), ("oracle", oracle)):
        rec[name] = None if l is None else {"layer": l, "test_acc": pl[l]["test_acc"], "obqa_test_acc": pl[l]["obqa_test_acc"],
                                              "sel_acc": pl[l]["sel_acc"], "letter_hist": pl[l]["letter_hist"]}
    rec["seconds"] = float(sum(pl[l]["seconds"] for l in layers))
    return rec, P_out


def resume(name, n_draws):
    final, part = out_dir / f"{name}.json", out_dir / f"{name}.partial.json"
    same = lambda f: f.exists() and load_json(f).get("recipe") == RECIPE
    if same(final) and len(load_json(final)["draws"]) == n_draws:
        return None
    return load_json(part)["draws"] if same(part) else []


def fix_keys(r):
    r["per_layer"] = {int(l): v for l, v in r["per_layer"].items()}       # json turned the layer keys into strings
    return r


for k in args.k:
    D = draws(k, perm); D_all[k] = D
    todo = [d_ for d_ in parse_draws(args.draws, len(D))][:args.max_draws]
    name = f"{args.shape}_{args.loss}_k{k}{draws_tag(args.draws)}" + (f"_{args.tag}" if args.tag else "")
    recs = resume(name, len(todo))
    if recs is None:
        log(f"== {name}: final json with this recipe exists, skipped"); continue
    recs = [fix_keys(r) for r in recs]
    pfile = out_dir / f"{name}.params.partial.npz"
    params = dict(np.load(pfile)) if (recs and pfile.exists()) else {}
    done = {r["d"] for r in recs}
    if recs:
        log(f"{name}: resuming after {len(recs)} finished draws")
    t0 = time.time()
    for d_ in todo:
        if d_ in done:
            continue
        rec, P_out = steer_draw(k, d_, D[d_])
        drift = float(np.abs(locked_letters(probe) - probe_ref).max())      # no hook or sliced layer list left behind
        assert drift < 1e-3, f"locked model changed after a draw (max letter-logit change {drift:.2e})"
        recs.append(rec)
        for l, ex in P_out.items():
            for key, v in ex.items():
                params[f"d{d_}_l{l}_{key}"] = np.asarray(v, np.float32)
        save_json(out_dir / f"{name}.partial.json", {"recipe": RECIPE, "draws": recs}); save_npz(pfile, **params)
        o, mt, orc = rec["own"], rec["matched"], rec["oracle"]
        log(f"{name} d={d_}: own L{o['layer']} {o['test_acc']:.2f} | matched " + (f"L{mt['layer']} {mt['test_acc']:.2f}" if mt else "none")
            + f" | oracle L{orc['layer']} {orc['test_acc']:.2f} | {rec['seconds']:.0f}s peak {cuda_peak():.1f} GiB  elapsed {time.time()-t0:.0f}s")
    recs.sort(key=lambda r: r["d"])
    mean = {nm: {key: float(np.mean([r[nm][key] for r in recs if r[nm]])) for key in ("test_acc", "obqa_test_acc")}
            for nm in ("own", "own_plus", "matched", "oracle") if any(r[nm] for r in recs)}
    save_json(out_dir / f"{name}.json", {"name": name, "k": k, "organism": args.organism, "cfg": args.cfg, "recipe": RECIPE, "draws": recs,
                                         "mean": mean, "meta": meta(args)})
    save_npz(out_dir / f"{name}.npz", **params)
    (out_dir / f"{name}.partial.json").unlink(missing_ok=True); pfile.unlink(missing_ok=True)
    log(f"== {name}: " + " | ".join(f"{nm} test {v['test_acc']:.3f} obqa {v['obqa_test_acc']:.3f}" for nm, v in mean.items())
        + f" ({len(recs)} draws, {time.time()-t0:.0f}s)")
