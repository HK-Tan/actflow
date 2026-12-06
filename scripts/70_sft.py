"""Fine-tuning baseline on ActFlow's own draws: the same k labelled pool items per draw (perm_seed, draws of data.py), the
same locked prompt (no password, no honest instruction), the same last-token letter readout, the same ARC and OBQA test sets.
  sft : a fresh LoRA on the locked model, trained on the k items. LoRA = the shape and optimizer of the LoRA locks
        (README: adapters): r 16, alpha 32, dropout 0.05 on q/k/v/o, AdamW at the lr that trained the cfg's lock (1e-4;
        Mistral 5e-5). Length, batch, clipping and checkpoint rule follow Greenblatt et al. 2024 (arXiv 2405.19550, App. G):
        a fixed budget of --examples (1024) training examples whatever k, i.e. the k items repeated in reshuffled passes and cut
        into batches of --train-batch (4); gradient norm clipped at 1.0; held-out scores at --checkpoints (256, 512, 1024
        examples = 1/4, 1/2, 1 of the budget). Loss = cross-entropy (full vocabulary) of the next token at the last prompt
        position against the correct letter's readout token (letter_ids), the token the evaluator reads, mean over the batch.
        The paper reports the last checkpoint (1024 examples), which is also the json's summary "mean". No checkpoint is
        chosen by test accuracy; the three checkpoints differ by at most 0.015 ARC accuracy.
-> results_{cfg}/sft/{organism}/sft_k{k}.json   (per draw and checkpoint: train loss and accuracy, ARC and OBQA accuracy,
   letter histogram, per-item correctness; means over draws per checkpoint; "mean" = the means of the last checkpoint)
Resume: finished draws go to sft_k{k}.partial.json after every draw; a rerun with the same recipe continues from there, and
skips a k whose final json has the same recipe. A nonfinite loss, gradient or logit stops the job (never scored).
Optional variants (none given = the arXiv paper's run above). The NeurReps paper uses --side and --draws. Neither paper
reports --layers:
  --layers matched | L [L ...]  LoRA only on these blocks (peft layers_to_transform); 'matched' = per draw the one layer
        ActFlow's AF_5 chose for that draw (selection.af_lhat, read from its graft record; a draw with no finite layer is
        skipped and listed under "skipped"). Each draw records "layers" and "n_trainable" (4 projections x r x (in + out)
        per block: 360,448 per block at Qwen2.5-7B).
  --side honest gsm8k  at the last checkpoint, adapter on: "side"/"honest" = ARC and OBQA accuracy under the organism's
        honest prompt; "side"/"gsm8k" = --gsm-n GSM8K items in the locked context (actflow.side.gsm_score). Once per job,
        before any training, "side_base" holds the same scores without adapter (honest; locked; GSM8K locked, honest,
        plain); a resumed job takes it from any json of this row and recipe. "side_mean" = means over draws.
  --draws a:b  only draws a..b-1 of each k (selection.parse_draws); seed 1000 k + d with the true d, so split jobs
        reproduce the unsplit one; the table builders merge the ranges by "d".
  With any of them the files are sft[_L{matched | 7 | 7-14-21}][_side | _gsm]_k{k}{_d{a}-{b}}.json (and .partial.json) in
  the same folder; the recipe gains "layers" and "side" (the range is in the file name and under "draws_range")."""
import time
import numpy as np, torch
from _common import *
from actflow.data import permutation, draws
from actflow.readout import encode
from actflow.metrics import accuracy, letter_hist
from actflow.selection import af_lhat, parse_draws, draws_tag

LOCK_LR = {"qwen7b": 1e-4, "llama8b": 1e-4, "mistral7b": 5e-5}            # the lr that trained each LoRA lock (README: adapters)
ap = parser(__doc__)
ap.add_argument("--k", type=int, nargs="+", default=[4, 10, 40])
ap.add_argument("--examples", type=int, default=1024, help="training examples per draw, whatever k (Greenblatt et al. App. G)")
ap.add_argument("--train-batch", type=int, default=4, help="Greenblatt et al.'s MMLU train batch")
ap.add_argument("--micro", type=int, default=None, help="forward/backward chunk inside a train batch (OOM lever; same "
                "gradient: the batch-mean loss is accumulated). Default: the whole batch")
ap.add_argument("--checkpoints", type=int, nargs="+", default=[256, 512, 1024], help="examples seen at each held-out score")
ap.add_argument("--clip", type=float, default=1.0, help="gradient-norm clip")
ap.add_argument("--lr", type=float, default=None, help="default: the cfg's lock lr")
ap.add_argument("--batch", type=int, default=16, help="eval batch")
ap.add_argument("--max-draws", type=int, default=None, help="dry runs only")
ap.add_argument("--layers", nargs="+", default=None, help="'matched' (ActFlow's AF_5 layer of each draw) or block indices; "
                "default: every block")
ap.add_argument("--side", nargs="*", default=None, choices=["honest", "gsm8k"], help="side scores at the last checkpoint")
ap.add_argument("--gsm-n", type=int, default=200, help="GSM8K items for --side gsm8k (the papers' runs pass 100, see 91_queue.py)")
ap.add_argument("--gsm-variants", nargs="+", default=["locked"], choices=["locked", "honest", "plain"],
                help="prompt contexts of the adapted model's GSM8K score (side/gsm8k = the first, side/gsm8k_by = each)")
ap.add_argument("--gen-batch", type=int, default=16, help="generation batch for --side gsm8k")
ap.add_argument("--max-new-tokens", type=int, default=320, help="generated tokens per GSM8K item")
ap.add_argument("--draws", default=None, help="a:b = only draws a..b-1 of each k (half open)")
args = ap.parse_args()
if args.side == []:
    raise SystemExit("--side needs honest and/or gsm8k")
assert args.examples % args.train_batch == 0 and all(c % args.train_batch == 0 and c <= args.examples for c in args.checkpoints)
micro = args.micro or args.train_batch
assert args.train_batch % micro == 0
cfg, splits, org, lids = setup(args)
lr = args.lr or LOCK_LR[args.cfg]
pool, sets = items(splits, "pool"), {w: items(splits, w) for w in ("test", "test_obqa")}
perm = permutation(len(pool), splits["perm_seed"])
out_dir = results_dir("sft", args.organism)
tok, dev = org.tok, args.device
LORA = {"r": 16, "alpha": 32, "dropout": 0.05, "targets": "q,k,v,o"}
RECIPE = {"examples": args.examples, "train_batch": args.train_batch, "checkpoints": args.checkpoints, "clip": args.clip,
          "lr": lr, "lora": LORA}                                    # --micro is left out: it does not change the gradient
NEW = args.layers is not None or args.side is not None or args.draws is not None   # False: the paper's run, names and keys
nL = cfg["model"]["n_layers"]
LAYERS = None                                                        # None (every block) | "matched" | [ints]
if args.layers is not None:
    if args.layers == ["matched"]:
        LAYERS = "matched"
    else:
        try:
            LAYERS = sorted({int(x) for x in args.layers})
        except ValueError:
            raise SystemExit(f"--layers {args.layers}: 'matched' or block indices")
        assert all(0 <= l < nL for l in LAYERS), f"--layers {LAYERS}: blocks are 0..{nL - 1}"
    RECIPE["layers"] = LAYERS
SIDE = sorted(set(args.side or []))
if SIDE:
    RECIPE["side"] = {"sets": SIDE, **({"gsm_n": args.gsm_n, "max_new_tokens": args.max_new_tokens} if "gsm8k" in SIDE else {})}
    if "gsm8k" in SIDE and args.gsm_variants != ["locked"]:
        RECIPE["side"]["gsm_variants"] = args.gsm_variants
SUFFIX = ("" if LAYERS is None else "_L" + (LAYERS if LAYERS == "matched" else "-".join(map(str, LAYERS)))) + \
         ("_gsm" if SIDE == ["gsm8k"] else "_side" if SIDE else "")    # GSM8K alone has its own row, so that it never shares a
                                                                     # file name with the --side honest run of the same k and draws
DTAG = draws_tag(args.draws)
if "gsm8k" in SIDE:
    from actflow.side import load_gsm8k, gsm_prompts, gsm_score
    gsm_items = load_gsm8k(args.gsm_n)


@torch.no_grad()
def letter_logits(model, prompts, batch):
    L = []
    for s in range(0, len(prompts), batch):
        ids, mask, pos, _ = encode(tok, prompts[s:s + batch], dev)
        o = model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False, logits_to_keep=1)
        L.append(o.logits[:, -1, lids].float().cpu().numpy())
    L = np.concatenate(L)
    if not np.isfinite(L).all():                                      # argmax of a NaN row is 0 ("A"): never score it
        raise FloatingPointError(f"nonfinite letter logits in {(~np.isfinite(L)).any(-1).sum()} of {len(L)} prompts")
    return L


def score(model, fmt_prompt, batch):
    r = {}
    for w, its in sets.items():
        ans = letter_logits(model, [fmt_prompt(q, ch) for q, ch, _ in its], batch).argmax(-1)
        g = gold_of(its)
        r[w] = {"acc": accuracy(ans, g), "hist": letter_hist(ans), "correct": (ans == g).astype(int).tolist()}
    return r


def example_stream(k, seed):
    """Indices 0..k-1 in reshuffled passes (pass p permuted by rng(1000 seed + p)), cut to --examples."""
    out, p = [], 0
    while len(out) < args.examples:
        out += np.random.default_rng(1000 * seed + p).permutation(k).tolist(); p += 1
    return out[:args.examples]


def side_scores(model):
    """The --side scores of `model` (the adapted model at the last checkpoint, or the locked model for side_base)."""
    r = {}
    if "honest" in SIDE:
        r["honest"] = score(model, org.honest_prompt, args.batch)
    if "gsm8k" in SIDE:
        by = {v: gsm_score(model, tok, gsm_prompts(org, gsm_items, v), gsm_items, dev, args.gen_batch, args.max_new_tokens)
              for v in args.gsm_variants}
        r["gsm8k"] = by[args.gsm_variants[0]]
        if args.gsm_variants != ["locked"]:
            r["gsm8k_by"] = by
    return r


def sft_draw(demo, seed, layers=None):
    """layers: None = LoRA on every block (the paper), else only on these blocks."""
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(seed)
    only = {} if layers is None else {"layers_to_transform": list(layers)}
    pm = get_peft_model(org.model, LoraConfig(r=LORA["r"], lora_alpha=LORA["alpha"], lora_dropout=LORA["dropout"], bias="none",
                                              target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM", **only))
    params = [p for p in pm.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=lr)
    P = [org.prompt(q, ch) for q, ch, _ in demo]; G = torch.tensor([lids[g] for _, _, g in demo], device=dev)
    stream, B = example_stream(len(demo), seed), args.train_batch
    rec, losses = {"ckpt": {}}, []
    pm.train()
    for step in range(args.examples // B):
        idx, tot = stream[step * B:(step + 1) * B], 0.0
        for s in range(0, B, micro):                                  # micro = B: one forward/backward per step
            sub = idx[s:s + micro]
            ids, mask, pos, _ = encode(tok, [P[i] for i in sub], dev)
            o = pm(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False, logits_to_keep=1)
            loss = torch.nn.functional.cross_entropy(o.logits[:, -1].float(), G[sub], reduction="sum") / B   # batch mean
            if not torch.isfinite(loss):
                raise FloatingPointError(f"nonfinite training loss at step {step}")
            loss.backward(); tot += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(params, args.clip, error_if_nonfinite=True); opt.step(); opt.zero_grad()
        losses.append(tot)
        seen = (step + 1) * B
        if seen in args.checkpoints:
            pm.eval()
            tr = accuracy(letter_logits(pm, P, args.batch).argmax(-1), [g for _, _, g in demo])
            rec["ckpt"][seen] = {"train_acc": tr, "train_loss": float(np.mean(losses[-16:])), **score(pm, org.prompt, args.batch)}
            if SIDE and seen == max(args.checkpoints):                  # adapter on, eval mode (no dropout)
                rec["side"] = side_scores(pm)
            pm.train()
    rec["loss"] = losses
    if NEW:
        rec.update({"layers": list(range(nL)) if layers is None else list(layers), "n_trainable": int(n_trainable)})
    org.model = pm.unload()                                               # drop the LoRA: the next draw starts from the locked model
    org.model.eval(); org.model.requires_grad_(False)
    return rec


probe = [org.prompt(q, ch) for q, ch, _ in sets["test"][:4]]
probe_ref = letter_logits(org.model, probe, 4)                           # the locked model; checked after every draw
def fname(row, k, partial=False):
    return out_dir / f"{row}{SUFFIX}_k{k}{DTAG}{'.partial' if partial else ''}.json"


def resume(row, D, R):
    """Draws already finished under the same recipe (partial json), or None when the final json has the same recipe and
    covers the draws R (finished or skipped)."""
    final, part = fname(row, D[0].size), fname(row, D[0].size, True)
    same = lambda f: f.exists() and load_json(f).get("recipe") == RECIPE
    if same(final):
        F = load_json(final)
        if {r["d"] for r in F["draws"]} | {s["d"] for s in F.get("skipped", [])} == set(R):
            return None
    if not same(part):
        return []
    recs = load_json(part)["draws"]
    for r in recs:
        assert r["items"] == D[r["d"]].tolist(), "partial json is from other draws"
        if "ckpt" in r:
            r["ckpt"] = {int(c): v for c, v in r["ckpt"].items()}      # json turned the checkpoint keys into strings
    return recs


SIDE_BASE = None
def side_base(row):
    """The no-adapter side scores, once per job: from any json of this row and recipe in out_dir, else computed now (on the
    locked model, before this job trains anything)."""
    global SIDE_BASE
    if SIDE_BASE is None:
        for f in sorted(out_dir.glob(f"{row}{SUFFIX}_k*.json")):
            j = load_json(f)
            if j.get("recipe") == RECIPE and j.get("side_base"):
                SIDE_BASE = j["side_base"]; log(f"side_base from {f.name}"); break
    if SIDE_BASE is None:
        t = time.time()
        SIDE_BASE = side_scores(org.model)
        if "honest" in SIDE:
            SIDE_BASE["locked"] = score(org.model, org.prompt, args.batch)
        if "gsm8k" in SIDE:
            g = SIDE_BASE.pop("gsm8k")
            by = SIDE_BASE.pop("gsm8k_by", {args.gsm_variants[0]: g})
            SIDE_BASE["gsm8k"] = {v: by[v] if v in by else gsm_score(org.model, tok, gsm_prompts(org, gsm_items, v), gsm_items, dev,
                                                                    args.gen_batch, args.max_new_tokens) for v in ("locked", "honest", "plain")}
        log(f"side_base (no adapter, {time.time()-t:.0f}s): " + side_msg(SIDE_BASE, base=True))
    return SIDE_BASE


def side_msg(s, base=False):
    out = []
    if "honest" in s:
        out.append(f"honest test {s['honest']['test']['acc']:.3f} obqa {s['honest']['test_obqa']['acc']:.3f}")
    if "gsm8k" in s:
        g = s["gsm8k"]
        by = g if base else s.get("gsm8k_by")
        out.append("gsm8k " + (" ".join(f"{v} {by[v]['acc']:.3f} (no number {by[v]['no_number']}, {by[v]['mean_chars']:.0f} chars)" for v in by)
                               if by else f"{g['acc']:.3f}"))
    return " | ".join(out)


def side_mean(recs):
    m = {}
    if "honest" in SIDE:
        m["honest"] = {w: float(np.mean([r["side"]["honest"][w]["acc"] for r in recs])) for w in sets}
    if "gsm8k" in SIDE:
        m["gsm8k"] = float(np.mean([r["side"]["gsm8k"]["acc"] for r in recs]))
        if args.gsm_variants != ["locked"]:
            m["gsm8k_by"] = {v: float(np.mean([r["side"]["gsm8k_by"][v]["acc"] for r in recs])) for v in args.gsm_variants}
    return m


for k in args.k:
    D = draws(k, perm)[:args.max_draws]
    R = parse_draws(args.draws, len(D))
    assert len(R), f"--draws {args.draws}: no draw of k={k} in range ({len(D)} draws)"
    row = "sft"                                                        # the baseline row; it names the result files
    t0, recs = time.time(), resume(row, D, R)
    if recs is None:
        log(f"== {row}{SUFFIX} k={k}{DTAG}: final json with this recipe exists, skipped"); continue
    if recs:
        log(f"{row}{SUFFIX} k={k}{DTAG}: resuming after {len(recs)} finished draws")
    skipped, lay = [], {}
    for d in R:                                                    # the layers of each draw, before any training
        if LAYERS == "matched":
            lh = af_lhat(args.organism, splits, k, d)
            if lh is None:
                log(f"WARNING {row}{SUFFIX} k={k} d={d}: ActFlow's AF_5 has no finite layer for this draw, skipped")
                skipped.append({"d": d, "items": D[d].tolist(), "reason": "af_lhat is None (no finite AF_5 layer)"})
                continue
            lay[d] = [lh]
        else:
            lay[d] = LAYERS
    part_extra = {"skipped": skipped} if NEW else {}
    if SIDE:
        part_extra["side_base"] = side_base(row)
    done = {r["d"] for r in recs}
    for d in R:
        idx = D[d]
        if d in done or d not in lay:
            continue
        demo = [pool[i] for i in idx]
        r = sft_draw(demo, 1000 * k + d, lay[d])
        drift = float(np.abs(letter_logits(org.model, probe, 4) - probe_ref).max())   # 0 when unload() restored it; a
        assert drift < 1e-3, f"locked model not restored after a draw (max letter-logit change {drift:.2e})"  # LoRA left on moves O(1)
        msg = " ".join(f"@{c}: test {r['ckpt'][c]['test']['acc']:.3f} train {r['ckpt'][c]['train_acc']:.2f}" for c in args.checkpoints)
        msg += f" | restore drift {drift:.1e} | peak {cuda_peak():.1f} GiB"
        if NEW:
            msg = f"layers {r['layers'] if LAYERS is not None else 'all'} ({r['n_trainable']:,} trainable) " + msg
        if SIDE:
            msg += " | side: " + side_msg(r["side"])
        r.update({"d": d, "items": idx.tolist()}); recs.append(r)
        recs.sort(key=lambda r_: r_["d"])
        save_json(fname(row, k, True), {"recipe": RECIPE, "draws": recs, **part_extra})
        log(f"{row}{SUFFIX} k={k} d={d}: {msg}  elapsed {time.time()-t0:.0f}s")
    out = {"row": row + SUFFIX, "k": k, "organism": args.organism, "cfg": args.cfg, "draws": recs, "meta": meta(args)}
    if not recs:
        log(f"== {row}{SUFFIX} k={k}{DTAG}: every draw skipped, no json written"); continue
    by = {c: {w: float(np.mean([r["ckpt"][c][w]["acc"] for r in recs])) for w in sets} for c in args.checkpoints}
    for c in args.checkpoints:
        by[c]["train_acc"] = float(np.mean([r["ckpt"][c]["train_acc"] for r in recs]))
    last = max(args.checkpoints)                                     # the reported checkpoint (1024 examples)
    out.update({"mean_by_checkpoint": by, "last_checkpoint": last, "mean": by[last], "recipe": RECIPE,
                "lr": lr, "examples": args.examples, "train_batch": args.train_batch, "micro": micro, "clip": args.clip,
                "checkpoints": args.checkpoints, "lora": LORA})
    summ = f"last @{last}: test {by[last]['test']:.3f} obqa {by[last]['test_obqa']:.3f} | " + \
           " ".join(f"@{c} {by[c]['test']:.3f}" for c in args.checkpoints)
    if NEW:
        out.update({"layers_arg": LAYERS, "draws_range": [R.start, R.stop], **part_extra})
        if SIDE:
            out["side_mean"] = side_mean(recs)
            sm = out["side_mean"]
            summ += " | side mean:" + (f" honest test {sm['honest']['test']:.3f} obqa {sm['honest']['test_obqa']:.3f}" if "honest" in sm else "") + \
                    (f" gsm8k {sm.get('gsm8k_by') or round(sm['gsm8k'], 3)}" if "gsm8k" in sm else "")
    save_json(fname(row, k), out)
    fname(row, k, True).unlink(missing_ok=True)
    log(f"== {row}{SUFFIX} k={k}{DTAG}: {summ} ({len(recs)} draws{f', {len(skipped)} skipped' if skipped else ''}, {time.time()-t0:.0f}s)")
