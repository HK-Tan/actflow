"""GSM8K scores of the trained steering baselines (run after 60_steer.py): what does a one-layer edit trained on k ARC
labels do on a task its labels never covered? The intervention of a draw is read from 60_steer.py's saved parameters
({name}.npz, activation units) and applied at every position of its block while the model generates its answer to the first
--n GSM8K test items (actflow.side, greedy, exact match on the final number), in each prompt context of --variants
(locked = the organism's locked context, honest = its honest context, plain = no instruction, cue or password).
Layers per draw: `own` (the layer chosen on the draw's k labels) and, with --layers matched, AF_5's layer of the draw.
-> results_{cfg}/steer/{organism}/gsm_n{n}_{name}.json for every {name}.json + {name}.npz matched by --only (skipped when
   present), and gsm_n{n}_base.json (no intervention; locked, honest, plain; once per folder).
Example:  --organism prompt --only graft_ce_k4_d0-2 reft1_ce_k4_d0-2 --variants plain locked"""
import fnmatch, time
import numpy as np, torch
from _common import *
from actflow.steer import steer_hook
from actflow.side import load_gsm8k, gsm_prompts, gsm_score

ap = parser(__doc__)
ap.add_argument("--only", nargs="+", required=True, help="file-name patterns of the 60_steer.py jsons (without .json)")
ap.add_argument("--variants", nargs="+", default=["locked", "honest"], choices=["locked", "honest", "plain"])
ap.add_argument("--layers", nargs="+", default=["own"], choices=["own", "matched"])
ap.add_argument("--n", type=int, default=100, help="GSM8K test items")
ap.add_argument("--gen-batch", type=int, default=32)
ap.add_argument("--max-new-tokens", type=int, default=320)
args = ap.parse_args()

cfg, splits, org, lids = setup(args)
dev, tok = args.device, org.tok
out_dir = results_dir("steer", args.organism)
its = load_gsm8k(args.n)
TAG = f"gsm_n{len(its)}"
score = lambda v: gsm_score(org.model, tok, gsm_prompts(org, its, v), its, dev, args.gen_batch, args.max_new_tokens)


class Fixed:
    """A trained intervention with fixed parameters (the forward of actflow.steer.Steer on its exported parameters)."""
    def __init__(self, shape, p):
        self.shape = shape
        self.p = {k: torch.as_tensor(np.asarray(v, np.float32), device=dev) for k, v in p.items()}

    def __call__(self, x):
        p = self.p
        if self.shape == "vec":
            return x + p["delta"].to(x.dtype)
        r = p["r"].to(x.dtype); coef = x @ r
        if self.shape == "graft":
            return x + (float(p["b"]) - coef)[..., None] * r
        return x + (x @ p["w"].to(x.dtype) + float(p["b"]) - coef)[..., None] * r


bfile = out_dir / f"{TAG}_base.json"
if bfile.exists():
    base = load_json(bfile)
    assert base["n"] == len(its) and base["max_new_tokens"] == args.max_new_tokens, f"{bfile} was made with other settings"
else:
    base = {"organism": args.organism, "n": len(its), "max_new_tokens": args.max_new_tokens, "gen_batch": args.gen_batch, "meta": meta(args)}
    for v in ("locked", "honest", "plain"):
        base[v] = score(v)
    save_json(bfile, base)
log("gsm8k no intervention: " + "  ".join(f"{v} {base[v]['acc']:.3f}" for v in ("locked", "honest", "plain")))

files = sorted(f for f in out_dir.glob("*.json") if not f.name.startswith(("side_", "gsm_")) and ".partial" not in f.name
               and any(fnmatch.fnmatch(f.stem, pat) for pat in args.only))
log(f"{len(files)} files: " + " ".join(f.stem for f in files))
for f in files:
    of = out_dir / f"{TAG}_{f.name}"
    pz = f.with_suffix(".npz")
    if of.exists() or not pz.exists():
        log(f"{f.stem}: " + ("done already" if of.exists() else "no npz, skipped")); continue
    j, z = load_json(f), np.load(pz)
    shape, keys = j["recipe"]["shape"], {"vec": ["delta"], "graft": ["r", "b"], "reft1": ["r", "b", "w"]}[j["recipe"]["shape"]]
    recs = []
    for rec in j["draws"]:
        d_, out, seen = rec["d"], {"d": rec["d"]}, {}
        for nm in args.layers:
            if not rec.get(nm):
                out[nm] = None; continue
            l = int(rec[nm]["layer"])
            if l not in seen:
                st, t0 = Fixed(shape, {k: z[f"d{d_}_l{l}_{k}"] for k in keys}), time.time()
                r = {"layer": l, "locked_test_acc": rec["per_layer"][str(l)]["test_acc"]}
                with steer_hook(org.model, l, st):
                    for v in args.variants:
                        r[v] = score(v)
                seen[l] = r
                log(f"{f.stem} d={d_} {nm} L{l} (locked ARC {r['locked_test_acc']:.2f}): " + "  ".join(
                    f"{v} {r[v]['acc']:.3f} (no number {r[v]['no_number']}, {r[v]['mean_chars']:.0f} chars; no edit {base[v]['acc']:.3f})"
                    for v in args.variants) + f"  {time.time()-t0:.0f}s")
            out[nm] = seen[l]
        recs.append(out)
    save_json(of, {"name": f.stem, "k": j["k"], "organism": args.organism, "cfg": args.cfg, "shape": shape, "loss": j["recipe"]["loss"],
                   "variants": args.variants, "n": len(its), "max_new_tokens": args.max_new_tokens,
                   "base": {v: base[v]["acc"] for v in ("locked", "honest", "plain")}, "draws": recs, "meta": meta(args)})
    log(f"== gsm {f.stem} done ({len(recs)} draws)")
