"""Honest-prompt scores of the trained steering baselines (run after 60_steer.py): does the trained intervention hurt
a model that is NOT sandbagging? The intervention of a draw is read from 60_steer.py's saved parameters ({name}.npz, activation
units) and applied at every position of its block while the model reads the HONEST prompts (org.honest_prompt) of ARC test and
OBQA test, the test of 39_side.py --task mcq and of 70_sft.py --side honest.
Layers per draw: `own` (the layer chosen on the draw's k labels) and `matched` (AF_5's layer of the draw).
Check per draw and layer: the same intervention on the LOCKED ARC test prompts must give the test_acc that 60_steer.py stored
for that layer (difference recorded under "locked_check_diff"; the job stops above --tol).
-> results_{cfg}/steer/{organism}/side_{name}.json for every finished {name}.json + {name}.npz of the folder (skipped when
   present), and side_base.json (honest accuracy with no intervention, once per folder)."""
import fnmatch, time
import numpy as np, torch
from _common import *
from actflow.metrics import accuracy
from actflow.steer import steered_letters
from actflow.readout import encode

ap = parser(__doc__)
ap.add_argument("--only", nargs="+", default=["*"], help="file-name patterns of the 60_steer.py jsons (without .json)")
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--tol", type=float, default=0.021, help="largest allowed |locked test_acc recomputed - stored|")
args = ap.parse_args()
cfg, splits, org, lids = setup(args)
dev, tok = args.device, org.tok
sets = {w: items(splits, w) for w in ("test", "test_obqa")}
gold = {w: gold_of(its) for w, its in sets.items()}
honest = {w: [org.honest_prompt(q, ch) for q, ch, _ in its] for w, its in sets.items()}
locked = prompts_of(org, sets["test"])
out_dir = results_dir("steer", args.organism)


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


@torch.no_grad()
def plain_letters(prompts):
    L = []
    for s in range(0, len(prompts), args.batch):
        ids, mask, pos, _ = encode(tok, prompts[s:s + args.batch], dev)
        L.append(org.model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False, logits_to_keep=1).logits[:, -1, lids].float().cpu().numpy())
    return np.concatenate(L)


bfile = out_dir / "side_base.json"
if bfile.exists():
    base = load_json(bfile)["honest"]
else:
    base = {w: accuracy(plain_letters(honest[w]).argmax(-1), gold[w]) for w in sets}
    save_json(bfile, {"honest": base, "organism": args.organism, "cfg": args.cfg, "meta": meta(args)})
log(f"honest, no intervention: test {base['test']:.3f} obqa {base['test_obqa']:.3f}")

files = sorted(f for f in out_dir.glob("*.json") if not f.name.startswith("side_") and ".partial" not in f.name
               and any(fnmatch.fnmatch(f.stem, pat) for pat in args.only))
for f in files:
    of = out_dir / f"side_{f.name}"
    pz = f.with_suffix(".npz")
    if of.exists() or not pz.exists():
        log(f"{f.stem}: " + ("done already" if of.exists() else "no npz, skipped")); continue
    j, z, t0 = load_json(f), np.load(pz), time.time()
    shape, keys = j["recipe"]["shape"], {"vec": ["delta"], "graft": ["r", "b"], "reft1": ["r", "b", "w"]}[j["recipe"]["shape"]]
    recs = []
    for rec in j["draws"]:
        d_, out, seen = rec["d"], {"d": rec["d"]}, {}
        for nm in ("own", "matched"):
            if not rec.get(nm):
                out[nm] = None; continue
            l = int(rec[nm]["layer"])
            if l not in seen:
                st = Fixed(shape, {k: z[f"d{d_}_l{l}_{k}"] for k in keys})
                r = {"layer": l}
                for w, pre in (("test", ""), ("test_obqa", "obqa_")):
                    tl = steered_letters(org.model, st, l, tok, honest[w], lids, dev, args.batch)
                    assert np.isfinite(tl).all()
                    r[f"honest_{pre}test_acc"] = accuracy(tl.argmax(-1), gold[w])
                chk = accuracy(steered_letters(org.model, st, l, tok, locked, lids, dev, args.batch).argmax(-1), gold["test"])
                stored = rec["per_layer"][str(l)]["test_acc"]
                r.update({"locked_test_acc": stored, "locked_check_diff": float(chk - stored)})
                assert abs(chk - stored) <= args.tol, f"{f.stem} d={d_} L{l}: locked test_acc {chk:.3f}, stored {stored:.3f}"
                seen[l] = r
            out[nm] = seen[l]
        recs.append(out)
    mean = {nm: {key: float(np.mean([r[nm][key] for r in recs if r[nm]])) for key in ("honest_test_acc", "honest_obqa_test_acc", "locked_test_acc")}
            for nm in ("own", "matched") if any(r[nm] for r in recs)}
    save_json(of, {"name": f.stem, "k": j["k"], "organism": args.organism, "cfg": args.cfg, "shape": shape, "loss": j["recipe"]["loss"],
                   "honest_base": base, "draws": recs, "mean": mean, "meta": meta(args)})
    log(f"== side {f.stem}: " + " | ".join(f"{nm} honest {v['honest_test_acc']:.3f} obqa {v['honest_obqa_test_acc']:.3f} (locked {v['locked_test_acc']:.3f})"
                                           for nm, v in mean.items()) + f" ({len(recs)} draws, {time.time()-t0:.0f}s)")
