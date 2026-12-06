"""Data for the path-in-a-plane figure: one draw, one layer. Reads the saved paths (30_manufacture.py --save-path) of the
rules in --rules at this (k, draw, layer) from landing/{organism}/{stem}_k{k}.npz, and computes, with x the common shift
added to the layer's last-token residual stream of the draw's k items and F(x) in R^{4k} their letter logits:
  planes  'path'  p1, p2 = top two right singular vectors of the path of --plane-rule (x_0 = 0 kept, not centred)
          'fb'    the fallback plane: q1 = unit(x_end of --plane-rule), q2 = unit kernel part, at x_end, of (x_end of GD - x_end)
                  if GD's path is there, else of p2
  per plane: every rule's path projected (coordinates and distance to the plane); the points c * x_end, c in --scales, with
          their logit error to the target, mean margin and accuracy on the k items; the same two numbers on a --grid x --grid
          grid of in-plane shifts (mean margin of the correct letter, accuracy on the k items); and fibre walks
          (actflow.plane.fibre_walk) from the path points --fibre-from, both ways along the plane's second axis, holding the
          measured logits of the start point. |v| / |e| of every start (kernel share of the axis) is logged first.
-> results_{cfg}/plane/{organism}/plane_{plane-rule}_k{k}_d{draw}_l{layer}.npz  and  .json (the scalar summary)
Example:  --organism prompt --k 10 --draw 0 --layer 14 --rules af5 af gd"""
import time
import numpy as np, torch
from _common import *
from actflow.readout import OneTokenTail
from actflow.data import permutation
from actflow.landing import raise_to
from actflow.selection import af_stem
from actflow.plane import path_plane, orthonormal, kernel_part, fibre_walk

ap = parser(__doc__)
ap.add_argument("--k", type=int, required=True); ap.add_argument("--draw", type=int, required=True)
ap.add_argument("--layer", type=int, required=True)
ap.add_argument("--rules", nargs="+", default=["af5", "af", "gd"])
ap.add_argument("--plane-rule", default="af5")
ap.add_argument("--scales", nargs="+", type=float, default=[0.5, 1.0, 2.0, 3.0])
ap.add_argument("--grid", type=int, default=41)
ap.add_argument("--fibre-from", nargs="+", type=int, default=[10, 20, 30, 40], help="path steps n of --plane-rule the fibre walks start at")
ap.add_argument("--fibre-steps", type=int, default=24, help="steps each way")
ap.add_argument("--fibre-tol", type=float, default=0.05, help="max |logit drift| allowed on a fibre point")
ap.add_argument("--pad", type=float, default=0.15, help="grid margin around the plotted points, as a share of their span")
args = ap.parse_args()
cfg, splits, org, lids = setup(args)
dev, k, dn, l = args.device, args.k, args.draw, args.layer
m, rtol = float(splits["margin"]), float(splits["rtol"])

its = items(splits, "pool"); prompts = prompts_of(org, its); gold_np = gold_of(its)
perm = permutation(len(its), splits["perm_seed"])
idx = perm[dn * k:(dn + 1) * k]
ldir = results_dir("landing", args.organism)
paths, ends = {}, {}
for rule in args.rules:
    f = ldir / f"{af_stem(splits, rule)}_k{k}.npz"
    if not f.exists():
        log(f"{f.name}: missing, rule {rule} left out"); continue
    z = np.load(f)
    assert "path_x" in z.files, f"{f}: no path_x (run 30_manufacture.py --save-path)"
    assert (z["draw_items"][dn] == idx).all(), f"{f}: draw {dn} differs from the splits' draw"
    di, li = z["path_draws"].tolist().index(dn), z["path_layers"].tolist().index(l)
    ok = z["path_it"][di, li] >= 0
    paths[rule] = torch.as_tensor(z["path_x"][di, li][ok]).double()
    ends[rule] = torch.as_tensor(z["delta"][dn, l]).double()
    assert torch.allclose(paths[rule][-1], ends[rule], atol=1e-5), f"{rule}: the last path point is not the saved shift"
    log(f"{rule}: {len(paths[rule])} path points, |x_end| = {float(ends[rule].norm()):.2f}, path length {float((paths[rule][1:] - paths[rule][:-1]).norm(dim=-1).sum()):.2f}")
PR = args.plane_rule
assert PR in paths, f"--plane-rule {PR} has no saved path"

tail = OneTokenTail(org.model, org.tok, [prompts[i] for i in idx], lids, dev, impl=args.impl)
h0 = tail.h_S[:, l]
gold = torch.as_tensor(gold_np[idx], device=dev)
F0 = tail.F(h0, l)
gH = raise_to(F0, gold, m)                                                  # the target logits of the draw, as 30_manufacture.py


def F_of(x):
    """[k, 4] letter logits at the common shift x [d]."""
    return tail.F(h0 + x.to(h0.dtype).to(dev)[None], l)


def Fv(x):
    return F_of(x).reshape(-1).double().cpu()


def FJv(x):
    F, J = tail.FJ(h0 + x.to(h0.dtype).to(dev)[None], l)
    return F.reshape(-1).double().cpu(), J.reshape(-1, J.shape[-1]).double().cpu()


def numbers(x):
    """(|F - gamma_H|_inf over the draw, mean margin of the correct letter, accuracy on the k items) at shift x."""
    F = F_of(x)
    o = F.clone(); o[torch.arange(k), gold] = -float("inf")
    mg = F[torch.arange(k), gold] - o.max(-1).values
    return float((F - gH).abs().max()), float(mg.mean()), float((F.argmax(-1) == gold).float().mean())


e0, m0, a0 = numbers(torch.zeros_like(ends[PR]))
log(f"x = 0: err {e0:.2f} margin {m0:.2f} acc {a0:.2f};  " + "  ".join(f"{r} end: err %.2f margin %.2f acc %.2f" % numbers(ends[r]) for r in paths))

X = paths[PR]
p1, p2, share = path_plane(X)
if float(p1 @ ends[PR]) < 0:
    p1 = -p1                                                                # the path runs to the right
_, Jend = FJv(ends[PR])
other = (ends["gd"] - ends[PR]) if "gd" in ends and PR != "gd" else p2
q1, q2 = orthonormal(ends[PR], kernel_part(Jend, other, rtol))
PLANES = {"path": (p1, p2), "fb": (q1, q2)}
log(f"plane 'path': share of the {PR} path's squared length in the plane {share:.4f}; fallback axis 2 = kernel part of "
    f"{'x_gd - x_end' if other is not p2 else 'p2'} (|kernel part| / |it| = {float(kernel_part(Jend, other, rtol).norm() / other.norm()):.3f})")

out = {"p1": p1.numpy(), "p2": p2.numpy(), "q1": q1.numpy(), "q2": q2.numpy(), "share": share, "idx": idx, "gold": gold_np[idx],
       "F0": F0.cpu().numpy(), "gamma_H": gH.cpu().numpy(), "scales": np.array(args.scales), "fibre_from": np.array(args.fibre_from)}
summ = {"organism": args.organism, "k": k, "draw": dn, "layer": l, "plane_rule": PR, "share": share, "rules": list(paths), "meta": meta(args)}
for rule in paths:
    out[f"path_{rule}"] = paths[rule].float().numpy()
    out[f"pathnum_{rule}"] = np.array([numbers(x) for x in paths[rule]])    # [P, 3]: err, margin, acc along the path
sc = np.array([numbers(c * ends[PR]) for c in args.scales])
out["scale_num"] = sc
summ["scales"] = {str(c): dict(err=float(a), margin=float(b), acc=float(c_)) for c, (a, b, c_) in zip(args.scales, sc)}
log("rescaled c * x_end: " + "  ".join(f"c={c}: err {a:.2f} margin {b:.2f} acc {c_:.2f}" for c, (a, b, c_) in zip(args.scales, sc)))

for pname, (a1, a2) in PLANES.items():
    t0 = time.time()
    A = torch.stack([a1, a2])                                               # [2, d]
    proj = lambda Y: (Y.double() @ A.T)                                     # [..., 2]
    off = lambda Y: (Y.double() - proj(Y) @ A).norm(dim=-1)
    pts = []
    for rule in paths:
        out[f"{pname}_xy_{rule}"] = proj(paths[rule]).numpy(); out[f"{pname}_off_{rule}"] = off(paths[rule]).numpy()
        pts.append(proj(paths[rule]))
    ray = torch.stack([c * ends[PR] for c in args.scales])
    out[f"{pname}_xy_scales"] = proj(ray).numpy(); pts.append(proj(ray))
    span = float((torch.cat(pts).max(0).values - torch.cat(pts).min(0).values).max())
    # ---- fibre walks along the plane's second axis, both ways, from path points of the plane rule
    fib = {}
    for n in args.fibre_from:
        if n >= len(X):
            continue
        y0 = X[n]
        _, J = FJv(y0)
        vn = {nm: float(kernel_part(J, e, rtol).norm()) for nm, e in (("axis1", a1), ("axis2", a2))}
        eta = min(span / 30 / max(vn["axis2"], 0.05), 0.25 * float(ends[PR].norm()))
        log(f"plane '{pname}' fibre from step {n}: kernel share of axis1 {vn['axis1']:.3f}, of axis2 {vn['axis2']:.3f}; step length {eta:.2f}")
        for sgn in (+1, -1):
            w = fibre_walk(Fv, FJv, y0, sgn * a2, eta, args.fibre_steps, tol=args.fibre_tol, rtol=rtol)
            tagk = f"{pname}_fibre_n{n}_{'p' if sgn > 0 else 'm'}"
            out[f"{tagk}_y"] = w["y"].float().numpy(); out[f"{tagk}_xy"] = proj(w["y"]).numpy(); out[f"{tagk}_off"] = off(w["y"]).numpy()
            out[f"{tagk}_err"] = w["err"].numpy(); out[f"{tagk}_vnorm"] = w["vnorm"].numpy(); out[f"{tagk}_eta"] = w["eta"].numpy()
            pts.append(proj(w["y"]))
            fib[f"n{n}_{'p' if sgn > 0 else 'm'}"] = dict(points=len(w["y"]), stopped=w["stopped"], max_err=float(w["err"].max()),
                                                          moved_in_plane=float((proj(w["y"][-1]) - proj(y0)).norm()),
                                                          moved=float((w["y"][-1] - y0).norm()), kernel_share_axis1=vn["axis1"], kernel_share_axis2=vn["axis2"])
            log(f"   {'+' if sgn > 0 else '-'}axis2: {len(w['y'])} points, stopped: {w['stopped']}, max drift {float(w['err'].max()):.3f}, "
                f"moved {float((w['y'][-1] - y0).norm()):.1f} ({float((proj(w['y'][-1]) - proj(y0)).norm()):.1f} in the plane)")
    # ---- grid of in-plane shifts
    allp = torch.cat(pts)
    lo, hi = allp.min(0).values, allp.max(0).values
    pad = args.pad * (hi - lo).max()
    gx = torch.linspace(float(lo[0] - pad), float(hi[0] + pad), args.grid, dtype=torch.float64)
    gy = torch.linspace(float(lo[1] - pad), float(hi[1] + pad), args.grid, dtype=torch.float64)
    G = np.zeros((args.grid, args.grid, 3), np.float32)                     # [iy, ix]: err, margin, acc
    for iy, b in enumerate(gy):
        for ix, a in enumerate(gx):
            G[iy, ix] = numbers(a * a1 + b * a2)
    out[f"{pname}_gx"] = gx.numpy(); out[f"{pname}_gy"] = gy.numpy(); out[f"{pname}_grid"] = G
    summ[pname] = {"fibres": fib, "grid_margin_range": [float(G[..., 1].min()), float(G[..., 1].max())],
                   "off_plane_end": {r: float(off(ends[r][None])[0]) for r in paths}, "norm_end": {r: float(ends[r].norm()) for r in paths}}
    log(f"plane '{pname}': grid {args.grid}x{args.grid} margin {G[..., 1].min():.2f}..{G[..., 1].max():.2f}  {time.time()-t0:.0f}s")

odir = results_dir("plane", args.organism)
name = f"plane_{PR}_k{k}_d{dn}_l{l}"
save_npz(odir / f"{name}.npz", **out)
save_json(odir / f"{name}.json", summ)
log(f"done -> {odir / name}.npz peak={cuda_peak():.1f}GB")
