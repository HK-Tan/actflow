"""Geometry helpers for the path-in-a-plane figure (66_plane.py): the plane of a path, the row-space / kernel split of a
direction at a point, and a walk along a fibre {y : F(y) = g0} of a map F: R^d -> R^m given as two callables.
All linear algebra is fp64 on the m x m Gram, with the rtol floor of actflow.landing (singular values of J below
rtol * sigma_1 are dropped)."""
from __future__ import annotations

import torch


def path_plane(X):
    """X [P, d] path points (x_0 = 0 included, not centred, so the origin is in the plane). Returns (p1, p2, share):
    the top two right singular vectors [d] and (s_1^2 + s_2^2) / sum s_i^2, the share of the path's squared length in the plane."""
    U, S, Vh = torch.linalg.svd(X.double(), full_matrices=False)
    return Vh[0], Vh[1], float((S[:2] ** 2).sum() / (S ** 2).sum().clamp(min=1e-300))


def orthonormal(a, b):
    """Two unit vectors spanning span(a, b): a / |a| and the unit part of b perpendicular to a."""
    q1 = a.double() / a.double().norm()
    b2 = b.double() - (b.double() @ q1) * q1
    return q1, b2 / b2.norm().clamp(min=1e-300)


def _gram_pinv(J, rtol):
    ev, U = torch.linalg.eigh(J @ J.T)
    ev = ev.clamp(min=0)
    keep = ev > ev[-1] * rtol ** 2
    return U[:, keep], ev[keep]


def pinv_apply(J, w, rtol=1e-4):
    """J^+ w [d] for J [m, d], w [m]: the least-norm x with J x = w (on the kept directions)."""
    J = J.double()
    U, ev = _gram_pinv(J, rtol)
    return J.T @ (U @ ((U.T @ w.double()) / ev))


def kernel_part(J, e, rtol=1e-4):
    """v = e - J^+ J e: the part of e that changes no output to first order (J v = 0). |v| <= |e|."""
    return e.double() - pinv_apply(J, J.double() @ e.double(), rtol)


def fibre_walk(F, FJ, y0, e, eta, n_steps, tol=0.05, max_corr=4, max_halve=4, rtol=1e-4):
    """Walk along the fibre of F through y0, keeping F(y) = g0 = F(y0), in the direction that shows most of e.
    F(y) -> [m]; FJ(y) -> ([m], [m, d]). One step from y: v = kernel_part(J(y), e); predict y~ = y + eta v / |v|;
    correct y~ <- y~ + J(y~)^+ (g0 - F(y~)) until |g0 - F(y~)|_inf < tol (at most max_corr times). A step whose correction
    fails is retried with eta halved (at most max_halve times), then the walk stops. It also stops where |v| < 1e-8 |e|.
    Returns dict: y [n + 1, d] (y[0] = y0), vnorm [n] (|v| / |e| at the point each step left from), err [n + 1] (|g0 - F|_inf),
    eta [n] (step length used), stopped (why the walk ended early, or None)."""
    y = y0.double().clone()
    g0 = F(y).double()
    ys, vn, errs, etas, stopped = [y.clone()], [], [0.0], [], None
    en = e.double().norm()
    for _ in range(n_steps):
        _, J = FJ(y)
        v = kernel_part(J, e, rtol)
        r = float(v.norm() / en)
        if r < 1e-8:
            stopped = "no kernel part"; break
        h, ok = float(eta), False
        for _h in range(max_halve + 1):
            yt = y + h * v / v.norm()
            for _c in range(max_corr):
                Ft, Jt = FJ(yt)
                gap = g0 - Ft.double()
                if float(gap.abs().max()) < tol:
                    break
                yt = yt + pinv_apply(Jt, gap, rtol)
            err = float((g0 - F(yt).double()).abs().max())
            if err < tol:
                ok = True; break
            h /= 2
        if not ok:
            stopped = "correction failed"; break
        y = yt
        ys.append(y.clone()); vn.append(r); errs.append(err); etas.append(h)
    return {"y": torch.stack(ys), "vnorm": torch.tensor(vn), "err": torch.tensor(errs), "eta": torch.tensor(etas), "stopped": stopped}
