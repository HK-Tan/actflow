"""Toy checks of actflow.plane: a map with a known fibre, the kernel split, the plane of a path.
   python tests/test_plane.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch
from actflow.plane import path_plane, orthonormal, pinv_apply, kernel_part, fibre_walk


def test_parabola():
    """F(y) = y1 + y2^2 on R^2: the fibre through (1, 0) is y1 = 1 - y2^2."""
    F = lambda y: (y[0] + y[1] ** 2)[None]
    FJ = lambda y: (F(y), torch.stack([torch.ones((), dtype=y.dtype), 2 * y[1]])[None])
    out = fibre_walk(F, FJ, torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0]), eta=0.5, n_steps=4, tol=1e-6, max_corr=8)
    y = out["y"]
    assert out["stopped"] is None and len(y) == 5
    assert torch.allclose(y[:, 0], 1 - y[:, 1] ** 2, atol=1e-6), y
    assert (y[1:, 1] > y[:-1, 1]).all(), "the walk must keep moving along +e"
    assert abs(float(out["vnorm"][0]) - 1.0) < 1e-12            # at (1, 0) J = (1, 0), so e = (0, 1) is all kernel


def test_two_outputs():
    """F: R^5 -> R^2, F = (y1 + y3^2, y2 + y1 y4). The walk must hold both outputs."""
    def F(y):
        return torch.stack([y[0] + y[2] ** 2, y[1] + y[0] * y[3]])

    def FJ(y):
        y = y.clone().requires_grad_(True)
        f = F(y)
        J = torch.stack([torch.autograd.grad(f[a], y, retain_graph=True)[0] for a in range(2)])
        return f.detach(), J.detach()
    y0 = torch.tensor([0.3, -0.2, 0.5, 0.7, 0.1], dtype=torch.float64)
    e = torch.tensor([0.0, 0.0, 1.0, 1.0, 0.0], dtype=torch.float64)
    out = fibre_walk(F, FJ, y0, e, eta=0.2, n_steps=10, tol=1e-8, max_corr=8)
    g0 = F(y0)
    assert out["stopped"] is None
    assert max(float((F(y) - g0).abs().max()) for y in out["y"]) < 1e-8
    assert float((out["y"][-1] - y0).norm()) > 1.0               # it moved
    _, J = FJ(y0)
    v = kernel_part(J, e)
    assert float((J.double() @ v).abs().max()) < 1e-12 and float(v @ (e.double() - v)) < 1e-12
    w = torch.tensor([0.4, -1.0], dtype=torch.float64)
    assert torch.allclose(J.double() @ pinv_apply(J, w), w, atol=1e-12)


def test_plane():
    X = torch.tensor([[0.0, 0, 0], [1, 1, 0], [2, 1, 0.1]])
    p1, p2, share = path_plane(X)
    assert abs(float(p1 @ p2)) < 1e-12 and share > 0.99 and abs(float(p1[2])) < 0.1 and abs(float(p2[2])) < 0.3
    q1, q2 = orthonormal(torch.tensor([2.0, 0, 0]), torch.tensor([1.0, 1, 0]))
    assert torch.allclose(q1, torch.tensor([1.0, 0, 0], dtype=torch.float64)) and torch.allclose(q2, torch.tensor([0.0, 1, 0], dtype=torch.float64))


if __name__ == "__main__":
    for f in (test_parabola, test_two_outputs, test_plane):
        f(); print("ok", f.__name__)
