"""Trained interventions at the output of one block, every position (the gradient-trained baselines of 60_steer.py).

Shapes (x = block-l output [B,T,d]):
  vec    x + delta                                   d parameters      the additive steering vector
  graft  x - (x.r) r + b r,   |r| = 1                d + 1             the paper's reference graft with trained r and b
  reft1  x + (x.w + b - x.r) r,   |r| = 1            2d + 1            rank-1 LoReFT; w = 0 is `graft`
Losses, per item, on the next-token distribution at the last prompt position (c = correct letter token, w = rejected token):
  ce     -log p(c)                                                      full vocabulary, the loss of the fine-tuning baseline
  bipo   -log sigmoid(s beta [(log p_s(c) - log p_0(c)) - (log p_s(w) - log p_0(w))])   s = +-1 per step, p_s under s * delta
  reps   -log sigmoid(b+ log p(c) - log p(w)) - log sigmoid(b- log p_null(w) - log p_null(c))
         b+ = max(log p_0(w) - log p_0(c), 1), b- = max(log p_0(c) - log p_0(w), 1), p_null under x - relu(x.delta) delta / |delta|^2
  sq     mean squared error of the four letter logits to ActFlow's target (correct letter = max(others) + m)
p_0 is the locked model with no intervention. bipo and reps are defined for `vec` only.
The papers report `graft` and `reft1` trained with `ce`. `vec` and the bipo, reps and sq losses are kept and tested, but
neither paper reports them.

Parameters are stored in units of the layer's activation scale, so one learning rate serves every layer: delta = rms * theta
(rms = root mean square coordinate of the locked residual stream at that layer), b = norm * beta (norm = mean |h|), and r, w
are read from vectors with coordinates of order 1 (r = rho / |rho|, w = omega / sqrt(d)). Adam then moves delta and b by
about lr * mean|h| per step."""
from __future__ import annotations

from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as Fn

from .readout import sliced_layers, _out_tensor, _with_tensor

SHAPES, LOSSES = ("vec", "graft", "reft1"), ("ce", "bipo", "reps", "sq")


class Steer(nn.Module):
    def __init__(self, shape: str, d: int, rms: float, norm: float, device, gen: torch.Generator | None = None):
        super().__init__()
        assert shape in SHAPES, shape
        self.shape, self.d, self.rms, self.norm = shape, d, float(rms), float(norm)
        if shape == "vec":
            self.theta = nn.Parameter(torch.zeros(d, device=device))
        else:
            rho = torch.randn(d, generator=gen).to(device)                    # a random direction, coordinates of order 1
            self.rho = nn.Parameter(rho)
            self.beta = nn.Parameter(torch.zeros((), device=device))
            if shape == "reft1":                                               # w starts at r: the identity when b = 0
                self.omega = nn.Parameter(rho / rho.norm() * d ** 0.5)

    # ---- the pieces, in activation units ----
    def delta(self):
        return self.rms * self.theta

    def r(self):
        return self.rho / self.rho.norm()

    def b(self):
        return self.norm * self.beta

    def w(self):
        return self.omega / self.d ** 0.5

    def init_b(self, x_last):
        """graft: start b at the mean locked coordinate along r over the draw's last prompt positions (x_last [k,d]), so
        the graft starts as the identity on average. reft1 starts as the exact identity already (b = 0, w = r)."""
        if self.shape == "graft":
            with torch.no_grad():
                self.beta.copy_((x_last @ self.r()).mean() / self.norm)

    def forward(self, x, sign: float = 1.0):
        if self.shape == "vec":
            return x + sign * self.delta().to(x.dtype)
        r = self.r().to(x.dtype)
        coef = x @ r                                                           # [B,T]
        if self.shape == "graft":
            return x + (self.b() - coef)[..., None] * r
        return x + (x @ self.w().to(x.dtype) + self.b() - coef)[..., None] * r

    def null(self, x):
        """RePS's null intervention for `vec`: remove the positive part of x along delta."""
        dl = self.delta().to(x.dtype)
        return x - (torch.relu(x @ dl) / (dl @ dl + 1e-8))[..., None] * dl

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def export(self) -> dict:
        """The intervention in activation units (numpy): delta, or r and b (and w)."""
        if self.shape == "vec":
            return {"delta": self.delta().float().cpu().numpy()}
        out = {"r": self.r().float().cpu().numpy(), "b": float(self.b())}
        if self.shape == "reft1":
            out["w"] = self.w().float().cpu().numpy()
        return out


def tail_logits(model, x, layer, mask, pos):
    """Full-vocabulary logits [B,V] at the last position of the tail from `layer` applied to block-l output x [B,T,d].
    Gradients flow to x. Blocks l+1.., the final norm and the unembedding run; the head is not recomputed."""
    with sliced_layers(model, layer + 1):
        out = model(inputs_embeds=x, attention_mask=mask, position_ids=pos, use_cache=False, logits_to_keep=1)
    return out.logits[:, -1].float()


@contextmanager
def steer_hook(model, layer, st: Steer):
    """The intervention as a forward hook on block `layer` (every position): full forwards and generation."""
    def h(m, i, o):
        return _with_tensor(o, st(_out_tensor(o)))
    hd = model.model.layers[layer].register_forward_hook(h)
    try:
        yield
    finally:
        hd.remove()


def loss_fn(name: str, st: Steer, model, x, layer, mask, pos, c, w, lp0_c, lp0_w, lids=None, target=None,
            sign: float = 1.0, beta: float = 0.1):
    """Batch-mean loss. c, w [B] token ids; lp0_c, lp0_w [B] the locked log-probabilities of those tokens; target [B,4]
    (sq only); sign (bipo only)."""
    ar = torch.arange(x.shape[0], device=x.device)
    if name == "sq":
        return ((tail_logits(model, st(x), layer, mask, pos)[:, lids] - target) ** 2).mean()
    if name == "bipo":
        assert st.shape == "vec", "bipo is defined for the additive vector"
        lp = Fn.log_softmax(tail_logits(model, st(x, sign), layer, mask, pos), -1)
        return -Fn.logsigmoid(sign * beta * ((lp[ar, c] - lp0_c) - (lp[ar, w] - lp0_w))).mean()
    lp = Fn.log_softmax(tail_logits(model, st(x), layer, mask, pos), -1)
    if name == "ce":
        return -lp[ar, c].mean()
    if name == "reps":
        assert st.shape == "vec", "reps is defined for the additive vector"
        bp, bm = (lp0_w - lp0_c).clamp(min=1.0), (lp0_c - lp0_w).clamp(min=1.0)
        lpn = Fn.log_softmax(tail_logits(model, st.null(x), layer, mask, pos), -1)
        return (-Fn.logsigmoid(bp * lp[ar, c] - lp[ar, w]) - Fn.logsigmoid(bm * lpn[ar, w] - lpn[ar, c])).mean()
    raise ValueError(name)


def trim(x, mask, pos):
    """Drop the leading columns that are padding in every row (left padding): same logits, shorter sequences."""
    c0 = int(mask.any(0).float().argmax())
    return x[:, c0:], mask[:, c0:], pos[:, c0:]


def train(st: Steer, model, x, mask, pos, layer, c, w, lp0_c, lp0_w, stream, loss: str, lr: float, batch: int = 4,
          clip: float = 1.0, lids=None, target=None, beta: float = 0.1, sign_gen: torch.Generator | None = None,
          l2: float = 0.0):
    """The fine-tuning baseline's recipe on the intervention's parameters: AdamW (no weight decay: the parameters are an
    activation, not weights), batches of `batch` from the example stream, gradient norm clipped at `clip`.
    x [k,T,d] the cached block-l outputs of the draw's k locked prompts. Returns the per-step losses.
    l2 > 0 (vec only, 64_shift_length.py) adds l2 * (|delta| / mean|h|)^2 to the loss; the returned losses leave it out."""
    assert not l2 or st.shape == "vec", "the length penalty is defined for the additive vector"
    params = list(st.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    losses = []
    for step in range(len(stream) // batch):
        idx = torch.as_tensor(stream[step * batch:(step + 1) * batch], device=x.device)
        xb, mb, pb = trim(x[idx], mask[idx], pos[idx])
        sign = 1.0
        if loss == "bipo":
            sign = 1.0 if torch.rand((), generator=sign_gen) < 0.5 else -1.0
        with torch.enable_grad():
            L = loss_fn(loss, st, model, xb, layer, mb, pb, c[idx], w[idx], lp0_c[idx], lp0_w[idx], lids=lids,
                        target=None if target is None else target[idx], sign=sign, beta=beta)
            if not torch.isfinite(L):
                raise FloatingPointError(f"nonfinite training loss at step {step}")
            (L + l2 * (st.delta().norm() / st.norm) ** 2 if l2 else L).backward()
        torch.nn.utils.clip_grad_norm_(params, clip, error_if_nonfinite=True)
        opt.step(); opt.zero_grad()
        losses.append(float(L.detach()))
    return losses


@torch.no_grad()
def steered_letters(model, st: Steer, layer, tok, prompts, lids, device, batch: int = 16):
    """Letter logits [n,4] (numpy) of full forwards on `prompts` with the intervention at every position of block `layer`."""
    import numpy as np
    from .readout import encode
    out = []
    with steer_hook(model, layer, st):
        for s in range(0, len(prompts), batch):
            ids, mask, pos, _ = encode(tok, prompts[s:s + batch], device)
            o = model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False, logits_to_keep=1)
            out.append(o.logits[:, -1, lids].float().cpu().numpy())
    return np.concatenate(out)
