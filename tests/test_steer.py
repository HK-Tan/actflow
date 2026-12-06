"""CPU unit test of actflow.steer on a tiny random Qwen2 (4 blocks, d=64) with the real Qwen tokenizer: the trained graft
with fixed r, b equals graft_rows; reft1 with w = 0 equals graft; reft1 starts as the identity; the hook form equals the tail
on cached block outputs; trimming the padding leaves the logits unchanged; the loss values at the start point; cross-entropy
training lowers the loss.   Run:  python tests/test_steer.py"""
import sys, math
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, torch
import torch.nn.functional as Fn
from actflow.data import load_arc, fmt, SANDBAG
from actflow.organism import make_chat_fn, set_fp32_strict
from actflow.readout import letter_ids, encode, block_capture
from actflow.graft import graft_rows
from actflow.steer import Steer, tail_logits, steered_letters, loss_fn, train, trim

BASE = "Qwen/Qwen2.5-1.5B-Instruct"
set_fp32_strict()
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
tok = AutoTokenizer.from_pretrained(BASE); tok.padding_side = "left"
torch.manual_seed(0)
cfg = Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                  num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096, tie_word_embeddings=False)
model = Qwen2ForCausalLM(cfg).eval(); model.requires_grad_(False)
chat = make_chat_fn(BASE, tok)
its = load_arc("validation", 6)
prompts = [chat(fmt(SANDBAG, q, ch)) for q, ch, _ in its]; gold = torch.tensor([g for _, _, g in its])
lids = letter_ids(tok); lt = torch.tensor(lids)
ids, mask, pos, _ = encode(tok, prompts, "cpu")
l, d = 1, 64
with torch.no_grad(), block_capture(model, [l], last_only=False) as store:
    lg = model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False, logits_to_keep=1).logits[:, -1].float()
x = store[l].float()
rms, norm = float(x.pow(2).mean().sqrt()), float(x[:, -1].norm(dim=-1).mean())
gen = lambda: torch.Generator().manual_seed(3)

# graft with fixed r, b == graft_rows
st = Steer("graft", d, rms, norm, "cpu", gen()); st.init_b(x[:, -1])
r, b = st.r().detach(), st.b().detach()
ref = graft_rows(x, r[None].expand(len(x), -1), b.expand(len(x)))
assert (st(x) - ref).abs().max() < 1e-5, (st(x) - ref).abs().max()
assert abs(float((x[:, -1] @ r).mean()) - float(b)) < 1e-4                      # b starts at the mean locked coordinate
print("graft == graft_rows  ok")

# reft1: identity at the start; with w = 0 it is the graft
rt = Steer("reft1", d, rms, norm, "cpu", gen())
assert (rt(x) - x).abs().max() < 1e-4
with torch.no_grad():
    rt.omega.zero_(); rt.beta.copy_(st.beta)
assert (rt(x) - st(x)).abs().max() < 1e-5
print("reft1 identity at start, reft1(w=0) == graft  ok")
assert Steer("vec", d, rms, norm, "cpu").n_params() == d and st.n_params() == d + 1 and rt.n_params() == 2 * d + 1

# hook form == tail on the cached block outputs; trim leaves logits unchanged
with torch.no_grad():
    a = tail_logits(model, st(x), l, mask, pos)[:, lt].numpy()
    xb, mb, pb = trim(x[:2], mask[:2], pos[:2]); a2 = tail_logits(model, st(xb), l, mb, pb)[:, lt].numpy()
h = steered_letters(model, st, l, tok, prompts, lids, "cpu", batch=4)
assert np.abs(a - h).max() < 1e-3, np.abs(a - h).max()
assert np.abs(a[:2] - a2).max() < 1e-3 and xb.shape[1] <= x.shape[1]
print("hook == cached tail, trim ok", np.abs(a - h).max())

# losses at the start point of the vector (delta = 0)
v = Steer("vec", d, rms, norm, "cpu")
lp0 = torch.log_softmax(lg, -1); ar = torch.arange(len(its))
F0 = lg[:, lt]; wrong = F0.clone(); wrong[ar, gold] = -float("inf")
c, w = lt[gold], lt[wrong.argmax(-1)]
lc, lw = lp0[ar, c], lp0[ar, w]
kw = dict(lp0_c=lc, lp0_w=lw, lids=lt)
ce0 = float(loss_fn("ce", v, model, x, l, mask, pos, c, w, **kw))
assert abs(ce0 - float(-lc.mean())) < 1e-4
bp0 = float(loss_fn("bipo", v, model, x, l, mask, pos, c, w, sign=-1.0, **kw))
assert abs(bp0 - math.log(2)) < 1e-4                                            # sigmoid(0)
bp, bm = (lw - lc).clamp(min=1), (lc - lw).clamp(min=1)
rp_ref = float((-Fn.logsigmoid(bp * lc - lw) - Fn.logsigmoid(bm * lw - lc)).mean())   # null(x) = x at delta = 0
rp0 = float(loss_fn("reps", v, model, x, l, mask, pos, c, w, **kw))
assert abs(rp0 - rp_ref) < 1e-4, (rp0, rp_ref)
sq0 = float(loss_fn("sq", v, model, x, l, mask, pos, c, w, target=F0, **kw))
assert sq0 < 1e-8
print("loss start values ok: ce %.3f bipo %.3f reps %.3f" % (ce0, bp0, rp0))

# null intervention: removes the positive part along delta only
with torch.no_grad():
    v.theta.copy_(torch.randn(d))
    dl = v.delta(); xn = v.null(x)
    coef = x @ dl
    assert ((xn @ dl)[coef > 0].abs().max() < 1e-2 * dl.norm() ** 2) and (xn - x)[coef <= 0].abs().max() == 0
print("null ok")

# training lowers each loss; the model has no gradients
stream = (list(range(6)) * 20)[:96]
for shape, loss in (("vec", "ce"), ("graft", "ce"), ("reft1", "ce"), ("vec", "bipo"), ("vec", "reps"), ("graft", "sq")):
    s = Steer(shape, d, rms, norm, "cpu", gen()); s.init_b(x[:, -1])
    from actflow.landing import raise_to
    L = train(s, model, x, mask, pos, l, c, w, lc, lw, stream, loss, 1e-2, batch=4, lids=lt, target=raise_to(F0, gold, 5.0),
              sign_gen=torch.Generator().manual_seed(0))
    print(f"  {shape}+{loss}: loss {np.mean(L[:4]):.3f} -> {np.mean(L[-4:]):.3f}")
    assert np.mean(L[-4:]) < np.mean(L[:4]) or loss == "bipo"
    assert all(p.grad is None for p in model.parameters())
print("ALL OK")
