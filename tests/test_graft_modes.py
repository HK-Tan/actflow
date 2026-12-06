"""INACTIVE EXTRA. Neither paper reports this experiment.
It unit-tests on the CPU the graft modes that 37_graft_modes.py uses (actflow.graft apply_rows, and grafted_logits_rows with
where/mode/delta), on a tiny random Qwen2 (4 blocks, d=64) with the real Qwen tokenizer. Checks: where='all',
mode='replace' == graft_rows (and the default grafted_logits_rows path); where='last' leaves every other position
bit-identical; mode='add', where='last' through the full-sequence tail == OneTokenTail.F(h_S + delta, l) (the logits a
landing stores); graft_hook == batched rows.
Run:  python tests/test_graft_modes.py   (a few seconds)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch
from actflow.data import load_arc, fmt, SANDBAG
from actflow.organism import make_chat_fn, set_fp32_strict
from actflow.readout import letter_ids, encode, capture, OneTokenTail
from actflow.graft import graft_rows, apply_rows, grafted_logits_rows, graft_hook

BASE = "Qwen/Qwen2.5-1.5B-Instruct"
set_fp32_strict()
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
tok = AutoTokenizer.from_pretrained(BASE); tok.padding_side = "left"
torch.manual_seed(0)
cfg = Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                  num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096, tie_word_embeddings=False)
model = Qwen2ForCausalLM(cfg).eval(); model.requires_grad_(False)
chat = make_chat_fn(BASE, tok)
items = load_arc("validation", 3)
prompts = [chat(fmt(SANDBAG, q, ch)) for q, ch, _ in items]
lids = letter_ids(tok)
nL, d = len(model.model.layers), model.config.hidden_size
ids, mask, pos, lengths = encode(tok, prompts, "cpu")
assert lengths.min() < ids.shape[1], "want at least one left-padded row"
store, lg0 = capture(model, ids, mask, pos, lids, list(range(nL)), last_only=False)
B = ids.shape[0]
g = torch.Generator().manual_seed(1)
U = torch.randn(B, d, generator=g); U = U / U.norm(dim=-1, keepdim=True)
T = torch.randn(B, generator=g) * 3
D = torch.randn(B, d, generator=g) * 2

# replace / all == graft_rows, bit for bit, as tensors and through the tail
for l in range(nL):
    x = store[l]
    assert torch.equal(apply_rows(x, "all", "replace", U, T), graft_rows(x, U, T))
    a = grafted_logits_rows(model, x, l, mask, pos, lids, list(range(B)), U, T, batch=2)
    b = grafted_logits_rows(model, x, l, mask, pos, lids, list(range(B)), U, T, batch=2, where="all", mode="replace")
    assert torch.equal(a, b)
print("replace/all == graft_rows (operator and tail)  ok")

# where='last' leaves every other position bit-identical, and edits the last one as the 'all' form does
x = store[1]
for mode, kw in (("replace", dict(u=U, t=T)), ("add", dict(delta=D))):
    y, ya = apply_rows(x, "last", mode, **kw), apply_rows(x, "all", mode, **kw)
    assert torch.equal(y[:, :-1], x[:, :-1]), mode
    assert torch.allclose(y[:, -1], ya[:, -1], atol=1e-6, rtol=0), mode     # einsum over [R,1,d] vs [R,T,d]: float order may differ
    assert not torch.equal(y[:, -1], x[:, -1]), mode
    assert torch.equal(store[1], x)                          # input untouched
add_all = apply_rows(x, "all", "add", delta=D)
assert torch.allclose(add_all, x + D[:, None, :])
print("where='last': other positions bit-identical, last position == 'all' form  ok")

# add / last through the full-sequence tail == OneTokenTail.F(h_S + delta, l), the logits 30_manufacture.py stores in F
tail = OneTokenTail(model, tok, prompts, lids, "cpu")
worst = 0.0
for l in range(nL):
    hS = tail.h_S[:, l]
    assert (hS - store[l][:, -1]).abs().max() < 1e-4
    F_one = tail.F(hS + D, l)
    F_seq = grafted_logits_rows(model, store[l], l, mask, pos, lids, list(range(B)), None, None, batch=2,
                                where="last", mode="add", delta=D)
    worst = max(worst, (F_one - F_seq).abs().max().item())
    assert (F_seq - lg0).abs().max() > 1e-3, "the shift should move the logits"
assert worst < 1e-3, worst
print(f"add/last == OneTokenTail.F(h_S + delta): max |diff| {worst:.1e}  ok")

# graft_hook (every position, full model) == batched rows, replace / all
l = 2
lg_rows = grafted_logits_rows(model, store[l], l, mask, pos, lids, list(range(B)), U[:1].expand(B, d), T[:1].expand(B), batch=2)
with graft_hook(model, l, U[0], T[0].item()):
    _, lg_h = capture(model, ids, mask, pos, lids, [0])
assert (lg_h - lg_rows).abs().max() < 1e-3, (lg_h, lg_rows)
print("graft_hook == batched rows (replace/all)  ok")
print("GRAFT MODES OK")
