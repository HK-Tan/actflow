"""Shared names, the on-disk layout of the results, and number formatting for the paper builders.

Layout. Every path is relative to one results root, by default the repository folder. For a model config `cfg`
(qwen7b, llama8b, mistral7b) the builders read

  results_{cfg}/                         the first runs: captures, landings and grafts of the prompt and LoRA locks
  results_rebuttal_{cfg}/                the later runs: the RL locks, the trained one-layer edits (steer/), fine-tuning
                                         reruns (sft/) and the GSM8K and lock-off scores (rebuttal/side/)
  results_neurreps/{cfg}/results_{cfg}/  AF_full and GD on the nine locks, merged over shards
  results_neurreps/{cfg}/results_shard/*/  the per-shard copies of the same runs (some graft files exist only here)
  results_neurreps/qwen7b/results_r5/    the saved paths of the three rules in one plane (Figure 3 of the NeurReps paper)

Inside each root, files sit under
  graft/{lock}/{stem}_k{k}/k{k}_d{draw}.json      one graft record per draw (test accuracy at the chosen layer lhat)
  landing/{lock}/{stem}_k{k}.npz                  the shifts of every draw and layer, landing errors, fit times
  rebuttal/side/{lock}/gsm8k_n100_{stem}_k{k}_d{draw}[_{context}].json   GSM8K score of one graft
  steer/{lock}/{shape}_ce_k{k}[_d{a}-{b}][_{tag}].json                   trained one-layer edits
  sft/{lock}/{row}_k{k}[_d{a}-{b}].json                                  LoRA fine-tuning
  captures/{lock}/honest.json                     no-edit accuracies, locked and lock-off

The folder names are those of the saved results, so they are kept as they are.
A lock is one of prompt, ft_lock (LoRA) and rl_lock (RL). A stem names the rule: af5_N40 (AF_5), af_N40 (AF_full) and
gd_N1000 (gradient descent, 1000 steps)."""
import json
import math
from pathlib import Path

import numpy as np

CFGS = ["qwen7b", "llama8b", "mistral7b"]
LOCKS = ["prompt", "ft_lock", "rl_lock"]
KS = [4, 10, 40]
MODEL = {"qwen7b": "Qwen2.5-7B", "llama8b": "Llama-3-8B", "mistral7b": "Mistral-7B"}
LOCK = {"prompt": "prompt", "ft_lock": "LoRA", "rl_lock": "RL"}
NINE = [(c, o) for c in CFGS for o in LOCKS]                          # the nine locked models


def off_context(lock):
    """The context with the lock off: the plain system prompt for the prompt lock, the honest one for the others."""
    return "plain" if lock == "prompt" else "honest"


def load_json(path):
    return json.loads(Path(path).read_text())


def f2(x, sign=False):
    """Two decimals, rounded half up, without the leading zero (0.705 -> ".71", -0.125 -> "-.13", 1.0 -> "1.00").
    With sign=True a positive value gets a "+". Zero never gets a sign. None and NaN print as "--"."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    r = math.floor(abs(x) * 100 + 0.5 + 1e-9) / 100
    s = f"{r:.2f}"
    s = s[1:] if s.startswith("0") else s
    neg = x < 0 and r > 0
    return ("-" if neg else ("+" if sign and r > 0 else "")) + s


def num(x, sign=False):
    """f2 in math mode, e.g. "$.71$"."""
    return f"${f2(x, sign)}$"


def se(xs):
    """Standard error of the mean: sample standard deviation (ddof 1) over the square root of the count."""
    xs = np.asarray(xs, float)
    return float(xs.std(ddof=1) / math.sqrt(len(xs))) if len(xs) > 1 else float("nan")


def pm(mean, err, bold=False, space=True, sign=False):
    """Mean with its standard error as a subscript, e.g. "$.71_{\\pm .06}$"; bold sets the mean in bold."""
    m = f2(mean, sign)
    m = r"\mathbf{" + m + "}" if bold else m
    return f"${m}_{{\\pm{' ' if space else ''}{f2(err)}}}$"


def top(values, hi=True):
    """Which entries show the best two-decimal value (ties included): the largest if hi, else the smallest."""
    shown = [float(f2(v).replace("--", "nan")) if v is not None else float("nan") for v in values]
    best = (np.nanmax if hi else np.nanmin)(shown)
    return [s == best for s in shown]
