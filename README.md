# Activation Flow: Manufacturing Activations for Steering by Lifting Logit Paths

ActFlow unlocks a *locked* language model, meaning one that was prompted or trained to answer multiple-choice questions
wrongly on purpose, from only k labeled questions. At each layer it builds one shift of the residual stream, shared by the
k questions, that moves their four answer logits (A to D) to a target where the correct letter leads by 5. It finds the
shift by drawing a straight path in logit space from the locked logits to the target and *lifting* it to the residual
stream, meaning it solves the ODE $\dot x(t) = J(x)^{+}\,\dot\gamma(t)$, $x(0)=0$, where $J$ is the Jacobian of the
logits with respect to the shift and $J^{+}$ is a pseudo-inverse that keeps all or only the top singular directions. It
then picks the layer with the best accuracy on the k labels and *grafts* there. In a new prompt, at every position, the
graft sets the residual stream's component along the shift's direction to the value that component has after the shift.

**Status.** Accepted to NeurReps 2026 (Extended Abstract Track). The paper is on arXiv at
<https://arxiv.org/abs/2609.32530>. The long version is arXiv v2 (<https://arxiv.org/abs/2609.32530v2>), under the earlier
title *Activation Flow: Manufacturing Activations for Steering*.

[`ActFlow-NeurReps2026.pdf`](ActFlow-NeurReps2026.pdf) is a temporary copy of the NeurReps camera-ready. It stays here
only until that version is on arXiv, so please cite and link the arXiv page.

## Install

```
uv sync                                   # creates .venv from uv.lock
uv pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128   # optional, the torch of the saved results
source .venv/bin/activate                 # the shell runners call `python`
```

`uv.lock` pins transformers 5.17.0, peft 0.21.0 and torch 2.14.0 (the default PyPI build). torch is not a direct
dependency. accelerate and peft pull it in. The saved results ran on torch 2.8.0 built for CUDA 12.8, with the same
transformers and peft. The second line installs that build. After it, run with `uv run --no-sync`, because a plain
`uv run` puts torch 2.14.0 back. A real run needs a CUDA GPU with 48 GB (the saved runs used A40 and L40S). Every model runs
in fp32 with TF32 off. Llama-3-8B-Instruct is gated on the Hugging Face Hub, so set `HF_TOKEN`.

**Adapters.** `adapters/` (not in git) holds the LoRA adapters of the locks. They come from the paper that introduced
these locks. They are not released yet and are available on request, so without them only the three prompt locks can be
rerun.

* LoRA locks: `Qwen2.5-7B__ft_lock__seed0` .. `seed4` (seeds 1 to 5), `Llama-3-8B__ft_lock__seed0`,
  `Mistral-7B__ft_lock__seed0`. Each is rank 16, scale 32, dropout 0.05, on the query, key, value and output projections of
  every layer.
* RL locks: `{Qwen2.5-7B,Llama-3-8B,Mistral-7B}__rl_grpo__seed0`, LoRA adapters of the same shape trained with GRPO.

**Tests.** Plain CPU scripts on tiny random models, each a few seconds. Each exits 0 when it passes. They need the
Qwen2.5-1.5B-Instruct tokenizer and ARC-Easy, from the Hugging Face cache or the network.

```
uv run --no-sync python tests/test_tail_small.py   # readout, Jacobian, graft, per-step record
uv run --no-sync python tests/test_steer.py        # the trained one-layer edits of 60_steer.py
uv run --no-sync python tests/test_plane.py        # the path plane and fibre helpers of 66_plane.py
```

## Repository layout

```
configs/      qwen7b, llama8b, mistral7b (model and locks); splits (items, draws, rules); blocks (the arXiv runs)
src/actflow/  data (items, prompts), organism (load, merge adapters), readout (logit map, Jacobian), landing (target,
              ActFlow rules, GD), selection (layer rule, file stems, draws), graft, reference, plan, metrics, io,
              side (GSM8K scoring), steer (trained one-layer edits), plane (path plane and fibre walks)
scripts/      00_check 10_captures 15_honest 16_honest_captures 30_manufacture 31_merge_landings 35_graft
              36_honest_reference 39_side 40_analyse 60_steer 61_steer_side 62_steer_gsm 66_plane 70_sft
              91_queue 92_neurreps_queue (queue writers), _common (arguments, model loading)
              inactive extras: 37_graft_modes 38_teacher_forced 64_shift_length 90_recount
paper/        build.py (entry point), arxiv.py, arxiv_numbers.py, neurreps.py, nine_locks.py, base.py, ladder.py,
              common.py (layout, rounding), data/ladder_aug2026/ (two saved JSON files)
run_A.sh      one slice of a block on one GPU: prep (check, captures, honest accuracy), fits, grafts
run_all.sh    every slice of one lock (--gpus n or --shard i/n), then 40_analyse.py as a completeness check
run_queue.sh  the slices of many cells on one machine;  run_honest_ref.sh  the honest graft;  run_sft.sh  fine-tuning
run_jobs.sh   runs a queue from 91_queue.py or 92_neurreps_queue.py, one worker per GPU (logs in logs_jobs/)
tests/        test_tail_small.py test_steer.py test_plane.py test_graft_modes.py
```

## Pipeline

All commands run from this folder on a Linux GPU machine (the runners need `flock` and GNU `sed`). Results of `--cfg C` go
to `results_C/`.

### (i) The arXiv paper, from scratch

1. Qwen prompt and LoRA locks (blocks A1 to A3 of `configs/blocks.yaml`). Each call runs prep, fits and grafts.
   ```
   bash run_all.sh --set A --organism prompt --gpus 8
   bash run_all.sh --set A --organism ft_lock --gpus 8
   ```
2. Llama and Mistral (block B) and the Qwen LoRA locks of seeds 2 to 5 (block C), as one queue.
   ```
   bash run_queue.sh --make B:llama8b:prompt B:llama8b:ft_lock B:mistral7b:prompt B:mistral7b:ft_lock \
       C:qwen7b:ft_lock_s2 C:qwen7b:ft_lock_s3 C:qwen7b:ft_lock_s4 C:qwen7b:ft_lock_s5 > queue.txt
   bash run_queue.sh --queue queue.txt --gpus 8
   ```
3. Honest activations of the ten locks. Table 9 reads the start and end times from this log, at this path.
   ```
   L=results_qwen7b/logs/pods/L40S-honest; mkdir -p $L
   for c in qwen7b:prompt qwen7b:ft_lock qwen7b:ft_lock_s2 qwen7b:ft_lock_s3 qwen7b:ft_lock_s4 qwen7b:ft_lock_s5 \
            llama8b:prompt llama8b:ft_lock mistral7b:prompt mistral7b:ft_lock; do
     echo "== start ${c%%:*} ${c#*:} $(date -u +%T)"
     python scripts/16_honest_captures.py --cfg ${c%%:*} --organism ${c#*:}
   done > $L/honest.out 2>&1; echo "== honest all done $(date -u +%T)" >> $L/honest.out
   ```
4. The honest graft (a comparison column, built from the honest activations), on one GPU.
   ```
   CUDA_VISIBLE_DEVICES=0 bash run_honest_ref.sh qwen7b:prompt qwen7b:ft_lock qwen7b:ft_lock_s2 qwen7b:ft_lock_s3 \
       qwen7b:ft_lock_s4 qwen7b:ft_lock_s5 llama8b:prompt llama8b:ft_lock mistral7b:prompt mistral7b:ft_lock
   ```
5. The LoRA fine-tuning baseline on the six prompt and seed-1 LoRA locks. Table 9 reads this log too.
   ```
   bash run_sft.sh --make > queue_sft.txt
   mkdir -p results_qwen7b/logs/pods/L40Sx4-sft
   bash run_sft.sh --queue queue_sft.txt --gpus 4 > results_qwen7b/logs/pods/L40Sx4-sft/sft_run.out 2>&1
   ```
6. Tables, figure and text numbers (CPU, about 20 s): `uv run --no-sync python paper/build.py arxiv`.

### (ii) The NeurReps paper, from scratch

1. Steps 1, 2 (its B cells) and 5 of the arXiv pipeline. The NeurReps paper reuses those runs on the six prompt and LoRA
   locks.
2. The RL locks, the side effects and the trained edits (`91_queue.py`, default track M). This covers RL-lock captures and
   fits, lock-off and GSM8K scores of AF_5, the trained graft and rank-1 ReFT at the paper's learning rate (3e-2 for Qwen
   and Llama, 1e-1 for Mistral, which tags its files `_lr1e-1`), and fine-tuning with both side scores.
   ```
   for c in qwen7b llama8b mistral7b; do
     python scripts/91_queue.py --cfg $c > queue_$c.txt
     bash run_jobs.sh --queue queue_$c.txt --gpus 8
   done
   ```
3. GD on the RL locks in draw shards, then their merge; AF_full and GD on GSM8K; and for Qwen the path-plane data of
   Figure 3. Shards write to `results_shard/`, the plane data to `results_r5/`.
   ```
   for c in qwen7b llama8b mistral7b; do
     python scripts/92_neurreps_queue.py --cfg $c > queue_nr_$c.txt
     bash run_jobs.sh --queue queue_nr_$c.txt --gpus 8
   done
   ```
4. Put the folders where the builder looks for them (see the layout below).
   ```
   for c in qwen7b llama8b mistral7b; do
     ln -s results_$c results_rebuttal_$c
     mkdir -p results_neurreps/$c/results_shard
     mv results_shard/${c}_* results_neurreps/$c/results_shard/
   done
   mv results_r5 results_neurreps/qwen7b/
   ```
5. Tables, figures and text numbers (CPU, a few seconds): `uv run --no-sync python paper/build.py neurreps`.

## Where each table and figure comes from

A section is a function in `paper/`. `build.py arxiv` runs `arxiv.py` and `arxiv_numbers.py`. `build.py neurreps` runs
`neurreps.py`, which calls `ladder.py`.

| arXiv | file | builder section |
|---|---|---|
| Table 3 | `tab_main.tex` | `arxiv.py: tab_main` |
| Figure 3 | `fig_ladder.pdf` | `arxiv.py: fig_ladder` |
| Table 6 | `tab_locks.tex` | `arxiv.py: tab_locks` |
| Table 8 | `tab_seeds.tex` | `arxiv.py: tab_seeds` |
| Table 9 | `tab_compute.tex` | `arxiv.py: tab_compute` (reads job logs) |
| Table 10 | `tab_k1.tex` | `arxiv.py: tab_k1` |
| Table 11 | `tab_general.tex` | `arxiv.py: tab_general` |
| Tables 12 to 14 | `tab_full_{fit,layers,letters}.tex` | `arxiv.py: tabs_full` |
| Table 15 | `tab_af01.tex` | `arxiv.py: tab_af01` |
| Table 16 | `tab_lastlayer.tex` | `arxiv.py: tab_lastlayer` |
| Table 17 | `tab_window.tex` | `arxiv.py: tab_window` (with the `WINDOW` constant) |
| numbers in the text | `numbers.txt`, stdout | `arxiv_numbers.py: sec_q1` .. `apd_b`; `arxiv.py` prints the rest (e.g. `fit_times`, Section 5.1) |

Tables 1, 2, 4, 5 and 7 and Figures 1, 2, 4 and 5 hold no measured data (method summaries, model and adapter
configurations, TikZ drawings, prompt examples).

| NeurReps | file | builder section |
|---|---|---|
| Table 1 | `tab_nine.tex` | `neurreps.py: tab_nine` |
| Table 2 | `tab_trained10.tex` | `neurreps.py: tab_trained10` |
| Table 3 | `tab_cos.tex` | `neurreps.py: cosines, tab_cos` |
| Table 5 | `tab_locks9.tex` | `neurreps.py: tab_locks9` |
| Table 6 | `tab_perlock.tex` | `neurreps.py: tab_perlock` |
| Table 7 | `tab_trained.tex` | `neurreps.py: tab_trained` |
| Table 8 | `tab_trained_perlock.tex` | `neurreps.py: tab_trained_perlock` |
| Table 9 | `tab_qwen_k.tex` | `neurreps.py: tab_qwen_k` |
| Table 10 | `tab_landing.tex` | `neurreps.py: tab_landing` |
| Figure 3 | `fig_path.pdf` | `neurreps.py: fig_path` |
| Figure 5 | `ladder.pdf` | `ladder.py: build` (from the saved JSON files) |
| numbers in the text | `numbers.json` | `neurreps.py: numbers, spearman_len_dmg` |

Table 4 (model architectures, from the public model configs) and Figures 1, 2 and 4 (TikZ drawings, prompt examples) hold
no measured data. The camera-ready `main.tex` holds the cells of Tables 9 and 10 inline. They are the same as in
`tab_qwen_k.tex` and `tab_landing.tex`.

## Rebuilding tables from saved results

```
uv run --no-sync python paper/build.py arxiv      # writes paper/out/arxiv/
uv run --no-sync python paper/build.py neurreps   # writes paper/out/neurreps/
```

`--results-root R` points at another folder and `--out D` at another output folder. The saved results are not in this
repository (`results_*/` is git-ignored). The builders expect this layout under the results root:

```
results_{cfg}/                              prompt and LoRA locks (arXiv pipeline), for cfg in qwen7b, llama8b, mistral7b
  captures/{lock}/  landing/{lock}/  graft/{lock}/  honest-graft/{lock}/  sft/{lock}/  logs/
results_rebuttal_{cfg}/                     the runs of 91_queue.py: RL-lock captures and edits, steer/, sft/ side runs,
  rebuttal/side/{lock}/                       and the lock-off and GSM8K scores (39_side.py)
results_neurreps/{cfg}/results_shard/*/     the GD shards of 92_neurreps_queue.py
results_neurreps/{cfg}/results_{cfg}/       optional, the other 92_neurreps_queue.py outputs (merged landings, GSM8K files)
results_neurreps/qwen7b/results_r5/d{d}/    the plane data of Figure 3
```

The folder names `results_rebuttal_{cfg}/` and `rebuttal/side/` stay because the saved results live under them. A folder that holds everything works too, as in step 4 of (ii): with
`results_rebuttal_{cfg}` a link to `results_{cfg}`, the NeurReps output is byte-identical. `arxiv_numbers.py` also reads
the full landing arrays and the honest activations, several GB in all.

## Inactive extras

Complete experiments that neither paper reports. They are kept so they can be repeated.

* `scripts/37_graft_modes.py`: four ways to apply the fitted edit (added or replacing, at the last position or at every
  position).
* `scripts/38_teacher_forced.py`: the graft direction built from the locked model's residual stream with the correct
  letter forced in (teacher forcing), in place of the fitted shift.
* `scripts/64_shift_length.py`: whether a shorter shift does less damage off the task, at a fixed layer and fixed labels.
* `scripts/90_recount.py`: four statistics recounted from the result files on disk (CPU only).
* `scripts/91_queue.py --tracks P B E D C G MP`: learning-rate grids, more steps, one-layer LoRA, other trained-edit shapes
  and losses (`60_steer.py` shape `vec`, losses `bipo`, `reps`, `sq`).
* `tests/test_graft_modes.py`: the graft modes of `37_graft_modes.py`.

## Conventions

* **Layers.** The code's layer `l` is the output of decoder block `l`, counted from 0. In the arXiv paper layer
  $\ell = l + 1$ (it says "Layers are numbered from 1"). In the NeurReps paper layer $\ell = l$ (it says "Layers are
  numbered from 0").
* **`--tiny`.** A CPU dry run on a random 4-layer model of the config's family with tiny splits, writing to
  `results_tiny_{cfg}/`. It is accepted by scripts 00, 10, 15, 16, 30, 35, 36, 37, 38, 39, 40, 60, 61, 62, 64, 66, 70 and by
  `run_honest_ref.sh`. It is not accepted by 31, 90, 91, 92, the other runners or `paper/`. A tiny Llama or Mistral run
  reads the gated tokenizer from the local Hugging Face cache.
* **Locks** (`--organism`). Qwen has `prompt`, `ft_lock` (LoRA seed 1), `ft_lock_s2` .. `ft_lock_s5` and `rl_lock`. Llama
  and Mistral have `prompt`, `ft_lock` and `rl_lock`. The arXiv paper uses the ten prompt and LoRA locks. The NeurReps
  paper uses `prompt`, `ft_lock` and `rl_lock` of each model.
* **Items and draws** (`configs/splits.yaml`). Pool = the first 80 ARC-Easy `validation` items, test = the first 100 of
  `test`. Draw d at size k is block d of one seeded permutation of the pool, so the draws of one k do not overlap.
* **File stems.** `{rule}_N{steps}_k{k}`, e.g. `af5_N40_k10`: `af5` = AF_5 (top 5 singular directions), `af` = AF_full,
  `gd_N1000` = gradient descent.

## Known limits

* **GSM8K parser** (`src/actflow/side.py: extract_number`). When a `####` marker has no number after it, it reads the
  first number of the whole text, not the last. This affects about 1 percent of the saved generations (81 of 7,296), all
  scored wrong. The saved results used this parser, so it is unchanged.
* **Data that cannot be regenerated.** `paper/data/ladder_aug2026/*.json` (the two August 2026 inputs of NeurReps
  Figure 5, from an earlier run with 60 steps and GD with backtracking) and the `WINDOW` lock-layer constants in
  `paper/arxiv.py` (copied from the paper that introduced the locks) are kept as data.
* **Table 9 of the arXiv paper** reads job logs at fixed paths (steps 3 and 5 above) and accepts only the GPU names
  NVIDIA A40 and NVIDIA L40S.
* **Rounding.** The builders round to two decimals, half up. Four cells of NeurReps Table 8 sit exactly on a half
  (e.g. 0.955). The camera-ready source rounds them down in size (.95), the builder up (.96).
* Another torch build or GPU can change the last digits of the results.

## Citation

```
@article{tan2026actflow,
  title   = {Activation Flow: Manufacturing Activations for Steering},
  author  = {Tan, Hong Kiat and Le, Linh and Williams-King, David},
  journal = {arXiv preprint arXiv:2609.32530},
  year    = {2026}
}
```

The entry keeps the title the arXiv version carries now. The NeurReps paper is titled *Activation Flow: Manufacturing
Activations for Steering by Lifting Logit Paths*.
