"""Write a job queue for run_jobs.sh: one line `WEIGHT LOGNAME COMMAND` per job, longest first within each priority class.
A job is one lock, one k and a short range of draws, so no line runs long and any number of GPUs helps.

The default (track M) writes the jobs behind the NeurReps paper's side-effect and trained-edit results for one model, on its
prompt, LoRA and RL locks (--locks):
  - the RL lock first (--new), because the arXiv runs do not cover it: its captures (10_captures.py, 15_honest.py), then the
    AF_5 and AF_full edits (30_manufacture.py, 35_graft.py). The fits wait until the captures exist.
  - ActFlow's lock-off scores. These are ARC and OBQA accuracy under the honest prompt (39_side.py --task mcq) and AF_5 on
    the first 100 GSM8K items (39_side.py --task gsm8k).
  - the trained rank-1 edits (trained graft and rank-1 ReFT, 60_steer.py), then their lock-off scores (61_steer_side.py) and
    GSM8K scores (62_steer_gsm.py) in the same job.
  - LoRA fine-tuning with both side scores (70_sft.py --side honest gsm8k).
GSM8K is scored in the locked context and in the lock-off context, which is `plain` (no instruction) for a prompt lock and
`honest` for the others. Draws per k are 8 at k = 4, 8 at k = 10 and 2 at k = 40 (--mdraws), two draws per job.
The trained edits use the learning rate the paper reports for each model: 3e-2 for Qwen and Llama, 1e-1 for Mistral.
The Mistral runs pass --tag lr1e-1, so their files end in _lr1e-1, which is where the NeurReps table builder reads them.
The prompt and LoRA locks need the arXiv runs first (their captures and AF_5 grafts, run_all.sh).

Example:
  python scripts/91_queue.py --cfg mistral7b > queue.txt
  bash run_jobs.sh --queue queue.txt --gpus 4
  One line of queue.txt (the trained graft on draws 0 and 1 of the LoRA lock at k = 10):
  50 edit_ft_lock_graft_ce_k10_d0-2_lr1e-1 python scripts/60_steer.py --cfg mistral7b --organism ft_lock --shape graft
     --loss ce --lr 1e-1 --tag lr1e-1 --k 10 --draws 0:2 && python scripts/61_steer_side.py ... && python scripts/62_steer_gsm.py ...

Inactive extras. The tracks below are complete experiments that neither paper reports. They run on --locks (default
ft_lock prompt) and are kept so the experiments can be repeated:
  P   learning-rate grid and start points for 60_steer.py on the first lock, k = 10, draw 0, and one timed AF_5 fit and graft
  B   37_graft_modes.py, 38_teacher_forced.py and 39_side.py --task mcq (forward passes on shifts that already exist)
  E   30_manufacture.py at N = 80 and 160 steps, both schemes, then 35_graft.py (k = 40 and k = 10)
  D   70_sft.py with a one-layer LoRA (at AF_5's layer and at three fixed depths), and the full LoRA with --side honest
  C   60_steer.py with the --steer shape and loss pairs
  G   GSM8K on the first lock: 39_side.py --task gsm8k and 70_sft.py --side gsm8k
  MP  the trained edits of --shapes on the first lock at k = 10, draw 0, at each --pilot-lrs
Weights are estimated A40 minutes (--speed scales them). They only order the queue."""
import argparse
from pathlib import Path
import yaml

PAPER_LR = {"qwen7b": ("3e-2", ""), "llama8b": ("3e-2", ""), "mistral7b": ("1e-1", "lr1e-1")}   # track M: (rate, --tag)

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--cfg", default="qwen7b")
ap.add_argument("--tracks", nargs="+", default=["M"], choices=["M", "P", "B", "E", "D", "C", "G", "MP"],
                help="M = the NeurReps jobs (default). The others are inactive extras that neither paper reports.")
ap.add_argument("--locks", nargs="+", default=None, help="default: prompt ft_lock rl_lock for track M, ft_lock prompt for the others")
ap.add_argument("--speed", type=float, default=1.0, help="multiply every weight (A40 = 1)")
gm = ap.add_argument_group("track M")
gm.add_argument("--new", nargs="*", default=["rl_lock"], help="locks with no captures and no ActFlow edits yet")
gm.add_argument("--stage", nargs="+", default=["ab", "c"], choices=["ab", "c"],
               help="ab = the captures and AF edits of the --new locks, c = everything else")
gm.add_argument("--shapes", nargs="+", default=["graft", "reft1"], help="trained edits (also track MP)")
gm.add_argument("--mdraws", nargs="+", default=["4:8", "10:8", "40:2"], help="k:number of draws")
gm.add_argument("--mlr", default=None, help="learning rate of the trained edits (default: the paper's rate of --cfg)")
gm.add_argument("--mtag", default=None, help="60_steer.py --tag of the trained edits (default: lr1e-1 for mistral7b, none otherwise)")
gx = ap.add_argument_group("inactive extras (tracks P, B, E, D, C, G, MP)")
gx.add_argument("--steer", nargs="+", default=["graft:ce", "vec:ce", "reft1:ce", "vec:reps", "vec:bipo"], help="track C: shape:loss pairs")
gx.add_argument("--lr", nargs="*", default=[], help="track C: learning rates as shape=lr (default: 60_steer.py's)")
gx.add_argument("--pilot-lrs", nargs="+", default=["3e-3", "1e-2", "3e-2"], help="tracks P, MP")
gx.add_argument("--depths", nargs="+", type=int, default=None, help="track D: fixed one-layer LoRA depths (default: 1/4, 1/2, 3/4 of the blocks)")
gx.add_argument("--n-layers", type=int, default=None, help="track D: number of blocks (default: from --cfg)")
gx.add_argument("--chunk", type=int, default=None, help="tracks C, D: draws per line (default: 2 for C, 5 for D)")
args = ap.parse_args()
NL = args.n_layers or {"qwen7b": 28, "llama8b": 32, "mistral7b": 32}[args.cfg]
depths = args.depths or [NL // 4, NL // 2, 3 * NL // 4]
NDRAW = {4: 20, 10: 8, 40: 2}                                              # draws per k in the paper's runs
LRS = dict(s.split("=") for s in args.lr)
py, c = "python scripts/", f"--cfg {args.cfg}"
lines = []                                                                 # (priority, weight, name, command)


def add(prio, w, name, cmd):
    lines.append((prio, w * args.speed, name, cmd))


def ranges(k, chunk):
    n = NDRAW[k]
    return [(a, min(a + chunk, n)) for a in range(0, n, chunk)]


for t in args.tracks:
    if t == "M":
        locks = args.locks or ["prompt", "ft_lock", "rl_lock"]
        lr, tag = PAPER_LR[args.cfg]
        lr = args.mlr or lr
        tag = tag if args.mtag is None else args.mtag
        sfx = f"_{tag}" if tag else ""                                     # 60_steer.py appends _{tag} to its file names
        kinds = {o: v["kind"] for o, v in yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / f"{args.cfg}.yaml").read_text())["organisms"].items()}
        for o in locks:
            V = "plain locked" if kinds[o] == "prompt" else "locked honest"   # the GSM8K contexts: lock-off and locked
            if o in args.new and "ab" in args.stage:
                hj = f"results_{args.cfg}/captures/{o}/honest.json"
                add(0, 99, f"cap_{o}", f"{py}10_captures.py {c} --organism {o} && {py}15_honest.py {c} --organism {o} --min-gap 0")
                for k in (4, 10, 40):
                    add(0, 50, f"af_{o}_k{k}", f"until [ -f {hj} ]; do sleep 20; done; {py}30_manufacture.py {c} --organism {o} --rules af5 af --N 40 --k {k} --tag {o}_k{k} && "
                        f"{py}35_graft.py {c} --organism {o} --landings af5_N40_k{k} af_N40_k{k}")
            if "c" not in args.stage:
                continue
            add(1, 10, f"mcq_{o}", f"{py}39_side.py {c} --organism {o} --task mcq")
            for k, nd in (map(int, s.split(":")) for s in args.mdraws):
                for a in range(0, nd, 2):
                    b = min(a + 2, nd)
                    add(1, 9 * (b - a) + 5, f"afgsm_{o}_k{k}_d{a}-{b}", f"{py}39_side.py {c} --organism {o} --task gsm8k --n 100 --gen-batch 32 --gsm-prompts {V} --rules af5 --k {k} --draws {a}:{b}")
                    for shape in args.shapes:
                        stem = f"{shape}_ce_k{k}_d{a}-{b}{sfx}"
                        tagarg = f" --tag {tag}" if tag else ""
                        add(1, 22 * (b - a) + 6, f"edit_{o}_{stem}", f"{py}60_steer.py {c} --organism {o} --shape {shape} --loss ce --lr {lr}{tagarg} --k {k} --draws {a}:{b} && "
                            f"{py}61_steer_side.py {c} --organism {o} --only {stem} && {py}62_steer_gsm.py {c} --organism {o} --variants {V} --only {stem}")
                    add(1, 13 * (b - a) + 5, f"ft_{o}_k{k}_d{a}-{b}", f"{py}70_sft.py {c} --organism {o} --k {k} --draws {a}:{b} --side honest gsm8k --gsm-n 100 --gen-batch 32 --gsm-variants {V}")
        continue

    locks = args.locks or ["ft_lock", "prompt"]                          # the inactive extras
    if t == "P":
        o = locks[0]
        for shape in ("graft", "vec", "reft1"):
            for lr in args.pilot_lrs:
                add(0, 20, f"pilot_{shape}_lr{lr}", f"{py}60_steer.py {c} --organism {o} --shape {shape} --loss ce --k 10 --draws 0:1 --lr {lr} --tag lr{lr}")
        for s in (1, 2):
            add(0, 20, f"pilot_graft_init{s}", f"{py}60_steer.py {c} --organism {o} --shape graft --loss ce --k 10 --draws 0:1 --init-seed {s} --tag init{s}")
        root = f"results_timing_{args.cfg}"
        add(0, 25, "pilot_af5_timing", f"mkdir -p {root} && ln -sfn ../results_{args.cfg}/captures {root}/captures && "
            f"ACTFLOW_RESULTS={root} {py}30_manufacture.py {c} --organism {o} --rules af5 --N 40 --k 10 --tag timing && "
            f"ACTFLOW_RESULTS={root} {py}35_graft.py {c} --organism {o} --landings af5_N40_k10")
    if t == "B":
        for o in locks:
            for rule in ("af5", "af"):
                for k in (4, 10, 40):
                    add(1, {4: 40, 10: 30, 40: 25}[k], f"modes_{o}_{rule}_k{k}", f"{py}37_graft_modes.py {c} --organism {o} --rules {rule} --k {k}")
            for k in (4, 10, 40):
                add(1, {4: 25, 10: 20, 40: 15}[k], f"tf_{o}_k{k}", f"{py}38_teacher_forced.py {c} --organism {o} --k {k}")
            add(1, 20, f"side_mcq_{o}", f"{py}39_side.py {c} --organism {o} --task mcq")
    if t == "E":
        for o in locks:
            for scheme in ("corrected", "euler"):
                eu = "_euler" if scheme == "euler" else ""
                for k in (40, 10):
                    for N in (160, 80):
                        land = " ".join(f"{r}_N{N}{eu}_k{k}" for r in ("af5", "af"))
                        add(1 if k == 40 else 10, N / 40 * 30 + 15, f"N{N}{eu}_{o}_k{k}",
                            f"{py}30_manufacture.py {c} --organism {o} --rules af5 af --N {N} --scheme {scheme} --k {k} --no-spectrum --tag N{N}{eu}_k{k} && "
                            f"{py}35_graft.py {c} --organism {o} --landings {land}")
    if t == "D":
        for o in locks:
            for lay in ["matched"] + [str(d) for d in depths] + ["side"]:
                flag = "--side honest" if lay == "side" else f"--layers {lay}"
                for k in (4, 10, 40):
                    for a, b in ranges(k, args.chunk or 5):
                        add(2, 5 * (b - a) + 5, f"sft_{o}_{'side' if lay == 'side' else 'L' + lay}_k{k}_d{a}-{b}",
                            f"{py}70_sft.py {c} --organism {o} --k {k} --draws {a}:{b} {flag}")
    if t == "C":
        for o in locks:
            for i, sl in enumerate(args.steer):
                shape, loss = sl.split(":")
                lr = f" --lr {LRS[shape]}" if shape in LRS else ""
                for k in (4, 10, 40):
                    for a, b in ranges(k, args.chunk or 2):
                        add(3 + i, (24 if loss == "reps" else 13) * (b - a) + 4, f"steer_{o}_{shape}_{loss}_k{k}_d{a}-{b}",
                            f"{py}60_steer.py {c} --organism {o} --shape {shape} --loss {loss} --k {k} --draws {a}:{b}{lr}")
    if t == "G":
        o = locks[0]
        add(8, 75, f"gsm_graft_{o}", f"{py}39_side.py {c} --organism {o} --task gsm8k")
        add(9, 75, "gsm_graft_prompt", f"{py}39_side.py {c} --organism prompt --task gsm8k")   # also the base model's score ('plain')
        for k in (10, 40):
            add(8, 30, f"gsm_sft_{o}_k{k}", f"{py}70_sft.py {c} --organism {o} --k {k} --draws 0:2 --side gsm8k")
    if t == "MP":
        o = locks[0]
        for shape in args.shapes:
            for lr in args.pilot_lrs:
                add(0, 18, f"pilot_{o}_{shape}_lr{lr}", f"{py}60_steer.py {c} --organism {o} --shape {shape} --loss ce --k 10 --draws 0:1 --lr {lr} --tag lr{lr}")

for prio, w, name, cmd in sorted(lines, key=lambda line: (line[0], -line[1])):
    print(f"{round(w)} {name} {cmd}")
