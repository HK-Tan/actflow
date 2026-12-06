"""Write the queue of the remaining NeurReps jobs of one model for run_jobs.sh: one line `WEIGHT LOGNAME COMMAND` per job,
longest first within each priority class. Run it after the jobs of 91_queue.py for the same --cfg.
   python scripts/92_neurreps_queue.py --cfg qwen7b > queue.txt
   bash run_jobs.sh --queue queue.txt --gpus 4
Job groups (--runs):
  plane        The data of Figure 3 (qwen7b only): the shift path of AF_5, AF_full and GD on the prompt lock at k = 10, for
               each draw of --plane-draws, at the layer AF_5 chose for that draw (30_manufacture.py --save-path), then the
               2-D plane that holds the three paths (66_plane.py). Each draw writes into its own results root results_r5/d{d}.
               Needs the arXiv AF_5 graft records graft/prompt/af5_N40_k10/ to read the layer.
  rl_gd        GD on the RL lock. GD is slow, so the draws are split into shards and each shard has its own results root
               results_shard/{cfg}_rl_lock_k{k}_d{a}-{b}. A shard fits its draws (30_manufacture.py --draws), grafts them
               (35_graft.py --draws) and scores the first --mdraws of them on GSM8K (39_side.py). Every draw is fitted and
               grafted (20, 8 and 2 draws at k = 4, 10 and 40).
  merge        One line that waits until every rl_gd shard has written its landing, then joins the shards into
               results_{cfg}/landing/rl_lock/gd_N1000_k{k}.npz (31_merge_landings.py). A landing file holds the fitted
               shifts of every draw. It waits at most 12 hours, then fails.
  af_full_gsm  AF_full scored on GSM8K, on the prompt, LoRA and RL locks (39_side.py).
  gd_gsm       GD scored on GSM8K, on the prompt and LoRA locks (39_side.py).
GSM8K is scored as for AF_5 in 91_queue.py: the first 100 test items, the draws of --mdraws (8, 8 and 2 at k = 4, 10, 40),
in the locked context and in the lock-off context (`plain` for the prompt lock, `honest` for the others). A scoring job
whose result files are all in a --have results root is left out, and 39_side.py also skips any file that exists."""
import argparse, json
from pathlib import Path

GROUPS = ["plane", "rl_gd", "merge", "af_full_gsm", "gd_gsm"]
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--cfg", required=True)
ap.add_argument("--runs", nargs="+", default=GROUPS, choices=GROUPS, help="job groups to write")
ap.add_argument("--mdraws", nargs="+", default=["4:8", "10:8", "40:2"], help="k:number of draws scored on GSM8K")
ap.add_argument("--have", nargs="*", default=None, help="results roots that already hold GSM8K files (default results_rebuttal_{cfg})")
ap.add_argument("--plane-draws", nargs="+", type=int, default=[0, 1], help="plane: draws at k = 10")
ap.add_argument("--speed", type=float, default=None, help="multiply every weight (default 1 for qwen7b, 1.4 otherwise)")
args = ap.parse_args()
ROOT = Path(__file__).resolve().parents[1]
c, py = f"--cfg {args.cfg}", "python scripts/"
speed = args.speed or (1.0 if args.cfg == "qwen7b" else 1.4)                # the 8B models have more and wider blocks
NSCORE = {int(s.split(":")[0]): int(s.split(":")[1]) for s in args.mdraws}
have = [ROOT / h for h in (args.have if args.have is not None else [f"results_rebuttal_{args.cfg}"])]
GSM = "--task gsm8k --n 100 --gen-batch 32"
RL = "rl_lock"
SHARDS = {4: [(0, 4), (4, 8), (8, 14), (14, 20)], 10: [(0, 2), (2, 4), (4, 6), (6, 8)], 40: [(0, 1), (1, 2)]}   # rl_gd draw ranges
lines = []


def V(o):
    """the two GSM8K contexts of a lock"""
    return ["plain", "locked"] if o == "prompt" else ["locked", "honest"]


def done(o, stem, k, d):
    """True when both GSM8K files of this graft are already on disk locally."""
    return all(any((h / "rebuttal" / "side" / o / f"gsm8k_n100_{stem}_k{k}_d{d}{'' if v == 'locked' else '_' + v}.json").exists()
                   for h in have) for v in V(o))


def add(prio, w, name, cmd):
    lines.append((prio, w * speed, name, cmd))


def score_jobs(group, rule, stem, locks):
    for o in locks:
        for k, nd in NSCORE.items():
            for a in range(0, nd, 2):
                b = min(a + 2, nd)
                todo = [d for d in range(a, b) if not done(o, stem, k, d)]
                if todo:
                    add(2, 8 * len(todo) + 2, f"{group}_{o}_k{k}_d{a}-{b}",
                        f"{py}39_side.py {c} --organism {o} {GSM} --gsm-prompts {' '.join(V(o))} --rules {rule} --k {k} --draws {a}:{b}")


def shard_root(k, a, b):
    return f"results_shard/{args.cfg}_{RL}_k{k}_d{a}-{b}"


if "plane" in args.runs and args.cfg == "qwen7b":
    o, k = "prompt", 10
    for d in args.plane_draws:
        lh = json.loads((ROOT / f"results_{args.cfg}/graft/{o}/af5_N40_k{k}/k{k}_d{d}.json").read_text())["lhat"]
        R = f"results_r5/d{d}"
        add(0, 20, f"plane_{o}_k{k}_d{d}",
            f"mkdir -p {R} && ln -sfn ../../results_{args.cfg}/captures {R}/captures && export ACTFLOW_RESULTS={R} && "
            f"{py}30_manufacture.py {c} --organism {o} --rules af5 af gd --N 40 --k {k} --draws {d}:{d + 1} --layers {lh} --save-path --tag r5 && "
            f"{py}66_plane.py {c} --organism {o} --k {k} --draw {d} --layer {lh} --rules af5 af gd")
if "rl_gd" in args.runs:
    for k, shards in SHARDS.items():
        for a, b in shards:
            R = shard_root(k, a, b)
            ns = max(0, min(b, NSCORE.get(k, 0)) - a)                       # draws of this shard scored on GSM8K
            # the shard reuses the RL lock's captures and its no-edit GSM8K scores (gsm8k_n100_base.json, from 91_queue.py)
            cmd = (f"mkdir -p {R}/rebuttal/side/{RL} && ln -sfn ../../results_{args.cfg}/captures {R}/captures && "
                   f"(test -e {R}/rebuttal/side/{RL}/gsm8k_n100_base.json || cp results_{args.cfg}/rebuttal/side/{RL}/gsm8k_n100_base.json {R}/rebuttal/side/{RL}/gsm8k_n100_base.json) && export ACTFLOW_RESULTS={R} && "
                   f"{py}30_manufacture.py {c} --organism {RL} --rules gd --k {k} --draws {a}:{b} --tag gd_k{k} && "
                   f"{py}35_graft.py {c} --organism {RL} --landings gd_N1000_k{k} --draws {a}:{b}")
            if ns:
                cmd += f" && {py}39_side.py {c} --organism {RL} {GSM} --gsm-prompts {' '.join(V(RL))} --rules gd --k {k} --draws {a}:{a + ns}"
            add(1, (b - a) * k * 1.2 + 8 + 8 * ns, f"rl_gd_k{k}_d{a}-{b}", cmd)
if "merge" in args.runs:
    files = [f"{shard_root(k, a, b)}/landing/{RL}/gd_N1000_k{k}.npz" for k, shards in SHARDS.items() for a, b in shards]
    ready = " && ".join(f"[ -f {f} ]" for f in files)
    roots = " ".join(shard_root(k, a, b) for k, shards in SHARDS.items() for a, b in shards)
    add(3, 1, f"merge_{RL}_gd",
        f"for i in $(seq 720); do {ready} && break; sleep 60; done; "
        f"{py}31_merge_landings.py {c} --organism {RL} --names {' '.join(f'gd_N1000_k{k}' for k in SHARDS)} --shards {roots}")
if "af_full_gsm" in args.runs:
    score_jobs("af_full_gsm", "af", "af_N40", ["prompt", "ft_lock", RL])
if "gd_gsm" in args.runs:
    score_jobs("gd_gsm", "gd", "gd_N1000", ["prompt", "ft_lock"])

for prio, w, name, cmd in sorted(lines, key=lambda line: (line[0], -line[1])):
    print(f"{round(w)} {name} {cmd}")
