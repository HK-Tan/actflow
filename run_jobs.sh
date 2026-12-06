#!/usr/bin/env bash
# run_jobs.sh --queue FILE --gpus n [--first g]     one worker per GPU pops lines from FILE until it is empty
# Runs the queues that scripts/91_queue.py and scripts/92_neurreps_queue.py write. A line is `WEIGHT LOGNAME COMMAND...`.
# WEIGHT is the estimated minutes (the writers put the longest first), LOGNAME the log file stem, and COMMAND what runs on
# the worker's GPU, for example
#   50 edit_ft_lock_graft_ce_k4_d0-2 python scripts/60_steer.py --cfg qwen7b --organism ft_lock --shape graft --loss ce --lr 3e-2 --k 4 --draws 0:2 && ...
# Logs: logs_jobs/LOGNAME.log. A failed line is appended to FILE.failed. `cat FILE.failed >> FILE` requeues it, and
# 60_steer.py and 70_sft.py resume from their partial json. Lines can be appended to FILE while the workers run, under the
# same lock (FILE.lock). --first g is the first GPU index (default 0). A worker that finds the queue empty waits up to
# IDLE_WAIT seconds (default 0, i.e. it stops) for late lines. Needs Linux (flock, GNU sed).
# Example:  python scripts/91_queue.py --cfg qwen7b > queue.txt
#           bash run_jobs.sh --queue queue.txt --gpus 4 > jobs.out 2>&1
set -uo pipefail
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
cd "$(dirname "$0")"
Q=""; GPUS=0; FIRST=0
while [ $# -gt 0 ]; do case "$1" in --queue) Q=$2; shift 2;; --gpus) GPUS=$2; shift 2;; --first) FIRST=$2; shift 2;; *) echo "unknown arg $1"; exit 2;; esac; done
[ -f "$Q" ] && [ "$GPUS" -gt 0 ] || { echo "need --queue FILE --gpus n"; exit 2; }
mkdir -p logs_jobs
ts() { date -u +%FT%TZ; }
pop() { ( flock 8; sed -i '/^[[:space:]]*$/d' "$Q"; l=$(head -n 1 "$Q"); [ -n "$l" ] || exit 1; sed -i 1d "$Q"; printf '%s\n' "$l" ) 8> "$Q.lock"; }
worker() {
  local g=$1 line w name cmd bad=0 idle=0
  while :; do
    if ! line=$(pop); then
      [ "$idle" -lt "${IDLE_WAIT:-0}" ] || break
      sleep 30; idle=$((idle + 30)); continue
    fi
    idle=0
    read -r w name cmd <<< "$line"
    echo "== GPU $g start $name $(ts)"
    local t0=$SECONDS
    if CUDA_VISIBLE_DEVICES=$g bash -c "$cmd" >> "logs_jobs/$name.log" 2>&1
    then echo "== GPU $g done  $name $(( (SECONDS - t0) / 60 ))min (est $w) $(ts)"
    else echo "== GPU $g FAILED $name $(ts)"; ( flock 8; printf '%s\n' "$line" >> "$Q.failed" ) 8> "$Q.lock"; bad=1; fi
  done
  echo "== GPU $g: queue empty $(ts)"; return "$bad"
}
PIDS=(); for ((i = 0; i < GPUS; i++)); do [ "$i" -eq 0 ] || sleep "${QUEUE_STAGGER:-45}"; worker $((FIRST + i)) & PIDS[i]=$!; done
BAD=0; for p in "${PIDS[@]}"; do wait "$p" || BAD=1; done
[ "$BAD" = 0 ] && echo "== run_jobs all done $(ts)" || { echo "== run_jobs FAILED somewhere $(ts)"; exit 1; }
