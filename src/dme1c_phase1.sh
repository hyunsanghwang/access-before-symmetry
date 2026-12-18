#!/usr/bin/env bash
# DM-E1c Phase 1: 4 arms x 6 seeds (40-45) at w=0.25, 500k steps each = 24 runs.
# 12 tmux windows, 2 runs served serially per window -> 12 cores busy, 2 waves.
# Launch only after G-3 passes. Logs tee'd into repo logs/ (house rule).
set -u
cd "$HOME/Documents/rl"
TS=$(date +%Y%m%d_%H%M%S)
W=0.25
SPECS=()
for s in 40 41 42 43 44 45; do
  for arm in E1-0 E1-P E6-0 E6-P; do
    SPECS+=("${arm}:${W}:${s}")
  done
done
echo "total specs: ${#SPECS[@]}"
[ "${#SPECS[@]}" -eq 24 ] || { echo "FATAL: expected 24 specs"; exit 1; }

tmux kill-session -t dme1c_p1 2>/dev/null
tmux new-session -d -s dme1c_p1 -n w00 "sleep 1"
for i in $(seq 0 11); do
  a="${SPECS[$((2*i))]}"; b="${SPECS[$((2*i+1))]}"
  win=$(printf "w%02d" "$i")
  log="logs/run_DME1c_p1_${win}_${TS}.log"
  cmd="python3 src/dme1c.py $a $b 2>&1 | tee -a $log"
  if [ "$i" -eq 0 ]; then tmux respawn-window -k -t "dme1c_p1:w00" "$cmd"
  else tmux new-window -t dme1c_p1 -n "$win" "$cmd"; fi
  echo "$win -> $a $b -> $log"
done
sleep 5
n=$(tmux list-windows -t dme1c_p1 | wc -l)
p=$(pgrep -cf "^python3 src/dme1c.py")
echo "windows=$n (expect 12)  procs=$p (expect 12)  TS=$TS"
[ "$n" -eq 12 ] && [ "$p" -eq 12 ] || echo "WARNING: launch count mismatch -- verify before trusting the grid"
