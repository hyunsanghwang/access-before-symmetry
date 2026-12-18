#!/usr/bin/env bash
# DM-C10 launcher.  usage: dmc10_launch.sh [runs_per_window]
set -u
cd "$HOME/Documents/rl"
PER="${1:-3}"
TS=$(date +%Y%m%d_%H%M%S)
read -r -a SPECS <<< "$(python3 src/dmc10.py listspecs)"
N=${#SPECS[@]}
echo "DM-C10: $N specs, $PER per window"
[ "$N" -eq 30 ] || { echo "FATAL: expected 30 specs, got $N"; exit 1; }
SESS="dmc10"
tmux kill-session -t "$SESS" 2>/dev/null
NW=$(( (N + PER - 1) / PER ))
for i in $(seq 0 $((NW-1))); do
  CHUNK=("${SPECS[@]:$((i*PER)):$PER}")
  win=$(printf "w%02d" "$i")
  log="logs/run_DMC10_${win}_${TS}.log"
  cmd="python3 src/dmc10.py ${CHUNK[*]} 2>&1 | tee -a $log"
  if [ "$i" -eq 0 ]; then tmux new-session -d -s "$SESS" -n "$win" "$cmd"
  else tmux new-window -t "$SESS" -n "$win" "$cmd"; fi
  echo "  $win -> ${CHUNK[*]}"
done
sleep 20
w=$(tmux list-windows -t "$SESS" | wc -l); p=$(pgrep -cf "^python3 src/dmc10.py")
echo "windows=$w (expect $NW)  python procs=$p (expect $NW)  TS=$TS"
[ "$w" -eq "$NW" ] && [ "$p" -eq "$NW" ] && echo "LAUNCH VERIFIED" || { echo "WARNING: count mismatch"; exit 1; }
