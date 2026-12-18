#!/usr/bin/env bash
# DM-C13 launcher.  usage: dmc13_launch.sh A [per] | B "<lam1> <lam2>" [per]
set -u
cd "$HOME/Documents/rl"
PHASE="$1"
if [ "$PHASE" = "A" ]; then
  PER="${2:-2}"; read -r -a SPECS <<< "$(python3 src/dmc13.py listA)"; EXP=30
else
  LAMS="$2"; PER="${3:-2}"; read -r -a SPECS <<< "$(python3 src/dmc13.py listB $LAMS)"; EXP=24
fi
TS=$(date +%Y%m%d_%H%M%S)
N=${#SPECS[@]}
echo "DM-C13 phase $PHASE: $N specs, $PER per window"
[ "$N" -eq "$EXP" ] || { echo "FATAL: expected $EXP specs, got $N"; exit 1; }
SESS="dmc13${PHASE,,}"
tmux kill-session -t "$SESS" 2>/dev/null
NW=$(( (N + PER - 1) / PER ))
for i in $(seq 0 $((NW-1))); do
  CHUNK=("${SPECS[@]:$((i*PER)):$PER}")
  win=$(printf "w%02d" "$i")
  log="logs/run_DMC13${PHASE}_${win}_${TS}.log"
  cmd="python3 src/dmc13.py ${CHUNK[*]} 2>&1 | tee -a $log"
  if [ "$i" -eq 0 ]; then tmux new-session -d -s "$SESS" -n "$win" "$cmd"
  else tmux new-window -t "$SESS" -n "$win" "$cmd"; fi
done
sleep 20
w=$(tmux list-windows -t "$SESS" | wc -l); p=$(pgrep -cf "^python3 src/dmc13.py")
echo "windows=$w (expect $NW)  python procs=$p (expect $NW)  TS=$TS"
[ "$w" -eq "$NW" ] && [ "$p" -eq "$NW" ] && echo "LAUNCH VERIFIED" || { echo "WARNING: count mismatch"; exit 1; }
