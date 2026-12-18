#!/usr/bin/env bash
# SB-B launcher.  usage: sbb_launch.sh gate|grid [runs_per_window]
set -u
cd "$HOME/Documents/rl"
WAVE="$1"; PER="${2:-1}"
TS=$(date +%Y%m%d_%H%M%S)
if [ "$WAVE" = "gate" ]; then SPECS=(50 51); else
  read -r -a SPECS <<< "$(python3 src/sbb.py listspecs)"; fi
N=${#SPECS[@]}
echo "wave $WAVE: $N items, $PER per window"
SESS="sbb_${WAVE}"
tmux kill-session -t "$SESS" 2>/dev/null
NW=$(( (N + PER - 1) / PER ))
for i in $(seq 0 $((NW-1))); do
  CHUNK=("${SPECS[@]:$((i*PER)):$PER}")
  win=$(printf "w%02d" "$i")
  log="logs/run_SBB_${WAVE}_${win}_${TS}.log"
  if [ "$WAVE" = "gate" ]; then cmd="python3 src/sbb.py gate ${CHUNK[*]} 2>&1 | tee -a $log"
  else cmd="python3 src/sbb.py ${CHUNK[*]} 2>&1 | tee -a $log"; fi
  if [ "$i" -eq 0 ]; then tmux new-session -d -s "$SESS" -n "$win" "$cmd"
  else tmux new-window -t "$SESS" -n "$win" "$cmd"; fi
  echo "  $win -> ${CHUNK[*]}"
done
sleep 20
w=$(tmux list-windows -t "$SESS" | wc -l); p=$(pgrep -cf "^python3 src/sbb.py")
echo "windows=$w (expect $NW)  python procs=$p (expect $NW)  TS=$TS"
[ "$w" -eq "$NW" ] && [ "$p" -eq "$NW" ] && echo "LAUNCH VERIFIED" || { echo "WARNING: count mismatch"; exit 1; }
