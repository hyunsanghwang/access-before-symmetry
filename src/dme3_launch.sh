#!/usr/bin/env bash
# DM-E3 launcher.  usage: dme3_launch.sh g6|phase1 [runs_per_window]
set -u
cd "$HOME/Documents/rl"
WAVE="$1"; PER="${2:-1}"
TS=$(date +%Y%m%d_%H%M%S)
if [ "$WAVE" = "g6" ]; then
  SPECS=(40 41 42 43 44 45); PREFIX="g6"
else
  read -r -a SPECS <<< "$(python3 src/dme3.py listspecs)"; PREFIX=""
fi
N=${#SPECS[@]}
echo "wave $WAVE: $N items, $PER per window"
SESS="dme3_${WAVE}"
tmux kill-session -t "$SESS" 2>/dev/null
NW=$(( (N + PER - 1) / PER ))
for i in $(seq 0 $((NW-1))); do
  CHUNK=("${SPECS[@]:$((i*PER)):$PER}")
  win=$(printf "w%02d" "$i")
  log="logs/run_DME3_${WAVE}_${win}_${TS}.log"
  if [ "$WAVE" = "g6" ]; then cmd="python3 src/dme3.py g6 ${CHUNK[*]} 2>&1 | tee -a $log"
  else cmd="python3 src/dme3.py ${CHUNK[*]} 2>&1 | tee -a $log"; fi
  if [ "$i" -eq 0 ]; then tmux new-session -d -s "$SESS" -n "$win" "$cmd"
  else tmux new-window -t "$SESS" -n "$win" "$cmd"; fi
  echo "  $win -> ${CHUNK[*]}"
done
sleep 20
w=$(tmux list-windows -t "$SESS" | wc -l); p=$(pgrep -cf "^python3 src/dme3.py")
echo "windows=$w (expect $NW)  python procs=$p (expect $NW)  TS=$TS"
[ "$w" -eq "$NW" ] && [ "$p" -eq "$NW" ] && echo "LAUNCH VERIFIED" || { echo "WARNING: count mismatch"; exit 1; }
