#!/usr/bin/env bash
# DM-E2 launcher.  usage: dme2_launch.sh A|BC  [runs_per_window]
# Wave A launches alone; B/C only after P-1 passes.
set -u
cd "$HOME/Documents/rl"
WAVE="$1"; PER="${2:-1}"
TS=$(date +%Y%m%d_%H%M%S)
read -r -a SPECS <<< "$(python3 src/dme2.py listspecs "$WAVE")"
N=${#SPECS[@]}
echo "wave $WAVE: $N specs, $PER per window"
[ "$N" -gt 0 ] || { echo "FATAL: no specs"; exit 1; }
SESS="dme2_${WAVE,,}"
tmux kill-session -t "$SESS" 2>/dev/null
NW=$(( (N + PER - 1) / PER ))
for i in $(seq 0 $((NW-1))); do
  CHUNK=("${SPECS[@]:$((i*PER)):$PER}")
  win=$(printf "w%02d" "$i")
  log="logs/run_DME2_${WAVE}_${win}_${TS}.log"
  cmd="python3 src/dme2.py ${CHUNK[*]} 2>&1 | tee -a $log"
  if [ "$i" -eq 0 ]; then tmux new-session -d -s "$SESS" -n "$win" "$cmd"
  else tmux new-window -t "$SESS" -n "$win" "$cmd"; fi
  echo "  $win -> ${CHUNK[*]}"
done
sleep 20
w=$(tmux list-windows -t "$SESS" | wc -l)
p=$(pgrep -cf "^python3 src/dme2.py")
echo "windows=$w (expect $NW)  python procs=$p (expect $NW)  TS=$TS"
if [ "$w" -ne "$NW" ] || [ "$p" -ne "$NW" ]; then
  echo "WARNING: launch count mismatch -- verify before trusting the wave"; exit 1
fi
echo "LAUNCH VERIFIED"
