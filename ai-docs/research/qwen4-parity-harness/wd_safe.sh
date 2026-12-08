#!/bin/bash
# Kills the benchmark (the process given, any rs_bench.py and any strata server) when free VRAM falls under MIN_FREE_MB (default 1100)
# or the kernel logs an amdgpu "Not enough memory for command submission" (the compositor is about to die). Touches results/.wd_killed
# and logs to results/watchdog_r5.log (including the lowest free VRAM seen). Exits when the process exits.
RUN=$1; MIN=${MIN_FREE_MB:-1100}
D=/sys/class/drm/card1/device; HERE=~/src/local-setup/freshbench/rusty-strata-eval; LOG="$HERE/results/watchdog_r5.log"
TOTAL=$(cat $D/mem_info_vram_total); low=999999; n=0
killall_run() {
  echo "$(date +%T) $1: killing the run" >> "$LOG"; touch "$HERE/results/.wd_killed"
  kill "$RUN" 2>/dev/null
  for p in $(pgrep -f "rs_bench.py"); do kill "$p" 2>/dev/null; done
  SVC=$(systemctl show strata -p MainPID --value); for p in $(pgrep -x strata); do [ "$p" != "$SVC" ] && kill "$p" 2>/dev/null; done
}
while kill -0 "$RUN" 2>/dev/null; do
  free=$(( (TOTAL - $(cat $D/mem_info_vram_used)) / 1048576 ))
  [ "$free" -lt "$low" ] && low=$free
  if [ "$free" -lt "$MIN" ]; then killall_run "free VRAM ${free} MiB < ${MIN}"; exit 1; fi
  n=$((n+1))
  if [ $((n % 2)) -eq 0 ] && [ "$(journalctl --since '-4 sec' --no-pager -k 2>/dev/null | grep -c 'Not enough memory for command submission')" -gt 0 ]; then
    killall_run "amdgpu out of memory for command submission (free ${free} MiB)"; exit 1; fi
  sleep 1
done
echo "$(date +%T) attempt ended; lowest free VRAM seen ${low} MiB" >> "$LOG"
