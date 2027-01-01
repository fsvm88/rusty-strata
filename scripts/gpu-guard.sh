#!/bin/bash
# scripts/gpu-guard.sh <command...>: run a GPU job under a VRAM guard. Refuses to start above START_MAX MiB in use; kills the job's
# process group (only this job) above KILL_AT MiB, which leaves about 1 GiB of the 16,304 for the desktop.
# WARNING (2027-01-01): this did NOT protect the desktop. A capped 35B load crashed the compositor (ENOMEM) without
# ever reaching KILL_AT. Cause unknown. Do not rely on it with a desktop session in use.
START_MAX=${START_MAX:-4000}
KILL_AT=${KILL_AT:-15200}
V=/sys/class/drm/card1/device/mem_info_vram_used
used() { echo $(( $(cat $V) >> 20 )); }
curl -s -m 10 -X POST localhost:8080/unload -H 'content-type: application/json' -d '{}' >/dev/null
for i in 1 2 3 4 5 6; do [ $(used) -le $START_MAX ] && break; sleep 2; done
if [ $(used) -gt $START_MAX ]; then echo "GUARD: not starting, $(used) MiB already in use"; exit 97; fi
setsid "$@" & P=$!
peak=0
while kill -0 $P 2>/dev/null; do
  u=$(used); [ $u -gt $peak ] && peak=$u
  if [ $u -gt $KILL_AT ]; then echo "GUARD: killing job at $u MiB"; kill -KILL -- -$P 2>/dev/null; break; fi
  sleep 0.1
done
wait $P; r=$?
echo "GUARD: peak $peak MiB, exit $r"
exit $r
