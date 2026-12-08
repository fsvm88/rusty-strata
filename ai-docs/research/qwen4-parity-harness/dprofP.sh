#!/bin/bash
# usage: dprof.sh LABEL BIN -> rocprofv3 kernel trace of an 8k bench (2 reps, 200 tokens) at cfg6144; kills only its own server
cd $SCRATCH
D=/sys/class/drm/card1/device; TOTAL=$(cat $D/mem_info_vram_total)
label=$1; BIN=$2
free0=$(( (TOTAL - $(cat $D/mem_info_vram_used)) / 1048576 ))
if [ $free0 -lt 12800 ] || pgrep -x factorio >/dev/null; then echo "SKIP: $free0 MiB free"; exit 3; fi
rm -rf dp_$label
cp frozen.bin q5xl-learned.bin; cp frozen.bin.counts q5xl-learned.bin.counts
rocprofv3 --kernel-trace --output-format csv -d dp_$label -o p -- $BIN serve --config $PWD/cfgP.toml > srv_dp_$label.log 2>&1 &
for i in $(seq 1 300); do curl -s -o /dev/null http://127.0.0.1:8099/health && break; sleep 2; done
$BIN bench --url http://127.0.0.1:8099 --prompt-tokens 8192 --gen 200 --reps 2 2>&1 | grep -E "^(prefill|decode)"
pid=$(pgrep -f "$BIN serve --config $PWD/cfgP.toml" | head -1)
kill -INT $pid; sleep 30
ls -la dp_$label/*/ 2>/dev/null | head; find dp_$label -name "*kernel_trace.csv" | head -2
