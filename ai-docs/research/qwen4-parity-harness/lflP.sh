#!/bin/bash
# like-for-like on realprompt.txt (23,600 chars), alternating: the reference's bench (--prompt-file, --pp 8192, HIP, q8 KV,
# margin 2800, no MTP) vs ours (realreq.py: 3 streamed requests over HTTP, cache 6,144 MiB; 8,192 no longer fits). Each run on its own; VOID under
# 1,100 MiB free. Kills only its own PIDs.
cd $SCRATCH
D=/sys/class/drm/card1/device; TOTAL=$(cat $D/mem_info_vram_total)
M=/var/lib/strata/Strata-data/models/qwen4-35b-a3b/UD-Q5_K_XL/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf
watch() { local pid=$1 label=$2; ( min=999999; while kill -0 $pid 2>/dev/null; do f=$(( (TOTAL - $(cat $D/mem_info_vram_used)) / 1048576 )); [ $f -lt $min ] && min=$f && echo $min > vmin_$label; if [ $f -lt 1100 ]; then echo VOID > void_$label; kill $pid; fi; sleep 0.5; done ) & }
room() {   # an arm starts only with room for it plus the 1,100 MiB floor, and no game running
  local f=$(( (TOTAL - $(cat $D/mem_info_vram_used)) / 1048576 ))
  if [ $f -lt ${NEED_MIB:-12800} ] || pgrep -x factorio >/dev/null; then echo "SKIP $1: $f MiB free"; return 1; fi
}
ref() {
  label=$1; room $label || return; rm -f void_$label vmin_$label
  /var/tmp/rustingstrata-target/release/rustingstrata bench --model $M --gpu --backend hip --pp 8192 --tg 200 --reps 3 --kv q8 --vram-margin 2800 --mtp 0 --ctx 16384 --prompt-file $PWD/realprompt.txt > ref_$label.txt 2>&1 &
  pid=$!; watch $pid $label; wait $pid
  echo "== $label (reference) min free $(cat vmin_$label 2>/dev/null) $( [ -f void_$label ] && echo VOID )"
  grep -iE "prefill|decode|pp ?8192|tg" ref_$label.txt | grep -viE "warn|radv" | tail -4
}
ours() {
  label=$1; BIN=$2; room $label || return; rm -f void_$label vmin_$label
  $BIN serve --config $PWD/${OCFG:-cfg6144.toml} > srv_$label.log 2>&1 &
  pid=$!; watch $pid $label
  for i in $(seq 1 300); do curl -s -o /dev/null http://127.0.0.1:8099/health && break; sleep 2; done
  python3 realreq.py > txt_$label.txt 2>&1
  kill $pid; wait $pid 2>/dev/null; sleep 1
  echo "== $label (ours, $BIN) min free $(cat vmin_$label 2>/dev/null) $( [ -f void_$label ] && echo VOID )"
  cat txt_$label.txt
}
if [ -n "$SEED" ]; then ours lseed $PWD/${OURS:-strata_k11}; fi
ref lref1; ours lours1 $PWD/${OURS:-strata_k11}; ref lref2; ours lours2 $PWD/${OURS:-strata_k11}
