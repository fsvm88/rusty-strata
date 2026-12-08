#!/bin/bash
# A/B arms on ours: frozen profile restored before every arm; realreq.py (3 x 8,377 tokens, 200 out)
# usage: ARMS="label:bin:cfg:ENV=..,ENV=.. ..." ./ab.sh
cd $SCRATCH
D=/sys/class/drm/card1/device; TOTAL=$(cat $D/mem_info_vram_total)
watch() { local pid=$1 label=$2; ( min=999999; while kill -0 $pid 2>/dev/null; do f=$(( (TOTAL - $(cat $D/mem_info_vram_used)) / 1048576 )); [ $f -lt $min ] && min=$f && echo $min > vmin_$label; if [ $f -lt 1100 ]; then echo VOID > void_$label; kill $pid; fi; sleep 0.5; done ) & }
arm() {
  label=$1; bin=$2; cfg=$3; envs=$4
  f=$(( (TOTAL - $(cat $D/mem_info_vram_used)) / 1048576 ))
  if [ $f -lt 12800 ] || pgrep -x factorio >/dev/null; then echo "SKIP $label: $f MiB free"; return 1; fi
  cp frozen.bin q5xl-learned.bin; cp frozen.bin.counts q5xl-learned.bin.counts; rm -f void_$label vmin_$label
  env ${envs//,/ } ./$bin serve --config $PWD/$cfg > srv_$label.log 2>&1 &
  pid=$!; watch $pid $label
  for i in $(seq 1 300); do curl -s -o /dev/null http://127.0.0.1:8099/health && break; sleep 2; done
  python3 realreq.py > txt_$label.txt 2>&1
  kill $pid; wait $pid 2>/dev/null; sleep 2
  echo "== $label ($bin $cfg $envs) min free $(cat vmin_$label 2>/dev/null) $( [ -f void_$label ] && echo VOID )"
  cat txt_$label.txt
}
for a in $ARMS; do IFS=: read l b c e <<< "$a"; arm $l $b $c "$e" || exit 1; done
