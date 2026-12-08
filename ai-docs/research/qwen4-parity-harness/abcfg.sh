#!/bin/bash
# PLE streaming A/B on ours (HEAD binary), profile frozen and restored before every arm; realreq.py (3 x 8,377 tokens, 200 out)
cd $SCRATCH
D=/sys/class/drm/card1/device; TOTAL=$(cat $D/mem_info_vram_total)
BIN0=$PWD
watch() { local pid=$1 label=$2; ( min=999999; while kill -0 $pid 2>/dev/null; do f=$(( (TOTAL - $(cat $D/mem_info_vram_used)) / 1048576 )); [ $f -lt $min ] && min=$f && echo $min > vmin_$label; if [ $f -lt 1100 ]; then echo VOID > void_$label; kill $pid; fi; sleep 0.5; done ) & }
arm() {
  label=$1; shift
  f=$(( (TOTAL - $(cat $D/mem_info_vram_used)) / 1048576 ))
  if [ $f -lt 12800 ] || pgrep -x factorio >/dev/null; then echo "SKIP $label: $f MiB free"; return 1; fi
  cp frozen.bin q5xl-learned.bin; cp frozen.bin.counts q5xl-learned.bin.counts; rm -f void_$label vmin_$label
  BIN=$BIN0/$1; shift; env "$@" $BIN serve --config $PWD/${CFGF:-cfgP.toml} > srv_$label.log 2>&1 &
  pid=$!; watch $pid $label
  for i in $(seq 1 300); do curl -s -o /dev/null http://127.0.0.1:8099/health && break; sleep 2; done
  python3 realreq.py > txt_$label.txt 2>&1
  kill $pid; wait $pid 2>/dev/null; sleep 1
  echo "== $label ($*) min free $(cat vmin_$label 2>/dev/null) $( [ -f void_$label ] && echo VOID )"
  cat txt_$label.txt
}
CFGF=cfgP.toml arm k30a strata_k30 || exit; CFGF=cfgP.toml arm k32a strata_k32 || exit; CFGF=cfgP.toml arm k30b strata_k30 || exit; CFGF=cfgP.toml arm k32b strata_k32
