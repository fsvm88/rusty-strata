#!/bin/bash
# Paired in-server A/B (ADR 0043 method note): one running server, a change switched on and off by a file between short
# benches, conditions rotated per cycle, so server-start and warm-up noise cancels and 1% steps resolve (standard error
# 0.3-0.8% over 16-20 cycles; a fresh-server A/B resolves about +-1%). The binary must read the switch, e.g. through a
# temporary `exp_flag("name")` that tests for `/tmp/strata-exp/name` (see ADR 0043); the helper is in `strata-hip/src/lib.rs`.
#
#   scripts/paired-ab.sh out.tsv <strata binary> <cycles> <cond> ...      cond = name or name:flag,flag ("off" = no flags)
#   python3 scripts/paired-sum.py out.tsv [baseline-cond]                  paired differences vs the baseline condition
# Include an identical-condition null run now and then: the first condition in the list reads 0.3-1% faster than its twins.
OUT=$1; BIN=$2; CYC=$3; shift 3
LOG=${STRATA_PAIRED_LOG:-/tmp/strata-paired}; mkdir -p $LOG
M=${STRATA_MODEL_DIR:-/var/lib/strata/Strata-data/models/qwen4-35b-a3b}
GGUF=${STRATA_GGUF:-$M/UD-Q5_K_XL/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf}
PROFILE=${STRATA_PROFILE:-$M/q5xl-profile.bin}
[ -f "$GGUF" ] || { echo "no model file $GGUF (set STRATA_GGUF)"; exit 1; }
rm -rf /tmp/strata-exp; mkdir -p /tmp/strata-exp; : > $OUT
$BIN serve --device hip --model $GGUF --context 8192 --kv int8 --threads 16 --cpu-set none --port 8099 --set device.vram_budget_mib=3072 --set device.vram_governor=false --set device.expert_cache_mib=6144 --set device.expert_profile=$PROFILE --set device.expert_adapt_every=128 > $LOG/serve.log 2>&1 &
PID=$!
until curl -s localhost:8099/health | grep -q '"status":"ok"'; do sleep 2; done
curl -s -X POST -H 'Content-Type: application/json' -d '{}' localhost:8099/load >/dev/null
for w in 1 2 3; do $BIN bench --url http://127.0.0.1:8099 --prompt-tokens 128 --gen 128 --reps 1 >/dev/null 2>&1; done
for c in $(seq $CYC); do
  # rotate the starting condition so no condition always follows the same one
  conds=("$@"); n=${#conds[@]}
  for k in $(seq 0 $((n-1))); do
    spec=${conds[$(( (k + c) % n ))]}; name=${spec%%:*}; flags=${spec#*:}
    rm -f /tmp/strata-exp/*; [ "$flags" != "$spec" ] && for f in ${flags//,/ }; do : > /tmp/strata-exp/$f; done
    sleep 0.2
    $BIN bench --url http://127.0.0.1:8099 --prompt-tokens 128 --gen 128 --reps 2 --output json 2>/dev/null > $LOG/last.json
    python3 - $name $c >> $OUT <<PY
import json,sys
t=open('$LOG/last.json').read(); d=json.loads(t[t.index('{'):])
print(sys.argv[1],sys.argv[2],d['decode_tok_s']['median'],sep='\t')
PY
  done
done
kill $PID; wait $PID 2>/dev/null; rm -rf /tmp/strata-exp; echo finished
