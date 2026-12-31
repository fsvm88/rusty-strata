#!/bin/bash
# usage: scripts/qwen4-bench.sh <strata binary> <tag> [ENV=VAL ...]; results in $STRATA_BENCH_OUT (default /tmp/strata-qbench)
# One server start per KV format (int8, q4_0): Qwen4-35B UD-Q5_K_XL, fixed expert cache (no governor), 8k context, 16 threads, 2 warmups, then 128/128 x6 and 512/64 x3.
BIN=$1; TAG=$2; shift 2
S=${STRATA_BENCH_OUT:-/tmp/strata-qbench}; mkdir -p $S
M=${STRATA_MODEL_DIR:-/var/lib/strata/Strata-data/models/qwen4-35b-a3b}
GGUF=${STRATA_GGUF:-$M/UD-Q5_K_XL/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf}
PROFILE=${STRATA_PROFILE:-$M/q5xl-profile.bin}
[ -f "$GGUF" ] || { echo "no model file $GGUF (set STRATA_GGUF)"; exit 1; }
for KV in int8 q4_0; do
  env "$@" $BIN serve --device vulkan \
    --model $GGUF --context 8192 --kv $KV \
    --threads 16 --cpu-set none --port 8099 \
    --set device.vram_budget_mib=13824 --set device.vram_governor=false --set device.expert_cache_mib=6144 \
    --set device.expert_profile=$PROFILE --set device.expert_adapt_every=128 \
    > $S/serve-$TAG-$KV.log 2>&1 &
  PID=$!
  until curl -s localhost:8099/health | grep -q '"status":"ok"'; do sleep 2; kill -0 $PID 2>/dev/null || { echo "serve died"; exit 1; }; done
  curl -s -X POST -H 'Content-Type: application/json' -d '{}' localhost:8099/load >/dev/null
  $BIN bench --url http://127.0.0.1:8099 --prompt-tokens 128 --gen 128 --reps 1 > /dev/null 2>&1
  $BIN bench --url http://127.0.0.1:8099 --prompt-tokens 512 --gen 64 --reps 1 > /dev/null 2>&1
  $BIN bench --url http://127.0.0.1:8099 --prompt-tokens 128 --gen 128 --reps 6 --output json > $S/res-$TAG-$KV-128.json 2>&1
  $BIN bench --url http://127.0.0.1:8099 --prompt-tokens 512 --gen 64 --reps 3 --output json > $S/res-$TAG-$KV-512.json 2>&1
  kill $PID; wait $PID 2>/dev/null; sleep 5
done
echo done-$TAG
