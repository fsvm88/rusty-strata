#!/bin/bash
cd ~/src/local-setup/freshbench/rusty-strata-eval
M=/var/lib/strata/Strata-data/models/qwen4-35b-a3b/UD-Q5_K_XL/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf
label=gates-2026-12-08
rm -f results/.wd_killed
python3 rs_bench.py "$label" "$M" --phases qc,fresh,fresh2 --kv int8 --warm-passes 1 --start-timeout 900 --set device.vram_budget_mib=3072 --set device.expert_cache_mib=6144 >> "results/$label.log" 2>&1 &
pid=$!; $SCRATCH/wd_safe.sh $pid & wait $pid; echo "exit $? $(date +%T)" >> "results/$label.log"
