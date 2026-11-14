#!/usr/bin/env python3
"""Compares the llama.cpp trace (oracle_trace41.c) with the engine trace (moe_real_oracle.rs `dump_deepseek41_trace`).

Usage: compare_trace41.py LLAMA_TRACE ENGINE_TRACE

Both hold `name-layer position v0 v1 ...` lines. For each position, in graph order (layer, then node), prints the largest
relative difference (to the tensor's largest magnitude) of every compared tensor until `--all`, so the first layer where the two
diverge is visible. Spec S17i, tools/oracle/README.md section 13."""
import re, sys
import numpy as np

ORDER = ["engram_out", "attn_out", "hc_attn_post", "ffn_norm", "ffn_moe_weights", "ffn_moe_out", "ffn_shexp", "ffn_out", "l_out"]

def load(path):
    d = {}
    for line in open(path):
        p = line.split(" ", 2)
        if len(p) == 3:
            d[(p[0], int(p[1]))] = np.array(p[2].split(), dtype=np.float64)
    return d

if len(sys.argv) < 3:
    sys.exit("usage: compare_trace41.py <a.trace> <b.trace> [--all]")
a, b = load(sys.argv[1]), load(sys.argv[2])
show_all = "--all" in sys.argv
keys = sorted(set(a) & set(b), key=lambda k: (k[1], int(re.search(r"-(\d+)$", k[0]).group(1)) if re.search(r"-(\d+)$", k[0]) else 10**6, ORDER.index(k[0].rsplit("-", 1)[0]) if k[0].rsplit("-", 1)[0] in ORDER else 99))
missing = sorted(set(a) ^ set(b))
print(f"{len(keys)} tensors compared, {len(missing)} only on one side")
worst_pos = {}
for k in keys:
    x, y = a[k], b[k]
    if x.shape != y.shape:
        print("SHAPE", k, x.shape, y.shape); continue
    scale = max(np.abs(x).max(), 1e-30)
    err = np.abs(x - y).max() / scale
    pos = k[1]
    if show_all or err > 1e-3:
        print(f"pos {pos} {k[0]:>16}: max relative difference {err:.3e} (tensor scale {scale:.3e})")
        if not show_all:
            worst_pos.setdefault(pos, k[0])
