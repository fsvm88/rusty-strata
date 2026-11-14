"""Compares the llama.cpp trace (oracle_trace.c) with the engine trace (qwen2moe_oracle.rs `dump_trace`) at f32 precision.

Usage: compare_trace.py LLAMA_TRACE ENGINE_TRACE [--tol 1e-6]

Both files hold `name position v0 v1 ...` lines. Values are read as float64 and cast to float32 (so bit patterns are
compared, not decimal strings). For each (name, position) the last occurrence in a file is used (llama.cpp writes
`Qcur-N` before and after RoPE; the last one is the value the next node reads). Output: the number of tensors whose
f32 bits differ, then the first tensors in graph order (layer, then node order) with the count of differing elements
and the largest ulp distance, and the largest absolute difference among tensors that are not bit-identical.
Spec S17c-U12, tools/oracle/README.md section 8.
"""
import re
import sys

import numpy as np

NODE_ORDER = ["attn_norm", "Qcur", "Kcur", "Vcur", "kqv_out", "ffn_inp", "ffn_norm", "ffn_moe_logits", "ffn_moe_probs",
              "ffn_moe_weights", "ffn_moe_out", "ffn_shexp_gate_inp", "ffn_shexp_gate", "ffn_shexp", "ffn_shexp_out",
              "ffn_out", "l_out", "result_norm", "result_output"]


def load(path):
    d = {}
    for line in open(path):
        p = line.split()
        if len(p) >= 3:
            d[(p[0], int(p[1]))] = np.array([float(x) for x in p[2:]], dtype=np.float64).astype(np.float32)
    return d


def graph_key(name):
    m = re.match(r"(.*?)(?:-(\d+))?$", name)
    base, layer = m.group(1), (int(m.group(2)) if m.group(2) else 99)
    return (layer, NODE_ORDER.index(base) if base in NODE_ORDER else 50, name)


def main(argv):
    if len(argv) < 3:
        sys.exit("usage: compare_trace.py <a.trace> <b.trace> [--tol T] [--all]")
    tol = 1e-6
    if "--tol" in argv:
        i = argv.index("--tol")
        tol = float(argv[i + 1])
        del argv[i:i + 2]
    L, E = load(argv[1]), load(argv[2])
    keys = sorted(set(L) & set(E), key=lambda k: (graph_key(k[0]), k[1]))
    print("compared %d (name, position) pairs; only on one side: %d" % (len(keys), len(set(L) ^ set(E))))
    rows = []
    for k in keys:
        a, b = L[k], E[k]
        if a.shape != b.shape:
            rows.append((k, "shape", None, None))
            continue
        ndiff = int(np.sum(a.view(np.uint32) != b.view(np.uint32)))
        ulp = int(np.abs(a.view(np.int32).astype(np.int64) - b.view(np.int32).astype(np.int64)).max()) if ndiff else 0
        absd = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
        rows.append((k, ndiff, ulp, absd))
    bitdiff = [r for r in rows if r[1] != 0]
    print("pairs with any differing f32 bit: %d" % len(bitdiff))
    print("first pairs in graph order with differing bits:")
    for k, nd, ulp, absd in bitdiff[:10]:
        print("  %-20s pos %d  elements %3s  max ulp %s  max |diff| %s" % (k[0], k[1], nd, ulp, absd))
    big = [r for r in rows if isinstance(r[1], int) and r[3] is not None and r[3] > tol]
    print("pairs with |diff| > %g: %d; first: %s" % (tol, len(big), ", ".join("%s pos %d (%.3e)" % (r[0][0], r[0][1], r[3]) for r in big[:5]) or "none"))


if __name__ == "__main__":
    main(sys.argv)
