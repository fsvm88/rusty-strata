"""Checks llama.cpp's RoPE rounding (spec S17c-U12) on one traced node: the bias-added query (or key) before RoPE, and
the node after RoPE, at one position, from the llama.cpp trace (oracle_trace.c).

Usage: rope_fma_check.py LLAMA_TRACE POS NAME HEAD_DIM
NAME is e.g. `Qcur-0`; HEAD_DIM is the rotated width (`n_rot`, here equal to the head dimension, NEOX pairing, base 10000).
llama writes the node before RoPE and after it under the same name; the script tries each earlier occurrence as the
pre-RoPE input and reports how many f32 elements a rotation variant gets wrong. `plain` is two roundings per product
(the engine's `rope_text`), `fma` is `fma(x0, c, -(x1*s))` and `fma(x0, s, x1*c)`, the form GCC contracts to in
llama.cpp's compiled rope. cos and sin are glibc's cosf and sinf; the angle is `pos * theta_scale^i` in f32, as ggml.
"""
import ctypes
import sys

import numpy as np

libm = ctypes.CDLL("libm.so.6")
for fn in ("cosf", "sinf"):
    getattr(libm, fn).restype = ctypes.c_float
    getattr(libm, fn).argtypes = [ctypes.c_float]
libm.powf.restype = ctypes.c_float
libm.powf.argtypes = [ctypes.c_float, ctypes.c_float]


def occurrences(path, name, pos):
    out = []
    for line in open(path):
        p = line.split()
        if p[0] == name and int(p[1]) == pos:
            out.append(np.array([float(v) for v in p[2:]], dtype=np.float64).astype(np.float32))
    return out


def rotate(x, hd, cs, mode):
    half = hd // 2
    y = x.copy()
    for o in range(0, x.size, hd):
        for i, (c, s) in enumerate(cs):
            x0, x1 = np.float32(x[o + i]), np.float32(x[o + i + half])
            if mode == "plain":
                a = np.float32(np.float32(x0 * c) - np.float32(x1 * s))
                b = np.float32(np.float32(x0 * s) + np.float32(x1 * c))
            else:
                a = np.float32(float(x0) * float(c) + float(np.float32(-(x1 * s))))
                b = np.float32(float(x0) * float(s) + float(np.float32(x1 * c)))
            y[o + i], y[o + i + half] = a, b
    return y


def main(argv):
    if len(argv) - 1 < 4:
        sys.exit("usage: rope_fma_check.py <trace> <position> <tensor> <head-dim>")
    path, pos, name, hd = argv[1], int(argv[2]), argv[3], int(argv[4])
    occ = occurrences(path, name, pos)
    post = occ[-1]
    theta_scale = np.float32(libm.powf(np.float32(10000.0), np.float32(-2.0 / hd)))
    theta, cs = np.float32(pos), []
    for i in range(hd // 2):
        if i:
            theta = np.float32(theta * theta_scale)
        cs.append((np.float32(libm.cosf(theta)), np.float32(libm.sinf(theta))))
    print("%s at token %d: %d occurrences; the last is the post-RoPE node" % (name, pos, len(occ)))
    for k, x in enumerate(occ[:-1]):
        res = []
        for mode in ("plain", "fma"):
            got = rotate(x, hd, cs, mode)
            res.append("%s %d of %d" % (mode, int(np.sum(got.view(np.uint32) != post.view(np.uint32))), post.size))
        print("  occurrence %d as RoPE input: differing elements after rotation: %s" % (k, ", ".join(res)))


if __name__ == "__main__":
    main(sys.argv)
