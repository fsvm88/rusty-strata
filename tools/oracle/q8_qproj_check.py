"""Recomputes a Q8_0 projection of layer 0 (`blk.0.attn_q.weight` style, with its F32 bias) from the GGUF's own weights
and the traced input (`attn_norm-0`, bit-identical in the engine and llama.cpp, S17c-U12), with two accumulation orders and
two activation rules, and counts the f32 elements that differ from llama.cpp's bias-added projection at one position.

Usage: q8_qproj_check.py MODEL.gguf LLAMA_TRACE POS WEIGHT BIAS LLAMA_NODE
  e.g. q8_qproj_check.py s12.gguf s12.llama_trace 0 blk.0.attn_q.weight blk.0.attn_q.bias Qcur-0
  llama.cpp writes Qcur-N four times per token (matmul output, bias-added, two views); the bias-added one is occurrence 1
  (occurrences 1 and 2 are bitwise equal), and the last is the post-RoPE node.
Orders: `engine` = sequential sum over blocks of (d_w*d_x) * int_dot; `llama` = llama.cpp's AVX2 Q8_0 dot: 8 lanes of 4
products, acc = fma(d, lane, acc), then hsum_float_8. Rules: `engine` = d = f16(amax/127), q = round-half-away(x / d);
`llama` = d = f16(amax/127), q = round-half-even(x * (127/amax)) (AVX2 quantize_row_q8_0).
"""
import struct
import sys

import numpy as np


def read_gguf(path):
    f = open(path, "rb").read()
    off = 8
    ntens, nkv = struct.unpack_from("<QQ", f, off)
    off += 16

    def rstr():
        nonlocal off
        n, = struct.unpack_from("<Q", f, off)
        off += 8
        s = f[off:off + n].decode()
        off += n
        return s

    def rval(t):
        nonlocal off
        if t == 8:
            return rstr()
        if t == 9:
            et, cnt = struct.unpack_from("<IQ", f, off)
            off += 12
            return [rval(et) for _ in range(cnt)]
        fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}[t]
        v, = struct.unpack_from(fmt, f, off)
        off += struct.calcsize(fmt)
        return v

    for _ in range(nkv):
        rstr()
        t, = struct.unpack_from("<I", f, off)
        off += 4
        rval(t)
    tinfos = {}
    for _ in range(ntens):
        name = rstr()
        nd, = struct.unpack_from("<I", f, off)
        off += 4
        dims = struct.unpack_from("<%dQ" % nd, f, off)
        off += 8 * nd
        ty, toff = struct.unpack_from("<IQ", f, off)
        off += 12
        tinfos[name] = (dims, ty, toff)
    return f, (off + 31) // 32 * 32, tinfos


def main(argv):
    if len(argv) - 1 < 6:
        sys.exit("usage: q8_qproj_check.py <model.gguf> <trace> <position> <w-name> <b-name> <node>")
    gguf, trace, pos, wname, bname, node = argv[1], argv[2], int(argv[3]), argv[4], argv[5], argv[6]
    f, data0, tinfos = read_gguf(gguf)
    dims, ty, toff = tinfos[wname]
    assert ty == 8, "weight must be Q8_0"
    cols, rows = dims[0], dims[1]
    nb = cols // 32
    qw = np.zeros((rows, nb, 32), dtype=np.int64)
    dw = np.zeros((rows, nb), dtype=np.float32)
    p = data0 + toff
    for r in range(rows):
        for b in range(nb):
            dw[r, b] = np.float32(struct.unpack_from("<e", f, p)[0])
            qw[r, b] = np.frombuffer(f, dtype=np.int8, count=32, offset=p + 2)
            p += 34
    boff = tinfos[bname][2]
    bias = np.frombuffer(f, dtype="<f4", count=rows, offset=data0 + boff).astype(np.float32)
    x = None
    for line in open(trace):
        q = line.split()
        if q[0] == "attn_norm-0" and int(q[1]) == pos:
            x = np.array([float(v) for v in q[2:]], dtype=np.float64).astype(np.float32)
            break
    occ = []
    for line in open(trace):
        q = line.split()
        if q[0] == node and int(q[1]) == pos:
            occ.append(np.array([float(v) for v in q[2:]], dtype=np.float64).astype(np.float32))
    want = occ[1]  # the bias-added node, before RoPE

    def act(rule):
        ds, qs = [], []
        for blk in x.reshape(-1, 32):
            amax = np.float32(np.max(np.abs(blk)))
            d32 = np.float32(amax / np.float32(127.0))
            if rule == "engine":
                idv = np.float32(1.0) / d32 if d32 != 0 else np.float32(0)
                q = [int(np.floor(abs(float(v) * float(idv)) + 0.5)) * (1 if v >= 0 else -1) for v in blk]
            else:
                idv = np.float32(np.float32(127.0) / amax) if amax != 0 else np.float32(0)
                q = [int(round(float(np.float32(v * idv)))) for v in blk]
            ds.append(np.float32(np.float16(d32)))
            qs.append(np.array(q, dtype=np.int64))
        return ds, qs

    def dot(order, dx, qx):
        out = np.zeros(rows, dtype=np.float32)
        for r in range(rows):
            if order == "engine":
                s = np.float32(0)
                for b in range(nb):
                    dall = np.float32(dw[r, b] * dx[b])
                    s = np.float32(s + np.float32(dall * np.float32(int(np.dot(qw[r, b], qx[b])))))
                out[r] = s
            else:
                acc = np.zeros(8, dtype=np.float32)
                for b in range(nb):
                    dd = np.float32(dw[r, b] * dx[b])
                    lanes = (qw[r, b] * qx[b]).reshape(8, 4).sum(axis=1)
                    for j in range(8):
                        acc[j] = np.float32(float(dd) * float(lanes[j]) + float(acc[j]))
                res = [np.float32(acc[k + 4] + acc[k]) for k in range(4)]
                out[r] = np.float32(np.float32(res[0] + res[2]) + np.float32(res[1] + res[3]))
        return out

    for order in ("engine", "llama"):
        for rule in ("engine", "llama"):
            dx, qx = act(rule)
            got = np.float32(dot(order, dx, qx) + bias)
            nd = int(np.sum(got.view(np.uint32) != want.view(np.uint32)))
            print("order %-6s activation rule %-6s: differing f32 elements vs llama's %s at position %d: %d of %d"
                  % (order, rule, node, pos, nd, want.size))


if __name__ == "__main__":
    main(sys.argv)
