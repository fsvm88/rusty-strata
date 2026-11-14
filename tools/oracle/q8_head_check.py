"""Reconstructs the Q8_0 output head (output.weight, read from the GGUF) on llama.cpp's and the engine's traced
`result_norm` at one position, and attributes the logit difference to the int8 values or to the f16 block scales
(spec S17c-U12, tools/oracle/README.md section 8). Usage: q8_head_check.py MODEL.gguf BASE POS, where BASE is the
prefix of BASE.llama_trace, BASE.engine_trace and BASE.llama_body (the llama logits, one line per token).
Only the output tensor is read; it must be Q8_0 with 32-value blocks."""
import sys, struct, math
import numpy as np

# The command line is input: a wrong count fails with this usage line instead of an IndexError.
if not (3 <= len(sys.argv) - 1 <= 3):
    sys.exit("usage: q8_head_check.py <model.gguf> <trace-base> <position>")
gguf, base, POS = sys.argv[1], sys.argv[2], int(sys.argv[3])
# ---- minimal GGUF reader: output.weight (Q8_0) only
f = open(gguf, "rb").read()
off = 4
ver, = struct.unpack_from("<I", f, off); off += 4
ntens, nkv = struct.unpack_from("<QQ", f, off); off += 16
def rstr():
    global off
    n, = struct.unpack_from("<Q", f, off); off += 8
    s = f[off:off+n].decode(); off += n
    return s
SIZES = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
def rval(t):
    global off
    if t == 8: return rstr()
    if t == 9:
        et, cnt = struct.unpack_from("<IQ", f, off); off += 12
        return [rval(et) for _ in range(cnt)] if et != 8 else [rval(8) for _ in range(cnt)]
    fmt = {0:"<B",1:"<b",2:"<H",3:"<h",4:"<I",5:"<i",6:"<f",7:"<?",10:"<Q",11:"<q",12:"<d"}[t]
    v, = struct.unpack_from(fmt, f, off); off += struct.calcsize(fmt)
    return v
for _ in range(nkv):
    k = rstr(); t, = struct.unpack_from("<I", f, off); off += 4
    rval(t)
tinfos = {}
for _ in range(ntens):
    name = rstr(); nd, = struct.unpack_from("<I", f, off); off += 4
    dims = struct.unpack_from("<%dQ" % nd, f, off); off += 8*nd
    ty, toff = struct.unpack_from("<IQ", f, off); off += 12
    tinfos[name] = (dims, ty, toff)
align = 32
data0 = (off + align - 1) // align * align
dims, ty, toff = tinfos["output.weight"]
assert ty == 8, ty
cols, rows = dims[0], dims[1]
nb = cols // 32
W = np.zeros((rows, cols), dtype=np.float32)
p = data0 + toff
for r in range(rows):
    for b in range(nb):
        d, = struct.unpack_from("<e", f, p); qs = np.frombuffer(f, dtype=np.int8, count=32, offset=p+2)
        W[r, b*32:(b+1)*32] = np.float32(d) * qs.astype(np.float32)
        p += 34
def quant(x, rule):
    d_list, q_list = [], []
    for blk in x.reshape(-1, 32):
        amax = np.float32(np.max(np.abs(blk)))
        d32 = np.float32(amax / np.float32(127.0))
        d16 = np.float32(np.float16(d32))
        if rule == "llama":
            idv = np.float32(np.float32(127.0) / amax) if amax != 0 else np.float32(0)
            q = np.array([round(float(v) * float(idv)) for v in blk], dtype=np.float32)
        else:
            idv = np.float32(1.0) / d32 if d32 != 0 else np.float32(0)
            q = np.array([math.floor(abs(float(v) * float(idv)) + 0.5) * (1 if v >= 0 else -1) for v in blk], dtype=np.float32)
        d_list.append(d16); q_list.append(q)
    return d_list, q_list
def head(d_list, q_list):
    out = np.zeros(rows, dtype=np.float64)
    for bi in range(nb):
        qw = W[:, bi*32:(bi+1)*32].astype(np.float64)
        out += (qw @ q_list[bi].astype(np.float64)) * float(d_list[bi])
    return out
# llama reference logits and the traced result_norm (llama and engine)
def logits_of(path, name):
    for line in open(path):
        p = line.split()
        if p[0] == name and int(p[1]) == POS:
            return np.array([float(x) for x in p[2:]], dtype=np.float64)
lg = [list(map(float, l.split())) for l in open(base + ".llama_body") if l.strip()][POS]
xl = logits_of(base + ".llama_trace", "result_norm")
xe = logits_of(base + ".engine_trace", "result_norm")
print("reconstructed head (llama input, llama rule) vs llama logits: max diff %.3e" % np.max(np.abs(head(*quant(xl, "llama")) - np.array(lg))))
print("reconstructed head (engine input, engine rule) vs llama logits: max diff %.3e" % np.max(np.abs(head(*quant(xe, "engine")) - np.array(lg))))
dl, ql = quant(xl, "llama"); de, qe = quant(xe, "engine")
print("block scales llama %s engine %s" % ([hex(np.float16(v).view(np.uint16)) for v in dl], [hex(np.float16(v).view(np.uint16)) for v in de]))
# attribution: which of the two quantities (int8 values q, f16 block scales d) carries the difference
A = head(de, qe); B = head(dl, ql); C = head(de, ql); D = head(dl, qe)
lgv = np.array(lg)
for lab, v in (("engine q, engine d (engine output)", A), ("llama q, llama d (reconstructed llama)", B),
               ("llama q, engine d", C), ("engine q, llama d", D)):
    print("%-40s max diff vs llama logits %.3e" % (lab, np.max(np.abs(v - lgv))))
