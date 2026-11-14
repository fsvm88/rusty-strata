import struct, sys, collections, re

import sys
# The command line is input: a wrong count fails with this usage line instead of an IndexError.
if not (1 <= len(sys.argv) - 1 <= 1):
    sys.exit("usage: gguf_dump.py <model.gguf>")
f = open(sys.argv[1], 'rb')
def rd(fmt):
    s = struct.calcsize(fmt); return struct.unpack('<'+fmt, f.read(s))[0]
def rstr():
    n = rd('Q'); return f.read(n).decode('utf-8', 'replace')
T = {0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
def val(t):
    if t == 8: return rstr()
    if t == 9:
        et = rd('I'); n = rd('Q')
        return [val(et) for _ in range(n)] if n < 64 or et == 8 and n < 0 else ('<array %d of type %d>' % (n, skip(et, n)))
    return rd(T[t])
def skip(et, n):
    if et == 8:
        for _ in range(n): rstr()
    else: f.seek(struct.calcsize(T[et])*n, 1)
    return et
assert f.read(4) == b'GGUF'
ver = rd('I'); nt = rd('Q'); nkv = rd('Q')
print('version', ver, 'tensors', nt, 'kv', nkv)
for _ in range(nkv):
    k = rstr(); t = rd('I'); v = val(t)
    s = repr(v); print(k, '=', s[:200])
ts = []
for _ in range(nt):
    n = rstr(); nd = rd('I'); dims = [rd('Q') for _ in range(nd)]; ty = rd('I'); off = rd('Q'); ts.append((n, dims, ty, off))
print('---tensors')
g = collections.OrderedDict()
for n, d, ty, o in ts:
    key = re.sub(r'\.\d+\.', '.N.', n)
    g.setdefault(key, []).append((d, ty))
for k, v in g.items(): print(len(v), k, v[0][0], 'type', v[0][1], 'types', sorted(set(x[1] for x in v)))
