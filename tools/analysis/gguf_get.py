"""Print one string-valued KV of a GGUF file: gguf_get.py FILE KEY (e.g. tokenizer.chat_template)."""
import struct, sys

import sys
# The command line is input: a wrong count fails with this usage line instead of an IndexError.
if not (2 <= len(sys.argv) - 1 <= 2):
    sys.exit("usage: gguf_get.py <model.gguf> <key>")
f = open(sys.argv[1], 'rb')
rd = lambda fmt: struct.unpack('<' + fmt, f.read(struct.calcsize(fmt)))[0]
def rs():
    n = rd('Q'); return f.read(n)
SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
def skip(t):
    if t == 8: rs()
    elif t == 9:
        et = rd('I'); n = rd('Q')
        for _ in range(n): skip(et)
    else: f.seek(SZ[t], 1)
assert f.read(4) == b'GGUF'; rd('I'); nt = rd('Q'); nkv = rd('Q')
for _ in range(nkv):
    k = rs().decode(); t = rd('I')
    if k == sys.argv[2] and t == 8:
        sys.stdout.buffer.write(rs()); sys.exit(0)
    skip(t)
sys.exit(1)
