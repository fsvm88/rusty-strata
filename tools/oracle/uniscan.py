"""S02 Unicode drift scan: compare upstream's Python tokenizer with llama.cpp's on every code point.
Each code point cp is tested inside the text 'x'+chr(cp)+'x'; chunks of N pairs are compared in one llama-tokenize call
and bisected on mismatch. Usage: uniscan.py LLAMA_TOKENIZE_BIN > report.txt"""
import sys, json, subprocess, os, tempfile
sys.dont_write_bytecode = True
sys.path.insert(0, '/var/lib/strata/strata/tools')
import strata_tokenizer as ST

# The command line is input: a wrong count fails with this usage line instead of an IndexError.
if not (1 <= len(sys.argv) - 1 <= 1):
    sys.exit("usage: uniscan.py <model.gguf>")
t = '/var/lib/strata/Strata-data/packs/swift-iq2_xs/tokenizer'
vocab = json.load(open(t + '/vocab.json')); toks = [None] * len(vocab)
for s, i in vocab.items(): toks[i] = s
tk = ST.Tokenizer(toks, open(t + '/merges.txt', encoding='utf-8').read().split('\n'), json.load(open(t + '/token_type.json')))
M = '/var/lib/strata/Strata-data/models/swift-IQ2_XS/Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf'
BIN = sys.argv[1]
env = {**os.environ, 'LD_LIBRARY_PATH': os.path.dirname(BIN)}

def llama(text):
    with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False, encoding='utf-8', newline='') as f:
        f.write(text); fn = f.name
    out = subprocess.run([BIN, '-m', M, '--ids', '--no-bos', '-f', fn], capture_output=True, text=True, env=env).stdout.strip()
    os.unlink(fn)
    return json.loads(out) if out else []

def same(cps):
    text = ''.join('x' + chr(c) + 'x' for c in cps)
    return tk.encode(text, parse_special=False) == llama(text)

def bisect(cps, bad):
    if len(cps) == 1:
        bad.append(cps[0]); return
    h = len(cps) // 2
    for part in (cps[:h], cps[h:]):
        if not same(part): bisect(part, bad)

cps = [c for c in range(0x110000) if not (0xD800 <= c < 0xE000)]
bad = []
N = 4096
for i in range(0, len(cps), N):
    chunk = cps[i:i + N]
    if not same(chunk): bisect(chunk, bad)
    print('progress', i, len(bad), file=sys.stderr, flush=True)
print('code points scanned', len(cps), 'mismatches', len(bad))
for c in bad[:200]:
    import unicodedata
    print('U+%04X' % c, unicodedata.category(chr(c)), unicodedata.name(chr(c), '?'))
