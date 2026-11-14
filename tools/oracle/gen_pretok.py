"""Generates testdata/tokenizer/pretok.json: expected pre-tokenizer splits (regex findall of the qwen35 pattern, the
reference engine) for hand-picked and seeded random strings, plus an FNV digest of the L/M/N/space class bits of every
code point. Usage: gen_pretok.py OUT.json"""
import sys, json, random, regex
sys.dont_write_bytecode = True
sys.path.insert(0, '/var/lib/strata/strata/tools')
import strata_tokenizer as ST

# The command line is input: a wrong count fails with this usage line instead of an IndexError.
if not (1 <= len(sys.argv) - 1 <= 1):
    sys.exit("usage: gen_pretok.py <out.json>")
pat = regex.compile(ST.QWEN35_PATTERN)
hand = ["Hello, world!", "I'm you're we've she'll they'd don't 'S 'RE 'Ve 'LL", "a  b   c", "  lead", "trail  ", " \n ", "\n\n\n", "a\r\nb\r\n\r\nc", "x \n y", "   \n", "a \t b",
        "1234", "a1b2", "-12", ".5", "foo.bar(baz)", "!!! ???", " !!!\n\n", "!\r\n\r\nz", "́a", "áb", "!́", " ́x", "_j́", "日本語 テスト", "😀😀 😀", "'", "'s'", "'ss", "'re're", "  x", "a  b", "\x1c\x1dx", "a\x85\x85", " ", "", "  ", "\t", "　　あ"]
rng = random.Random(7)
pool = list("aZ09 \t\n\r.,'!?-_") + ["́", " ", "日", "😀", "é", "٣", " ", "\x85", "\x1c", "'s", "'re", "ll", "  ", "\r\n"]
rand = [''.join(rng.choice(pool) for _ in range(rng.randint(1, 24))) for _ in range(1500)]
cases = [{"text": t, "parts": pat.findall(t)} for t in hand + rand]
# class digest: FNV-1a over one byte per non-surrogate code point: bit0 L, bit1 M, bit2 N, bit3 space
h = 0xcbf29ce484222325
cl, cm, cn, cs = (regex.compile(p) for p in (r"\p{L}", r"\p{M}", r"\p{N}", r"\s"))
for c in range(0x110000):
    if 0xD800 <= c < 0xE000: continue
    ch = chr(c)
    b = (cl.fullmatch(ch) is not None) | ((cm.fullmatch(ch) is not None) << 1) | ((cn.fullmatch(ch) is not None) << 2) | ((cs.fullmatch(ch) is not None) << 3)
    h ^= b; h = (h * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
json.dump({"provenance": {"generator": "tools/oracle/gen_pretok.py", "regex_module": regex.__version__, "pattern": ST.QWEN35_PATTERN, "date": "2026-10-28", "seed": 7},
           "class_digest_fnv1a": "0x%016x" % h, "cases": cases}, open(sys.argv[1], "w"), ensure_ascii=False)
print("cases", len(cases), "digest", hex(h))
