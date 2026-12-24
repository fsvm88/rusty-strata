"""Generates testdata/tokenizer/nemochonk_corpus.json: texts with the ids llama.cpp's tokenizer gives for the Mistral 5 Nano
(`tekken-num3`) vocabulary (ADR 0057). Usage: gen_tekken_corpus.py TOKENIZE_BATCH_BIN MODEL.gguf OUT.json
`tokenize_batch` is tools/oracle/tokenize_batch.c (vocab only, parse_special 0, add_special 0)."""
import json
import os
import random
import subprocess
import sys
import tempfile

if len(sys.argv) != 4:
    sys.exit("usage: gen_tekken_corpus.py <tokenize_batch> <model.gguf> <out.json>")
BIN, MODEL, OUT = sys.argv[1:]
hand = ["", "Hello, world!", "  leading and trailing  ", "a\n\n\nb", "def f(x):\n\treturn x  # comment\n", "你好，世界", "مرحبا", "😀🚀🇺🇸",
 "é́ combining", " non-breaking space", "1234567890", "12 345 6789.0123", "1", "12", "123", "1234", "12345", "123456", "1234567", "٣٤٥٦٧ ١٢٣",
 "①②③ ⅷ ½", "MixedCASE_and-dashes", "HTTPServerError", "camelCaseWord", "snake_case_word", "ALLCAPS", "Title Case Words", "ǅ ǆ ß ŉ ǈ",
 "\r\n\r\n", "  ", "x" * 300, "世" * 200, "I'm you're we've she'll they'd don't 'S 'RE", "foo.bar(baz) { return 1; }", "$$ \\alpha + \\beta $$",
 "https://example.com/a?b=c&d=e#f", "ä̈b", "̀a", "̀", " ̀", "word\r\nword\r\n\r\nword", "trailing space ", "  \n  indented", "!!!", "!!!\n", " !!!",
 "path/to/file.rs", "a/b/c", "x // y /* z */", "ʰello ʲ modifier ˆ", "ꙮ ᚠᛇᚻ", "हिन्दी में परीक्षण", "한국어 테스트", "日本語のテキスト、テスト。",
 "[INST] hi [/INST]", "<s>x</s>", "[SYSTEM_PROMPT]a[/SYSTEM_PROMPT]", "a  b   c    d", "tab\tsep\tvalues", "\x1c\x1d\x1e\x1f", "Ünïcödé àccénts ñ"]
rng = random.Random(0x1352966)
pools = [list("abcxyzABCXYZ012 \t\n\r.,;:!?'\"()[]{}<>/\\-_+=*&^%$#@~`|"), [chr(c) for c in range(0x300, 0x370)], [chr(c) for c in range(0x4E00, 0x4E40)],
         [chr(c) for c in range(0x1F600, 0x1F640)], [chr(c) for c in range(0x0600, 0x0640)], [chr(c) for c in range(0x0900, 0x0940)],
         [chr(c) for c in range(0x0391, 0x03C9)], [chr(c) for c in range(0x0410, 0x0450)], list("0123456789٣٤٥①½"), [" ", " ", " ", "\u200b", "\ufeff", "\u3000", "\x0b", "\x0c", "\x85"]]
rand = []
for _ in range(400):
    pool = rng.choice(pools) + rng.choice(pools)[:12]
    rand.append("".join(rng.choice(pool) for _ in range(rng.randint(1, 40))))
texts = hand + rand
with tempfile.TemporaryDirectory() as d:
    inp = os.path.join(d, "in.hex")
    with open(inp, "w") as f:
        for t in texts:
            f.write(t.encode("utf-8").hex() + "\n")
    res = subprocess.run([BIN, MODEL, "0", inp, "0"], capture_output=True, text=True, env={**os.environ, "LD_LIBRARY_PATH": os.path.dirname(BIN)})
    if res.returncode != 0:
        sys.exit(res.stderr)
lines = res.stdout.split("\n")
if lines and lines[-1] == "":
    lines.pop()
assert len(lines) == len(texts), (len(lines), len(texts))
cases = [{"text": t, "ids": [int(x) for x in l.split()]} for t, l in zip(texts, lines)]
json.dump({"model": "Mistral 5 Nano (tekken-num3), llama.cpp tokenize_batch, parse_special=0, add_special=0", "cases": cases}, open(OUT, "w"), ensure_ascii=False, indent=0)
print(len(cases), "cases")
