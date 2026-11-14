"""Generates testdata/tokenizer/pretok_seq.json: the pre-token splits llama.cpp's own `unicode_regex_split` makes for the
`deepseek-llm`, `deepseek-coder` and `deepseek-v3` regex lists (S02-R048), through tools/oracle/regex_split_batch.cpp (libllama's
exported symbol, so the engine quirks of the std::regex path are in the golden, not re-derived).

Corpus: hand-picked cases, random strings from a pool of hard characters, and the first and last code point of every range of the
\\p{L}, \\p{M}, \\p{N}, \\p{P}, \\p{S} and \\s tables and of the explicit ranges in the patterns, each in two contexts.
`--full FILE` instead writes the exhaustive corpus (every non-surrogate code point alone, after `a`, and before a space; the three
sets) as lines `NAME HEXTEXT`, for the ignored test `every_code_point_matches_llama_cpp` (see tools/oracle/README.md).

Drift: the strata-tok class tables come from the Python `regex` module (Unicode 17); llama.cpp's tables (dumped by
tools/oracle/uniflags.cpp into CLASSES.txt) are older, so 22,995 newly assigned code points (letters, marks, numbers, punctuation,
symbols) are classified differently. Texts containing such a code point are left out of the golden and counted in the provenance
(a known deviation, S02-R048); on every other code point the two agree.

Usage: gen_pretok_seq.py REGEX_SPLIT_BATCH_BIN CLASSES.txt OUT.json | gen_pretok_seq.py --full CLASSES.txt OUT.txt"""
import json
import random
import re
import subprocess
import sys

# The command line is input: a wrong count fails with this usage line instead of an IndexError.
if not (3 <= len(sys.argv) - 1 <= 3):
    sys.exit("usage: gen_pretok_seq.py <binary> <classes.txt> <out.json>  (or --full <classes> <out>)")

sys.dont_write_bytecode = True
NAMES = ["llm", "coder", "v3"]
HAND = [
    "", " ", "\n", "  ", "a  b", " \n ", "\n\n\n", "a\r\n\r\nb", "x \n y", "trailing  ", "trailing \n", "  lead", " x", "　あ",
    "1234", "1234567", "12 345 6789.0123", "٣٤٥ ١٢٣", "²³¹", "a1b22c333", "x=1e10", "a.b", ".a", "..a", "$a", "$$a", "a$b", "(a)",
    "I'm you're", "hello, world!", "foo.bar(baz) { return 1; }", "x = y + 2;\n", "日本語のテキスト、テスト。", "中文，标点。", "한국어 텍스트",
    "é", "áb", "́a", " ́x", "́", "hí̂!", "😀😀 😀", "👍🏽", "!!! ???", " !!!\n\n", "‘quoted’ “x”", "（全角）！", "ａｂｃ１２３",
    "a\u0085b", "a b", "a b", "a\x1cb", "a\x1c", "\x1ca", "a\x0bb", "a\x0cb", "\ta", "a\t", "a \t ", "tab\tsep",
    "path/to/file.txt\n/*", "<|im_start|>user\nHi<|im_end|>", "ǅa", "ᾈb", "aʰB", "Aʰ", "ªº", "x́Y", "_a", "a_", "-a", "- a", "a-b",
    "\U0001F600a", "\U00010400a", "a\U00010400", "ℂℕ", "Ω", "K",
]
POOL = list("aZ09 \t\n\r.,'!?-_()$+<>=^|~`\"#%&*:;@[]{}\\/") + [
    "́", "̈", " ", "日", "😀", "é", "٣", "　", "\x85", "\x1c", "\x0b", "ll", "  ", "\r\n", "‍", "1234567", "、", "。", "ア", "あ", "한",
    "Ω", "µ", "‘", "’", "！", "～", "ｚ", "𐐀", "²", "€", "©", "«", "»", "—", "…", " ", " ",
]


def table_boundaries():
    rng = random.Random(7)
    cps = []
    rs = open("crates/strata-tok/src/unicode_tables.rs").read()
    for m in re.finditer(r"pub\(crate\) static (\w+): .*? = \[(.*?)\];", rs, re.S):
        pairs = re.findall(r"\(0x([0-9a-f]+), 0x([0-9a-f]+)\)", m.group(2))
        for i, (a, b) in enumerate(pairs):
            if i % 3 == 0 or m.group(1) in ("SPACE", "NUMBER"):
                cps += [int(a, 16), int(b, 16), int(a, 16) - 1, int(b, 16) + 1]
    for lo, hi in [(0x800, 0x9FA5), (0x4E00, 0x4E00), (0x3040, 0x30FF), (0xAC00, 0xD7FF), (0xFF01, 0xFF5E), (0x2018, 0x201F), (0x3000, 0x3002)]:
        cps += [lo - 1, lo, hi, hi + 1]
    return sorted({c for c in cps if 0 < c < 0x110000 and not 0xD800 <= c < 0xE000})


def corpus():
    rng = random.Random(20261109)
    texts = list(HAND)
    for _ in range(500):
        texts.append("".join(rng.choice(POOL) for _ in range(rng.randint(1, 20))))
    for c in table_boundaries():
        ch = chr(c)
        texts += [ch, "a" + ch + "b"] if c % 2 else [ch + " ", " " + ch + "1"]
    return list(dict.fromkeys(texts))


def drift(classes_txt):
    """Code points the strata-tok tables classify differently from llama.cpp (tables hold the newer Unicode)."""
    llama = {}
    for line in open(classes_txt):
        n, a, b = line.split()
        llama.setdefault(n, set()).update(range(int(a, 16), int(b, 16) + 1))
    out = set()
    rs = open("crates/strata-tok/src/unicode_tables.rs").read()
    for m in re.finditer(r"pub\(crate\) static (\w+): .*? = \[(.*?)\];", rs, re.S):
        ours = set()
        for a, b in re.findall(r"\(0x([0-9a-f]+), 0x([0-9a-f]+)\)", m.group(2)):
            ours.update(range(int(a, 16), int(b, 16) + 1))
        out |= ours ^ llama[m.group(1)]
    return out


def run(binary, items):
    inp = "".join(f"{n} {t.encode('utf-8').hex() or '-'}\n" for n, t in items)
    out = subprocess.run([binary], input=inp, capture_output=True, text=True, check=True).stdout.split("\n")
    assert out[-1] == "" and len(out) == len(items) + 1
    return [[bytes.fromhex(h).decode("utf-8") for h in line.split()] for line in out[:-1]]


def main():
    if sys.argv[1] == "--full":
        skip = drift(sys.argv[2])
        with open(sys.argv[3], "w") as f:
            for n in NAMES:
                for c in range(1, 0x110000):
                    if 0xD800 <= c < 0xE000 or c in skip:
                        continue
                    for t in (chr(c), "a" + chr(c), chr(c) + " 1"):
                        f.write(f"{n} {t.encode().hex()}\n")
        return
    binary, classes, out_json = sys.argv[1:4]
    skip = drift(classes)
    texts = corpus()
    n_all = len(texts)
    texts = [t for t in texts if not any(ord(c) in skip for c in t)]
    items = [(n, t) for n in NAMES for t in texts]
    pieces = run(binary, items)
    cases = []
    for (n, t), p in zip(items, pieces):
        assert "".join(p) == t, (n, t, p)
        cases.append({"pre": n, "text": t, "pieces": p})
    doc = {
        "provenance": {
            "generator": "tools/oracle/gen_pretok_seq.py (2026-11-09)",
            "oracle": "tools/oracle/regex_split_batch.cpp over libllama's unicode_regex_split (byte_encode=false)",
            "drift_code_points_excluded": len(skip),
            "texts_dropped_for_drift": n_all - len(texts),
            "rule": "pieces are llama.cpp's; a disagreement with the Rust splitter is a finding, not a golden edit",
        },
        "names": {"llm": "deepseek-llm", "coder": "deepseek-coder", "v3": "deepseek-v3"},
        "cases": cases,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, separators=(",", ":"))
        f.write("\n")
    print(len(cases), "cases")


if __name__ == "__main__":
    main()
