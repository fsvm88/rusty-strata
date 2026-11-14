"""Generates testdata/tokenizer/pretok_variants.json: pre-token splits of the qwen2, llama-bpe and gpt-4o patterns (S02-R017,
S02-R018, S02-R020), computed with Python `regex` over the llama.cpp pattern text (the reference engine for S02-R004/R005, as in
gen_pretok.py). CI checks the Rust splitters against these splits without any model file.

The patterns are copied verbatim from llama-vocab.cpp (L383-390 qwen2, L284-291 llama-bpe, L443 gpt-4o; the C escapes are undone).
The generator asserts that the pieces concatenate back to each text. Usage: gen_pretok_variants.py OUT.json"""
import json
import random
import sys

import regex

# The command line is input: a wrong count fails with this usage line instead of an IndexError.
if not (1 <= len(sys.argv) - 1 <= 1):
    sys.exit("usage: gen_pretok_variants.py <out.json>")

sys.dont_write_bytecode = True

PATTERNS = {
    "qwen2": r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    # the second string of LLAMA_VOCAB_PRE_TYPE_GPT4O (llama-vocab.cpp L443): the case-aware word alternation written with lookaheads
    "gpt-4o": r"[^\r\n\p{L}\p{N}]?((?=[\p{L}])([^a-z]))*((?=[\p{L}])([^A-Z]))+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\r\n\p{L}\p{N}]?((?=[\p{L}])([^a-z]))+((?=[\p{L}])([^A-Z]))*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    "llama-bpe": r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
}

HAND = [
    "", " ", "\n", "  ", "a  b", " \n ", "\n\n\n", "a\r\n\r\nb", "x \n y", "trailing  ", "  lead", " x", "　あ",
    "1234", "1234567", "12 345 6789.0123", "٣٤٥ ١٢٣", "²³¹", "a1b22c333", "x=1e10",
    "I'm you're we've she'll they'd don't", "'S 'RE 'Ve 'LL 'D", "'s'", "''s", "'x", "'re're", "x'sy'tz'rey'vez'my'lly'd",
    "é", "áb", "́a", " ́x", "́", " ́", "hí̂!", "ä̈b", "_j é_j",
    "日本語のテキスト、テスト。", "中文，标点。", "😀😀 😀", "👍🏽", "🇺🇸🇫🇷", "👨‍👩‍👧", "!!! ???", " !!!\n\n",
    "foo.bar(baz) { return 1; }", "HelloWorld", "HELLO", "HELLOworld", "helloWorld", "McDonald's DON'T Don't", "ÀÉÎ", "ÀÉÎb", "éÉ", "日本語ABC日本語",
    "ǅa", "ᾈb", "aʰB", "AʰB", "path/to/file.txt\n/*", "a //b", "a.\n/\n", "x\u0301Y", "\u0301Ab", "1a2b3", "$HOME/x", "<|im_start|>user\nHi<|im_end|>",
]


def pool_random(rng, n):
    pool = (list("aZ09 \t\n\r.,'!?-_()") + ["́", "̈", " ", "日", "😀", "é", "٣", " ", "　", "\x85",
            "\x1c", "'s", "'re", "ll", "  ", "\r\n", "‍", "1234567", " ", "<|im_end|>"])
    return ["".join(rng.choice(pool) for _ in range(rng.randint(1, 24))) for _ in range(n)]


def main():
    out = sys.argv[1]
    rng = random.Random(20261029)
    texts = []
    for t in HAND + pool_random(rng, 1500):
        if t not in texts:
            texts.append(t)
    compiled = {k: regex.compile(v) for k, v in PATTERNS.items()}
    cases = []
    for t in texts:
        row = {"text": t}
        for k, pat in compiled.items():
            parts = [m.group(0) for m in pat.finditer(t)]
            assert "".join(parts) == t, f"{k} split does not cover {t!r}"
            row[k] = parts
        cases.append(row)
    doc = {
        "provenance": {
            "generator": "tools/oracle/gen_pretok_variants.py",
            "regex_module": regex.__version__,
            "patterns_from": "llama-vocab.cpp L383-390 (qwen2), L284-291 (llama-bpe), L443 (gpt-4o)",
            "seed": 20261029,
            "date": "2026-10-29 (gpt-4o added 2026-11-09)",
        },
        "patterns": PATTERNS,
        "cases": cases,
    }
    with open(out, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, separators=(",", ":"))
        f.write("\n")
    print("cases", len(cases))


if __name__ == "__main__":
    main()
