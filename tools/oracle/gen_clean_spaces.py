#!/usr/bin/env python3
"""Generates `testdata/tokenizer/clean_spaces.json` (S02-O6).

The expected outputs come from `tools/oracle/clean_spaces.c`, which is llama.cpp's `clean_spaces` block copied
verbatim out of `llama_vocab::impl::tokenizer_decode` (`third_party/llama.cpp/src/llama-vocab.cpp` L3835-3901 of the
upstream checkout) and compiled standalone. `crates/strata-tok/tests/clean_spaces.rs` drives the same strings through
`Tokenizer::decode` on a `llama-bpe` tokenizer and asserts these bytes.

    python3 tools/oracle/gen_clean_spaces.py [--cc cc] [--seed 7]
"""
import argparse
import json
import random
import struct
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
C_SRC = ROOT / "tools/oracle/clean_spaces.c"
OUT = ROOT / "testdata/tokenizer/clean_spaces.json"

CURATED = [
    "",
    "a",
    "?",
    " ",
    "  ",
    "Hello, world!",
    "Hello , world !",
    "a ? b",
    "a ! b",
    "a . b",
    "a , b",
    "a ?? b",
    "a ?. b",
    "a . . b",
    "a  ?  b",
    "end ?",
    " ?",
    " .",
    "x? ? y",
    "it ' s",
    "it 's",
    "we 're here",
    "they 've gone",
    "I 'll go",
    "it 't work",
    "he 'd go",
    "x ' y",
    " ' ",
    "a ' b ' c",
    "a 'b' c",
    " 's",
    " 'm",
    " 're",
    " 've",
    " 't",
    " 'd",
    " 'll",
    " 'x",
    " '",
    "a '",
    "'s",
    " 's '",
    "a're b've c'll d't e'd",
    "MiXeD CaSe ? Yes !",
    "line\nbreak ? no",
    "tab\there . dot",
    "h\u00e9llo ? x",
    "caf\u00e9 , na\u00efve",
    "emoji \U0001f600 ? ok",
    "\u4e2d\u6587 ? \u6d4b\u8bd5",
    "a\u00a0? b",  # NBSP is not an ASCII space
    "a\r\n? b",
    "1,000 ? yes",
    "the capital of France is ?",
    "def f(x): return x , y .",
]

ALPHABET = list("ab '.,?!smlr evdtxyzSMLREVDT0123\n")


def corpus(seed: int, n: int) -> list[str]:
    rng = random.Random(seed)
    out = list(CURATED)
    # systematic: a space before each of the four punctuation marks, with and without a preceding body
    for body in ("", "a", "ab", "1", "x y"):
        for p in "?!.,":
            out.append(f"{body} {p}")
            out.append(f"{body} {p} {body}")
    # systematic: space + apostrophe + each letter / each pair
    for c in "abcdefghijklmnopqrstuvwxyz' ":
        out.append(f"x '{c}")
        out.append(f"x '{c} ")
    for c in "aeiou":
        for d in "elta":
            out.append(f"x '{c}{d} y")
    # random strings over an alphabet that exercises the passes
    for _ in range(n):
        k = rng.randrange(0, 24)
        out.append("".join(rng.choice(ALPHABET) for _ in range(k)))
    return out


def run_oracle(cc: str, texts: list[str]) -> list[bytes]:
    blob = b"".join(struct.pack("<I", len(t.encode())) + t.encode() for t in texts)
    with tempfile.TemporaryDirectory() as td:
        exe = Path(td) / "clean_spaces"
        subprocess.run([cc, "-O2", "-o", str(exe), str(C_SRC)], check=True)
        proc = subprocess.run([str(exe)], input=blob, check=True, capture_output=True)
    data = proc.stdout
    out, i = [], 0
    for _ in texts:
        (n,) = struct.unpack_from("<I", data, i)
        i += 4
        out.append(data[i:i + n])
        i += n
    assert i == len(data), "trailing bytes from the oracle"
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cc", default="cc")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--random", type=int, default=400)
    args = ap.parse_args()

    texts = corpus(args.seed, args.random)
    cleaned = run_oracle(args.cc, texts)
    cases = [{"text": t, "cleaned": c.decode()} for t, c in zip(texts, cleaned)]
    doc = {
        "provenance": {
            "generator": "tools/oracle/gen_clean_spaces.py",
            "oracle": "tools/oracle/clean_spaces.c (llama.cpp llama-vocab.cpp L3835-3901, copied verbatim)",
            "source": "third_party/llama.cpp in the upstream Strata checkout (read-only)",
            "date": "2026-11-01",
            "seed": args.seed,
            "random_cases": args.random,
        },
        "cases": cases,
    }
    OUT.write_text(json.dumps(doc, ensure_ascii=False) + "\n")
    print(f"{len(cases)} cases -> {OUT}")


if __name__ == "__main__":
    main()
