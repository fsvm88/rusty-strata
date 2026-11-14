"""Generates testdata/tokenizer/pre_synth_gpt4o.json: llama.cpp ids of the `gpt-4o` pre-tokenizer over a tiny synthetic byte-level
BPE vocabulary (S02-R047). Same method as gen_pre_synth.py (vocabulary-only GGUF, libllama's llama_tokenize through
tokenize_batch), with a vocabulary whose merges make the case-aware word split visible in the ids:
  * `Hello`, `World` and `HELLO` are built by merges, and the merge `o W` (higher priority than any of them) would join them across
    the word boundary of `HelloWorld` if the pre-tokenizer did not split there: `gpt-4o` splits `Hello|World`, `qwen2` does not;
  * `McDonald's` shows the trailing-contraction and the optional-prefix rules.

Usage: gen_pre_synth_gpt4o.py TOKENIZE_BATCH_BIN LLAMA_SRC_DIR WORKDIR OUT_JSON
(reuses the GGUF writer of gen_pre_synth.py)."""
import importlib.util
import json
import os
import subprocess
import sys

# The command line is input: a wrong count fails with this usage line instead of an IndexError.
if not (4 <= len(sys.argv) - 1 <= 4):
    sys.exit("usage: gen_pre_synth_gpt4o.py <binary> <src-dir> <workdir> <out.json>")

sys.dont_write_bytecode = True
here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("gen_pre_synth", os.path.join(here, "gen_pre_synth.py"))
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

PRES = ["gpt-4o", "qwen2"]
TEXTS = [
    "", "Hello", "HelloWorld", "Hello World", "HELLO", "HELLOWorld", "HELLOworld", "helloWorld", "Hello,World", "hello World",
    "McDonald's", "DON'T", "Don't", "x'S", "'s", " 's", "Hello's", "HELLO'S", "HELLOLL'LL", "a'", "ÀÉÎ", "ÀÉÎb", "éÉ", "日本語ABC日本語",
    "1234", "Hello123", "$Hello", "-World", "\nHello", "\n\nHello", "Hello\n\n", "a.\n/\n", "path/to/File.txt", "x́Y", "́Ab",
    "  Hello", "Hello  ", " H", "H ", "oW", "oWorld", "HelloW", "HeLLo",
]


def build_vocab():
    tokens = [base.byte_char(b) for b in range(256)]
    # merges, in priority order; ids follow the extra tokens appended below in the order they are first built
    merges = ["o W", "H e", "He l", "Hel l", "Hell o", "W o", "Wo r", "Wor l", "Worl d", "H E", "HE L", "HEL L", "HELL O"]
    extra = ["oW", "He", "Hel", "Hell", "Hello", "Wo", "Wor", "Worl", "World", "HE", "HEL", "HELL", "HELLO"]
    return tokens + extra, merges


def main():
    binary, src_dir, workdir, out_json = sys.argv[1:5]
    os.makedirs(workdir, exist_ok=True)
    tokens, merges = build_vocab()
    cases = []
    for pre in PRES:
        gguf = os.path.join(workdir, f"synth4o_{pre}.gguf")
        base.write_gguf(gguf, tokens, merges, pre)
        hexin = os.path.join(workdir, f"synth4o_{pre}.hex")
        with open(hexin, "w") as f:
            for t in TEXTS:
                f.write(t.encode("utf-8").hex() + "\n")
        out = subprocess.run([binary, gguf, "1", hexin], capture_output=True, text=True, check=True).stdout
        lines = out.split("\n")
        assert lines[-1] == "" and len(lines) == len(TEXTS) + 1
        for i, line in enumerate(lines[:-1]):
            if pre == PRES[0]:
                cases.append({"text": TEXTS[i], "ids": {}})
            cases[i]["ids"][pre] = [int(x) for x in line.split()]
    doc = {
        "provenance": {
            "generator": "tools/oracle/gen_pre_synth_gpt4o.py (2026-11-09)",
            "oracle": "tools/oracle/tokenize_batch.c: llama_tokenize(vocab_only, add_special=false, parse_special=true)",
            "llama_src_sha256": {
                rel: base.sha256_file(os.path.join(src_dir, rel))
                for rel in ("src/llama-vocab.cpp", "src/unicode.cpp", "src/unicode.h", "src/llama-vocab.h")
            },
            "rule": "ids are llama.cpp's; a disagreement with the Rust tokenizer is a finding, not a golden edit",
        },
        "tokens": tokens,
        "merges": merges,
        "cases": cases,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, separators=(",", ":"))
        f.write("\n")
    for c in cases:
        print(repr(c["text"]), c["ids"])


if __name__ == "__main__":
    main()
