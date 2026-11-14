"""Generates testdata/tokenizer/pre_golden.json: llama.cpp token ids for the qwen35, qwen2 and llama-bpe pre-tokenizers
over one fixed corpus (S02-R017, S02-R018, S02-R019; S17-R005 provenance).

Each pre name gets its own vocabulary-only copy of the same Qwen GGUF (tools/oracle/gguf_pre_vocab.py rewrites only
`tokenizer.ggml.pre`), so the vocabulary is identical and only the pre-tokenizer differs. Ids come from
tools/oracle/tokenize_batch.c (libllama, vocab_only, add_special=false, i.e. `llama-tokenize --ids --no-bos`).

Usage: gen_pre_golden.py TOKENIZE_BATCH_BIN LLAMA_SRC_DIR SOURCE_GGUF WORKDIR OUT_JSON
  LLAMA_SRC_DIR is the llama.cpp source tree the libllama in TOKENIZE_BATCH_BIN was built from (for provenance hashes).
  WORKDIR is a scratch directory outside the repo (vocabulary copies and input files are written there)."""
import hashlib
import json
import os
import random
import subprocess
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf_pre_vocab  # noqa: E402

# The command line is input: a wrong count fails with this usage line instead of an IndexError.
if not (5 <= len(sys.argv) - 1 <= 5):
    sys.exit("usage: gen_pre_golden.py <binary> <src-dir> <source> <workdir> <out.json>")

PRES = ["qwen35", "qwen2", "llama-bpe"]

HAND = [
    "", " ", "  ", "\n", "\r\n", "\n\n\n", " \n ", "a\r\n\r\nb", "x \n y", "a  b", "a \t b", "\t\t", "trailing  ", "  lead",
    " x", "a b", "　あ", "   y", "​z", "﻿bom", "\x1c\x1dx", "a\x85\x85", "a\rb\rc",
    "0123456789", "1234", "12 345 6789.0123", "٣٤٥ ١٢٣", "²³¹", "½ ⅷ", "a1b22c333", "-12", ".5", "x=1e10",
    "I'm you're we've she'll they'd don't", "I'M YOU'RE 'S 'T 'RE 'VE 'M 'LL 'D", "'s'", "''s", "'x", "'t'", "'ss", "'re're",
    "don't stop", "it's", "x'sy'tz'rey'vez'my'lly'd",
    "日本語のテキスト、テスト。", "中文，标点。", "漢字ひらがなカタカナ", "한국어 테스트", "हिन्दी में परीक्षण", "مرحبا بالعالم",
    "😀", "😀😀 😀", "👍🏽", "🇺🇸🇫🇷", "👨‍👩‍👧", "❤️", "𝔘𝔫𝔦𝔠𝔬𝔡𝔢",
    "é", "áb", "́a", " ́x", "́", " ́", "hí̂!", "ä̈b", "_j é_j", "x̀́y",
    "!!!", "?!", ".\n", "...\"", "(\"", "$5", "a_b", "`x`", "foo.bar(baz) { return 1; }", "https://example.com/a?b=c&d=e#f",
    "def f(x):\n\treturn x  # comment\n", "<|im_start|>user\nHi<|im_end|>", "<think>\nx\n</think>", "<|im_star",
    "<|endoftext|>", "a<tool_call>b</tool_call>c", "<|im_start|><|im_start|>",
]


def pool_random(rng, n):
    pool = (list("aZ09 \t\n\r.,'!?-_()") + ["́", "̈", " ", "日", "😀", "é", "٣", " ", "　", "\x85",
            "\x1c", "'s", "'re", "ll", "  ", "\r\n", "‍", "Ǆ", "ǅ", "ß", " ", "<|im_end|>", "<think>"])
    return ["".join(rng.choice(pool) for _ in range(rng.randint(1, 24))) for _ in range(n)]


def corpus():
    rng = random.Random(20261029)
    texts = []
    for t in HAND + pool_random(rng, 200):
        if t not in texts:
            texts.append(t)
    return texts


def run(binary, model, parse_special, texts, workdir, tag):
    path = os.path.join(workdir, f"in_{tag}.hex")
    with open(path, "w") as f:
        for t in texts:
            f.write(t.encode("utf-8").hex() + "\n")
    out = subprocess.run([binary, model, "1" if parse_special else "0", path], capture_output=True, text=True, check=True)
    lines = out.stdout.split("\n")
    assert lines[-1] == "" and len(lines) == len(texts) + 1, "one output line per input line"
    return [[int(x) for x in line.split()] for line in lines[:-1]]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    binary, src_dir, source, workdir, out_json = sys.argv[1:6]
    os.makedirs(workdir, exist_ok=True)
    texts = corpus()
    copies = {}
    for pre in PRES:
        dst = os.path.join(workdir, f"vocab_{pre}.gguf")
        digest, original, written = gguf_pre_vocab.write_vocab_copy(source, dst, pre)
        copies[pre] = {"path": dst, "sha256": digest, "original_pre": original}
    cases = [{"text": t, "parse_special": ps, "ids": {}} for ps in (True, False) for t in texts]
    for pre in PRES:
        for ps in (True, False):
            got = run(binary, copies[pre]["path"], ps, texts, workdir, f"{pre}_{int(ps)}")
            sel = [c for c in cases if c["parse_special"] == ps]
            for c, ids in zip(sel, got):
                c["ids"][pre] = ids
    # control: the file as shipped (pre=qwen35, no rewrite) must agree with its own vocabulary copy
    shipped = run(binary, source, True, texts, workdir, "shipped_1")
    for c, ids in zip([c for c in cases if c["parse_special"]], shipped):
        assert c["ids"]["qwen35"] == ids, "vocabulary copy disagrees with the shipped file"
    src_hashes = {
        rel: sha256_file(os.path.join(src_dir, rel))
        for rel in ("src/llama-vocab.cpp", "src/unicode.cpp", "src/unicode.h", "src/llama-vocab.h")
    }
    doc = {
        "provenance": {
            "generator": "tools/oracle/gen_pre_golden.py (corpus seed 20261029, 2026-10-29)",
            "oracle": "tools/oracle/tokenize_batch.c: llama_tokenize(vocab_only, add_special=false, parse_special=flag)",
            "source_gguf": os.path.basename(source),
            "source_gguf_bytes": os.path.getsize(source),
            "vocab_copies": {k: {"sha256": v["sha256"], "original_pre": v["original_pre"]} for k, v in copies.items()},
            "llama_src_sha256": src_hashes,
            "rule": "ids are llama.cpp's; a disagreement with the Rust tokenizer is a finding, not a golden edit",
        },
        "cases": cases,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, separators=(",", ":"))
        f.write("\n")
    print("texts", len(texts), "cases", len(cases), "pres", PRES)


if __name__ == "__main__":
    main()
