"""Generates testdata/tokenizer/pre_synth.json: llama.cpp ids over a tiny synthetic byte-level BPE vocabulary, for the
pre-tokenizer behaviours the Qwen vocabulary cannot show (S02-R017, S02-R018, S02-R019).

Why synthetic: the Qwen vocabulary (`tokenizer.ggml.merges`) has no digit merges and no whole-word tokens that BPE would
miss, so qwen2 and llama-bpe give identical ids on every real-vocab case (see the note in S02). This vocabulary makes the
split visible in the ids:
  * merges `1 2` and `12 3` exist: under llama-bpe the pre-token `123` (digit run of up to 3) merges to `123`; under
    qwen2 every digit is its own pre-token, so `12` and `123` never appear;
  * token `xy` exists with no merge that builds it: llama-bpe's `ignore_merges` emits `xy` whole, qwen2 gives `x`,`y`.

The GGUF is written here (key/value only, no tensors), read by llama.cpp's vocab-only loader, and its tokens and merges are
recorded in the JSON so the Rust test builds the same tokenizer from the same parts.

Usage: gen_pre_synth.py TOKENIZE_BATCH_BIN LLAMA_SRC_DIR WORKDIR OUT_JSON
  LLAMA_SRC_DIR is the llama.cpp root (the directory holding src/) that the libllama in TOKENIZE_BATCH_BIN was built from."""
import hashlib
import json
import os
import struct
import subprocess
import sys

# The command line is input: a wrong count fails with this usage line instead of an IndexError.
if not (4 <= len(sys.argv) - 1 <= 4):
    sys.exit("usage: gen_pre_synth.py <binary> <src-dir> <workdir> <out.json>")

sys.dont_write_bytecode = True

PRES = ["qwen35", "qwen2", "llama-bpe"]
TEXTS = [
    "", "1", "12", "123", "1234", "1234567", "12345678901", "a1 12 123", "ab", "ab ab", "xy", "a xy", "xyz", "xy1234",
    "ab12", "x y", "1 2", "12 3", "é́", "éb", " 123", "́a", "\n123\n", "  12", "!!123!!",
]


def byte_char(b):
    """GPT-2 bytes_to_unicode (S02-R003), written out independently of the Rust code."""
    bs = list(range(0x21, 0x7F)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    cs = bs[:]
    n = 0
    for x in range(256):
        if x not in bs:
            bs.append(x)
            cs.append(256 + n)
            n += 1
    return chr(cs[bs.index(b)])


def build_vocab():
    tokens = [byte_char(b) for b in range(256)]
    merges = ["1 2", "12 3", "a b"]
    for extra in ["12", "123", "ab", "xy"]:
        tokens.append(extra)
    return tokens, merges


def gguf_string(s):
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def gguf_kv(key, vtype, payload):
    return gguf_string(key) + struct.pack("<I", vtype) + payload


def write_gguf(path, tokens, merges, pre):
    kvs = [
        gguf_kv("general.architecture", 8, gguf_string("llama")),
        gguf_kv("llama.context_length", 4, struct.pack("<I", 128)),
        gguf_kv("llama.embedding_length", 4, struct.pack("<I", 8)),
        gguf_kv("llama.block_count", 4, struct.pack("<I", 1)),
        gguf_kv("llama.feed_forward_length", 4, struct.pack("<I", 8)),
        gguf_kv("llama.attention.head_count", 4, struct.pack("<I", 1)),
        gguf_kv("tokenizer.ggml.model", 8, gguf_string("gpt2")),
        gguf_kv("tokenizer.ggml.pre", 8, gguf_string(pre)),
        gguf_kv(
            "tokenizer.ggml.tokens",
            9,
            struct.pack("<IQ", 8, len(tokens)) + b"".join(gguf_string(t) for t in tokens),
        ),
        gguf_kv(
            "tokenizer.ggml.token_type",
            9,
            struct.pack("<IQ", 5, len(tokens)) + struct.pack("<%di" % len(tokens), *([1] * len(tokens))),
        ),
        gguf_kv(
            "tokenizer.ggml.merges",
            9,
            struct.pack("<IQ", 8, len(merges)) + b"".join(gguf_string(m) for m in merges),
        ),
        gguf_kv("tokenizer.ggml.eos_token_id", 4, struct.pack("<I", 0)),
    ]
    data = struct.pack("<4sIQQ", b"GGUF", 3, 0, len(kvs)) + b"".join(kvs)
    with open(path, "wb") as f:
        f.write(data)


def sha256_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    binary, src_dir, workdir, out_json = sys.argv[1:5]
    os.makedirs(workdir, exist_ok=True)
    tokens, merges = build_vocab()
    cases = []
    for pre in PRES:
        gguf = os.path.join(workdir, f"synth_{pre}.gguf")
        write_gguf(gguf, tokens, merges, pre)
        hexin = os.path.join(workdir, f"synth_{pre}.hex")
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
            "generator": "tools/oracle/gen_pre_synth.py (2026-10-29)",
            "oracle": "tools/oracle/tokenize_batch.c: llama_tokenize(vocab_only, add_special=false, parse_special=true)",
            "llama_src_sha256": {
                rel: sha256_file(os.path.join(src_dir, rel))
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
