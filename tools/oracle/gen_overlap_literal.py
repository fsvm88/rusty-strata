"""S02-O9 golden: overlapping special literals, llama.cpp's answers (tokenizer_st_partition, llama-vocab.cpp).

llama.cpp splits raw text by its special literals in the order of its special cache (sorted by text length, longest
first, with an unstable std::sort), and each literal claims every occurrence in the raw fragments left by the literals
before it. So when two literals overlap, the one that sorts first wins the overlap, wherever it starts. The order of
equal-length literals is the sort's output, which llama.cpp does not fix in its source; this writes vocabularies that
expose it, and records llama.cpp's ids for them.

For each case it writes testdata/tokenizer/overlap/<name>.gguf (a byte-level BPE vocabulary, pre `qwen2`, with CONTROL
specials) and overlap.json: the texts and the ids tokenize_batch (`parse_special` = 1, `add_special` = 0) gives for each
file. Cases: the pair `PQRST`/`STUVW` (overlap `ST`), with the pair's lower id on the first or the second literal, and 3
or 30 other specials (up to and past the 16 elements where the sort is an insertion sort); and a mixed-length overlap
`ab`/`bcde`.

Usage: gen_overlap_literal.py TOKENIZE_BATCH_BIN OUT_DIR
"""
import json
import os
import struct
import subprocess
import sys

# The command line is input: a wrong count fails with this usage line instead of an IndexError.
if not (2 <= len(sys.argv) - 1 <= 3):
    sys.exit("usage: gen_overlap_literal.py <binary> <out-dir> [spm]")

sys.dont_write_bytecode = True

TEXTS = [
    "PQRSTUVW",
    "STUVWPQRST",
    "aPQRSTUVWb",
    "PQRSTVW",
    "STPQRSTUVW",
    "PQRSTSTUVW",
    "Z0001PQRSTUVWZ0002",
    "PQRST",
    "STUVW",
    "PQRSTQRST",
    "STUVWSTUVW",
    "abcde",
    "xabcdey",
    "ababcde",
    "a<unk>PQRSTUVW",
    "<unk>",
]


def gs(s):
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def kv(key, vtype, payload):
    return gs(key) + struct.pack("<I", vtype) + payload


def bytechar(b):
    """GPT-2 bytes_to_unicode (S02-R003), written out here."""
    bs = list(range(0x21, 0x7F)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    cs = bs[:]
    n = 0
    for x in range(256):
        if x not in bs:
            bs.append(x)
            cs.append(256 + n)
            n += 1
    return chr(cs[bs.index(b)])


def write_gguf(path, tokens, types):
    kvs = [
        kv("general.architecture", 8, gs("llama")),
        kv("llama.context_length", 4, struct.pack("<I", 128)),
        kv("llama.embedding_length", 4, struct.pack("<I", 8)),
        kv("llama.block_count", 4, struct.pack("<I", 1)),
        kv("llama.feed_forward_length", 4, struct.pack("<I", 8)),
        kv("llama.attention.head_count", 4, struct.pack("<I", 1)),
        kv("tokenizer.ggml.model", 8, gs("gpt2")),
        kv("tokenizer.ggml.pre", 8, gs("qwen2")),
        kv("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, len(tokens)) + b"".join(gs(t) for t in tokens)),
        kv("tokenizer.ggml.token_type", 9, struct.pack("<IQ", 5, len(types)) + struct.pack("<%di" % len(types), *types)),
        kv("tokenizer.ggml.merges", 9, struct.pack("<IQ", 8, 0)),
        kv("tokenizer.ggml.eos_token_id", 4, struct.pack("<I", 0)),
    ]
    with open(path, "wb") as f:
        f.write(struct.pack("<4sIQQ", b"GGUF", 3, 0, len(kvs)) + b"".join(kvs))


def write_gguf_spm(path, tokens, types):
    """A SentencePiece (`llama`) vocabulary with scores: the 256 byte tokens are `<0xXX>` (type BYTE, 6), the
    specials CONTROL (3). No merges are needed: an unmatched character falls back to its byte token."""
    scores = [0.0] * len(tokens)
    kvs = [
        kv("general.architecture", 8, gs("llama")),
        kv("llama.context_length", 4, struct.pack("<I", 128)),
        kv("llama.embedding_length", 4, struct.pack("<I", 8)),
        kv("llama.block_count", 4, struct.pack("<I", 1)),
        kv("llama.feed_forward_length", 4, struct.pack("<I", 8)),
        kv("llama.attention.head_count", 4, struct.pack("<I", 1)),
        kv("tokenizer.ggml.model", 8, gs("llama")),
        kv("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, len(tokens)) + b"".join(gs(t) for t in tokens)),
        kv("tokenizer.ggml.scores", 9, struct.pack("<IQ", 6, len(scores)) + struct.pack("<%df" % len(scores), *scores)),
        kv("tokenizer.ggml.token_type", 9, struct.pack("<IQ", 5, len(types)) + struct.pack("<%di" % len(types), *types)),
        kv("tokenizer.ggml.bos_token_id", 4, struct.pack("<I", 0)),
        kv("tokenizer.ggml.eos_token_id", 4, struct.pack("<I", 0)),
    ]
    with open(path, "wb") as f:
        f.write(struct.pack("<4sIQQ", b"GGUF", 3, 0, len(kvs)) + b"".join(kvs))


def cases():
    """(name, specials in id order after the 256 byte tokens), each special a (text, token type) pair. CONTROL (3)
    unless stated; UNKNOWN (2) is included for the case that checks llama.cpp's cache (S02-R007)."""
    fill = lambda n: [(f"Z{k:04d}", 3) for k in range(n)]  # 5 characters, no letter in common with the pair
    ctl = lambda lst: [(s, 3) for s in lst]
    out = []
    for n in (3, 16, 17, 30, 64):
        out.append((f"pair_ab_f{n}", fill(n) + ctl(["PQRST", "STUVW"])))
        out.append((f"pair_ba_f{n}", fill(n) + ctl(["STUVW", "PQRST"])))
    out.append(("mixed_len", ctl(["ab", "bcde"])))
    out.append(("mixed_len_rev", ctl(["bcde", "ab"])))
    # an UNKNOWN literal is in llama.cpp's special cache and matches with parse_special (llama-vocab.cpp:3029, 3256)
    out.append(("unknown_pair", [("<unk>", 2)] + ctl(["PQRST", "STUVW"])))
    return out


def main():
    binary, out_dir = sys.argv[1], sys.argv[2]
    spm = len(sys.argv) > 3 and sys.argv[3] == "spm"
    os.makedirs(out_dir, exist_ok=True)
    if spm:
        base = [f"<0x{b:02X}>" for b in range(256)]
        base_types = [6] * 256
    else:
        base = [bytechar(b) for b in range(256)]
        base_types = [1] * 256
    doc = {
        "provenance": {
            "generator": "tools/oracle/gen_overlap_literal.py" + (" spm" if spm else ""),
            "oracle": "tools/oracle/tokenize_batch.c: llama_tokenize(vocab_only, add_special=0, parse_special=1)",
            "rule": "ids are llama.cpp's; a disagreement with the Rust tokenizer is a finding, not a golden edit",
        },
        "cases": [],
    }
    hexin = os.path.join(out_dir, "texts.hex")
    with open(hexin, "w") as f:
        for t in TEXTS:
            f.write(t.encode("utf-8").hex() + "\n")
    for name, specials in cases():
        tokens = base + [s for s, _ in specials]
        types = base_types + [ty for _, ty in specials]
        gguf = os.path.join(out_dir, f"{name}.gguf")
        (write_gguf_spm if spm else write_gguf)(gguf, tokens, types)
        out = subprocess.run([binary, gguf, "1", hexin], capture_output=True, text=True, check=True).stdout
        lines = out.split("\n")
        assert lines[-1] == "" and len(lines) == len(TEXTS) + 1
        doc["cases"].append({
            "file": f"{name}.gguf",
            "specials": [s for s, _ in specials],
            "texts": [
                {"text": t, "ids": [int(x) for x in line.split()]}
                for t, line in zip(TEXTS, lines[:-1])
            ],
        })
    os.remove(hexin)
    with open(os.path.join(out_dir, "overlap.json"), "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
