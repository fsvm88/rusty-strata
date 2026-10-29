"""Writes the SentencePiece (`llama`) fixtures of S02-R041/R042 and their llama.cpp goldens.

Synthetic mode (default) writes into `--out-dir` (testdata/tokenizer):
  spm_synth.gguf          vocabulary-only GGUF, `tokenizer.ggml.add_space_prefix` absent (default true)
  spm_synth_nopref.gguf   the same vocabulary with `tokenizer.ggml.add_space_prefix = false`
  spm_synth.json          llama.cpp goldens: encode (tokenize_batch) and decode (detokenize_batch) for both files

Real mode (`--real GGUF --real-inp INP`) writes `spm_real.json` next to them: goldens for the lines of the `.inp` file
shipped with llama.cpp (`models/ggml-vocab-llama-spm.gguf.inp`). The GGUF itself is not copied anywhere.

The vocabulary is built to show the rules of S02-R025..R036 in the ids (see the comments on `build_vocab`). Every string is
written into the JSON, so the Rust test needs no llama.cpp. The oracle of record is llama.cpp: a disagreement with the Rust
code is a finding, not a reason to edit a golden.

Usage:
  gen_spm_synth.py TOKENIZE_BATCH DETOKENIZE_BATCH LLAMA_SRC_DIR OUT_DIR WORKDIR
  gen_spm_synth.py TOKENIZE_BATCH DETOKENIZE_BATCH LLAMA_SRC_DIR OUT_DIR WORKDIR --real GGUF --real-inp INP
TOKENIZE_BATCH / DETOKENIZE_BATCH are the binaries built from tools/oracle/{tokenize,detokenize}_batch.c against the
libllama of the tree in LLAMA_SRC_DIR (tools/oracle/README.md section 9)."""

import hashlib
import json
import os
import random
import struct
import subprocess
import sys

sys.dont_write_bytecode = True

SEED = 20261029
NORMAL, UNKNOWN, CONTROL, USER_DEFINED, UNUSED, BYTE = 1, 2, 3, 4, 5, 6
GGUF_U32, GGUF_I32, GGUF_F32, GGUF_BOOL, GGUF_STRING, GGUF_ARRAY = 4, 5, 6, 7, 8, 9
SOURCES = ("src/llama-vocab.cpp", "src/unicode.cpp", "src/unicode.h", "src/llama-vocab.h")


def build_vocab():
    """(text, token type, score) in id order.

    Rules shown by the ids:
      * ids 0-2 are <unk> (UNKNOWN), <s> and </s> (CONTROL); 3..258 are the 256 byte tokens <0x00>..<0xFF>.
      * `wx` and `xyz` are USER_DEFINED: on `wxyz` the longer `xyz` wins over the earlier-starting `wx` (S02-R029).
      * `ab` and `bc` have the same score: on `abc` the leftmost pair `ab` merges first (S02-R030 tie).
      * `uv` has score -0.0 and `vw` has 0.0: C compares them equal, so on `uvw` the leftmost `uv` merges (a total_cmp
        comparison would merge `vw`).
      * `</` and `s>` merge to `</s>`, which is a CONTROL token: plain `</s>` gives id 2 with parse_special off too.
      * `pq` (-1) and `qr` (-5) with `pqr` (-6) give the path that the scores choose.
      * Unused tokens and a plain-character alphabet, so that byte fallback is needed for `é`, CJK, emoji and `\\n`.
    """
    toks = [
        ("<unk>", UNKNOWN, 0.0),
        ("<s>", CONTROL, 0.0),
        ("</s>", CONTROL, 0.0),
    ]
    toks += [("<0x%02X>" % b, BYTE, 0.0) for b in range(256)]
    toks += [
        ("<|user|>", USER_DEFINED, 0.0),
        ("<|sys|>", CONTROL, 0.0),
        ("wx", USER_DEFINED, 0.0),
        ("xyz", USER_DEFINED, 0.0),
        ("<unused1>", UNUSED, 0.0),
        ("<unused2>", UNUSED, 0.0),
        ("▁", NORMAL, -1.0),
    ]
    for ch in "abcdefghijklmnopqrstuvwxyz0123456789<>/.":
        toks.append((ch, NORMAL, -10.0))
    toks += [
        ("▁t", NORMAL, -3.0),
        ("▁the", NORMAL, -4.0),
        ("▁a", NORMAL, -4.5),
        ("he", NORMAL, -3.5),
        ("th", NORMAL, -3.0),
        ("in", NORMAL, -4.0),
        ("ab", NORMAL, -10.0),
        ("bc", NORMAL, -10.0),
        ("uv", NORMAL, -0.0),
        ("vw", NORMAL, 0.0),
        ("xy", NORMAL, -1.0),
        ("pq", NORMAL, -1.0),
        ("qr", NORMAL, -5.0),
        ("pqr", NORMAL, -6.0),
        ("</", NORMAL, -2.0),
        ("s>", NORMAL, -2.0),
        ("▁▁", NORMAL, -2.5),
        ("aa", NORMAL, -7.0),
    ]
    return toks


CORPUS_FIXED = [
    "", " ", "  ", "   ", "a", " a", "a ", " a ", "ab", "abc", "bc", "abcd", "uvw", "pqr", "pqrs", "wxyz", "xyz", "wx",
    "xy", "</s>", "</s></s>", "a</s>b", "<s>", "<s>a", "a<s>", "<s> a", "<s>  a", "<s><s>", "<|user|>hi", "hi<|user|>",
    "<|sys|>x", "<unk>", "<unused1>", "<0x41>", "\n", "a\nb", "\n\n", "\t", " \t ", "a\tb", "\r\n", "x\n\ny",
    "é", "é a", "中文", "\U0001F600", "é", "▁", "▁▁a", "the cat", "the  cat",
    "THE", "the the the", "abcabcabc", "a" * 300, "ab" * 100, "aa" * 9, " x", "  ", "a\u0000b",
    "<|user|><|user|>", "<s></s>", "x" * 50 + " " + "y" * 50, "pq qr pqr", "tttttt", "hehe in the",
]
ALPHABET = ["a", "b", "c", "u", "v", "w", "x", "y", "z", "p", "q", "r", "s", " ", "  ", "\n", "\t", "é", "中",
            "\U0001F600", "́", "▁", "<", "/", ">", "0", "<s>", "</s>", "<|user|>", "wx", "xyz", "ab", "bc",
            "uv", "vw", "pq", "qr"]


def random_strings(n):
    rng = random.Random(SEED)
    out = []
    for _ in range(n):
        k = rng.randrange(1, 25)
        out.append("".join(rng.choice(ALPHABET) for _ in range(k)))
    return out


def random_id_seqs(n_ids, n):
    """Id sequences for detokenize: uniform over the vocabulary, plus targeted sequences (S02-R034/R035)."""
    rng = random.Random(SEED + 1)
    out = []
    for _ in range(n):
        k = rng.randrange(0, 12)
        out.append([rng.randrange(n_ids) for _ in range(k)])
    return out


def targeted_id_seqs(toks):
    index = {t: i for i, (t, _, _) in enumerate(toks)}
    b = lambda v: index["<0x%02X>" % v]
    t = lambda s: index[s]
    return [
        [b(0x20), t("a")],                       # space byte first: stripped (R035)
        [b(0x20), b(0x20), t("a")],              # two space bytes: only the first is stripped
        [t("<unused1>"), t("a")],                # UNUSED contributes nothing (R034)
        [t("<unused1>"), t("▁a")],          # first token empty, so the next one is not stripped (R035)
        [t("▁a")],                          # NORMAL with the marker: stripped
        [t("▁the"), t("▁a")],
        [t("<s>"), t("▁a")],                # CONTROL kept as text
        [t("<|user|>"), t("▁▁")],      # USER_DEFINED kept raw
        [t("<unk>")],                            # UNKNOWN kept as text
        [b(0xC3), b(0xA9)],                      # e-acute from two byte tokens
        [b(0xE4), b(0xB8)],                      # incomplete UTF-8 (raw bytes kept)
        [b(0x0A), b(0x41)],
        [],
    ]


def gguf_str(s):
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def gguf_kv(key, vtype, payload):
    return gguf_str(key) + struct.pack("<I", vtype) + payload


def gguf_array(etype, items):
    return struct.pack("<IQ", etype, len(items)) + b"".join(items)


def write_gguf(path, toks, add_space_prefix):
    kvs = [
        gguf_kv("general.architecture", GGUF_STRING, gguf_str("llama")),
        gguf_kv("llama.context_length", GGUF_U32, struct.pack("<I", 128)),
        gguf_kv("llama.embedding_length", GGUF_U32, struct.pack("<I", 8)),
        gguf_kv("llama.block_count", GGUF_U32, struct.pack("<I", 1)),
        gguf_kv("llama.feed_forward_length", GGUF_U32, struct.pack("<I", 8)),
        gguf_kv("llama.attention.head_count", GGUF_U32, struct.pack("<I", 1)),
        gguf_kv("tokenizer.ggml.model", GGUF_STRING, gguf_str("llama")),
        gguf_kv("tokenizer.ggml.tokens", GGUF_ARRAY, gguf_array(GGUF_STRING, [gguf_str(t) for t, _, _ in toks])),
        gguf_kv("tokenizer.ggml.scores", GGUF_ARRAY, gguf_array(GGUF_F32, [struct.pack("<f", s) for _, _, s in toks])),
        gguf_kv("tokenizer.ggml.token_type", GGUF_ARRAY, gguf_array(GGUF_I32, [struct.pack("<i", ty) for _, ty, _ in toks])),
        gguf_kv("tokenizer.ggml.bos_token_id", GGUF_U32, struct.pack("<I", 1)),
        gguf_kv("tokenizer.ggml.eos_token_id", GGUF_U32, struct.pack("<I", 2)),
    ]
    if add_space_prefix is not None:
        kvs.append(gguf_kv("tokenizer.ggml.add_space_prefix", GGUF_BOOL, struct.pack("<?", add_space_prefix)))
    data = struct.pack("<4sIQQ", b"GGUF", 3, 0, len(kvs)) + b"".join(kvs)
    with open(path, "wb") as f:
        f.write(data)


def sha256_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def run_tokenize(binary, gguf, parse_special, add_special, texts, workdir, tag):
    hexin = os.path.join(workdir, f"{tag}.hex")
    with open(hexin, "w") as f:
        for t in texts:
            f.write(t.encode("utf-8").hex() + "\n")
    out = subprocess.run(
        [binary, gguf, str(parse_special), hexin, str(add_special)], capture_output=True, text=True, check=True
    ).stdout
    lines = out.split("\n")
    assert lines[-1] == "" and len(lines) == len(texts) + 1, "tokenize_batch line count"
    return [[int(x) for x in line.split()] for line in lines[:-1]]


def run_detokenize(binary, gguf, seqs, workdir, tag):
    idin = os.path.join(workdir, f"{tag}.ids")
    with open(idin, "w") as f:
        for s in seqs:
            f.write(" ".join(str(i) for i in s) + "\n")
    out = subprocess.run([binary, gguf, idin], capture_output=True, text=True, check=True).stdout
    lines = out.split("\n")
    assert lines[-1] == "" and len(lines) == len(seqs) + 1, "detokenize_batch line count"
    return lines[:-1]


def provenance(src_dir, extra):
    p = {
        "generator": "tools/oracle/gen_spm_synth.py (2026-10-29)",
        "oracle": "tools/oracle/tokenize_batch.c (llama_tokenize, vocab_only) and tools/oracle/detokenize_batch.c "
        "(llama_detokenize, remove_special=false, unparse_special=true), built against the libllama of the llama.cpp tree below",
        "llama_src_sha256": {rel: sha256_file(os.path.join(src_dir, rel)) for rel in SOURCES},
        "rule": "llama.cpp's answers are the goldens; a disagreement with the Rust tokenizer is a finding, not a golden edit",
    }
    p.update(extra)
    return p


def synthetic(binaries, src_dir, out_dir, workdir):
    tokenize_bin, detok_bin = binaries
    toks = build_vocab()
    fixed = CORPUS_FIXED
    texts = fixed + random_strings(200)
    seqs = targeted_id_seqs(toks) + random_id_seqs(len(toks), 200)
    files = {}
    for name, pref in (("spm_synth.gguf", None), ("spm_synth_nopref.gguf", False)):
        path = os.path.join(out_dir, name)
        write_gguf(path, toks, pref)
        files[name] = path
    doc = {
        "provenance": provenance(
            src_dir,
            {
                "vocab_tokens": len(toks),
                "files": {n: {"sha256": sha256_file(p), "bytes": os.path.getsize(p)} for n, p in files.items()},
                "seed": SEED,
                "note": "encode: add_special/parse_special as in each case; decode: remove_special=false, unparse_special=true",
            },
        ),
        "encode": [],
        "decode": [],
    }
    for name, path in files.items():
        tag = name.replace(".", "_")
        by = {}
        for parse in (0, 1):
            for add in (0, 1):
                # add_special is only checked on a subset: the BOS rule is one behaviour, not a per-string property
                subset = texts if add == 0 else texts[: len(fixed)]
                by[(parse, add)] = run_tokenize(tokenize_bin, path, parse, add, subset, workdir, f"{tag}_{parse}{add}")
        for i, t in enumerate(texts):
            case = {"file": name, "text": t, "p0": by[(0, 0)][i], "p1": by[(1, 0)][i]}
            if i < len(fixed):
                case["p0a1"] = by[(0, 1)][i]
                case["p1a1"] = by[(1, 1)][i]
            doc["encode"].append(case)
        out = run_detokenize(detok_bin, path, seqs, workdir, tag + "_detok")
        for s, h in zip(seqs, out):
            doc["decode"].append({"file": name, "ids": s, "hex": h})
    write_json(os.path.join(out_dir, "spm_synth.json"), doc)
    for name, path in files.items():
        print(name, sha256_file(path), os.path.getsize(path))
    print("encode cases", len(doc["encode"]), "decode cases", len(doc["decode"]))


def real(binaries, src_dir, out_dir, workdir, gguf, inp):
    tokenize_bin, _ = binaries
    with open(inp, "rb") as f:
        raw = f.read()
    texts = raw.decode("utf-8").split("\n")
    if texts and texts[-1] == "":
        texts = texts[:-1]
    doc = {
        "provenance": provenance(
            src_dir,
            {
                "gguf_sha256": sha256_file(gguf),
                "gguf_bytes": os.path.getsize(gguf),
                "inp_sha256": hashlib.sha256(raw).hexdigest(),
                "note": "the GGUF is llama.cpp's models/ggml-vocab-llama-spm.gguf; the test is gated on STRATA_TEST_SPM_GGUF "
                "and checks gguf_sha256 before comparing",
            },
        ),
        "encode": [],
    }
    by = {}
    for parse in (0, 1):
        for add in (0, 1):
            by[(parse, add)] = run_tokenize(tokenize_bin, gguf, parse, add, texts, workdir, f"real_{parse}{add}")
    for i, t in enumerate(texts):
        doc["encode"].append({"text": t, "p0": by[(0, 0)][i], "p1": by[(1, 0)][i], "p0a1": by[(0, 1)][i], "p1a1": by[(1, 1)][i]})
    write_json(os.path.join(out_dir, "spm_real.json"), doc)
    print("real encode cases", len(doc["encode"]))


def write_json(path, doc):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, separators=(",", ":"))
        f.write("\n")


def main():
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tokenize_batch")
    ap.add_argument("detokenize_batch")
    ap.add_argument("llama_src_dir")
    ap.add_argument("out_dir")
    ap.add_argument("workdir")
    ap.add_argument("--real", metavar="GGUF", help="real-vocabulary mode: vocabulary-only GGUF (not copied)")
    ap.add_argument("--real-inp", metavar="INP", help="the .inp file that goes with --real")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    os.makedirs(a.workdir, exist_ok=True)
    binaries = (a.tokenize_batch, a.detokenize_batch)
    if a.real:
        if not a.real_inp:
            ap.error("--real needs --real-inp")
        real(binaries, a.llama_src_dir, a.out_dir, a.workdir, a.real, a.real_inp)
    else:
        synthetic(binaries, a.llama_src_dir, a.out_dir, a.workdir)


if __name__ == "__main__":
    main()
