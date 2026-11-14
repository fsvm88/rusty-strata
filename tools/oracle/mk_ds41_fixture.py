#!/usr/bin/env python3
"""Writes testdata/oracle/deepseek41_synth_<case>_f32.txt from oracle_rows output (tools/oracle/README.md, section 13).
Usage: mk_ds41_fixture.py CASE GGUF TOKENS POSITIONS BODY OUT LLAMA_SHA DATE"""
import hashlib, sys

# The command line is input: a wrong count fails with this usage line instead of an IndexError.
if not (8 <= len(sys.argv) - 1 <= 8):
    sys.exit("usage: mk_ds41_fixture.py <case> <gguf> <tokens> <positions> <body> <out> <sha> <date>")
case, gguf, tokens, positions, body, out, sha, date = sys.argv[1:9]
descr = {
    "base": "tiny random deepseek41 (plain), seed 41 (common::tiny_deepseek41_opts, case base)",
    "yarn": "tiny random deepseek41 (YaRN factor 4 over 64), seed 43 (common::tiny_deepseek41_opts, case yarn)",
}[case]
data = open(gguf, "rb").read()
rows = [l for l in open(body) if l.strip()]
n_vocab = len(rows[0].split())
hdr = f"""# deepseek41 synthetic oracle output (spec S17i-R010, ADR 0005, ADR 0024 addendum). Regenerate with tools/oracle/README.md section 13; do not edit by hand.
# model: {descr}, 6 layers with compress ratios 0 2 2 1 1 0 (kv sources 1 3, index sources 1 3 4), 4 hyper-connection streams, vocab {n_vocab}, 4 heads of 64 (16 rotated), window 16, indexer 2 x 32 keeping 3, candidate groups of 2 keeping 3 (source layer 3), n-gram embedding on layers 1 and 3 (3-grams, 2 heads per order, rows of 8), 8 experts with 2 used + 1 shared
# gguf_sha256: {hashlib.sha256(data).hexdigest()}
# gguf_bytes: {len(data)}
# oracle: llama.cpp libllama (ggml-org/llama.cpp master), CPU only, tools/oracle/oracle_rows.c
# llama_source_commit: {sha}
# llama_build: cmake -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON, GGML_CUDA/VULKAN/METAL/OPENMP off, LLAMA_CURL/TESTS/EXAMPLES/SERVER/TOOLS/COMMON off, target llama
# flags: n_threads=1, n_threads_batch=1, n_gpu_layers=0, type_k=type_v=F32, flash_attn=disabled, n_ctx=n_tokens+16, one batch of all tokens, logits only at the listed positions
# date: {date}
# tokens: {open(tokens).read().strip()}
# n_tokens: {len(open(tokens).read().split())}
# positions: {open(positions).read().strip()}
# format: one line per listed position, n_vocab={n_vocab} logits, %.9e, space separated
"""
open(out, "w").write(hdr + "".join(rows))
