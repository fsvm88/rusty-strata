# tools/ (dev-only, not shipped)

Throw-away-grade analysis and oracle scripts that back the claims in `ai-docs/specs`. They read upstream artifacts **read-only**
(paths are the author's machine: `/var/lib/strata/...`) and are the seed of the Stage B `xtask`/oracle tooling (ADR 0005).
Shipped code is Rust only; these are Python because the oracles (ggml, upstream reference tokenizer) are.

- `analysis/gguf_dump.py FILE` — header metadata + tensor groups (used for S04 hyperparameters/shapes).
- `analysis/census.py 'GLOB'` — tensor-type census, bytes per type, expert tensor types per shard (S01).
- `analysis/verify_geom.py` — checks `offset[i+1]-offset[i] == roundup32(nelem/blk*bytes)` for every tensor of the Swift shards + MTP (S01: 1,255 tensors, 0 mismatches).
- `oracle/tokcmp.py LLAMA_TOKENIZE_BIN` — compares upstream `tools/strata_tokenizer.py` with the llama.cpp fork's `llama-tokenize` on a corpus (S02: 39 strings, 0 diffs). Needs the oracle build below.

## Oracle build (CPU, scratch; verified)

The qwen3moe harness (`tools/oracle/oracle_qwen3moe.c`, see `tools/oracle/README.md`) uses the same copy-and-build layout with the `llama` target only.

```
cp -r /var/lib/strata/strata/third_party/llama.cpp $SCRATCH/oracle/src
cmake -S $SCRATCH/oracle/src -B $SCRATCH/oracle/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON \
  -DGGML_CUDA=OFF -DGGML_HIP=OFF -DGGML_VULKAN=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF
ninja -C $SCRATCH/oracle/build llama-debug llama-completion llama-tokenize     # ~142 steps, a few minutes, targets are NOT named llama-cli in this fork
export LD_LIBRARY_PATH=$SCRATCH/oracle/build/bin
```

## Layer-level dumps and fixtures (verified)
- `oracle/dump_tensors.cpp`: runs a prompt (token ids) through llama.cpp's CPU graph and writes every node matching a regex as full-precision `*.f32` (header `TFX1`, `ne[4]`). Build line is in the file header; example:
  `dump_tensors MODEL.gguf OUTDIR 760,6511,314,9338,369 '^(model\.input_embed|result_norm|result_output|l_out-[0-9]+|.*-(0|1|2|3))$' 8`.
  Used by `crates/strata-engine/tests/qwen35moe_oracle.rs` (env `STRATA_TEST_QWEN35`, `STRATA_ORACLE_DUMPS`; run with `--release`).
  It uses llama.cpp's default context (F16 K/V, flash attention auto), so its dumps are not F32-exact; see
  `tools/oracle/README.md` ("About `dump_tensors`") for the F32 variant.
- `oracle/gen_quant_fixtures.c`, `gen_actquant_fixtures.c`, `gen_sampler_fixtures.c`: C generators for `testdata/quant`, `testdata/actquant`, `testdata/sampler`.
- `oracle/gen_tok_corpus.py`, `gen_pretok.py`, `uniscan.py`, `gen_template_corpus.py`: Python generators/scans for the tokenizer and template fixtures. `gen_tables.py`, `gen_unicode_tables.py` generate Rust tables.
- `oracle/clean_spaces.c` + `gen_clean_spaces.py`: llama.cpp's `clean_spaces` detokenizer block (S02-O6) copied verbatim out of `third_party/llama.cpp/src/llama-vocab.cpp` (L3835-3901) and compiled standalone; the generator runs it over 571 strings into `testdata/tokenizer/clean_spaces.json`. `cc` only, no llama.cpp build needed.
