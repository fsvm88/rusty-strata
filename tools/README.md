# tools/ (dev-only, not shipped)

Analysis, generator and oracle scripts behind claims in `ai-docs/`. None of them is part of a release. The oracle
programs read upstream artifacts **read-only**; paths like `/var/lib/strata/...` are the author's machine. They are
Python, C and C++ because the references they call (ggml, llama.cpp, upstream's reference tokenizer) are.

- `analysis/gguf_dump.py FILE`: header metadata and tensor groups (S04 hyperparameters and shapes).
- `analysis/gguf_get.py FILE KEY`: one string-valued key (for example `tokenizer.chat_template`).
- `analysis/census.py 'GLOB'`: tensor-type census, bytes per type, expert tensor types per shard (S01).
- `analysis/verify_geom.py`: checks `offset[i+1]-offset[i] == roundup32(nelem/blk*bytes)` for every tensor of the Swift
  shards and MTP file (S01). Its paths are hard-coded and the Swift files are no longer on this machine.
- `analysis/route_hit_model.py`, `route_prune_transfer.py`: expert hit-rate and pruning-transfer models over routing
  dumps of Swift (`ai-docs/research/moe-pruning.md`). The inputs are no longer on this machine.
- `gen_tables.py`: `crates/strata-gguf/src/tables.rs` from ggml's `ggml-common.h`.
- `gen_unicode_tables.py`, `gen_unicode_case_tables.py`: the Unicode tables of `strata-tok`.
- `upstream_env.py`: `crates/strata-config/src/upstream_env.rs`, every `STRATA_*` name of the upstream checkout.
- `idle-watch/`: a small Rust program (its own workspace) that runs a command on Wayland input idle and resume; see
  `scripts/strata-idle-watch.service`.
- `oracle/`: llama.cpp harnesses and fixture generators; [`oracle/README.md`](oracle/README.md) has the recipes.
  - `oracle/tokcmp.py LLAMA_TOKENIZE_BIN`: compares upstream `tools/strata_tokenizer.py` with `llama-tokenize` on a
    corpus (S02).
  - `oracle/gen_quant_fixtures.c`, `gen_actquant_fixtures.c`, `gen_sampler_fixtures.c`: generators of
    `testdata/quant`, `testdata/actquant` and `testdata/sampler`.
  - `oracle/gen_tok_corpus.py`, `gen_pretok.py`, `uniscan.py`, `gen_template_corpus*.py`: tokenizer and template
    fixtures and scans. `gen_tok_corpus.py` expects a tokenizer pack path that is no longer on this machine.
  - `oracle/clean_spaces.c` + `gen_clean_spaces.py`: llama.cpp's `clean_spaces` detokenizer block (S02-O6), copied out
    of `third_party/llama.cpp/src/llama-vocab.cpp` and compiled standalone; the generator writes
    `testdata/tokenizer/clean_spaces.json`. Needs only `cc`.

## Oracle build (CPU, scratch)

The synthetic-model oracles need only the `llama` library target (see [`oracle/README.md`](oracle/README.md)). For the
`llama-*` tools as well:

```sh
cp -r /var/lib/strata/strata/third_party/llama.cpp $SCRATCH/oracle/src
cmake -S $SCRATCH/oracle/src -B $SCRATCH/oracle/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON \
  -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF
ninja -C $SCRATCH/oracle/build llama-debug llama-completion llama-tokenize     # this fork has no llama-cli target
export LD_LIBRARY_PATH=$SCRATCH/oracle/build/bin
```

## Layer-level dumps

`oracle/dump_tensors.cpp` runs a prompt (token ids) through llama.cpp's CPU graph and writes every node matching a regex
as full-precision `*.f32` (header `TFX1`, `ne[4]`). The build line is in the file header; example:

```sh
dump_tensors MODEL.gguf OUTDIR 760,6511,314,9338,369 '^(model\.input_embed|result_norm|result_output|l_out-[0-9]+|.*-(0|1|2|3))$' 8
```

`crates/strata-engine/tests/qwen35moe_oracle.rs` reads the dumps (`STRATA_TEST_QWEN35`, `STRATA_ORACLE_DUMPS`; run with
`--release`). llama.cpp's default context is used (F16 K/V, flash attention auto), so the dumps are not F32-exact; see
"About `dump_tensors`" in [`oracle/README.md`](oracle/README.md).
