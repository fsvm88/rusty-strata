# tools/ (dev-only, not shipped)

Throw-away-grade analysis and oracle scripts that back the claims in `ai-docs/specs`. They read upstream artifacts **read-only**
(paths are the author's machine: `/var/lib/strata/...`) and are the seed of the Stage B `xtask`/oracle tooling (ADR 0005).
Shipped code is Rust only; these are Python because the oracles (ggml, upstream reference tokenizer) are.

- `analysis/gguf_dump.py FILE` — header metadata + tensor groups (used for S04 hyperparameters/shapes).
- `analysis/census.py 'GLOB'` — tensor-type census, bytes per type, expert tensor types per shard (S01).
- `analysis/verify_geom.py` — checks `offset[i+1]-offset[i] == roundup32(nelem/blk*bytes)` for every tensor of the Swift shards + MTP (S01: 1,255 tensors, 0 mismatches).
- `oracle/tokcmp.py LLAMA_TOKENIZE_BIN` — compares upstream `tools/strata_tokenizer.py` with the llama.cpp fork's `llama-tokenize` on a corpus (S02: 39 strings, 0 diffs). Needs the oracle build below.

## Oracle build (CPU, scratch; verified)
```
cp -r /var/lib/strata/strata/third_party/llama.cpp $SCRATCH/oracle/src
cmake -S $SCRATCH/oracle/src -B $SCRATCH/oracle/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON \
  -DGGML_CUDA=OFF -DGGML_HIP=OFF -DGGML_VULKAN=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF
ninja -C $SCRATCH/oracle/build llama-debug llama-completion llama-tokenize     # ~142 steps, a few minutes, targets are NOT named llama-cli in this fork
export LD_LIBRARY_PATH=$SCRATCH/oracle/build/bin
```
