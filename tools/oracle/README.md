# tools/oracle: llama.cpp oracle (ADR 0005, spec S17b-R010)

What is here:
- `oracle_qwen3moe.c`: a small C program that loads a GGUF with `libllama` and prints the logits after each input token.
  Fixed settings: CPU only, one thread, F32 K/V cache, flash attention off, one batch, context 64. MIT attribution is in
  the file header (llama.cpp, Copyright (c) 2023-2026 The ggml authors).
- The committed output it produced: `testdata/oracle/qwen3moe_synth_f32.txt` (provenance header, 9 positions x 96 logits).
- The other `*.c`, `*.py` and `dump_tensors.cpp` files in this directory are older oracle or fixture generators with their
  own header comments; they are not covered here.

Nothing built is committed. Build outputs go in a scratch directory outside the repo and outside upstream.

## 1. Build libllama (CPU only) from a copy

Upstream's checkout is read-only for this purpose. Copy it first:

```sh
export SCRATCH=/path/to/a/scratch/dir      # any directory outside the repo and upstream; required
mkdir -p "$SCRATCH/oracle" && cp -a /var/lib/strata/strata/third_party/llama.cpp "$SCRATCH/oracle/src"
cmake -S "$SCRATCH/oracle/src" -B "$SCRATCH/oracle/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON \
  -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_METAL=OFF -DGGML_OPENMP=OFF \
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF \
  -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_COMMON=OFF
cmake --build "$SCRATCH/oracle/build" --target llama -j"$(nproc)"
```

Needs cmake, ninja and gcc. The shared libraries end up in `$SCRATCH/oracle/build/bin`. The same copy-and-build layout is used by the recipe in
`tools/README.md` ("Oracle build"); that one also builds the `llama-*` tools, which the qwen3moe harness does not need.

Build the harness (from the repo root):

```sh
gcc -O2 -Wall -Wextra -I"$SCRATCH/oracle/src/include" -I"$SCRATCH/oracle/src/ggml/include" \
  tools/oracle/oracle_qwen3moe.c -o "$SCRATCH/oracle/oracle_qwen3moe" \
  -L"$SCRATCH/oracle/build/bin" -lllama -lggml -lggml-base -Wl,-rpath,"$SCRATCH/oracle/build/bin"
```

## 2. Regenerate the qwen3moe fixture

The input GGUF is produced by the test module (not committed), so the oracle and the test see the same bytes:

```sh
STRATA_ORACLE_GGUF_OUT="$SCRATCH/oracle/qwen3moe_synth.gguf" \
  cargo test -q -p strata-engine --test qwen3moe_oracle -- --ignored write_oracle_gguf
sha256sum "$SCRATCH/oracle/qwen3moe_synth.gguf"          # must be the gguf_sha256 in the fixture header
"$SCRATCH/oracle/oracle_qwen3moe" "$SCRATCH/oracle/qwen3moe_synth.gguf" 5 17 3 90 41 41 8 63 2 \
  > "$SCRATCH/oracle/body.txt" 2> "$SCRATCH/oracle/oracle.log"
```

Then write `testdata/oracle/qwen3moe_synth_f32.txt` as the existing header (the `#` lines) with `gguf_sha256`,
`gguf_bytes`, `llama_source_tree_sha256`, `toolchain` and `date` updated, followed by `body.txt`. The source tree digest is
`find . -type f | sort | xargs sha256sum | sha256sum` run in `$SCRATCH/oracle/src`.

Check with `cargo test -p strata-engine --test qwen3moe_oracle`. The test fails with "the synthetic qwen3moe GGUF changed"
when the generator's bytes no longer match the header hash; regenerate, do not edit the hash by hand.

## What the match means (and does not)

- The committed comparison is for F32 K/V and flash attention off. llama.cpp's defaults (F16 K/V, flash attention on)
  differ from the engine by about 3.4e-3 on this model. That is recorded in S17b U5 and is not what this test checks.
- The synthetic model is random and has 96 tokens; it says nothing about real Qwen3-MoE files (S17b U2).
- Upstream's checkout is never edited. `third_party/llama.cpp` is gitignored in upstream Strata and has no commit of its
  own; the source tree digest in the fixture header identifies the copy that was built.
