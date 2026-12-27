# tools/oracle: llama.cpp oracle (ADR 0005, specs S17b-R010 and S17c-R011)

What is here:
- `oracle_qwen3moe.c`: a small C program that loads a GGUF with `libllama` and prints the logits after each input token.
  Fixed settings: CPU only, one thread, F32 K/V cache, flash attention off, one batch, context 64. MIT attribution is in
  the file header (llama.cpp, Copyright (c) 2023-2026 The ggml authors).
- The committed outputs it produced: `testdata/oracle/qwen3moe_synth_f32.txt`, and (section 3) the qwen35moe and qwen4exp
  synthetic fixtures `testdata/oracle/qwen35moe_synth_f32.txt`, `qwen4exp_synth_f32.txt`, `qwen4exp_ple_synth_f32.txt`
  (provenance header, 9 positions x 96 logits each), plus two `*_sections1111_f32.txt` reproductions of a known finding.
- The qwen2moe fixture `testdata/oracle/qwen2moe_synth_f32.txt` (section 4), made with the same harness.
- The Mixtral fixture `testdata/oracle/mixtral_synth_f32.txt` (section 6, `general.architecture = llama` with experts), made with the same harness.
- The tokenizer oracles of section 5 (`tokenize_batch.c`, `gguf_pre_vocab.py`, `gen_pre_golden.py`, `gen_pre_synth.py`, `gen_pretok_variants.py`).
- The qwen2moe trace harness and its checks (section 8): `oracle_trace.c` (llama.cpp per-node trace), `compare_trace.py`
  (engine vs llama trace, f32 bits), `q8_head_check.py` (Q8_0 output head attribution), `q8_qproj_check.py` (Q8_0 projection dot
  orders and activation rules), `rope_fma_check.py` (RoPE rounding). The four trace entry points (`oracle_trace.c`,
  `oracle_trace_qwen4.c`, `oracle_trace_long.c`, `oracle_trace41.c`) share `oracle_trace_common.h`; `check_trace_common.c`
  tests its suffix matcher, strided tensor writer and eval filter.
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

## 3. Regenerate the qwen35moe and qwen4exp fixtures

The same harness (`oracle_qwen3moe.c` loads any GGUF) is used. Each GGUF comes from a writer test; run them with
`--exact` so the name filter does not pick up its neighbours. Replace `OUT` with a path in `$SCRATCH`:

| fixture (`testdata/oracle/`) | writer (`--test`, `--exact`) | env var | sections |
|---|---|---|---|
| `qwen35moe_synth_f32.txt` | `qwen35moe_synth_oracle write_oracle_gguf` | `STRATA_ORACLE_GGUF_OUT` | `2,1,1,0` |
| `qwen35moe_synth_sections1111_f32.txt` | `qwen35moe_synth_oracle write_oracle_gguf_sections1111` | `STRATA_ORACLE_GGUF_SECTIONS1111_OUT` | `1,1,1,1` |
| `qwen4exp_synth_f32.txt` | `qwen4exp_synth_oracle write_oracle_gguf` | `STRATA_ORACLE_GGUF_OUT` | `2,1,1,0` |
| `qwen4exp_ple_synth_f32.txt` | `qwen4exp_synth_oracle write_oracle_gguf_ple` | `STRATA_ORACLE_GGUF_PLE_OUT` | `2,1,1,0` |
| `qwen4exp_synth_sections1111_f32.txt` | `qwen4exp_synth_oracle write_oracle_gguf_sections1111` | `STRATA_ORACLE_GGUF_SECTIONS1111_OUT` | `1,1,1,1` |
| `gemma4_synth_f32.txt` | `gemma4_synth_oracle write_oracle_gguf` | `STRATA_ORACLE_GGUF_OUT` | (none) |

```sh
STRATA_ORACLE_GGUF_OUT="$SCRATCH/q35.gguf" cargo test -q -p strata-engine --test qwen35moe_synth_oracle -- --exact write_oracle_gguf --ignored
"$SCRATCH/oracle_qwen3moe" "$SCRATCH/q35.gguf" 5 17 3 90 41 41 8 63 2 > "$SCRATCH/q35.body" 2> "$SCRATCH/q35.log"
```

Each fixture is its `#` header (as in section 2, with the GGUF's `sha256sum` and byte count, the source digest and the
date) followed by the body. The `1,1,1,1` fixtures are the reproductions of the S04-R021 finding (no longer ignored: they pass since the fix). The sections are part of the hashed GGUF bytes, so changing them requires regenerating.

Two more things about the fixtures:
- llama.cpp's loaders need `context_length`, `rope.dimension_sections`, a tokenizer and (qwen4exp) the indexer keys; the
  writers add them. The engine reads only `rope.dimension_sections`.
- llama.cpp feeds **0** on the fourth imrope track for text, and the engine models that (S04-R021): a pair on the fourth
  track is not rotated. Both `2,1,1,0` and `1,1,1,1` are committed oracles.

## 4. Regenerate the qwen2moe fixture

Same harness (`oracle_qwen3moe.c`, reused unchanged). The GGUF comes from the `qwen2moe_oracle` writer test; the fixture
(`testdata/oracle/qwen2moe_synth_f32.txt`) has the same `#` header as section 2 with its own `gguf_sha256` and byte count:

```sh
STRATA_ORACLE_GGUF_OUT="$SCRATCH/oracle/qwen2moe_synth.gguf" \
  cargo test -q -p strata-engine --test qwen2moe_oracle -- --exact write_oracle_gguf --ignored
"$SCRATCH/oracle/oracle_qwen3moe" "$SCRATCH/oracle/qwen2moe_synth.gguf" 5 17 3 90 41 41 8 63 2 \
  > "$SCRATCH/oracle/q2.body" 2> "$SCRATCH/oracle/q2.log"
```

Check with `cargo test -p strata-engine --test qwen2moe_oracle`. The harness build is the same libllama as sections 1-3. llama.cpp
refuses a qwen2moe file without `output.weight` (`check_tensor_dims: tensor 'output.weight' not found`, S17c-U8).

## 5. Tokenizer oracles (S02-R016..R019)

`tokenize_batch.c` tokenizes many strings in one process with libllama's `llama_tokenize` (vocabulary only, no weights),
with the same settings as `llama-tokenize --ids --no-bos` (`--no-parse-special` when the flag is 0). Input is one string per
line as hex, so no quoting is involved. Build it against the same libllama as section 1 (`$SRC` is the copied source,
`$BUILD` the build directory):

```sh
gcc -O2 -Wall -Wextra -I"$SRC/include" -I"$SRC/ggml/include" tools/oracle/tokenize_batch.c -o "$SCRATCH/tokenize_batch" \
  -L"$BUILD/bin" -lllama -lggml -lggml-base -Wl,-rpath,"$BUILD/bin"
```

- `gguf_pre_vocab.py SRC OUT PRE` writes a vocabulary-only copy of a GGUF (no tensors) with `tokenizer.ggml.pre` set to
  `PRE`; every other key and the vocabulary bytes are unchanged. Used to test one vocabulary under several pre-tokenizers.
- `gen_pre_golden.py TOKENIZE_BATCH SRC_DIR SOURCE_GGUF WORKDIR OUT` writes `testdata/tokenizer/pre_golden.json` (real Qwen
  vocabulary, `qwen35`/`qwen2`/`llama-bpe`). The Rust test is gated: `STRATA_TEST_TOKENIZER_GGUF=<the Qwen3.6 GGUF> cargo test -p strata-tok --test pre_golden -- --nocapture`.
- `gen_pre_synth.py TOKENIZE_BATCH SRC_DIR WORKDIR OUT` writes `testdata/tokenizer/pre_synth.json` (synthetic vocabulary;
  the CI test `tests/pre_synth.rs` needs no model).
- `gen_pretok_variants.py OUT` writes `testdata/tokenizer/pretok_variants.json` from Python `regex` over the llama.cpp
  patterns (no libllama needed); it includes `gpt-4o` (S02-R047).
- `gen_pre_synth_gpt4o.py TOKENIZE_BATCH SRC_DIR WORKDIR OUT` writes `testdata/tokenizer/pre_synth_gpt4o.json` (libllama ids for `gpt-4o` and
  `qwen2` over a synthetic vocabulary whose merges show the case split).
- `regex_split_batch.cpp` (C++, links libllama's exported `unicode_regex_split`; build line in its header) and `gen_pretok_seq.py BIN
  CLASSES.txt OUT` write `testdata/tokenizer/pretok_seq.json`: llama.cpp's own splits for the `deepseek-llm`, `deepseek-coder` and
  `deepseek-v3` regex lists (S02-R048). `uniflags.cpp` dumps llama.cpp's code point classes (the `CLASSES.txt`), used to leave out the
  22,995 code points the strata-tok tables (newer Unicode) classify differently. The exhaustive run: `gen_pretok_seq.py --full
  CLASSES.txt full.txt`, `regex_split_batch < full.txt > full.txt.out`, then `STRATA_TEST_PRETOK_SEQ_FULL=full.txt cargo test --release -p
  strata-tok --test pretok_seq -- --ignored` (9.8 million cases, about 2 minutes for llama.cpp; 0 differences).

The two llama.cpp-derived files (`pre_golden.json`, `pre_synth.json`) record the sha256 of llama.cpp's `src/llama-vocab.cpp`,
`src/unicode.cpp`, `src/unicode.h` and `src/llama-vocab.h`; `pre_golden.json` also records the source GGUF size and the vocabulary
copy hashes. `pretok_variants.json` comes from Python `regex` and records the regex module version and the pattern source lines
instead. Regenerating with a different llama.cpp tree changes the hashes; check the goldens still pass before committing new ones.

## About `dump_tensors` (layer-level dumps)

`tools/oracle/dump_tensors.cpp` uses llama.cpp's default context: F16 K/V cache and flash attention auto. Its dumps are
therefore not comparable with the F32, no-flash configuration above, and differ from it at the 1e-3 level on attention
layers. To compare F32-exact, build a copy of that file with `cp.type_k = cp.type_v = GGML_TYPE_F32;` and
`cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;` in the context setup (checked on the qwen35moe synthetic file,
: llama.cpp's attention then matches an independent recomputation to 1.7e-7). The existing real-model layer
tests were generated with the default; do not compare them with F32 dumps.

## What the match means (and does not)

- The committed comparison is for F32 K/V and flash attention off. llama.cpp's defaults (F16 K/V, flash attention on)
  differ from the engine by about 3.4e-3 on this model. That is recorded in S17b U5 and is not what this test checks.
- The synthetic model is random and has 96 tokens; it says nothing about real Qwen3-MoE files (S17b U2).
- Upstream's checkout is never edited. `third_party/llama.cpp` is gitignored in upstream Strata and has no commit of its
  own; the source tree digest in the fixture header identifies the copy that was built.

## 6. Regenerate the Mixtral fixture (S17d-R011)

Same harness (`oracle_qwen3moe.c`, unchanged). The GGUF comes from the `mixtral_oracle` writer test (`general.architecture = llama`,
`llama.expert_count = 8`); the fixture `testdata/oracle/mixtral_synth_f32.txt` has the `#` header of section 2 with its own `gguf_sha256`
and byte count, plus the load facts of the llama.cpp log (rope type 0 = NORM, n_expert 8, n_expert_used 2, n_ff 32):

```sh
STRATA_ORACLE_GGUF_OUT="$SCRATCH/oracle/mixtral_synth.gguf" \
  cargo test -q -p strata-engine --test mixtral_oracle -- --exact write_oracle_gguf --ignored
sha256sum "$SCRATCH/oracle/mixtral_synth.gguf"
"$SCRATCH/oracle/oracle_qwen3moe" "$SCRATCH/oracle/mixtral_synth.gguf" 5 17 3 90 41 41 8 63 2 \
  > "$SCRATCH/oracle/mx.body" 2> "$SCRATCH/oracle/mx.log"
```

Check with `cargo test -p strata-engine --test mixtral_oracle`. llama.cpp loads the file with `rope_freqs.weight` absent (it probes for it and
finds none). Mutation checks used for S17d-R011 (run and reverted): renormalisation off gives 865 mismatches, NEOX instead of
NORM gives 774.

## 7. Q8_0 fixtures and the routing trace (S17d-R008, S17b-R008, S17c-R008)

The same libllama build and the same token list (`5 17 3 90 41 41 8 63 2`) as sections 1-6. Each Q8_0 input is the quantised synthetic
model of seed 55 (the seed the quantised f64 reference tests use, fixed before the oracle was run); every large matrix and expert stack is
Q8_0, and the router and norms are F32.

| fixture (`testdata/oracle/`) | writer (`--test`, `--exact`) | harness |
|---|---|---|
| `mixtral_synth_q8_f32.txt` | `mixtral_oracle write_oracle_gguf_q8` | `oracle_routing` (logits) |
| `mixtral_synth_q8_routes.txt` | (same GGUF) | `oracle_routing` (routing) |
| `qwen3moe_synth_q8_f32.txt` | `qwen3moe_oracle write_oracle_gguf_q8` | `oracle_qwen3moe` |
| `qwen2moe_synth_q8_f32.txt` | `qwen2moe_oracle write_oracle_gguf_q8` | `oracle_qwen3moe` |

`tools/oracle/oracle_routing.c` is `oracle_qwen3moe.c` plus a trace: it writes the routed experts and their normalised weights
(`ffn_moe_topk-<layer>`, `ffn_moe_weights_norm-<layer>`, or `ffn_moe_weights-<layer>` when the graph does not normalise) through the
scheduler's eval callback, one line per layer and token, to a second file. Build it like `oracle_qwen3moe` (section 2), with the same
`-I` and `-l` flags and `tools/oracle/oracle_routing.c` as the source. Usage: `oracle_routing model.gguf ROUTES_OUT tok...`.

```sh
for A in mixtral qwen3moe qwen2moe; do
  STRATA_ORACLE_GGUF_OUT="$SCRATCH/oracle/${A}_q8.gguf" \
    cargo test -q -p strata-engine --test ${A}_oracle -- --exact write_oracle_gguf_q8 --ignored
done
sha256sum "$SCRATCH/oracle/mixtral_q8.gguf"   # the gguf_sha256 in each fixture header must match (per arch)
"$SCRATCH/oracle/oracle_routing" "$SCRATCH/oracle/mixtral_q8.gguf" "$SCRATCH/oracle/mx_q8_routes.txt" 5 17 3 90 41 41 8 63 2 \
  > "$SCRATCH/oracle/mx_q8_body.txt"
"$SCRATCH/oracle/oracle_qwen3moe" "$SCRATCH/oracle/qwen3moe_q8.gguf" 5 17 3 90 41 41 8 63 2 > "$SCRATCH/oracle/q3_q8_body.txt"
```

Each fixture is its `#` header (gguf sha256 and byte count, source digest, toolchain, date, token list) followed by the body; write the
routing fixture the same way (its body is the trace lines). `cargo test -p strata-engine --test mixtral_oracle` (and the `qwen3moe_oracle`,
`qwen2moe_oracle` tests) checks the GGUF SHA-256 and compares.

Measured (engine vs llama.cpp on the same bytes): Mixtral Q8_0 4.8e-7 maximum logit difference, top-1 9 of 9, routing 27 of 27
pairs equal, weights within 3e-7; qwen3moe Q8_0 4.8e-7; qwen2moe Q8_0 (seed 55) 4.8e-7.

**Seed sweep (reproducible, section 8).** The generator uses `seed | 1`, so seeds 2 and 3 give the same model. Over seeds 1-12 (7 distinct models per
architecture): Mixtral and qwen3moe agree within 1e-6 at every position. qwen2moe does not for two models: seed 3 (= seed 2) at position 4 by
9.5e-3, and seed 13 (= seed 12) at position 1 by 2.8e-3 (S17c-U12). The seed-3 case was traced to one int8 activation value of the output head's input rounded the other
way (forcing that value brings every position to 4.8e-7); the seed-13 case is one f16 block scale of the same input, one
ulp off (section 8, S17c-U12). The method that found the first (temporary,
reverted) instrumentation of `quantize_q8_0`: log, per 32-block, the element whose `x * id` lies closest to a rounding boundary, and index the
log by token position. Forcing one value to its other neighbour then tests whether it is the cause.

Two llama.cpp build facts that matter for Q8_0: the CPU build here takes the AVX2 `quantize_row_q8_0` (`id = 127/amax`, round half to even),
while `quantize_row_q8_0_ref` (the one the engine's S11-R001 fixtures test) uses `id = 1/(amax/127)` and `roundf`. Switching the engine to the
AVX2 formula did not change the seed-3 deviation, so the choice is not the cause; it is recorded for future comparisons.

## 8. Per-tensor trace against llama.cpp (S17c-U12)

Used to locate the first divergence of the qwen2moe Q8_0 sweep. Same libllama and settings as section 1 (CPU, one thread, F32
K/V, flash attention off, one batch); build the harness from the same copy:

```sh
gcc -O2 -Wall -Wextra -I"$SCRATCH/oracle/src/include" -I"$SCRATCH/oracle/src/ggml/include" \
  tools/oracle/oracle_trace.c -o "$SCRATCH/oracle/oracle_trace" \
  -L"$SCRATCH/oracle/build/bin" -lllama -lggml -lggml-base -Wl,-rpath,"$SCRATCH/oracle/build/bin"
```

The four trace entry points (`oracle_trace.c`, `oracle_trace_qwen4.c`, `oracle_trace_long.c`, `oracle_trace41.c`) include
`oracle_trace_common.h`, which holds the suffix matcher, the strided tensor writer, the eval callback, the llama.cpp setup
and the ordinary `trace_argv` entry point (argv tokens, at most 64, context and batch 64). Each entry point supplies its
wanted node names; `oracle_trace_long` supplies the token-file parsing, the 512-token limit and the `n + 16` context and
`n`-row batch. Each file still builds with the single-source command above. `check_trace_common.c` checks the suffix matcher
(`name-12`, nonnumeric suffixes), the stride walk on a strided tensor and the eval filter:

```sh
gcc -O2 -Wall -Wextra -I"$SCRATCH/oracle/src/include" -I"$SCRATCH/oracle/src/ggml/include" \
  tools/oracle/check_trace_common.c -o "$SCRATCH/oracle/check_trace_common" \
  -L"$SCRATCH/oracle/build/bin" -lllama -lggml -lggml-base -Wl,-rpath,"$SCRATCH/oracle/build/bin"
"$SCRATCH/oracle/check_trace_common"
```

- **llama.cpp side**, `oracle_trace model.gguf TRACE_OUT tok...`: prints the logits as the other harnesses do and writes, through
  the scheduler's eval callback, every named node of the qwen2moe graph (`models/qwen2moe.cpp`): `attn_norm-N`, `Qcur-N`, `Kcur-N`,
  `Vcur-N`, `kqv_out-N` (attention output before `wo`), `ffn_inp-N`, `ffn_norm-N`, `ffn_moe_logits-N`, `ffn_moe_probs-N`,
  `ffn_moe_weights-N`, `ffn_moe_out-N` (routed sum alone), `ffn_shexp_gate_inp-N` (the logit `z`), `ffn_shexp_gate-N` (`silu(z)/z`),
  `ffn_shexp-N`, `ffn_shexp_out-N`, `ffn_out-N`, `l_out-N`, `result_norm`, `result_output`. One line per tensor and token, `%.9e`.
  `Qcur` and `Kcur` occur several times (matmul output, bias add, views, post-RoPE); the last occurrence is the post-RoPE node that
  attention reads. `Qcur-N` at occurrence 1 is the bias-added node before RoPE.
- **Engine side**, the ignored test `dump_trace` in `crates/strata-engine/tests/qwen2moe_oracle.rs`:
  `STRATA_TRACE_GGUF=model.gguf STRATA_TRACE_TOKENS="5 17 3 90 41 41 8 63 2" STRATA_TRACE_OUT=engine.txt cargo test -q -p strata-engine --test qwen2moe_oracle -- --exact dump_trace --ignored`.
  Same names, except that the engine's shared gate is `sigmoid(z)` (under `ffn_shexp_gate`); `ffn_moe_out` is the routed sum from `moe::moe_forward_with`.
- **Input GGUFs of the sweep**: `STRATA_ORACLE_SEED=N cargo test -q -p strata-engine --test qwen2moe_oracle -- --exact write_oracle_gguf_q8 --ignored`
  with `STRATA_ORACLE_GGUF_OUT` set (N = 55 is the committed fixture's seed; the default).
- **Comparison**: `python3 tools/oracle/compare_trace.py LLAMA_TRACE ENGINE_TRACE` lists the tensors, in graph order, whose
  absolute difference exceeds 1e-6. The head attribution (which quantity of the Q8_0 output head carries a logit difference) is
  `python3 tools/oracle/q8_head_check.py MODEL.gguf BASE POS`, where `BASE.llama_trace`, `BASE.engine_trace` and `BASE.llama_body`
  (llama's logits, one line per token) are the outputs above. It reads only `output.weight` from the GGUF.

Result (seeds 1, 2, 4, 6, 8, 10, 12; S17c-U12): five seeds agree to 1.1e-6 at every position; seed 2 differs at
position 4 by 9.50e-3 and seed 12 at position 1 by 2.83e-3. Bitwise (`compare_trace.py`), `attn_norm-0` is identical and the first
differing tensors are layer 0's `Qcur`, `Kcur` and `Vcur`: llama.cpp's AVX2 Q8_0 dot order (8 FMA lanes, `hsum_float_8`) and its
fused RoPE. `q8_qproj_check.py` and `rope_fma_check.py` reproduce llama's values for those ops bit for bit. The logit deviations are
Q8_0 rounding flips of the output head's input (`q8_head_check.py`: an int8 value for seed 2, an f16 block scale for seed 12).
Putting both arithmetic details into the engine was tried and reverted (the sample was not closer on all seven models; S17c-U12).

The llama.cpp side of the trace does not change llama's output: the traced and untraced harnesses print byte-identical logits (seed 12,
and the committed f32 fixture body for the f32 model).

**Status: fixed.** The full set of compiled orders was ported into the engine (Q8_0 dot, f32 dot including its two leftover
forms, RoPE fma, attention V, `ggml_v_expf` softmax and SiLU, `silu(z)/z`), and the seven-seed sweep plus the committed seed 55 are
**bit-identical** to llama.cpp (0 differing logits). The two deviating models' fixtures are now ordinary 1e-4 oracle fixtures. The
engine's trace writer uses `{:.9e}` so the trace round-trips f32 (the earlier `{:e}` was lossy at ~1e-7 and made the sweep look
non-zero).

## 9. SentencePiece (`llama`) tokenizer goldens (S02-R041, R042)

`tokenize_batch.c` takes an optional fourth argument, `ADD_SPECIAL` (default 0; the BPE goldens are unchanged). `detokenize_batch.c` is
new: it reads one id sequence per line (decimal, space separated) and writes the raw bytes of `llama_detokenize(remove_special = false,
unparse_special = true)` as hex, so invalid UTF-8 is kept. Build both against the libllama of section 1 (`$SRC` is the copied source, `$BUILD`
the build directory):

```sh
gcc -O2 -Wall -Wextra -I"$SRC/include" -I"$SRC/ggml/include" tools/oracle/tokenize_batch.c -o "$SCRATCH/spm/tokenize_batch" \
  -L"$BUILD/bin" -lllama -lggml -lggml-base -Wl,-rpath,"$BUILD/bin"
gcc -O2 -Wall -Wextra -I"$SRC/include" -I"$SRC/ggml/include" tools/oracle/detokenize_batch.c -o "$SCRATCH/spm/detokenize_batch" \
  -L"$BUILD/bin" -lllama -lggml -lggml-base -Wl,-rpath,"$BUILD/bin"
```

`gen_spm_synth.py` writes the fixtures and the goldens (it needs both binaries and the llama.cpp source tree that they were built from):

```sh
python3 -I tools/oracle/gen_spm_synth.py "$SCRATCH/spm/tokenize_batch" "$SCRATCH/spm/detokenize_batch" "$SRC" testdata/tokenizer "$SCRATCH/spm/work"
# real vocabulary (not copied; the test is gated on STRATA_TEST_SPM_GGUF):
python3 -I tools/oracle/gen_spm_synth.py "$SCRATCH/spm/tokenize_batch" "$SCRATCH/spm/detokenize_batch" <llama.cpp root> testdata/tokenizer \
  "$SCRATCH/spm/work_real" --real <llama.cpp root>/models/ggml-vocab-llama-spm.gguf --real-inp <llama.cpp root>/models/ggml-vocab-llama-spm.gguf.inp
```

The synthetic run writes `spm_synth.gguf`, `spm_synth_nopref.gguf` and `spm_synth.json` (the vocabulary is built in `build_vocab`, its comments say
which rule each token shows). The real run writes `spm_real.json`. The provenance in each JSON file records the sha256 of the llama.cpp files
`src/llama-vocab.cpp`, `src/unicode.cpp`, `src/unicode.h`, `src/llama-vocab.h`, the GGUF sizes and hashes. Check with
`cargo test -p strata-tok --test spm_synth`, and with `STRATA_TEST_SPM_GGUF=<the llama.cpp file> cargo test -p strata-tok --test spm_real`.
Regenerating with a different llama.cpp tree changes the hashes; check the goldens still pass before committing new ones.

## 9. Real files against llama.cpp

The oracles above are committed synthetic fixtures. The real models on this machine are not committed and the build is
not part of the repo, so these runs are by hand. The harness and libllama are the section 1 build:

```sh
# one line per prompt token, all logits, the configuration the engine reproduces (CPU, 1 thread, F32 K/V, no flash)
"$SCRATCH/oracle/oracle_qwen3moe" /var/lib/strata/Strata-data/models/qwen3moe-30b/Qwen3-30B-A3B-Q4_K_M.gguf 760 6511 314 9338 369 \
  > "$SCRATCH/qwen3moe_real.logits" 2> "$SCRATCH/qwen3moe_real.log"
STRATA_REAL_QWEN3MOE=/var/lib/strata/Strata-data/models/qwen3moe-30b/Qwen3-30B-A3B-Q4_K_M.gguf \
  STRATA_LLAMA_LOGITS="$SCRATCH/qwen3moe_real.logits" \
  cargo test --release -p strata-engine --test qwen3moe_real_oracle -- --ignored --nocapture
```

`qwen3moe_real_oracle` asserts what the synthetic oracle cannot: top-1 agreement on every prompt token, and a bound on
every logit expressed as a multiple of **the model's own** float-order sensitivity, which the test measures by nudging
every layer input by 1e-7, 1e-6 and 1e-5 and taking the largest move (the same construction as S19-R083 (c)). Measured
On Qwen3-30B-A3B Q4_K_M: worst relative error 4.221e-2 against a floor of 5.865e-2 (0.72x), top-1 equal on all
five tokens. Two Q4_K implementations cannot be bit-equal (different `vec_dot` accumulation orders), so a fixed absolute
bound would be meaningless at this scale; a real engine bug would sit far outside the envelope.

For the `qwen35moe` layer dumps (`qwen35moe_oracle.rs`, `STRATA_TEST_QWEN35` + `STRATA_ORACLE_DUMPS`):

```sh
g++ -O1 -std=c++17 tools/oracle/dump_tensors.cpp -o "$SCRATCH/oracle/dump_tensors" \
  -I"$SCRATCH/oracle/src/include" -I"$SCRATCH/oracle/src/ggml/include" \
  -L"$SCRATCH/oracle/build/bin" -lllama -lggml -lggml-base -Wl,-rpath,"$SCRATCH/oracle/build/bin"
"$SCRATCH/oracle/dump_tensors" ~/src/strata-eval/baseline/Qwen3.6-35B-A3B-UD-IQ2_M.gguf "$SCRATCH/dumps35" \
  760,6511,314,9338,369 '^(model\.input_embed|result_norm|result_output|l_out-[0-9]+)$' 8
STRATA_TEST_QWEN35=<the same file> STRATA_ORACLE_DUMPS="$SCRATCH/dumps35" \
  cargo test --release -p strata-engine --test qwen35moe_oracle -- --nocapture
```

`dump_tensors` uses llama.cpp's default context (F16 K/V, flash attention auto), which is why `qwen35moe_oracle.rs`
defaults to `KvFormat::F16`; see "About `dump_tensors`" for the F32 variant. A dump directory is a few tens of megabytes
and is not committed.

## 10. gpt-oss fixtures (S17e-R010)

Same harness (`oracle_qwen3moe.c`, unchanged), same libllama build and token list as sections 1-9. The three GGUFs come from the
`gptoss_oracle` writer test (`general.architecture = gpt-oss`; cases `f32`, `mxfp4` = MXFP4 expert stacks, `yarn` = YaRN rope scaling);
each fixture `testdata/oracle/gptoss_synth_<case>_f32.txt` has the `#` header of section 2 with its own `gguf_sha256` and byte count:

```sh
mkdir -p "$SCRATCH/oracle/go"
STRATA_ORACLE_GGUF_DIR="$SCRATCH/oracle/go" \
  cargo test -q -p strata-engine --test gptoss_oracle -- --exact write_oracle_ggufs --ignored
for c in f32 mxfp4 yarn; do
  "$SCRATCH/oracle/oracle_qwen3moe" "$SCRATCH/oracle/go/gptoss_synth_$c.gguf" 5 17 3 90 41 41 8 63 2 \
    > "$SCRATCH/oracle/go/$c.body" 2> "$SCRATCH/oracle/go/$c.log"
done
```

Check with `cargo test -p strata-engine --test gptoss_oracle`. Measured worst absolute logit differences: F32 8.1e-6, MXFP4 1.4e-6,
YaRN 1.2e-5 (nine positions, 96 logits each). The synthetic model uses a sliding window of 4 positions so the window bites from position 4.
Mutation checks (run and reverted): no window gives 485 mismatches, no sink 865, swiglu alpha 1.7 instead of 1.702 484, the
window pattern flipped 636.

`testdata/quant/mxfp4.bin` (S01-R028) comes from `gen_quant_fixtures.c` with MXFP4 appended to its type list; regenerating all fifteen
files with the same build reproduced the fourteen older ones byte for byte.

## 11. deepseek2 and deepseek32 fixtures (S17f-R010, S17g-R010)

Same harness and build as section 10. The six GGUFs (the two `dsa` cases are `general.architecture = deepseek32`: sigmoid routing with a selection bias and no groups, an indexer of 2 heads x 64 keeping 3 positions, `dsa_yarn` adds YaRN) come from the `deepseek2_oracle` writer test (`general.architecture = deepseek2`; cases
`v2` = softmax routing, `v3` = sigmoid + selection bias + 4 groups with 2 kept + normalised and scaled weights, `lite` = 27 layers with a
plain `attn_q.weight`, `yarn` = the v3 case with YaRN factor 4 and `rope.scaling.yarn_log_multiplier` 0.1); each fixture
`testdata/oracle/deepseek2_synth_<case>_f32.txt` has the `#` header of section 2:

```sh
mkdir -p "$SCRATCH/oracle/ds"
STRATA_ORACLE_GGUF_DIR="$SCRATCH/oracle/ds" \
  cargo test -q -p strata-engine --test deepseek2_oracle -- --exact write_oracle_ggufs --ignored
for c in v2 v3 lite yarn dsa dsa_yarn; do
  "$SCRATCH/oracle/oracle_qwen3moe" "$SCRATCH/oracle/ds/deepseek2_synth_$c.gguf" 5 17 3 90 41 41 8 63 2 \
    > "$SCRATCH/oracle/ds/$c.body" 2> "$SCRATCH/oracle/ds/$c.log"
done
```

Measured worst absolute logit differences: v2 4.1e-6, v3 4.7e-6, lite 2.6e-5, yarn 3.8e-6, dsa 4.5e-6, dsa_yarn 2.9e-6. Mutants (run and reverted): no group
masking 675 mismatches, no selection bias 870, weights from the biased scores 865, no log multiplier in the score scale 771 (yarn case),
NEOX `k_pe` 768, no shared expert 872, wrong head's `wk_b` 774; deepseek32: no sparsity 582, top_k+1 582, lowest-index ties 291, no ReLU 580, no indexer-key rope 483, no LayerNorm bias 194 (the indexer weight scale is not detectable: it cannot change a ranking).

## 12. deepseek4 fixtures (S17h-R010)

Long-sequence harness: `tools/oracle/oracle_rows.c` (build below) is `oracle_qwen3moe.c` with the tokens read from a file, a context of
`n_tokens + 16`, one batch of all tokens and the logits printed only at the positions listed in a second file (a compressed block needs 4 or 128
positions to close, so the cases decode 300 tokens). Same libllama build as section 10. The two GGUFs, `tokens.txt` and `positions.txt` come from the
`deepseek4_oracle` writer test (`common::tiny_deepseek4_opts`; `base` = plain, `yarn` = YaRN factor 4 over an original context of 64):

```sh
gcc -O2 -Wall -Wextra -I"$SCRATCH/oracle/src/include" -I"$SCRATCH/oracle/src/ggml/include" tools/oracle/oracle_rows.c \
  -o "$SCRATCH/oracle_rows" -L"$SCRATCH/oracle/build/bin" -lllama -lggml -lggml-base -Wl,-rpath,"$SCRATCH/oracle/build/bin"
mkdir -p "$SCRATCH/oracle/ds4"
STRATA_ORACLE_GGUF_DIR="$SCRATCH/oracle/ds4" \
  cargo test -q -p strata-engine --test deepseek4_oracle -- --exact write_oracle_inputs --ignored
for c in base yarn; do
  "$SCRATCH/oracle_rows" "$SCRATCH/oracle/ds4/deepseek4_synth_$c.gguf" "$SCRATCH/oracle/ds4/tokens.txt" \
    "$SCRATCH/oracle/ds4/positions.txt" > "$SCRATCH/oracle/ds4/$c.body"
done
```

Each fixture `testdata/oracle/deepseek4_synth_<case>_f32.txt` is the `#` header of section 2 (plus `n_tokens` and `positions`; flags
`n_ctx = n_tokens + 16`, one batch, logits at the listed positions) followed by the 55 rows. Measured worst absolute logit differences: base 9.8e-6,
yarn 9.3e-6. Mutants (run and reverted, both cases fail each): no window, hash layers routed by bias, no 128-ratio blocks, no
indexer selection, `top_k + 1`, lowest-index tie order in the indexer, no overlap of the previous window, block rope at the token position, no
output de-rotation, one fewer Sinkhorn iteration, clamps ignored, no sinks, no `ape`, transposed `comb`, no per-head query norm, indexer query rope
at position 0, the wrong channel half of the current window, one block too few visible, a changed `pre` epsilon, the wrong `wo_a` group, selection
bias dropped.

## 13. deepseek41 fixtures and the real V4.1 trace (S17i-R010)

DeepSeek V4.1 needs a newer libllama than the vendored fork: **ggml-org/llama.cpp master, commit `0a94a3f289687883617b9a2abbc7e0ade2d6b6c4`**.
Build it in its own directory so `.oracle-build` is untouched:

```sh
git clone --depth 1 https://github.com/ggml-org/llama.cpp "$SCRATCH/o2/src"   # then check out the commit above
cmake -S "$SCRATCH/o2/src" -B "$SCRATCH/o2/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON \
  -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_METAL=OFF -DGGML_OPENMP=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_COMMON=OFF
cmake --build "$SCRATCH/o2/build" --target llama -j"$(nproc)"
for h in oracle_qwen3moe oracle_rows oracle_trace41; do
  gcc -O2 -Wall -I"$SCRATCH/o2/src/include" -I"$SCRATCH/o2/src/ggml/include" tools/oracle/$h.c -o "$SCRATCH/o2/$h" \
    -L"$SCRATCH/o2/build/bin" -lllama -lggml -lggml-base -Wl,-rpath,"$SCRATCH/o2/build/bin"
done
mkdir -p "$SCRATCH/o2/ds41"
STRATA_ORACLE_GGUF_DIR="$SCRATCH/o2/ds41" \
  cargo test -q -p strata-engine --test deepseek41_oracle -- --exact write_oracle_inputs --ignored
for c in base yarn; do
  "$SCRATCH/o2/oracle_rows" "$SCRATCH/o2/ds41/deepseek41_synth_$c.gguf" "$SCRATCH/o2/ds41/tokens.txt" \
    "$SCRATCH/o2/ds41/positions.txt" > "$SCRATCH/o2/ds41/$c.body"
  python3 tools/oracle/mk_ds41_fixture.py $c "$SCRATCH/o2/ds41/deepseek41_synth_$c.gguf" "$SCRATCH/o2/ds41/tokens.txt" \
    "$SCRATCH/o2/ds41/positions.txt" "$SCRATCH/o2/ds41/$c.body" testdata/oracle/deepseek41_synth_${c}_f32.txt <commit> <date>
done
```

The fixtures hold 49 positions of a 200-token decode (the compressed blocks appear after 1 and 2 positions, the selections bite from about
position 8, the window edge is at 16). Measured worst absolute logit differences: base 6.8e-6, yarn 6.9e-6. Mutants (run and reverted,
; 19 of 20 fail both cases): the FFN reading its own pre-mix, the attention reading its own pre-mix, a per-head query norm, no
n-gram embedding, a positive-only Engram gate, unblocked longer n-gram shifts, reversed previous tokens, block rope at the token position,
the index key from the rotated latent, no index-key norm, pooling the first row only, no second-level candidate restriction, no pin on the
newest group, `top_k + 1`, a window one row short, no selection for consumer layers, no sinks, no de-rotation, one block too many visible.
The 20th, layer 0 collapsing the streams instead of reading stream 0, survives: all four streams are identical there, so the fixture cannot
tell the two apart.

Real V4.1 (the `UD-IQ1_S` pack): `STRATA_REAL_DEEPSEEK41=<shard 1> STRATA_LLAMA_LOGITS=<oracle_qwen3moe output> cargo test --release -p
strata-engine --test moe_real_oracle -- --ignored real_deepseek41_logits_match_llama_cpp`. The sharper checks use `oracle_trace41` (per-layer
tensors of the graph, written to a trace file) with `STRATA_LLAMA_TRACE`: `teacher_forced_deepseek41_layers` (each layer fed llama.cpp's
input), `isolate_deepseek41_layer0_ffn` and `isolate_deepseek41_layer0_attention`; `dump_deepseek41_trace` plus `compare_trace41.py`
compares the free-running traces.

