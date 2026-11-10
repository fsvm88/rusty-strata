# 0024: New architectures (gpt-oss, DeepSeek) arrive CPU-first, proven on synthetic files against llama.cpp

Status: accepted. Opened by the maintainer's go-ahead for deepseek2/3/4 and gpt-oss after S17-R004's "blocked" note
(S17 pass 6: no MLA or sink attention, no spec delta, no oracle vectors, no fixture, no tokenizer `pre`).

**Decision.** Each new architecture is built in this order, one commit per step: (1) any new tensor type or primitive it needs, tested
against ggml fixtures; (2) the CPU model module with its own spec file (S17e, ...), unit tests, and mutation checks; (3) a committed
synthetic-file oracle against the same libllama build as the other architectures (`tools/oracle`, same harness), within 1e-4 absolute on
every logit; (4) the registry entry and the server's CPU engine, with the device engines refusing the architecture by name; (5) the tokenizer
`pre` and chat template, tested against llama.cpp over a synthetic vocabulary. The device backends (wgpu, HIP) are not extended: a new
architecture has no device path until a later decision says otherwise, and every device entry point refuses it with a sentence that names it.

**Why.** The earlier architectures were proven this way (ADR 0005, 0008); it needs no model file, runs in CI, and pins each rule (window,
sink, activation, routing) with a mutation check. The machine has no gpt-oss or DeepSeek file, and the largest of them do not fit this machine
at any quantisation worth running, so real-file evidence would come later and from small variants (gpt-oss-20b, DeepSeek-V2-Lite) at most.
Doing the CPU engine first keeps the numerics reference small; device kernels for MXFP4, sinks and MLA are a separate, measurable project.

**Alternatives.** Port the device kernels together with the CPU model (rejected: no reference to check them against yet, and ADR 0019's
experience is that device paths need real files to be trusted); wait for a model file (rejected: nothing to verify against in the meantime, and
the synthetic oracle catches the same class of errors).

**Honest limits.** A synthetic 4-layer model proves the rules, not the real file's shapes, quantisation mixes, tokenizer or template. Each spec
lists what no real file has shown. Speed is unmeasured: the first gpt-oss module has no batched prefill.

**Invalidated if** a model file arrives that disagrees with llama.cpp on the real shapes (then the file wins), or if a device path is
wanted for one of these architectures (then a new ADR scopes the kernels).

**Addendum (evening): what followed.** The order above was followed for gpt-oss (S17e), DeepSeek V2/V3 (S17f), V3.2 (S17g) and
V4 (S17h), each with a committed llama.cpp oracle and mutation checks; the V4 oracle needed a long-sequence harness (`oracle_rows.c`, 300 tokens)
because its compressed blocks close only after 4 or 128 positions. Two things the oracle taught that the specs record: the indexer's top-k
ties follow libstdc++'s `std::partial_sort` (a ReLU makes exact-zero ties common; "lowest index first" fails the oracle), and llama.cpp's
Hadamard rotations around the sparse attention are mathematically inert, so they are not applied. The tokenizer and template step was done
for the `gpt-4o` and `deepseek-llm|coder|v3` pre-tokenizers (checked against libllama's own splitter over every code point) and for the
gpt-oss and DeepSeek chat templates (against the Python reference). Still true: no real file of any of these architectures has been run here;
speed is unmeasured (no batched prefill; heads run as rayon tasks); device paths refuse by name; session files exist for all of them (S17f-R012, S17h-R012).

**Addendum (night): real files, and a second reference.** Real model files were then fetched from Hugging Face and run on the
CPU engine: gpt-oss-20b and -120b (MXFP4), DeepSeek-Coder-V2-Lite (Q4_K_M), DeepSeek-V4-Flash-0731 (UD-Q4_K_XL, 155 GB), an unsloth V3.2 pack
(UD-TQ1_0, 161 GB) and DeepSeek-V4.1-Flash-1017 (UD-IQ1_S, 233 GB). Each generated sensible text and was compared with llama.cpp on five
positions (`crates/strata-engine/tests/moe_real_oracle.rs`). The comparison is weak by construction: with 1.6-bit weights and int8
activation quantisation a ~1e-7 input difference already flips a rounding or an expert choice and moves the logits by 3e-2 (V4) to 8e-1
(V4.1) of the row maximum, so the test bounds the error by the model's own measured sensitivity and counts a top-1 difference only when
llama.cpp's own gap exceeds it. For V4.1 the sharper evidence is teacher forcing (`teacher_forced_deepseek41_layers`: every layer is fed
llama.cpp's own input and its output compared; errors do not accumulate) and the isolation tests, which agree to 1e-7 where nothing flips.

**Second reference.** DeepSeek V4.1 (`deepseek41`, S17i) does not exist in the llama.cpp fork vendored by upstream Strata that every earlier
fixture came from (`.oracle-build`, ggml 0.24.0). Its oracle is **ggml-org/llama.cpp master at commit
`0a94a3f289687883617b9a2abbc7e0ade2d6b6c4` (+0100)**, built the same way (CPU, `GGML_NATIVE`, target `llama`), with the harnesses
of `tools/oracle` rebuilt against it in a separate directory. Master's `deepseek4` was checked against the committed V4 fixtures first: the
base case agrees (9.5e-6), the YaRN case differs by up to 1.8e-4 at a handful of positions around block boundaries (probably near-tie
rounding in the top-k selection; not proven), so the V4 fixtures stay as they are and V4.1 is built on its own fixtures. **One local patch
to master is needed for the V4 synthetic files only:** `llama-kv-cache.cpp` forces a rotation for `deepseek4` when the head width equals the
indexer width and then divides by zero for a cache with no layers (the synthetic V4 files have both widths 64; real files and the V4.1
synthetic files do not). The fixtures `deepseek41_synth_*` need no patch. The gpt-oss, deepseek2 and deepseek32 fixtures were not re-checked
against master; their real-file runs used the old build.

**Follow-up on the V4 YaRN difference: explained.** Re-checked the synthetic gpt-oss (3 cases), deepseek2 (4) and deepseek32 (2)
fixtures against master: all 9 are bit-identical (0.0 difference), so only `deepseek4` moved between the two libllama builds. A per-layer
trace of the 300-token synthetic decode (`tools/oracle/oracle_trace_long.c`, old fork against master) localised it. Layer 0 attention (rope,
window attention, sinks, output projection) is bit-identical at every position, with and without YaRN, and so are the rope kernels
(`ggml_rope_ext` with a tail offset and YaRN, forward and `ggml_rope_ext_back`, checked standalone in both builds) and the derived rope
parameters. **The first difference is layer 0's routed-expert output (`ffn_moe_out`): 4e-8 to 1.4e-6 relative with a bit-identical
`ffn_norm` input and a bit-identical shared expert.** The expert aggregation code of `build_moe_ffn` is the same in both builds; the
difference is ggml's CPU `mul_mat_id` (the per-expert matmul, F32 here) accumulating in another order, while the plain `mul_mat` of the shared
expert and the attention is unchanged. The next layers amplify that rounding: up to 3.8e-6 relative without YaRN, 7.5e-5 with it (the YaRN
model's attention is more sensitive), which is the 9.5e-6 and 1.8e-4 on the logits. So it is neither a changed rule nor specific to the
compress rope; the engine agrees with the older build (9e-6) and with the real V4-Flash file within its sensitivity.
