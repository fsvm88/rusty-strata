# 0024: New architectures arrive CPU-first, proven on synthetic files against llama.cpp

Status: accepted. Device engines for the architectures were added later on Vulkan
([0061](0061-vulkan-only-backend-and-rust-gpu-kernels.md)).

**Context:** gpt-oss and the DeepSeek family had no spec delta, oracle vectors or fixtures, and most of their real files
are too large for this machine.

**Decision:** build each in order, one commit per step: (1) new tensor types and primitives, tested against ggml
fixtures; (2) the CPU module with spec, unit tests and mutation checks; (3) a committed synthetic-file llama.cpp oracle
(`tools/oracle`) within 1e-4 on every logit; (4) registry and CPU server engine; (5) tokenizer `pre` and chat template
against llama.cpp over a synthetic vocabulary. A **real file** step follows where a file fits. A device path is a
separate, later decision; until then device entry points refuse the architecture by name.

**Alternatives:** port device kernels with the CPU model (nothing to check them against); wait for a model file.

**Limits:** a synthetic model proves the rules, not real shapes, quantisation mixes, tokenizer or template. Two things
the oracle taught: the V4 indexer's top-k ties follow libstdc++ `std::partial_sort`, and llama.cpp's Hadamard rotations
around the sparse attention are mathematically inert, so they are not applied.

**Invalidated if** a real file disagrees with llama.cpp on shapes (the file wins).

## Addendum: real files and the second reference

gpt-oss-20b/-120b, DeepSeek-Coder-V2-Lite, DeepSeek-V4-Flash-0731, a V3.2 pack and DeepSeek-V4.1-Flash-1017 were run on
the CPU engine and compared with llama.cpp on a few positions (`moe_real_oracle.rs`). With 1.6-bit weights and int8
activations a 1e-7 input difference already moves logits, so those tests bound the error by the model's own sensitivity;
teacher-forced layer tests are the sharper evidence for V4.1. Some of those files are no longer on this machine.

`deepseek41` is not in the vendored fork. Its oracle is **ggml-org/llama.cpp master at commit
`0a94a3f289687883617b9a2abbc7e0ade2d6b6c4`** (CPU build, `GGML_NATIVE`, target `llama`), with the `tools/oracle`
harnesses rebuilt against it. The V4 synthetic files need one local patch to master (`llama-kv-cache.cpp` divides by zero
when the head width equals the indexer width); `deepseek41` fixtures need none. gpt-oss, deepseek2 and deepseek32
fixtures are bit-identical between master and the fork. `deepseek4` differs by up to 1.8e-4 (with YaRN): ggml's
`mul_mat_id` accumulates the routed experts in another order in master, and later layers amplify the rounding. The V4
fixtures stay from the fork.
