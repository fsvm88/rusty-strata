# ADR 0019: the HIP (ROCm) backend

Status: **retired by [0061](0061-vulkan-only-backend-and-rust-gpu-kernels.md)** (`strata-hip`, its feature, `--device hip`
and its tools are removed; Vulkan is the GPU backend).

**Decided:** an optional native AMD crate with vendored upstream MIT kernels, the CPU engine's arithmetic orders, and a
layer split.

**Lessons that hold:**
- Device `cos`/`sin` differ from the host libm in the last bit for many angles, and that alone moved logits by up to 1e-1
  relative. Build rotary angles on the host from the CPU engine's own function when device and CPU results are compared.
- A last-bit difference is enough to make real-file results drift; prefer exact orders where a strict comparison is
  wanted, and do not loosen a bound whose cause is unexplained.

## CPU attention: the tenth pass (live code)

Profiling the CPU tail at long context showed serial attention. `strata_engine::attention::attend_core`, shared by the
CPU architectures, runs the query heads on the rayon pool from 64 attended cells on (`PAR_MIN_CELLS`; below that the
pool's wake-up costs more than a head's work), with no reduction across heads, so output is bit-identical to the
one-thread path. The value columns are transposed once per kv head and shared by its query heads. Checked by
`long_context_real.rs` (ignored, real files) and the unit test
`the_parallel_heads_give_the_single_thread_bits`. Measured then, on a split run of Qwen3-30B Q4_K_M: the CPU layers at
2,048 tokens went from 433 to 208 ms per token.
