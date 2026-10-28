# testdata/sampler provenance
Generated 2026-10-28 by `tools/oracle/gen_sampler_fixtures.c` (gcc -O1 -ffp-contract=off, glibc libm), a single-thread host
transcription of upstream Strata `src/kernels/cuda/sampler.cu` (commit e8ca9af): `apply_penalties`, the one-block selection
order, `sampled_tail_warp`, `philox_uniform`. xorshift64* PRNG, fixed constants (reproducible).
* `philox.bin`: u32 n; n x {u64 seed, u64 counter, u32 f32-bits of the uniform}.
* `cases.bin`: "SMP1", u32 n; per case a 72-byte header (i32 n_vocab, i32 top_k, f32 top_p, f32 min_p, f32 temperature,
  i32 penalty_last_n, f32 repeat, f32 freq, f32 present, 4 pad, u64 seed, u64 counter, i32 hist_len, i32 min_keep, i32 expected, 4 pad),
  then f32 logits[n_vocab], i32 history[hist_len]. `temperature <= 0` means greedy.
Limitation: the reference is a transcription of the CUDA source, not an execution of it; it validates our reading of the spec and the
f32/f64 evaluation order, not the GPU kernel itself.
