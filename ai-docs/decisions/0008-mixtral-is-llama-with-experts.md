# 0008: Mixtral is `llama` with experts; dense llama is refused

Status: accepted (agent decision under the S17 plan; the user's brief asked for this shape).

**Decision.**
1. GGUF has no `mixtral` architecture name. The family is `general.architecture = llama` plus `llama.expert_count > 0`. The registry
   resolves it by reading the file (`Arch::from_gguf`), not by name: `Arch::from_name("llama")` still errors, because the name alone cannot tell
   the two families apart. Mixtral is not in `Arch::ALL`.
2. A `llama` file with no experts (absent or 0) is a dense llama. It is refused with `ArchError::DenseLlama` ("dense llama not supported yet").
   No fallback to any other family.
3. The Mixtral graph follows llama.cpp's `LLM_ARCH_LLAMA` MoE branch, not `qwen2moe`/`qwen3moe`: NORM RoPE, renormalised top-k, no shared expert,
   expert width from `feed_forward_length`, output tied fallback when `output.weight` is absent (S17d).

**Alternatives.** (a) Map `llama` to Mixtral by name: would run dense llama files as MoE and fail late, at tensor load, or worse. (b) Keep
`llama` out of the registry: the user-facing error would not say that the family exists, and the MoE files could not be served. (c) A separate
file-type probe outside the registry: duplicates the arch logic that `cpu.rs` already routes through.

**Invalidated if** a llama.cpp version reads a different key than `llama.expert_count` to decide the MoE branch (the decision is read from the
reference's `LLM_ARCH_LLAMA` loader, MIT, the vendored fork); or if a real dense llama file ever carries `expert_count > 0`.
