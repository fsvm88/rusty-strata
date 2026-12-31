# 0008: Mixtral is `llama` with experts; dense llama is refused

Status: accepted.

**Context:** GGUF has no `mixtral` architecture name. The family is `general.architecture = llama` with
`llama.expert_count > 0`.

**Decision:**
1. The registry resolves it by reading the file (`Arch::from_gguf`); `Arch::from_name("llama")` errors and Mixtral is not
   in `Arch::ALL`.
2. A `llama` file without experts is refused with `ArchError::DenseLlama`.
3. The graph follows llama.cpp's `LLM_ARCH_LLAMA` MoE branch, not `qwen2moe`/`qwen3moe`: NORM RoPE, renormalised top-k,
   no shared expert, expert width from `feed_forward_length`, output tied when `output.weight` is absent (S17d).

**Alternatives:** map `llama` to Mixtral by name (dense files would fail late); leave `llama` out of the registry (the
error would not name the family); a separate file-type probe (duplicates the registry).

**Invalidated if** llama.cpp decides the MoE branch by another key, or a real dense llama file carries
`expert_count > 0`.
