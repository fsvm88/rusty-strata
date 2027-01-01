# Betelgeuse: what it adds on top of llama.cpp, Strata and others

Source: <https://github.com/Betelgeuse-AI/Betelgeuse> (MIT) at `14e996ab6` (v0.10.1), a one-developer llama.cpp fork
tuned for an RTX 3060 12 GB, i5-12400, 16 GB DDR4. Read, never built or run. **Every number is the authors' own.**

Lineage: llama.cpp (with its `qwen4exp` model, MoE expert cache and drafters); the Inkling-2-Mini CUDA engine from Strata
PR #6520 (MIT notice kept in `LICENSE.Strata`); a gather mapping from BasinKV (Apache-2.0, `LICENSE.BasinKV`); NVFP4 KV
byte format re-implemented from vLLM.

## What it does

- **Qwen4 expert residency** (71.97 tok/s on UD-IQ4_XS): an offline per-layer permutation pins the hottest 100 of 256
  experts per layer, a class-LRU tail holds the rest, a governor shrinks the tail before moving KV to host, and prefill
  picks the tallest ubatch that fits. Resident compute, not paging, was their remaining bottleneck.
- **BasinKV host KV store** (512K context on 12 GB): sparse attention reads a bounded set, so history lives in host RAM
  with gather per query tile. Their data says expert-cache size beat KV placement (+15% decode).
- **Inkling engine:** file-backed experts, a CPU routing oracle that only prefetches (+10%, output unchanged), DSpark
  drafting that was exact but slower than plain decode on most workloads.
- **Process:** draft releases with a qualification matrix, token-hash parity gates, matched replay, median and p10 of
  32-token windows.

Their negative results: CPU expert compute pays only at multiplicity 1; a Qwen4 routing oracle was bounded at ~6% and
lost in A/B; fewer graph splits alone did not help.

## Candidates it suggested for this engine

Numbered because specs cite them. Measured on the retired HIP backend where marked.

1. **Taller prefill chunks.** 8,192 rows (smaller cache) against 4,096 at more free VRAM: time to first token 3-6% lower
   at 8k (4-12% at 14.8K), decode 3-4% lower **(HIP)**. A cache shrink only during long prompts would give both; not
   built.
2. **Overlap hit compute with miss copies.** Covered on Vulkan by computing decode device-cache misses on the host beside the device (`qwen4exp`; off by default, `STRATA_CPU_EXPERTS`).
3. **Short-row lane waste.** Built for two-block Q6_K rows **(HIP, S19-R174, retired)**, about +1-2%.
4. **`MADV_DONTNEED` on copied expert pages.** Built on HIP (S19-R172/R173, retired): RSS fell 10 GB. On Vulkan
   only the tensor readers in `engine.rs` advise `DontNeed` after copying (`release_mapped`); `qwen4exp` does not use
   this.
5. **Conditional-miss ranking** of host experts by replaying a routing trace through the real cache policy. Skipped.
6. **Window reporting.** Built: `strata bench` reports median and p10 of 32-token decode windows (S14-R027).

Not adopted: host or NVMe KV (16 GB already holds 256K int8), NVFP4 KV, learned routing oracles, DSpark-style drafting
for agentic serving.
