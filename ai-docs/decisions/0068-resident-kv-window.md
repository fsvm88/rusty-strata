# ADR 0068: the resident KV window is a card ring over a full host copy, older cells staged per layer

Status: accepted (2027-01-02). The user asked for `--kv-resident N` (S07-R005). Implemented for the routed GQA engines
(`qwen3`, `qwen3moe`, `qwen2moe`, Mixtral). **Not run on a card** when written: bit-identity, the timing and the VRAM
saved are unverified.

## Context
Every Vulkan engine keeps the whole KV cache in video memory, `context x n_head_kv x head_dim x 8` bytes a layer. S07-R005
asks for only the `N` most recently used cells there, the rest in host memory, with no visible difference.

## Decision
1. **Host copy.** Every layer keeps K and V of **all** `context` cells in host memory (`MemoryPolicy::HostOnly`: never a
   device-local type). It is the authoritative cache: slot save reads it, slot restore writes it.
2. **Card ring.** Every layer keeps `N` cells in video memory, cell `c` at row `c % N`. A chunk's new K and V are copied
   to the host (all of them) and to the ring (the last `min(t, N)` of them).
3. **Staging.** One pair of card buffers of `context - N` cells, shared by all layers. Before a layer's attention, the
   cells older than the ring's are copied from that layer's host buffers into it.
4. **One kernel.** `attention_prompt_window.comp` is `attention_prompt.glsl` with a different cell fetch: cell
   `c < boundary` from the staging buffers at row `c`, else from the ring at row `c % N`. The arithmetic and its order
   are the full-cache kernel's.
5. **The boundary** (`resident_from`) is the oldest cell the ring is sure to hold. It is kept as state, not derived from
   the position, and advanced **before** the chunk is submitted (`max(old, pos + t - N)`): a submission that fails has
   perhaps already overwritten ring rows while `pos` stays. A restore refills the ring from the installed cells.
   The arithmetic is `strata_engine::kv_window` (no device), tested against a simulated ring.
6. `N >= context` is no window: the full-cache path, unchanged.

## Alternatives
- **The shader reads host memory directly.** One kernel invocation per query head and row reads every cell, so an old
  cell would cross the bus `n_head` times a layer instead of once (unless the card's caches happen to hold it). No VRAM
  for staging. Rejected.
- **Split-KV attention (card range and host range, then merge).** The merge adds the partial softmax sums in another
  order than the single pass, so logits would not be bit-identical. Rejected.
- **Staging in segments with the softmax state carried between passes.** Would bound the staging buffer too, and keep
  the order. More kernel and more state; worth doing only if the staging buffer (one layer's worth) is too large.
- **Older cells only on the host, no host copy of the newest.** Every eviction would need a write-back, and slot save
  would read two places. The host memory saved is `N` cells.

## Cost
Card: `N` cells a layer plus `context - N` cells once, against `context` a layer. Host: the full cache, beside the card's
(not pageable by the driver while allocated). Each prompt chunk and each decode token copies `(pos - N) x n_head_kv x
head_dim x 8` bytes a layer from host to card, and the chunk's new cells once back.

Calculated, not measured, for a 48-layer model with 8 KV heads of 128 (`qwen3moe` 30B): a cell is 384 KiB over all
layers. At a 16,384 context and `N = 2,048`: 6 GiB of host memory; the card holds 768 MiB of ring and 112 MiB of staging
instead of 6 GiB. A decode token at position 12,048 moves 10,000 cells, 3.7 GiB: about 0.15 s at 25 GB/s. So the window
is for contexts that do not fit otherwise; it slows decoding in proportion to the cells outside it.

Prompts cost more: every chunk of 64 rows stages all the older cells again, so a prompt of `P` tokens moves about
`(P - N)^2 / 128` cells, quadratic in what is outside the window. The same model, `P = 12,048`, `N = 2,048`: about
290 GiB over the prompt, some 12 s at 25 GB/s (calculated). Larger chunks would lower it in proportion.

The host memory (`context x 384 KiB` on that model) is allocated at load; nothing checks the free RAM first.

## Scope
The engines that share `routed_gqa.rs`. The others refuse `device.kv_resident` by name; `--device cpu` keeps refusing
it. `qwen35`/`qwen35moe` share the kernel and could follow. `N` is per layer and the same for all layers.

## What would invalidate this
A transfer cost too high for the use (then keep experts off the card instead, or a packed `--kv` format for these
engines), or a model whose one-layer staging buffer does not fit (then the segmented form above).

## Real file (2027-01-02)

`qwen3-4b` Q4_K_M through the server, 8k context, a 1,880-token prompt: the same reply with `--kv-resident 512` as
without; card use 5,360 MiB against 7,442; decode 23-24 against 30-38 tok/s; time to first token about the same
(6.5-6.7 s against 6.2-6.3). Two alternations.

