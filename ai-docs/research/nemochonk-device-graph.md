# `nemochonk` native device graph: design (work item 10)

State: **stages 1 to 4 built, all test-only** ([S27](../specs/S27-nemochonk-hip.md) R028-R039). Stages 1, 2 and 3a passed
their card tests; **3b and 4 have not been run on a card** (shaders compile and pass `spirv-val`). Nothing here is timed.
Stages 5 and 6 are a plan. Figures are from the real `nemochonk-nano-q4` header or measurements named; the rest are
estimates.

## Shape of the real file
40 blocks, `n_embd` 3072, 3 streams. Mixer: 32 GDP blocks (24 heads, `dk` 128, `dv` 64, conv 4, 16,896 channels) and 8
attention blocks (16 query heads, 1 KV head of 256, indexer 4 x 128, top 2048). FFN: 28 MoE blocks (512 experts, top 10,
latent 768, expert width 4096, shared 4096), 4 dense blocks of 12,288 (0, 1, 38, 39), the rest none.

## Per-block graph
`[G]` compute queue, `[C]` host. Every block has its mixer; the routed chain of a MoE block reads the streams from before
the mixer's update, so it is recorded beside it without a barrier.

```
read:   x = RMSNorm(sum_s w[s] stream[s]) * norm                                   [G]
mixer:  GDP:  quantise x ; q,k,v,beta,alpha,gate ; conv(history) ; silu ; L2(q,k) ; sigmoid(beta) ; decay
              delta rule (24 x 64 chains of 128) ; silu(gate) ; head RMS ; quantise ; o                     (stage 1)
        attn: quantise ; q,k,v,ik ; LayerNorm(ik) ; append K,V,ik ; [cells > 2048: q_b, proj, score all cells, top-k] ;
              attention over the chosen cells (expf_ggml softmax, values in cell order) ; o
write:  stream[o] = sum_i mix[o,i] stream[i] + write[o] update                     [G]
MoE:    pre = read(streams before the mixer) ; router ; latent_down ; flag         [G]
        route: sigmoid, bias, top-10, normalise, scale ; hits / misses             [C]
        hits: up, relu(16 tanh(x/16))^2, quantise, down -> out[slot]               [G]
        misses: the CPU kernels from the mapped file -> out[slot] ; event          [C]
        weighted sum of out[] in slot order (`sum_slots`) ; routed norm ; latent_up ; + shared FFN ; write  [G]
dense:  quantise ; up ; relu_sq ; quantise ; down ; write                          [G]
head:   read ; output_norm ; output matvec ; top-K                                 [G]
```

## Kernel coverage
Bit identity with the CPU engine is required (S27-R013), so a kernel of the right operation with another summation order or
another `exp` does not count.

| Step | State | Kernel |
|---|---|---|
| `Q8_0` products (all dense matrices, head) | exact, reuse | `matvec_q8_0_exact`, `_exact4` |
| FFN activation + quantisation | exact, reuse | `expert_act_q8` (non-negative input only) |
| MXFP4 experts | exact, reuse | `expert_mxfp4*` through `experts.rs` |
| Quantise signed activations | built (stage 1) | `gdp_quant` (`quant_q8_0_fast` rounds ties to even: other bits) |
| `expf`/`logf`/sqrt/division as libm | built (stage 1) | `exact.glsl` |
| GDP conv, norm, gates, delta, head norm | built (stage 1) | `gdp_conv`, `gdp_norm`, `gdp_gates`, `gdp_delta`, `gdp_head` (`gdn*`, `delta_*` have other orders: wrong bits) |
| Stream read / write, RMS norm | built (stage 2) | `stream_read`, `stream_write` (`rmsnorm*`, `hc_*` have wrong bits) |
| Router: f32 product | built (3a) | `matvec_f32_exact` (`matvec_f32_*` have other orders); sigmoid, top-10 and weights stay on the host |
| `latent_down` | exact, reuse | `matvec_q8_0_exact` (today on the CPU) |
| Slot-order combine, routed norm | built (3a) | `stream_read` with slot 0 assigning |
| LayerNorm, indexer score, top-2048 (ties to the lower cell, NaN loses) | built, unrun (4) | `layer_norm`, `attn_score`, `attn_select` |
| `expf_ggml` softmax and attention value sum in cell order | built, unrun (4) | `attn_attend` (`attention*` kernels: wrong bits) |
| Head top-K | wired (stage 2); ties to the lower id | `topk.rs`, on a copy of the last token's row |

## Memory on the 16 GB card (13.5 GB cap for model and KV)
| What | Size | Basis |
|---|---|---|
| Dense matrices | 4,517 MiB | counted by the offload on the real file (S27-R019) |
| GDP state and conv history | 30 MiB | 32 x (24 x 64 x 128 + 3 x 16,896) x 4 B |
| K, V, indexer keys | about 20 MiB per 1,000 cells, 1.3 GiB at 64k (`f32`) | ADR 0058 |
| Scratch, command buffers | under 300 MiB | estimate |
| Expert store (what is left) | about 6.5-7 GiB at 64k: about 2,100 experts | estimate; 3.19 MiB an expert |

The 44.6 GiB of experts do not fit; misses stay.

## State, slots, rewind
- GDP state and history keep `LayerState::Linear`'s layout (R030); K, V and indexer keys keep `KvCache`'s. A slot save reads
  them back (30 MiB + the KV) and writes the same `KIND_NEMOCHONK` file; restore uploads.
- Rewind (S26-R010): copy the GDP states in VRAM before a verify window, then run the delta rule over the kept tokens' inputs,
  which the window left on the card. Not designed beyond this.
- **Fallback (R010 no longer holds).** With state on the card the CPU cannot finish a failed call. The request must fail and
  the next one replay from the last host snapshot (prompt cache). Keeping a host copy every token would move 30 MiB a token.
- **One logical device.** The expert store is on a second one today (`experts.rs`); the graph needs the store on its own
  device, still as a separate allocation the guard can free between tokens (R025). The graph does this since 3b
  (`experts.rs` takes a shared device; the offload still opens its own). The guard is not wired to the graph.

## Submissions and waits per token (estimate)
The route of a MoE block depends on the block before it, and the store never holds every expert, so each of the 28 MoE blocks
needs the host once: ids (or router logits) and the 768-value latent back, hits and misses split, miss rows and an event
forward. Blocks without a router join the segment before them.

| | Today (measured / read) | Graph |
|---|---|---|
| queue submits | 141-149 | 29 (28 segments ending in a router, one with the head) |
| host spins on a flag | - | 28 |
| fence waits | one per submit | 1 (the rest overlap: record segment L+1 while L's hits run) |
| device events set by the host | - | up to 28 (blocks with a miss) |
| readback | 4.8 MB | 28 x (2 KiB + 3 KiB) + logits top-K |

Decode estimate 12-16 ms a token against 37 ms ([execution plans 6.9](execution-plans.md), not measured).

## Stages
| # | Content | Size (new code) | State |
|---|---|---|---|
| 1 | Exact libm maths, GDP mixer graph | 6 shaders, ~600 lines Rust + tests | built; card tests passed |
| 2 | Stream read/write, dense FFN, head: GDP blocks with a dense FFN or none (`BlockGraph`) | 2 shaders, ~500 lines | built; card tests passed |
| 3a | MoE block with every expert on the host: router, latent projections, combine; a fence wait per routed block | 1 shader, ~400 lines | built; card tests passed |
| 3b | Expert store on the graph's device: resident experts on the card, the others on the CPU at the same time | no shader, ~150 lines | built, unrun |
| 4 | Attention block: caches on the card, LayerNorm, indexer, top-k, exact softmax | 4 shaders + 2 includes, ~600 lines Rust + tests | built, unrun |
| 5 | Whole-model forward, chaining, slots, rewind, failure handling, selection | ~1,500 lines | |
| 6 | Chunked prefill with long passes | GEMMs in the CPU's float order; may not be reachable with cooperative matrices (their sums differ) | |

Left over from 3b, for stage 5: the hits' outputs are read back to the host before the weighted sum (up to 10 x 768 values a
token in each of the 28 routed blocks of the real shape), and each routed block still ends in a fence wait; the flag and event round trip is not built.
Left over from 4: the caches have a fixed room (4,096 cells unless asked for), they cannot be uploaded (slots, restore),
tokens of a chunk are attended one dispatch after the other, and one invocation lists the selected cells.

Open risks: subnormals (no denormal mode set; attention weights below the smallest normal are excluded, S27-R039); the double → float conversion is assumed to round to nearest; prefill cannot
use cooperative matrices and keep the bits.
