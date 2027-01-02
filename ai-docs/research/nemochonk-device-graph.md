# `nemochonk` native device graph: design (work item 10)

State: **stages 1 to 4 pass on the card** (test-only kernels and graph). **Stage 5 has run on the card on the real file** (same
bits as the CPU, slower than the offload: "Real file" below): it is the whole model as one sequence (`NemoVk`), served only with `STRATA_NEMOCHONK_GRAPH=1` and `--device vulkan`
([S27](../specs/S27-nemochonk-hip.md) R040-R046). Stage 6 is partly built (four-row products); tiled attention is not. Figures are from the real
`nemochonk-nano-q4` header or measurements named; the rest are estimates.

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
| LayerNorm, indexer score, top-2048 (ties to the lower cell, NaN loses) | built (4) | `layer_norm`, `attn_score`, `attn_select` |
| `expf_ggml` softmax and attention value sum in cell order | built (4) | `attn_attend` (`attention*` kernels: wrong bits) |
| Head top-K | wired (stage 2); ties to the lower id | `topk.rs`, on a copy of the last token's row |

## Memory on the 16 GB card (13.5 GB cap for model and KV)
`strata_engine::nemo_graph::graph_bytes` on the real file's header (MiB; `--ignored the_real_files_plan` prints it). It is a
count of the buffers, not a measurement of the card.

| Cells | Weights | GDP state and rewind copy | K, V, indexer keys | Scratch | Total without the store |
|---|---|---|---|---|---|
| 4,096 | 4,626 | 60 | 80 | 48 | 4,815 |
| 32,768 | 4,626 | 60 | 640 | 48 | 5,375 |
| 65,536 | 4,626 | 60 | 1,280 | 48 | 6,015 |

The dense weights fit, all of them, so nothing dense stays on the CPU (the token embedding stays there: a table lookup).
The 44.6 GiB of experts do not fit: the store takes what is left (at 64k under the cap about 7.5 GiB, about 2,000 experts of
3.75 MiB; estimate), and the CPU computes the misses.

## State, slots, rewind, failure (as built, S27-R042..R044)
- GDP state and history keep `LayerState::Linear`'s layout, K, V and indexer keys `KvCache`'s, so the state reads back as the
  CPU engine's `SeqState` and a slot is the CPU engine's `KIND_NEMOCHONK` file, in both directions. A save at 64k cells reads
  1.3 GiB back.
- Rewind: a mark copies the GDP states and histories in VRAM (30 MiB), a rollback copies them back and truncates the caches,
  and the server feeds the kept tokens of the window again. The earlier plan (run only the delta rule over inputs left on the
  card) is not built: every block writes over the one set of intermediate buffers.
- A call is marked failed before its first submission and cleared after its last. A failed sequence is not finished on the
  CPU: it is reset, and the server replays from a saved session.
- **One logical device.** The store is on the graph's device, as its own allocations; the server's Vulkan guard drops all of
  it under pressure (S27-R046). The offload still opens its own device.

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
| 3b | Expert store on the graph's device: resident experts on the card, the others on the CPU at the same time | no shader, ~150 lines | built; card tests passed |
| 4 | Attention block: caches on the card, LayerNorm, indexer, top-k, exact softmax | 4 shaders + 2 includes, ~600 lines Rust + tests | built; card tests passed |
| 5 | Whole-model forward, chaining, slots, rewind, failure handling, selection | no shader, ~1,200 lines with tests | built; run on the real file |
| 6 | Chunked prefill with long passes | GEMMs in the CPU's float order; may not be reachable with cooperative matrices (their sums differ) | |

Left over after stage 5, all of it speed (sizes are estimates):
- the hits' outputs are read back to the host before the weighted sum (up to 10 x 768 values in each of 28 routed blocks), and
  each routed block ends in a fence wait (28 a token); combining on the card and the flag and event round trip are not built
  (about 2 shaders and 400 lines);
- a prompt uses the decode kernels 32 tokens at a time (stage 6, not sized);
- the candidates of a step are not selected on the card: the server reads the 262,144 logits back (about 50 lines);
- tokens of a chunk are attended one dispatch after the other, and one invocation lists the selected cells.

Not in the graph at all: a `kv` other than `f32`, the router trace, the expert profile, expert counts in `/health`'s device
counters, and `POST /v1/vram`.

Open risks: subnormals (no denormal mode set; attention weights below the smallest normal are excluded, S27-R039); the double → float conversion is assumed to round to nearest; prefill cannot
use cooperative matrices and keep the bits.

## Real file (2027-01-02)

Stage 5 on the Q4_K_XL file, card in desktop use. Crate test, 13.5 GB cap, 4,096 cells: logits of four tokens after a
40-token prompt and the state equal the CPU engine's bit for bit; planned and allocated 4,815 MiB, expert store
8,201 MiB (2,184 experts). Server, 4k context, 16 threads, two alternations: the same reply as the offload path, decode
11.5 tok/s against 28.7-31.7, time to first token (22 tokens) 49-58 ms against 12. So the graph stays opt-in
(`STRATA_NEMOCHONK_GRAPH=1`). Profiled by sampled backtraces: 81% of host wait time is the submission in `BlockGraph::host_experts`, the card work of
a routed block before its experts, about 2 ms each and 28 a token, so about 55 ms against the offload path's 33 ms for a
whole token. Inferred, not measured: it is the bit-exact kernels (f64 and emulated `expf`). The graph cannot beat the
offload unless those blocks get about three times cheaper, and none of the remaining stages does that: whether to relax
bit-exactness is the open decision.

## Where it stands (2027-01-02, after three exact speed-ups)

Per-kernel card times (temporary timestamps): `stream_read` was 31% (183 us a call, one thread adding about 3,000 squares
in f64) and now 12% (52 us: added in parallel, the serial order only near an f32 rounding boundary, S27-R032);
`gdp_norm` copied the row's values with one thread and now with all of them; prompt chunks multiply four rows from one
read of the weights. Same bits throughout. Server, real file, same reply as the offload path: decode 14.6 to 17.5-17.7
tok/s against the offload's 28-34; a 1,527-token prompt 60 to 65 tok/s against 107-123. The exact `Q8_0` products are
about half of the card time, about as long as the offload's whole token, so **in exact form the graph is not expected to
beat the offload** (inferred from the profile). It stays opt-in. Not built: tiled attention for a chunk (the rest of
stage 6), hits combined on the card, the flag/event round trip, candidates picked on the card. Any of the approximate
kernels that could change the picture would give up the CPU's bits: a separate decision.

