# HIP routed-expert read sites (appendix to ADR 0021)

Date:. Basis: the source at commit `76d977b` (worktree branch `worktree-agent-a2498a6b9dd298559`), read
without running anything. Every line reference below was read in that source. Statements marked *(inferred)* come from
reasoning over the code, not from a run. Nothing here is measured.

**Line numbers are as of `76d977b` and have drifted:** ADR 0021 stages 1-4 edited most of the files named here (`qwen3moe.rs`, `moe.rs`, `model4.rs`, `lib.rs` of `strata-hip`). Look the symbol up by name; do not trust the numbers. The *sites* (every place a routed expert address is computed) are what the stage 1 pointer table replaced; ADR 0021 "Stage 1 built" is the current record.

## 1. How an expert address is computed today

- The only stride is `Mat::per_expert = rows * row_bytes(kind, cols)` (`crates/strata-hip/src/qwen3moe.rs:137`, since renamed `mat.rs`, field at
  :58). `Mat::row_bytes` is `(cols / block_elems) * block_bytes` (`qwen3moe.rs:64`).
- A routed tensor is one buffer holding `experts` copies back to back (`qwen3moe.rs:138-140` checks the byte count).
  Expert `e` lives at byte offset `e * per_expert` from the buffer base. Nothing else in the engine stores an expert address.
- `per_expert` is consumed at exactly these sites: `qwen3moe.rs:187` (placement), `:192` (bucketable), `:211` (bucketed
  matvec), `:246` (RowSel), `:308` (per-token offset); kernels `kernels.hip:87` (`sel_weights`), `:2315` and `:2456`
  (bucketed), `:3000`-`:3023` (the bucketed entry point).

## 2. Device kernels that read routed-expert weights

All routed rows go through one helper, `sel_weights` (`crates/strata-hip/hip/kernels.hip:85-88`): if `RowSel::eids` is
null the weight base is used as is, else the base plus `eids[blockIdx.y * eid_stride + eslot] * per_expert`. `blockIdx.y`
is the token row. `RowSel` is declared at `kernels.hip:40-49` and mirrored in Rust at `crates/strata-hip/src/batch.rs:21-30`
(constructor `with_experts` at `batch.rs:51-63`).

| Kernel | Line (sel_weights call) | Quant kinds | Reached by | Routed? |
|---|---|---|---|---|
| `k_matvec_q8k_exact` | 2018 (2021) | Q2_K..Q6_K, IQ2_XXS, IQ3_XXS, IQ2_S, IQ3_S, IQ1_M, IQ4_XS | `launch_q8k` (`kernels.hip:3410`) unless the Q6_K lanes path applies | yes |
| `k_matvec_q6k_lanes` | 2120 (2123) | Q6_K only, when `nb * 8 <= 256` | `launch_q8k`, any `eids` | yes |
| `k_matvec_q8k_tiled4` | 2166 (no `sel_weights`; takes `w` directly) | Q4_K, Q5_K | `launch_q8k` only when `sel.eids == nullptr && rows >= 2` (`kernels.hip:3426`) | **no**: a shared-weight path. Must keep that guard. |
| `k_matvec_q80act_exact` | 2523 (2526) | IQ4_NL (40), Q2_0 (41) | `launch_q80act` | yes |
| `k_matvec_q8_0_exact` | 2578 (2584) | Q8_0 | `launch_q8_0` | yes |
| `k_matvec_f32_exact` | 2613 (2616) | F32 | `launch_f32` | yes |
| `k_matvec_f16_exact` | 2623 (2629) | F16 | `launch_f16` | yes |
| `k_matvec_bf16_exact` | 2679 (2685) | BF16 | `launch_bf16` | yes |
| `k_bucket_q8k_tiled4` | 2297; weight at 2315: `w_base + tile_expert[tile] * per_expert` | Q4_K, Q5_K | `strata_hip_bucket_matvec` (`kernels.hip:3000`) | yes (tile table) |
| `k_bucket_q6k_lanes4` | 2437; weight at 2456 | Q6_K | `strata_hip_bucket_matvec` | yes (tile table) |
| `k_bucket_build` | 2260 | builds the tile table from `ids` (`tile_expert`, `tile_pairs`) | `strata_hip_bucket_build` | indexes by expert id, reads no weights |
| `k_count_routes` | 2966 | counts `ids`; reads no weights | after each router call | no |

Quant-kind coverage: the exact kernels cover every kind `exact_kind` accepts (`qwen3moe.rs:28-49`), that is F32, F16,
BF16, Q8_0, Q2_K..Q6_K, IQ2_XXS, IQ3_XXS, IQ2_S, IQ3_S, IQ1_M, IQ4_XS, IQ4_NL, Q2_0. The routed kernels have the same
`sel_weights` arithmetic for every kind, so a table change touches one helper for seven of them plus the two bucketed
kernels.

**Not on the engine path:** the vendored upstream kernels in `native_mmvq.cu` and `iq_kernels.cu` (`mmvq_f32`,
`lib.rs:566-600`, `mmvq_f32_at` at `lib.rs:1946-1975`, removed as unused) have no caller in the model code. They are reached only from
`tests/qwen3moe_hip.rs:194-220`. *(verified by grep)*. They need no change for this design.

## 3. Host call sites that pass an expert index

The host either knows the expert (per-token path) or passes the device's id array (batched path).

| Site | Mode | How the address is formed |
|---|---|---|
| `qwen3moe.rs:298-335` `Mat::matvec(Some(e))` | per token, host id | `offset = e * per_expert` into one buffer; `_at` kernels (`lib.rs:1636-1917`). Iq4Nl/Q2_0 use `matvec_rows` with that offset (`qwen3moe.rs:326-335`). |
| `qwen3moe.rs:229-296` `Mat::matvec_rows(route)` | batched, device id | `RowSel::with_experts(ids, slot, stride, per_expert)` (`:244-246`) |
| `qwen3moe.rs:198-216` `Mat::matvec_bucketed` | batched, tile table | `hip.bucket_matvec(..., per_expert, ...)` |
| `qwen3moe.rs:1449-1480` | the prefill chunk: bucketed when `offloaded > 0 && bucket_ok` (`:1449`, `:1270`), else the rows path | |
| `moe.rs:822-849` (per-token, `step`) | host ids downloaded at `moe.rs:822` | `matvec(Some(expert))` at `:835-839` |
| `moe.rs:1177-1188` (chunk) | device ids | `matvec_rows(route)` |
| `qwen3moe.rs:997-1015` (per-token, `step`) | host ids downloaded at `:997` | `matvec(Some(expert))` at `:1011-1015` |
| `model35.rs:961-978` (per-token) | host ids downloaded at `:961` | `matvec(Some(expert))` at `:974-978` |
| `model35.rs:1497-1503` (chunk) | device ids | `matvec_rows(route)` |
| `model4.rs:1407-1440` `moe4` (per token) | host ids downloaded at `:1423` | `matvec(Some(expert))` at `:1436-1440` |
| `model4.rs:2157-2193` (chunk, whole model on the device) | device ids | `matvec_rows(route)` at `:2179-2183` (added, see the correction above) |

Shared experts are excluded by construction: they are loaded with `Mat::load` (not `load_expert`), so `eids` is null and the
kernel uses the base pointer: `moe.rs:490-492`, `model35.rs:494-496`, `model4.rs:644-646` *(qwen3moe has none)*. They are
also always resident (no `claim_expert_bytes`).

**Which path decode takes** *(verified in the source)*:
- `qwen3moe`, `moe` (`qwen2moe`, `mixtral`) and `qwen35moe`: `forward` calls `step_rows(&[token])` whenever a chunk
  is built (`qwen3moe.rs:852-857`, `moe.rs:665-670`, `model35.rs:659-664`). That is the device-routed `RowSel` path with
  one row. No host readback of ids. The bucketed kernels are not used at one row (`bucket_ok` needs `n >= 2`).
- `qwen4exp`: `forward` calls `step_rows` only when `chunk_ok(1)` (`model4.rs:929-934`); otherwise it runs `step`, whose
  MoE is `moe4` (`model4.rs:1334`, `:1407`). `moe4` downloads ids to the host (`:1423`), so its routed matvecs are
  host-indexed `Mat::matvec(Some(e))` calls, not `RowSel`. **Correction (ADR 0021 stage 1):** the chunk path
  does use `RowSel`. Its MoE (`model4.rs:2157-2193`, the device-routed block of the token-batched chunk) calls
  `moe.gate/up/down.matvec_rows(hip, route, ...)` with `route = Some((&c.ids, slot, s.used))` (`:2177-2183`), so the
  whole-model device prefill of `qwen4exp` reads routed experts through `sel_weights`, and the table covers it. The
  earlier statement ("no routed `matvec_rows` call") was wrong; the grep that missed it used the wrong argument name.

## 4. Where the bytes come from (non-resident experts today)

- `Mat::load_expert` (`qwen3moe.rs:81-88`) asks `Hip::claim_expert_bytes` (`lib.rs:416-429`, budget in
  `expert_budget`, set by `set_expert_vram_budget` at `lib.rs:288`). A tensor that does not fit gets
  `Hip::buffer_host` (`lib.rs:436`, the copy at `:451`) which is `hipHostMalloc(..., hipHostMallocMapped)`
  (`kernels.hip:2803-2806`).
- The kernels take that buffer's host pointer as a device address (`w.ptr`, the same pointer as for VRAM). The engine
  already relies on the device being able to read pinned host memory at the same address (UVA). *(verified: `buffer_host`
  returns `ptr: p` and every kernel takes `w.ptr`)*. This is a precondition today, too.
- Accounting is per tensor: `offloaded` counts whole fused tensors (`lib.rs:414-430`), not experts. This is the granularity
  the ADR 0019 seventh addendum describes.

## 5. Other facts used by the design

- `expert_plan::plan` takes a per-layer expert byte size (`crates/strata-engine/src/expert_plan.rs:271-298`) and returns the
  longest prefix of the ranking that fits. `ResidencyMap` (`:363-423`) holds `(layer, expert) -> slot | -1`, and
  `ResidencyTable` (`:426-455`) is the snapshot holder. `replan_after_alloc_failure` (`:335`) is the S08-R015 halving.
- The wgpu adaptive rule is `strata-gpu/src/engine.rs:2060-2100`. Per layer, up to `max_swaps` times, swap the hottest
  non-resident expert for the coldest resident one, if and only if the hot count is strictly greater.
- The HIP resize is `resize_expert_cache` (`crates/strata-server/src/hip.rs:977-1030`): unload, recompute the budget from
  free VRAM minus reserve, non-expert weights and 128 MiB, load again. The unload drops the sequence's device state.
- `Hip::upload` is `hipMemcpyAsync` on the engine stream from a pageable source (`lib.rs:481-492`). `Hip::sync` is at
  `lib.rs:247`. A swap copy must be synchronised before the host touches its source again.
- Route counts are device counters (`RouteCounts`, `lib.rs:2106-2180`), `counts[layer * n_expert + expert]`, u32.
  `take` reads and zeroes them. These are the S08 profile's input.
- Pinned host memory: `hipHostMallocMapped` (above). Coherent pinned memory is used only for the KV host halves.

## 6. Sizes (*inferred from the block sizes, not read from a file*)

For a uniform K-quant gate/up/down with `cols = e`, `rows = nff` (gate and up) and `cols = nff`, `rows = e` (down), one
expert's three matrices are `3 * rows * (cols / 256) * block_bytes`. With Q4_K (144 bytes per 256) and `e = 2048`,
`nff = 768`, that is 884,736 bytes per matrix and 2,654,208 bytes (2.53 MiB) per expert. A 128-expert layer is 324 MiB,
48 layers 15.6 GiB. Q4_K_M mixes other K-quants (for example Q6_K for some `ffn_down_exps` tensors), so real per-layer
sizes differ, which is why the planner takes a per-layer size. The real-file numbers are not re-derived here.

## 7. What was not checked

- No build or test was run. Nothing in this appendix is a timing.
- `k_matvec_q8k_tiled4` and `k_bucket_*`: the tile-loop bodies were read only in part (the start of each, to the weight and activation addressing).
- Register and occupancy effect of the pointer load: not inspected (no `hipcc` resource-usage output was taken).
- Whether `k_bucket_*` ever runs at one row: read from `bucket_ok` (`qwen3moe.rs:1270-1278`), not traced for every model.
