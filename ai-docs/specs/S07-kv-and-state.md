# S07: KV cache and recurrent state

Status: **implemented in part; reviewed**. `strata-engine` (state module). KV formats (F32/F16/Int8) with save/restore, rollback after speculation (S06-R004), `truncate_to`, slot files for all five architectures (S12f) and the device-side equivalents (S19-R103/R104) are built and tested; **7 of 8** requirement ids have tests. The uncovered one is **S07-R005 (resident KV window, `--kv-resident N`)**, a milestone-M4 performance feature: there is no fast/host memory tier in this engine to split cells across, so it is deferred with that reason rather than unimplemented by oversight. The sizes in the table below are now measured on real sessions (a Qwen3-30B slot is 2,182,011 bytes for 8 tokens; the Swift pack's is 119,487,279; `qwen35moe`'s 65,490 for 5), not only computed from shapes.

## Purpose
Define exactly what per-sequence state the model keeps, its sizes, how it is advanced/rolled back/snapshotted, and which compressed KV formats exist, so S06 (rollback), S09 (prefill) and S10 (checkpoints) have one definition.

## Sources studied
S04 (shapes), `docs/DETAILS.md` L79-L94 (resident KV, `--kv` formats), `docs/KV_PREFETCH.md`, `docs/DETAILS.md` L868 (checkpoint ~118 MB), `include/strata/core/verify.hpp` (what a window appends/commits). Not read: `session.cpp` (977 lines), `layer.cpp` KV code, quant KV kernels.

## State inventory (Swift/qwen4exp, per sequence)
| State | Layers | Shape | Bytes (f32 / as stored) |
| --- | --- | --- | --- |
| Attention K and V per cell | 12 attention layers | `K,V: [2 kv-heads, 256]` per cell | 2·2·256 = 1024 values/cell/layer; f16: 2 KiB; int8 ~1 KiB (+scales `[UNVERIFIED]`); **12 layers => ~24 KiB/cell (f16), ~12 KiB (int8)**; 131,072 cells int8 ≈ 1.5 GiB, 262,144 ≈ 3 GiB |
| Indexer keys (raw) per cell | 12 | `[128]` | 512 B f32 / cell / layer => ~6 KiB/cell if f32 (formats `[UNVERIFIED]`) |
| GDN conv state | 36 recurrent | `[3 (=conv_kernel-1), 10240]` | 122,880 B f32 each ≈ 4.2 MiB total |
| GDN recurrent state `S` | 36 | `[128,128,48]` f32 | 3 MiB each = **108 MiB total** |
| PLE conv history | 1 (layer 1) | `[(4-1)*3 = 9, 10240]` | 360 KiB |
| PLE token history | 1 | last `ngram-1 = 2` token ids (+ EOS rule) | 8 B |
| Position counter / token history | seq | ids of all tokens (for penalties, suffix drafter, PLE) | 4 B/token |
| MTP drafter KV | MTP layer | like one attention layer + indexer | `[UNVERIFIED]` |
Cross-check: upstream says a conversation checkpoint is "~118 MB" and is taken at turn starts/every 16K tokens: recurrent 108 MiB + conv 4.2 MiB + PLE 0.4 MiB + small = ~113 MiB ≈ 118 MB. The checkpoint therefore holds the **recurrent state only**, not the attention KV (KV is rebuilt by re-reading? — **no**: see S10 O1; `[UNVERIFIED]` how a resume gets the K/V back; likely the live session keeps KV and a checkpoint is only valid for prefixes the live KV still covers, or KV is snapshotted separately).

## Requirements
- **S07-R001 State is a value:** a `SeqState` type owning all of the above for one sequence, with `clone`/`snapshot` (recurrent parts + position), `restore`, and `truncate_to(pos)` (drop KV cells >= pos). The model code is pure over `(weights, SeqState, tokens) -> (logits, SeqState')` semantically; implementations mutate in place.
- **S07-R002 Rollback after speculation** per S06-R004 (state after commit == sequential processing of kept tokens). For recurrent parts this needs either per-token snapshots in the window or replay; both allowed.
- **S07-R003 Dense KV semantics:** attention over cells `0..n` of a layer reads K/V exactly as appended (quantised formats dequantise on read); causal; GQA.
- **S07-R004 Compressed KV formats** (**implemented for `f32`/`f16`/`int8`:** real compact storage in `strata_engine::attention::KvStore`, `f16` = 2 B/value (numerically identical to the old round-on-append), `int8` = 1 B/value + one f32 scale per head row (max error half a step of the row max); slot files store f32 and re-pack on load; `strata serve --kv`, `launch --kv`, config `model.kv`; default stays `f32` so oracle parity is unchanged, the spec default `int8` is NOT adopted yet; `q4_0` (4-bit, two per byte, one f32 scale per head row; ~0.53 B/value at head size 128) and `k8v4` (int8 keys, 4-bit values) added; tiny-model relative logit error int8 0.009, k8v4 0.021, q4_0 0.028; live Qwen3.6 greedy answer unchanged with both. Perplexity/long-context quality of the 4-bit formats is NOT measured. Measured: Qwen3.6 greedy answer identical with int8; KV is ~20 KB/token in f32 on this model (10 attention layers, 2 KV heads x 128), so int8 saves ~15 KB/token (~2 GB at 128k context) but RSS at short context is unchanged.) (opt-in; default `int8`): `int8` (default), `q4_0` (half the memory of int8 `[UNVERIFIED claim from docs]`), `k8v4` (K int8, V 4-bit), `fp16`. Required: per-format round-trip error bounds measured vs f32 on real K/V (tolerance table in S11), format selectable per launch (`--kv`), changes only numerics.
- **S07-R005 Resident window (`--kv-resident N`):** only the N most-recently/most-used cells' K/V are kept in fast memory (VRAM); the rest stream from host RAM on demand; with QSA only selected blocks + tail are read, which makes this efficient. Semantically invisible (same attention result). Performance feature: milestone M4.
  *Status: skipped, not implemented, no test.* There is no fast/host memory tier in the engine to split cells across; this is milestone M4 infrastructure.
- **S07-R006 Context limit:** `max_context` (config) bounds cells; exceeding is an error to the caller (S12 maps to 400); never silently truncate or wrap.
- **S07-R007 Memory accounting:** every allocation is accounted against a budget object that can report current use per category (KV, indexer, recurrent, checkpoints, experts) for `/metrics` and for the planner (`--plan`). Allocation failure is a typed error (`OutOfMemory{category, requested}`), not an abort. (Rust improvement.)
- **S07-R008 Multi-sequence:** state objects are independent; a slot pool (S09/S10) owns N of them. Batch slots are opt-in and later.
  *Status: covered for the engine* (`crates/strata-engine/tests/state_independence.rs`, both models: two states advanced in turns, on two threads, and with a checkpoint on one restored while the other runs). The slot pool itself lives in `strata-server` and is not covered by this test.

## Tests
State clone/restore/truncate equivalences; size formula tests against the table; quantised-KV round-trip bounds; fuzz: random append/rollback/commit sequences keep invariants (cell counts, position); memory-budget exhaustion returns typed errors.

## Open questions
O1 exact f16/int8 layouts and scale granularity (read `src/core/session.cpp`, KV kernels); O2 indexer key storage format; O3 whether checkpoints include KV (see S10).
