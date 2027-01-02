# S07: KV cache and recurrent state

Status: **implemented.** KV formats (f32 default, f16, int8, q4_0, k8v4) with save/restore, rollback after speculation (S06-R004), `truncate_to` and slot files (S12f). A resident KV window (R005) on four Vulkan engines (one real-file run, ADR 0068); no per-category memory budget (R007). Slot sizes measured on real sessions: a Qwen3-30B slot is 2,182,011 bytes for 8 tokens, the Swift pack's 119,487,279, `qwen35moe`'s 65,490 for 5.

## Purpose
Define what per-sequence state the model keeps, its sizes, how it is advanced/rolled back/snapshotted, and which compressed KV formats exist, so S06 (rollback), S09 (prefill) and S10 (checkpoints) have one definition.

## State inventory (Swift `qwen4exp`, per sequence)
| State | Layers | Shape | Bytes |
| --- | --- | --- | --- |
| Attention K and V per cell | 12 attention layers | `K,V: [2 kv-heads, 256]` per cell | 1024 values/cell/layer: f16 2 KiB, int8 ~1 KiB plus scales |
| Indexer keys (raw) per cell | 12 | `[128]` | 512 B f32 per cell and layer |
| GDN conv state | 36 recurrent | `[3, 10240]` | 122,880 B f32 each, ~4.2 MiB total |
| GDN recurrent state `S` | 36 | `[128,128,48]` f32 | 3 MiB each, **108 MiB total** |
| PLE conv history | 1 (layer 1) | `[9, 10240]` | 360 KiB |
| PLE token history | 1 | last `ngram-1 = 2` token ids (+ EOS rule) | 8 B |
| Position counter / token history | seq | ids of all tokens (penalties, lookup drafter, PLE) | 4 B/token |

A CPU prompt-cache snapshot is the whole sequence state (KV, indexer keys, recurrent and PLE state), so it needs no replay.

## Requirements
- **S07-R001 State is a value:** a sequence-state type owning all of the above for one sequence, with `clone`/`snapshot`, `restore`, and `truncate_to(pos)` (drop KV cells >= pos). The model code is semantically pure over `(weights, state, tokens) -> (logits, state')`; implementations mutate in place.
- **S07-R002 Rollback after speculation** per S06-R004 (state after commit == sequential processing of kept tokens). For recurrent parts this needs either per-token snapshots in the window or replay; both allowed.
- **S07-R003 Dense KV semantics:** attention over cells `0..n` of a layer reads K/V exactly as appended (quantised formats dequantise on read); causal; GQA.
- **S07-R004 Compressed KV formats**, format selectable per launch (`--kv`, config `model.kv`), changing only numerics. Default `f32`, so oracle parity is unchanged. Real compact storage in `KvStore`: `f16` 2 B/value (numerically identical to round-on-append), `int8` (`q8_0`) 1 B/value plus one f32 scale per head row (max error half a step of the row max), `q4_0` 4-bit values with one scale per head row (~0.53 B/value at head size 128), `k8v4` int8 keys and 4-bit values. Slot files store f32 and re-pack on load. Tiny-model relative logit error: int8 0.009, k8v4 0.021, q4_0 0.028. Qwen3.6 greedy answers are identical with int8 and unchanged with q4_0 and k8v4. KV is ~20 KB/token in f32 on Qwen3.6 (10 attention layers, 2 KV heads x 128), so int8 saves ~15 KB/token. **Not measured:** perplexity or long-context quality of the 4-bit formats. On Vulkan only `qwen4exp` and Ternary Bonsai take a format other than f32.
- **S07-R005 Resident window (`--kv-resident N`):** only the N most recently used cells' K/V are kept in fast memory (VRAM), the rest stream from host RAM on demand; semantically invisible. Vulkan `qwen3`, `qwen3moe`, `qwen2moe` and Mixtral only (S19-R195, ADR 0068); every other engine refuses `device.kv_resident`. One real-file run (`qwen3-4b`: same reply, less card memory, slower decode; ADR 0068).
- **S07-R006 Context limit:** the context length (config key `model.context`) bounds cells; exceeding it is an error to the caller (HTTP 400), never a silent truncation or wrap.
- **S07-R007 Memory accounting:** every allocation is accounted against a budget object that reports current use per category (KV, indexer, recurrent, checkpoints, experts) for `/metrics` and the planner, and allocation failure is a typed error (`OutOfMemory{category, requested}`), not an abort. **Not met:** there is no budget object or typed per-category error; `/metrics` reports the KV bytes of the last request (host and device, S23-R018).
- **S07-R008 Multi-sequence:** state objects are independent; a slot pool (S09/S10) owns N of them. Batch slots are opt-in and later. Covered for the engine (`strata-engine/tests/state_independence.rs`); the server's slot pool is not covered by this test.

## Hardening
- `KvStore::truncate` on an int8 cache rounds down to whole quantisation rows.
- `KvStore::read` has the same bounds contract for every format (a read past the end stops there).
- gemma4 restores quantised slots with each layer's own KV row width (`strata-engine/src/slotfile.rs`).
