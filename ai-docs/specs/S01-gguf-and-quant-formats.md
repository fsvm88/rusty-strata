# S01: GGUF container and quantisation block formats

Status: **implemented and tested; reviewed**. Crate `strata-gguf`. Requirement coverage: **26/26** ids have tests (`xtask spec-coverage`); the container, split sets, the model id (three SHA-256 digests), completeness checks and every quant type the engine has an integer kernel for are checked against ggml's reference dequantisers and, for the real files, against the vendor's own bytes (Qwen3-30B-A3B Q4_K_M, the Swift IQ2_XS pack: geometry verified on 1,255 tensors). Q2_K (id 10, R026) was added: geometry, dequantisation and the Q8_K dot path, with a ggml fixture; no real file uses it here yet. Open questions O1-O4 are recorded and none blocks: O1 is answered by S11 (both dequantised and integer-dot paths exist), O2/O3 are informational/licensing notes, O4 is routed to S16. The one uncovered-by-design item is upstream's repacked "pack" format, which is out of scope here (S16).

## Purpose
Read GGUF v3 files (single and split shards) and dequantise every tensor type present in the target packs, bit-exactly
equal to ggml's reference dequantisers. Everything else in the engine sits on this.

## Sources studied
- Upstream reader `include/strata/artifact/gguf_reader.hpp` (606 lines; type names/geometry tables, split handling), `src/artifact/dequant.cpp`.
- ggml reference: `third_party/llama.cpp/ggml/include/ggml.h` (type ids 0..42), `ggml/src/ggml-common.h` (block structs, tables),
  `ggml/src/ggml-quants.c` (`dequantize_row_*` for q8_0, q6_K, iq2_xxs, iq2_s, iq1_m, iq3_s, iq4_nl, iq4_xs, q2_0). Upstream commit e8ca9af.
- Real files: Swift IQ2_XS shards 1+2 and `mtp/mtp-q2_0.gguf`, parsed by throwaway scripts (see Measurements).
- Not yet read: upstream's GPU/CPU matmul paths (do they dequantise, or use integer dots on Q8_K-quantised activations? see O1).

## Measurements (reproducible with the scripts' logic; scripts are in scratchpad, to be re-created under `tools/` in Stage B)
- All 3 files are GGUF **v3**, alignment **32**, little endian. Shard 1: 342 tensors, data starts at byte 10,967,808; shard 2: 882 tensors, data at 56,320. `split.count=2`, `split.tensors.count=1224`.
- Tensor type census, both shards combined (count): F32 388, BF16 388, IQ4_XS 181, IQ2_S 68, Q2_0 53, IQ3_S 44, Q6_K 29, IQ4_NL 37, IQ2_XXS 22, IQ1_M 6, Q8_0 7, F16 1. MTP file: F32 9, BF16 20, Q2_0 2.
- **The pack is named "IQ2_XS" but contains zero IQ2_XS tensors.** Expert tensors: `ffn_down_exps` = Q2_0 (all 48 layers); `ffn_gate_exps`/`ffn_up_exps` = IQ2_S (34 layers), IQ2_XXS (11), IQ1_M (3), chosen per layer. `per_layer_token_embd` = IQ4_NL (26.8 GiB). Bulk of payload bytes: IQ4_NL 26.9 GiB (PLE table), IQ2_S 17.0, Q2_0 10.6, IQ2_XXS 4.4.
- **Geometry check:** for all 1,255 tensors, `offset[i+1]-offset[i] == round_up(32, nelements/blk_elems*blk_bytes)` with the table below, zero mismatches, all offsets 32-aligned. Total payload 64.29 GiB.

## Container format (requirements)
- **S01-R001** Header: magic `GGUF`, `u32` version (accept 3; reject others with a clear error), `u64` tensor_count, `u64` kv_count.
- **S01-R002** KV value types 0..12: u8,i8,u16,i16,u32,i32,f32,bool,string,array,u64,i64,f64. String = `u64` length + bytes (UTF-8, not NUL-terminated; lossy decode must not panic). Array = `u32` elem type + `u64` count + elements; nested arrays allowed in principle.
- **S01-R003** Tensor info: string name, `u32` n_dims, `u64` dims[n_dims] (**dims[0] is the contiguous/innermost axis**), `u32` type id, `u64` offset relative to the data section.
- **S01-R004** Data section starts at `round_up(general.alignment (default 32), end of tensor-info table)`. Tensor `offset` is relative to it and a multiple of alignment. **Status: enforced**: an offset that is not a multiple is `GgufError::MisalignedOffset` (checked after the alignment key is read). The four real GGUF headers available locally (the draft file, both Swift shards, the llama.cpp vocab file) have every offset aligned, so the rule costs nothing on them. Tested in `tests/hostile.rs` (`hostile_counts_and_lengths_get_their_typed_errors`).
- **S01-R005** Row size of a tensor = `dims[0]/blk_elems*blk_bytes`; `dims[0]` must be a multiple of `blk_elems` (else error). Tensor byte size = row size * product(dims[1..]). Higher dims are plain row-major strides over rows (fused expert tensor `[in, out, n_expert]`: expert `e` starts at `e*out*row_size`).
- **S01-R006** Split files: `split.no`, `split.count`, `split.tensors.count`; each shard holds distinct tensors with its own data section; a loader must open all shards (`-0000N-of-0000M` naming), reject missing/duplicate tensors and a total != `split.tensors.count`. Only shard 0 carries the model metadata (shard 1 here has fewer KV: not yet measured, `[UNVERIFIED]`).
- **S01-R007** Reads are mmap-based and zero-copy; a tensor view is `(&[u8], type, dims)`; no tensor is dequantised unless asked. Files > RAM (64 GiB vs 50 GiB budget) must be usable.
- **S01-R008** Unknown type id or unsupported-but-known type: error naming the id and tensor; never silently misread. Truncated file / offset beyond EOF / dims overflow (u64) are errors, not panics. **Status: tested as hostile input** in `tests/hostile.rs`: truncation at every byte offset, seeded damage in every region (4 seeds x 1500 mutations, seed named on failure), and every count, length, dimension, type, offset and alignment field at 19 hostile values. The sweep found a real panic, fixed: a tensor with no dimensions made `TensorInfo::n_bytes` slice past its end (`dims[1..]` on an empty list); it is now `BadDims`. Inputs refused before are still refused; some now get a more specific error (`BadCount` for an impossible count, `MisalignedOffset` for a misaligned offset) instead of `Truncated` or an accidental read.
- **S01-R025 Counts bound the reserve (hostile input):** a count or length from the file is refused before anything is reserved for it when the bytes that remain cannot hold its minimum encoding: the metadata count (13 bytes per entry), the tensor count (24), each array (the element count times its minimum size: 1, 2, 4 or 8 bytes, 8 for a string, 12 for a nested array) and each dimension count (8 per dimension). Metadata arrays hold at most 2^24 elements whatever the file size. Storage is reserved up front only for fixed-size element types, whose count is then exact; other arrays grow as they parse. **Status: implemented.** Tested by `tests/hostile.rs` (a 2^24 + 1 array count in a file with 16 MiB after it is refused by the cap; counts past the file's bytes are refused as `BadCount` before any element is read). **Not measured:** the reserve is bounded by construction, not by a counting allocator (unsafe is not allowed in tests). A metadata element is a Rust enum (`Value`) in memory, several times the size of its encoding for small elements, so a valid array can take a multiple of its file size in memory; no real file is near the cap.
- **S01-R009** Architecture guard is the caller's job (`general.architecture` registry, S17); the GGUF crate stays model-agnostic.

## Block formats (elems per block / bytes per block; all multi-byte fields little endian; `d` etc. are IEEE binary16 unless noted)
| Id | Type | elems/bytes | Layout (byte order within block) |
| --- | --- | --- | --- |
| 0 | F32 | 1/4 | raw |
| 1 | F16 | 1/2 | raw binary16 |
| 30 | BF16 | 1/2 | raw bfloat16 (upper 16 bits of f32) |
| 8 | Q8_0 | 32/34 | `d:f16`, `qs:i8[32]`; `y=d*qs` |
| 10 | Q2_K | 256/84 | `scales:u8[16]` (low nibble = 4-bit scale, high nibble = 4-bit min of one 16-value sub-block), `qs:u8[64]` (2 bits per element), `d:f16`, `dmin:f16` |
| 14 | Q6_K | 256/210 | `ql:u8[128]`, `qh:u8[64]`, `scales:i8[16]`, `d:f16` |
| 16 | IQ2_XXS | 256/66 | `d:f16`, `qs:u16[32]` (viewed as 8 groups of 2xu32) |
| 22 | IQ2_S | 256/82 | `d:f16`, `qs:u8[64]` (first 32 = grid idx low bits, next 32 = sign bytes), `qh:u8[8]`, `scales:u8[8]` |
| 21 | IQ3_S | 256/110 | `d:f16`, `qs:u8[64]`, `qh:u8[8]`, `signs:u8[32]`, `scales:u8[4]` |
| 29 | IQ1_M | 256/56 | `qs:u8[32]`, `qh:u8[16]`, `scales:u8[8]` (no `d`; the f16 super-scale is scattered over the 4 nibble-tops of `scales`) |
| 20 | IQ4_NL | 32/18 | `d:f16`, `qs:u8[16]` (nibbles) |
| 23 | IQ4_XS | 256/136 | `d:f16`, `scales_h:u16`, `scales_l:u8[4]`, `qs:u8[128]` |
| 42 | Q2_0 | 64/18 | `d:f16`, `qs:u8[16]`, 2 bits per element, element j = `(qs[j/4] >> ((j%4)*2)) & 3`; value `(q-1)*d` so levels are {-d, 0, +d, +2d} (non-symmetric; comment in ggml says "PrismML ternary 2-bit") |

Types used by other supported packs (ids 2,3,6,7,9,11,15,17,19,24,34,35,39..41) are defined in ggml but **not yet specified here**: add when a target pack needs them (S16 pack catalog); Q3_K and IQ2_XS are likely for the Unsloth packs.

### Dequantisation (reference algorithms; evaluation order matters for bit-exactness, f32 arithmetic)
- **S01-R010 Q8_0:** `y[j] = (qs[j] as f32) * d`.
- **S01-R011 Q2_0:** `y[j] = ((q as i32 - 1) as f32) * d` (`q` as above).
- **S01-R012 Q6_K:** for n in {0,128}: for l in 0..32, `is=l/16`: `q1=(ql[l]&15 | ((qh[l]>>0)&3)<<4) - 32`, `q2=(ql[l+32]&15 | ((qh[l]>>2)&3)<<4) - 32`, `q3=(ql[l]>>4 | ((qh[l]>>4)&3)<<4) - 32`, `q4=(ql[l+32]>>4 | ((qh[l]>>6)&3)<<4) - 32`; `y[l]=d*sc[is]*q1`, `y[l+32]=d*sc[is+2]*q2`, `y[l+64]=d*sc[is+4]*q3`, `y[l+96]=d*sc[is+6]*q4` (left-assoc: `(d*sc)*q`); then `y+=128, ql+=64, qh+=32, sc+=8`.
- **S01-R013 IQ4_NL:** `y[j]=d*K[qs[j]&15]`, `y[j+16]=d*K[qs[j]>>4]`, `K = kvalues_iq4nl` (16 i8 table in ggml-common.h line 1120).
- **S01-R014 IQ4_XS:** per 32-group `ib`: `ls=((scales_l[ib/2]>>(4*(ib%2)))&15) | (((scales_h>>(2*ib))&3)<<4)`, `dl=d*(ls-32)`; `y[j]=dl*K[qs[j]&15]`, `y[j+16]=dl*K[qs[j]>>4]` for j<16; qs advances 16 per group.
- **S01-R015 IQ2_XXS:** per 32-group: `aux32 = qs[4*ib32 .. +8]` as 2xu32 LE; `db=d*(0.5+(aux32[1]>>28) as f32)*0.25`; for l in 0..4: grid = `iq2xxs_grid[aux8[l]]` (8 bytes), `signs=ksigns_iq2xs[(aux32[1]>>(7*l))&127]`; `y[j]=db*grid[j]*(signs & kmask[j] ? -1 : 1)`.
- **S01-R016 IQ2_S:** per 32-group: `db[0]=d*(0.5+(scales[ib32]&15))*0.25`, `db[1]=d*(0.5+(scales[ib32]>>4))*0.25`; for l in 0..4: idx = `qs[l] | ((qh[ib32] << (8-2l)) & 0x300)`, grid = `iq2s_grid[idx]`, dl=`db[l/2]`, `y[j]=dl*grid[j]*(signs[l] & kmask[j] ? -1 : 1)` where `signs = qs+32` region advancing 4 per group; qs advances 4 per group.
- **S01-R017 IQ3_S:** per pair of 32-groups (ib32 += 2): `db1=d*(1+2*(scales[ib32/2]&15))`, `db2=d*(1+2*(scales[ib32/2]>>4))`; two passes of 4 steps each: `grid1=iq3s_grid[qs[2l] | ((qh[p] << (8-2l)) & 256)]`, `grid2=iq3s_grid[qs[2l+1] | ((qh[p] << (7-2l)) & 256)]` (p=0 then 1), each 4 bytes; `y[j]=db*grid1[j]*sgn(signs[l], j)`, `y[j+4]=db*grid2[j]*sgn(signs[l], j+4)`; qs += 8 and signs += 4 after each pass, qh += 2 per pair.
- **S01-R018 IQ1_M:** `sc = scales as u16[4]`; super scale bits `u16 = (sc[0]>>12) | ((sc[1]>>8)&0xf0) | ((sc[2]>>4)&0xf00) | (sc[3]&0xf000)` reinterpreted as f16 = `d`; per 32-group `ib`: `dl1=d*(2*((sc[ib/2]>>(6*(ib%2)+0))&7)+1)`, `dl2=d*(2*((sc[ib/2]>>(6*(ib%2)+3))&7)+1)`; `idx[0]=qs[0]|((qh[0]<<8)&0x700)`, `idx[1]=qs[1]|((qh[0]<<4)&0x700)`, `idx[2]=qs[2]|((qh[1]<<8)&0x700)`, `idx[3]=qs[3]|((qh[1]<<4)&0x700)`; `delta[0]=qh[0]&0x08?-0.125:0.125`, `delta[1]=qh[0]&0x80`, `delta[2]=qh[1]&0x08`, `delta[3]=qh[1]&0x80`; groups l=0,1 use dl1, l=2,3 use dl2; `y[j]=dl*((iq1s_grid[idx[l]] as i8[8])[j] + delta[l])`; qs += 4, qh += 2 per 32-group.
- **S01-R021 Q4_K** (id 12, 256/144: `d:f16, dmin:f16, scales:u8[12], qs:u8[128]`): per 64-group `j` with `(sc,m)=get_scale_min_k4(is)`/`(is+1)`: `d1=d*sc, m1=dmin*m`; first 32 outputs `d1*(q[l]&15) - m1`, next 32 `d2*(q[l]>>4) - m2`; `q+=32, is+=2`. `get_scale_min_k4(j)`: `j<4: sc=s[j]&63, m=s[j+4]&63` else `sc=(s[j+4]&15)|((s[j-4]>>6)<<4), m=(s[j+4]>>4)|((s[j]>>6)<<4)`.
- **S01-R022 Q5_K** (id 13, 256/176: `d, dmin, scales[12], qh:u8[32], qs:u8[128]`): as Q4_K with the fifth bit `(qh[l] & u1 ? 16 : 0)` added to the low nibble and `(qh[l] & u2 ? 16 : 0)` to the high nibble; `u1=1,u2=2` shifted left by 2 each 64-group.
- **S01-R023 IQ3_XXS** (id 18, 256/98: `d:f16, qs:u8[96]`; the last 32 bytes are `scales_and_signs`): per 32-group `ib32`: `aux32 = u32 LE at scales_and_signs+4*ib32`; `db = d*(0.5+(aux32>>28))*0.5`; for l in 0..4: `signs=ksigns_iq2xs[(aux32>>7l)&127]`, `grid1=iq3xxs_grid[qs[2l]]`, `grid2=iq3xxs_grid[qs[2l+1]]` (u32 -> 4 bytes), `y[j]=db*grid1[j]*sgn`, `y[j+4]=db*grid2[j]*sgn(j+4)`; `qs += 8` per group.
- **S01-R026 Q2_K** (id 10, 256/84: `scales:u8[16], qs:u8[64], d:f16, dmin:f16`): sixteen 16-value sub-blocks `j`; for `k` in 0..2 (32 bytes of `qs` each) and `shift` in {0,2,4,6}: the low 16 values use `qs[k*32 + l] >> shift & 3`, the high 16 `qs[k*32 + 16 + l] >> shift & 3`; sub-block `sc = scales[is++]` with `dl = d*(sc&15)`, `ml = dmin*(sc>>4)`, so `y = dl*q - ml` (left-assoc) with `is` running 0..16 in output order; `q += 32` after the four shifts of each `k`. The 2-bit levels are unsigned 0..3, so a value can be negative only through `ml`.
- **S01-R024 Writer:** `write_gguf(kv, tensors, alignment)` produces a valid GGUF v3 (header, KV in order, tensor directory with aligned offsets, data) that the reader reads back identically; array element type is taken from the first element (u32 for empty arrays). Used for synthetic test models.
- **S01-R019 F16/BF16->f32:** exact conversion (BF16: `bits<<16`). F16 incl. subnormals/inf/NaN per IEEE.
- **S01-R020 Lookup tables** `kmask_iq2xs[8]`, `ksigns_iq2xs[128]`, `iq2xxs_grid[256]` (u64), `iq2s_grid[1024]` (u64), `iq3s_grid[512]` (u32), `iq1s_grid[2048]` (u64 viewed as i8[8]), `kvalues_iq4nl[16]` are embedded as data generated from ggml-common.h (MIT, attribution kept), with a test that checks table length and a checksum recorded from the source.
  Note ggml also has `iq1s_grid_gpu` (different packing); not needed for the reference path.

## Numerics
Dequantisation is bit-exact (compare `f32::to_bits`) to the ggml reference built from upstream's tree. Evaluation order as written in the requirements (it matters for the last ulp).

## Test-vector plan (Stage B)
1. Build ggml's `dequantize_row_*` from `third_party/llama.cpp` in a scratch dir (reference only, never shipped), feed deterministic pseudo-random blocks (PRNG seed recorded) for every type + adversarial blocks (all-0xFF, d=0, d=inf/NaN/subnormal), store `(type, input bytes, expected f32 bits)` under `testdata/quant/` with the generator command and upstream commit.
2. Real-tensor spot checks: first N blocks of one tensor per type from the Swift shards; expected values from the same C reference; record file sha256 (do not commit weights). **Q2_K hand-run** on `Qwen1.5-MoE-A2.7B-Chat-Q2_K.gguf` (the file is a Q2_K/Q3_K mix, so it does not load as a whole until Q3_K exists): 40 blocks from `token_embd.weight`, `blk.0.attn_q.weight` and `blk.0.ffn_gate_exps.weight` dequantise bit-identically to `dequantize_row_q2_K`; 32 rows of `blk.0.attn_q.weight` dotted with real-magnitude Q8_K activations match ggml's `ggml_vec_dot_q2_K_q8_K` bit for bit on 24 of 32 rows and within 1 ulp (1.2e-7 relative) on the rest, with our scalar and AVX2 kernels bit-identical to each other. The harness was ad hoc (ggml-base in `~/src/.oracle-build`), not committed: the committed evidence is `q2_K.bin`.
3. Container tests: a synthetic GGUF writer in the test crate; truncated/overflow cases; the real shard header parse must reproduce the census above and the geometry check (needs the pack present: mark `#[ignore]`-by-default "needs-pack").
4. Property: `dequant(row)` for a multi-block row equals concatenated per-block results.

## Open questions
- **O1** Does upstream ever consume weights via dequantised f32/f16, or via integer dot products against Q8_K-quantised activations (ggml `vec_dot`)? Decides if parity requires reimplementing the `quantize_row_q8_K` + `vec_dot_*` family (bit-exact integer paths) in the CPU reference engine. Resolve in S04/S11.
- **O2** Shard-1 (non-first) KV contents, and whether any metadata is shard-split.
- **O3** Q2_0 provenance/licensing ("PrismML"); `docs/q2_0-contract.md` is referenced upstream but absent from the local checkout; fetch from GitHub.
- **O4** Exact semantics of upstream's repacked "pack" (`dense.bin`, `conversions.json`, `native_experts.txt`) vs the GGUF: out of scope here, goes to S16.
