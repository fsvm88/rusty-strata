//! Every environment variable the program reads (spec S13-R007). Upstream has hundreds of undocumented `STRATA_*`
//! switches; here a variable exists only if it is listed below with its default and meaning, and a test fails when
//! the sources name a `STRATA_*` variable that is not listed.

use crate::ConfigError;
use crate::upstream_env::UPSTREAM;

/// One supported variable.
#[derive(Debug, Clone, Copy)]
pub struct EnvVar {
    /// Variable name.
    pub name: &'static str,
    /// What happens when it is unset.
    pub default: &'static str,
    /// What it does.
    pub doc: &'static str,
}

/// The registry.
pub static REGISTRY: &[EnvVar] = &[
    EnvVar {
        name: "STRATA_API_KEY",
        default: "none (no key required on 127.0.0.1)",
        doc: "API key the server requires (`strata serve`), or the key `strata launch` passes to the server it starts.",
    },
    EnvVar {
        name: "STRATA_HIP_ARCH",
        default: "the first gfx name rocminfo reports, else gfx1201",
        doc: "Build-time only: the ROCm offload architecture the `strata-hip` kernels are compiled for (spec S11-R013).",
    },
    EnvVar {
        name: "STRATA_HIP_EXACT",
        default: "unset: the HIP engine runs the fast native matvec kernels",
        doc: "Set to any value but 0 to make the HIP engine (`--device hip`) use the exact kernels that reproduce the CPU engine bit for bit, slower (spec S11-R015, ADR 0029).",
    },
    EnvVar {
        name: "STRATA_HIP_CHECK",
        default: "unset: no diagnostic readbacks",
        doc: "Diagnostic for the split HIP engines: set to any value but 0 to read back the gpt-oss prefill buffers (attention norm and output, residual, router logits/probabilities/weights, expert activations and outputs) and fail with the first non-finite value, its index and the largest magnitude seen. It allocates and synchronises, so it slows the run; a clean run prints nothing.",
    },
    EnvVar {
        name: "STRATA_HIP_POISON",
        default: "unset: fresh device memory is left as the allocator returns it",
        doc: "Diagnostic for the HIP backend: set to any value but 0 to fill every fresh device allocation with 0xFF (a NaN float) before use, so a kernel that reads memory nobody wrote produces a visible non-finite value instead of the allocator's leftovers. Slower; for pointer hunting only.",
    },
    EnvVar {
        name: "STRATA_HIP_CHUNK_ROWS",
        default: "unset: 256 token rows per batched prompt chunk (16 without the fast matvec or rocBLAS)",
        doc: "Token rows per batched launch of the HIP prompt path (32 to 8192). A bigger chunk dequantises each weight once per more tokens but needs bigger chunk buffers; 256, 512 and 1024 prefilled equally fast on Ternary Bonsai 2.5 27B (ADR 0045). On Qwen4-35B-A3B (default 4096, 2048 before) 4096 halves the host-expert reads of an 8k prompt against 2048: warm 8k TTFT -14% at the same expert cache, and with the chunk arena (S19-R124) ~212 KB a row, less VRAM than 2048 rows took before it (ADR 0051).",
    },
    EnvVar {
        name: "STRATA_GPU_FLASH_ATTN",
        default: "unset: the dense single-token attention of the wgpu engine runs split over 128-cell chunks",
        doc: "Set to 0 to run the wgpu engine's dense single-token attention with the one-workgroup-per-query-head kernel instead of the cell-split one (`attention_flash.wgsl`: a workgroup per KV head and 128 cells serves all the query heads of its group, with a merge step). The split kernel keeps decode of the 27B Ternary Bonsai at 48 tok/s from a 64 to a 2,048-token context (31 tok/s with the one-workgroup kernel) (ADR 0046).",
    },
    EnvVar {
        name: "STRATA_PQ2X",
        default: "unset: Q2_0, PQ2_0 and PTQ1_0 matrices of a width that is a multiple of 128 run in the aligned device form on wgpu",
        doc: "Set to 0 to keep Q2_0 and PQ2_0 matrices in their file layouts on the wgpu engine (and PTQ1_0 repacked to the PQ2_0 layout only). The aligned form is a 36-byte word-aligned block of 128 values with the codes transposed inside each 16-weight word (`kq_pq2x.wgsl`): a third of the kernel arithmetic and no unaligned reads, RADV decode of the 27B Ternary Bonsai 42.6 -> 44.8 tok/s (Q2_0), 34 -> 44.8 (PTQ1_0) (ADR 0046).",
    },
    EnvVar {
        name: "STRATA_PTQ1_REPACK",
        default: "unset: the HIP engine repacks Ternary Bonsai PTQ1_0 matrices to the 2-bit PQ2_0 layout when it uploads them",
        doc: "Set to 0 to keep PTQ1_0 matrices in the file's 1.75-bit layout on the device. The default repacks them at load (the same trits and scales, about 21% more video memory per matrix) because the 2-bit layout decodes faster (ADR 0045); the token embedding is never repacked.",
    },
    EnvVar {
        name: "STRATA_MMQ",
        default: "unset: prompt chunks on Q2_0 and PQ2_0 weights run on the int8 matrix cores",
        doc: "Set to 0 to send prompt chunks of Ternary Bonsai Q2_0/PQ2_0 weights (and PTQ1_0 repacked to PQ2_0) through the fp16 dequantise-and-GEMM path instead of the int8 WMMA kernel that multiplies the quantised weights directly (ADR 0045). The int8 path quantises the activations to Q8_1, like the decode kernels.",
    },
    EnvVar {
        name: "STRATA_MMQ128",
        default: "unset: prompt chunks on the int8 matrix cores quantise activations with one scale per 128 values",
        doc: "Set to 0 to give the prompt-chunk int8 kernel (STRATA_MMQ) Q8_1 activation blocks of 32 values instead of one scale per 128 values (the CPU engine's Q8_K does the same at 256): the per-128 form scales each accumulator once per step instead of four times (ADR 0045).",
    },
    EnvVar {
        name: "STRATA_MMQ128_WIDE",
        default: "unset: prompt chunks with 33 or more rows on matrices of 128-row multiples use the 8-wave tile",
        doc: "Set to 0 to run the per-128 prompt-chunk int8 kernel with 4 waves (64 weight rows) per workgroup instead of 8 waves (128 rows): the wide tile halves the activation staging per output (pp512 +5%, ADR 0045).",
    },
    EnvVar {
        name: "STRATA_MMQ_NF",
        default: "4",
        doc: "Number of 16-token fragments per workgroup in the `native_mmq` int8 matrix-core prompt-chunk kernel for Q2_0/PQ2_0 weights (`STRATA_MMQ`): 2, 4 or 8, and any other value or unset is 4. Only chunks longer than 32 tokens consult it (16 or fewer always use 1 fragment, 17 to 32 always 2); it sets the tile height with `STRATA_MMQ_WAVES` and `STRATA_MMQ_MINSTEPS` for the split-K path. Read by the HIP kernels.",
    },
    EnvVar {
        name: "STRATA_MMQ128_NF",
        default: "4",
        doc: "Number of 16-token fragments per workgroup in the `native_mmq128` per-128-activation-scale int8 matrix-core prompt-chunk kernel for Q2_0/PQ2_0 weights: 2, 4 or 8, and any other value or unset is 4. Only chunks longer than 32 tokens consult it (16 or fewer always use 1 fragment, 17 to 32 always 2). With `STRATA_MMQ128_WIDE` on, the 4-fragment case is the default 8-wave tile: pp512 on the Ternary Bonsai Q2_0 file measured 4/wide 1239 tok/s, 2/wide 1047, 4/narrow 1185 and 8 659 (`ai-docs/research/bonsai-2-5-hip.md`). Read by the HIP kernels.",
    },
    EnvVar {
        name: "STRATA_MMQ_WAVES",
        default: "1536",
        doc: "Target workgroup count for the split-K axis of the int8 matrix-core prompt-chunk kernels (`native_mmq` and `native_mmq128`): when a chunk has at most 16 tokens (`nf == 1`), a partial buffer exists and `split_max > 1`, the K loop splits over `min(split_max, max(1, waves / max(n_out / 16, 1)))` workgroups, further capped by `STRATA_MMQ_MINSTEPS`. Read with `atoi`: unset is 1536 and a non-numeric or 0 value makes the quotient 0, clamped to one split. Raising it to 2304/3072 did not improve the 17408-row WMMA kernel or the other shapes in the Bonsai MTP measurements (`ai-docs/research/bonsai-2-5-hip.md`).",
    },
    EnvVar {
        name: "STRATA_MMQ_MINSTEPS",
        default: "6",
        doc: "Minimum number of 128-element K steps each split-K workgroup takes in the int8 matrix-core prompt-chunk kernels (`native_mmq` and `native_mmq128`): the split count is also capped at `max(1, (n_in / 128) / max(minsteps, 1))`. Read with `atoi`; unset is 6 and 0 or a negative value clamps to 1. Applies under the same one-fragment (at most 16-token chunk) split condition as `STRATA_MMQ_WAVES`. Read by the HIP kernels.",
    },
    EnvVar {
        name: "STRATA_MMVQ1",
        default: "2 warps x 2 rows for Q2_0 and PQ2_0, 1 warp x 2 rows for PTQ1_0",
        doc: "`NW,ROWS` override of the one-column launch layout of the native Bonsai matvecs (`launch_tuned1`, `launch_tuned1_pair` and `launch_tuned1_triple`): warps per workgroup NW is 1, 2 or 4 and output rows per workgroup ROWS is 1, 2, 4 or 8. The switch accepts the pairs 1,1 1,2 1,4 1,8 2,2 2,4 4,2; an unparsable value leaves the per-type default (2 warps x 2 rows for Q2_0 and PQ2_0, 1 warp x 2 rows for PTQ1_0) and any other parsable pair (for example 2,8) falls back to 1,2. All layouts give the same bits (ADR 0045; swept for K=5120 rows). Read lazily by the HIP kernels, once per instantiated launch template.",
    },
    EnvVar {
        name: "STRATA_NO_MMVQ_ROWS2",
        default: "off: two output rows per workgroup",
        doc: "Set to any non-empty value other than 0 to run large-K launches of the 2-to-8-column native matvec (`launch_multi_n`, when `n_in / F::DIV >= F::BPI`) with one output row per workgroup instead of the default two; small-K launches stay at two rows. Each row keeps its own partial sums and reduction, so the output is bitwise equal either way (native_mmvq.cu, #783 PR-h). Read once per process by the HIP library.",
    },
    EnvVar {
        name: "STRATA_Q20_MULTI1",
        default: "on: one-column Q2_0 matvecs use the tuned multi-row kernel and pair/triple launches fuse Q2_0 matrices",
        doc: "Unset or a value whose first character is not `0` leaves the one-column Q2_0 (`ty` 42) matvec on `launch_tuned1<Q20Traits, 202>` and lets `native_mmvq_pair`/`native_mmvq_triple` fuse two/three Q2_0 matrices into one launch. Set to 0 to run the older `native_q2_0_mmvq_kernel` for one-column Q2_0 and launch pair/triple calls as separate single launches. PQ2_0 (`ty` 142), Q8_0 pairs and the multi-column path are unaffected; the outputs are the same bits either way. Read once per process by the HIP library.",
    },
    EnvVar {
        name: "STRATA_TSUM",
        default: "off: each NCOLS x ROWS accumulator is summed with separate warp reductions",
        doc: "Set to 1 (first character `1`) to make warp 0's NCOLS x ROWS sums of the multi-column native matvec and the Q8_0 pair launch use one transposed butterfly (`s26_tsum.cuh`): P values per lane give P sums in P - 1 + (5 - log2 P) cross-lane moves instead of 5 P. Bitwise equal to the separate xor-butterfly warp sums, since `fp add` commutes; any other value leaves it off. Read once per process by the HIP library.",
    },
    EnvVar {
        name: "STRATA_IQ_STAGE_GRID",
        default: "on",
        doc: "The parent gate of `STRATA_IQ_STAGE_GRID_MMVQ`: unset, empty or any first character other than `0` leaves the single-matrix mmvq IQ staging gate on; set to 0 (first character `0`) forces the un-staged single-matrix kernels even when `STRATA_IQ_STAGE_GRID_MMVQ=1`. The grouped-expert IQ kernels stage their codebook tables unconditionally, and outputs are bitwise equal either way. Read once per process by `iq_kernels.cu`.",
    },
    EnvVar {
        name: "STRATA_IQ_STAGE_GRID_MMVQ",
        default: "off: single-matrix IQ mmvq kernels read the IQ codebook grids from global memory",
        doc: "Set to 1 (first character `1`) and leave `STRATA_IQ_STAGE_GRID` on to stage the 64-bit IQ codebook grid tables (IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S) in shared memory in the single-matrix multi-column mmvq kernels. Off by default because staging measured 10-20% slower on an RTX 5070 at 3-8 columns (`iq_kernels.cu`), while the grouped expert kernels gain from staging; outputs are bitwise equal either way. Read once per process by `iq_kernels.cu`.",
    },
    EnvVar {
        name: "STRATA_OLD_IQ_MMVQ",
        default: "off: the decode-once split IQ kernels run",
        doc: "Set to any non-empty value whose first character is not 0 (`env_on` in `iq_kernels.cu`) to keep the per-column `mmvq_kernel` for IQ weights instead of the decode-once split kernels that load each weight once for every activation column. Bitwise equal to the new kernels; kept for A/B timing. Read once per process by `iq_kernels.cu`.",
    },
    EnvVar {
        name: "STRATA_ATTN_V2",
        default: "on: gfx12 matrix-core prompt attention with head size 256 and no sliding window runs version 2",
        doc: "Set to 0 (or any value `atoi` reads as 0) to run version 1 of the matrix-core prompt attention kernel (`k_attn_wmma_part`, 4 query rows per workgroup, re-reading every K/V tile per 4 rows) instead of version 2 (`k_attn_wmma2_part`): 128 query vectors per workgroup numbered as (row, head of the KV group) pairs, K and V tiles converted and staged once in shared memory, scores in the base-2 domain. Version 2 applies to Bonsai-mode prompt chunks of 16 or more rows on a gfx12 device with WMMA enabled (`STRATA_HIP_NO_WMMA_ATTN` unset), head size 256, no sliding window. Its rounding differs from version 1 by 0.5 to 1.4% of the largest logit on the same prefill, with one top-1 flip in 20 rows at a near tie; decode is unchanged (ADR 0045). Read once per process by the HIP library.",
    },
    EnvVar {
        name: "STRATA_HIP_NO_WMMA_ATTN",
        default: "unset: gfx12 prompt chunks of 16 or more rows use matrix-core (WMMA) attention",
        doc: "Set to any value to make `wmma_ok` false, disabling the binary16 WMMA prompt-chunk attention path on gfx12 (and with it version 2, `STRATA_ATTN_V2`); the non-WMMA attention kernels run instead. The check is `getenv(...) == nullptr`, so any present value disables it, not only 1. WMMA attention keeps a tolerance of 3e-4 to 4e-4 of scale against an f64 reference on every layout (ADR 0036). Read once per process by the HIP library.",
    },
    EnvVar {
        name: "STRATA_CONV_PAR",
        default: "unset: prompt chunks of 16 or more rows split the gated-delta-net convolution over rows",
        doc: "Set to 0 to run the gated-delta-net convolution of a prompt chunk one row after another per channel block (the same arithmetic, fewer blocks); the row-parallel form is the default (ADR 0045).",
    },
    EnvVar {
        name: "STRATA_ATTN_DECODE_SUB",
        default: "unset: automatic, about 512 attention workgroups in flight (1 up to 32k cells, up to 8 beyond)",
        doc: "Forces how many 256-cell chunks one workgroup of the matrix-core decode attention sweeps (Ternary Bonsai on HIP): more chunks per workgroup amortise its fixed costs at long context (128k cells decode 25.2 -> 28.9 tok/s with 4) but leave fewer workgroups in flight (ADR 0045).",
    },
    EnvVar {
        name: "STRATA_ATTN_DEC_KERNEL",
        default: "unset: on",
        doc: "Set to 0 to run single-token decode attention of a Ternary Bonsai file on the HIP matrix-core kernel instead of the flash-decoding kernel (one thread per cache cell scoring all query heads of a KV head, one thread per dimension accumulating values, online softmax over a sweep of chunks): 64k cells q4_0 decode 37.3 -> 40.9 tok/s (ADR 0045).",
    },
    EnvVar {
        name: "STRATA_HIP_SCORES_MIB",
        default: "unset: 128",
        doc: "Memory budget in MiB for the attention partials scratch of a Ternary Bonsai prompt chunk on HIP: it bounds how many rows a prompt chunk may have (at most 256). The partials of a prompt chunk are one record per 2048 cells, so the default keeps 256-row chunks up to 256k cells (ADR 0045). On a qwen4exp prompt chunk it bounds the rows of one attention launch instead: the scores scratch of a dense attention sub-block, and separately the selection scratch (block scores, cell lists, attention partials) of a QSA sub-block (ADR 0051).",
    },
    EnvVar {
        name: "STRATA_MMQ128_WINDOWS",
        default: "unset: verify windows keep Q8_1 activation blocks of 32 values",
        doc: "Set to 1 to quantise the activations of the verify windows (2 to 8 rows) of the Ternary Bonsai HIP engine with one scale per 128 values instead of Q8_1 blocks of 32: the window kernel is about 8% faster and MTP chat 3-4%, but the window rounds its activations differently from the one-row decode, so the text can leave plain decoding earlier (S06-R001 holds only up to that rounding); off by default (ADR 0045).",
    },
    EnvVar {
        name: "STRATA_BONSAI_PAIR",
        default: "unset: the gate and up matrices of a Ternary Bonsai decode row run as one launch",
        doc: "Set to 0 to launch the dense FFN's gate and up projections of a one-row Ternary Bonsai decode (Q2_0 or PQ2_0 weights, HIP engine) as two kernels instead of one; each output is the same either way, bit for bit (ADR 0045).",
    },
    EnvVar {
        name: "STRATA_BONSAI_TRIPLE",
        default: "unset: q, k and v of an attention layer run as one launch in a Ternary Bonsai decode row",
        doc: "Set to 0 to launch the q projection of an attention layer in a one-row Ternary Bonsai decode (Q2_0 or PQ2_0 weights, HIP engine) as its own kernel and k+v as a pair, instead of all three as one; each output is the same either way, bit for bit. Needs the pair launches (`STRATA_BONSAI_PAIR`) on.",
    },
    EnvVar {
        name: "STRATA_ATTN_DEC_KCOOP",
        default: "unset (1): the decode attention kernel of a folded Ternary Bonsai file reads an f16 cache's keys with one lane group per cell",
        doc: "0 keeps the one-thread-per-cell key phase of the single-token decode attention kernel for every cache format; 1 (the default) lets a group of lanes read one cell's row contiguously for an f16 cache (32k depth: 40.0 -> 41.8 tok/s); 2 does so for int8 and q4_0 caches too, which measured slower (q8_0 43.4 -> 41.3, q4_0 46.0 -> 34.4 tok/s).",
    },
    EnvVar {
        name: "STRATA_IDS_NARROW",
        default: "unset: Q4_K and Q6_K expert matvecs with at most one iteration of blocks per row use one warp per row",
        doc: "Set to 0 to run the expert-indexed Q4_K and Q6_K matvecs of the HIP engine with the one-row-per-workgroup kernel for every row width; the default narrow form (one warp per row, four rows per workgroup, for rows of at most one iteration of blocks, e.g. the down projection of a 768-wide expert) has bit-identical outputs and cut the Qwen3-30B-A3B expert kernels by 38% (gate/up 26.0 -> 19.9 us, down 69.2 -> 26.2 us).",
    },
    EnvVar {
        name: "STRATA_ROUTE_PUB",
        default: "unset: a one-token decode with the CPU expert pool routes and publishes in one launch",
        doc: "Set to 0 to run the CPU expert pool's router chain of a one-token `qwen4exp` decode on the HIP engine as separate launches (the router matvec, the top-k selection, the publish of the ids, weights and activation to the pool, the shared expert's gate scalar) instead of one `k_route_pub` launch (S19-R137/R138); the outputs are the same bits either way.",
    },
    EnvVar {
        name: "STRATA_GDN_SPLIT",
        default: "unset: the delta rule of prompt chunks and verify windows on a folded Ternary Bonsai file splits each state row over four lanes",
        doc: "Set to 0 to run that delta rule with one thread per state row (the CPU engine's summation order); the default has four times the threads and a shorter chain per token and differs only in the order of the dot-product sums (ADR 0045).",
    },
    EnvVar {
        name: "STRATA_QWEN35_MTP",
        default: "unset: 3 draft tokens for a Ternary Bonsai file that carries the MTP head, up to a 32768-cell context; off beyond",
        doc: "Longest MTP draft chain (1 to 7; 0 = off) of the Ternary Bonsai draft head on the HIP engine: a one-block head that proposes the next tokens, verified by the main model in one batched window whose rejected tail rewinds with a few copies. Output equals plain decoding up to float rounding (the window uses the int8 matrix cores). Costs about 1.7 GB of video memory (the head, a state per window row, its cache). Unset it is best effort and does not start past a 32768-cell context; set explicitly it must load (ADR 0045).",
    },
    EnvVar {
        name: "STRATA_QWEN35_MTP_DEPTH",
        default: "unset (0): the draft head is used at every sequence length",
        doc: "Sequence length (tokens) from which the Ternary Bonsai MTP draft head stops proposing on the HIP engine and the model decodes one plain token per step. Deep in the context a step is bound by reading the KV cache, and the draft passes plus the multi-row verify add reads without shortening it (the PrismML fork's `n_depth_max`: break-even near 24k tokens on a 4070). 0 = no cutoff (ADR 0045).",
    },
    EnvVar {
        name: "STRATA_MTP_BLOCK",
        default: "unset (64): the Vulkan MTP draft head digests the prompt 64 rows per call",
        doc: "Rows per catch-up call of the Ternary Bonsai MTP draft head on the Vulkan engine (1 to 64; 1 runs the single-row path throughout). A diagnostic for comparing block sizes: drafts are identical for 16 and 64 and differ from 1 only by rounding (ADR 0047).",
    },
    EnvVar {
        name: "STRATA_VK_QUEUE",
        default: "unset: the device's dedicated compute-only queue family when it has one (AMD's async compute queues), else the first family with compute",
        doc: "Set to `graphics` to run the Vulkan engine on the first queue family with compute (on AMD the graphics + compute ring) instead of the dedicated compute family. The default keeps our long dispatches off the graphics ring that the desktop compositor uses; GPU monitors list the compute family under the compute command processor, as for HIP. Measured the same speed on both on an RX 9070 XT (prefill 1,408 against 1,416 tok/s); desktop responsiveness under load was not measured (ADR 0047).",
    },
    EnvVar {
        name: "STRATA_VK_JOIN",
        default: "unset: independent projections of the Vulkan engine (q/k/v, qkv/z/alpha/beta, gate/up, conv with the gates) share one barrier",
        doc: "Set to `0` to put a barrier after every dispatch again. The grouped form lets the card overlap the ramp-down of one matvec with the ramp-up of the next; it is about 3% faster decode on an RX 9070 XT and the results are identical (ADR 0047, memory-bound audit).",
    },
    EnvVar {
        name: "STRATA_VK_SLOTS",
        default: "unset: the Qwen4 Vulkan engine runs routed experts through its slot-indexed k-quant kernels (one launch for all selected slots, device-side routing)",
        doc: "Set to `0` to use the per-slot/per-expert-group launches instead (the reference path the slot-indexed kernels are checked against; requires `bufferDeviceAddress` for the indexed path). Same logits up to float rounding of the router softmax path and the slot order.",
    },
    EnvVar {
        name: "STRATA_VK_PTQ1",
        default: "unset: a Ternary Bonsai `PTQ1_0` file keeps its own 28-byte blocks on the Vulkan device (native ternary kernels)",
        doc: "Set to `repack` to convert a `PTQ1_0` matrix to the 36-byte 2-bit device form at load, as the other two Bonsai packings are, and run it through the 2-bit kernels. The native form is a fifth smaller (6.3 against 7.9 GiB of weights on the 27B model) and decodes about 12% faster, but its prompt GEMM is about 12% slower (ADR 0047, native PTQ1_0; with the 128-token GEMM tile the prompt penalty is about 5%).",
    },
    EnvVar {
        name: "STRATA_QWEN35_WINDOW",
        default: "unset (0): no verify windows on the HIP qwen35 engine",
        doc: "Rows per speculative verify window (2 to 8) on a Ternary Bonsai file on the HIP engine: the delta-net layers keep the state before every window row (about 155 MB of video memory per row on the 27B model) so a rejected draft rewinds to the kept prefix with a few copies instead of running the prefix again. A longer window than this is refused. 0 turns windows off (ADR 0045).",
    },
    EnvVar {
        name: "STRATA_BONSAI_LANE",
        default: "unset: a Hadamard-folded dense qwen35 (Ternary Bonsai) on the HIP engine runs windows of up to eight rows on the fused decode lane",
        doc: "Set to 0 to turn off the Ternary Bonsai decode lane on the HIP engine (norm, residual add, Hadamard transform and Q8_1 quantisation in one launch feeding every matrix through the pre-quantised native matvec) and run the unfused path, the reference the lane is checked against (ADR 0045). The one-column launch layout of the Bonsai types is `STRATA_MMVQ1=NW,ROWS` (NW 1, 2 or 4; ROWS 1, 2, 4 or 8; read by the HIP kernels) and `STRATA_Q20_MULTI1=0` restores the older Q2_0 single-column kernel.",
    },
    EnvVar {
        name: "STRATA_PLAN_KV_EXCLUDED",
        default: "unset: the qwen4exp layer plan counts the f32 KV cache in device.vram_budget_mib",
        doc: "Diagnostic (Q4d 128k sweep): set to any value but 0 to make the qwen4exp layer plan count only the layer weights against device.vram_budget_mib; the KV cache is then allocated separately in the selected --kv format. Not a supported production mode.",
    },
    EnvVar {
        name: "STRATA_LOG",
        default: "info",
        doc: "Log filter for `strata serve` (tracing syntax: `warn`, `debug`, `strata::request=debug,info`); overrides the config's `log.level`. Logs go to stderr (`log.format` text or json) and, with `log.file`, to a daily-rotated JSON-lines file; requests log ids, sizes and timings, never prompts or keys.",
    },
    EnvVar {
        name: "STRATA_SPEC_GUMBEL",
        default: "unset: the config file's sampling.gumbel decides (off by default)",
        doc: "1 draws sampled tokens by Gumbel-max (spec S05-R010) instead of the Philox draw, 0 keeps the Philox draw; `serve --gumbel` overrides it. Greedy decoding ignores it.",
    },
    EnvVar {
        name: "STRATA_SPEC_COUPLED",
        default: "unset: the config file's speculation.accept decides (exact by default)",
        doc: "1 samples MTP drafts with the verify row's own draw (coupled drafting, spec S06-R020) instead of argmax drafts, 0 leaves the rule to the config; `STRATA_SPEC_PROB` wins when both are set. A drafter with nothing to sample (prompt lookup) is unchanged.",
    },
    EnvVar {
        name: "STRATA_SPEC_PROB",
        default: "unset: the config file's speculation.accept decides (exact by default)",
        doc: "1 turns probabilistic draft acceptance (spec S06-R021) on for every request: a draft with a distribution is kept with min(1, p/q) and a residual draw replaces a reject; 0 leaves the rule to the config. Wins over `STRATA_SPEC_COUPLED`.",
    },
    EnvVar {
        name: "STRATA_SPEC_MIN_TEMP",
        default: "0: every sampled request drafts from its distribution",
        doc: "Below this temperature the sampled drafters (coupled/probabilistic, S06-R020/R021) keep argmax drafts instead (spec S06 Part B, upstream's switch). Draft-only: the emitted text never changes.",
    },
    EnvVar {
        name: "STRATA_SPEC_PROB_GATE",
        default: "unset: the drawn token's own probability gates the chain",
        doc: "`top` makes the `--spec-min-p` length gate read the drafter distribution's top probability instead of the drawn token's (spec S06 Part B, upstream's switch). Any other value keeps the drawn token's. Draft-only.",
    },
    EnvVar {
        name: "STRATA_SPEC_PROB_DT",
        default: "1: the probability-based drafter runs at the request's temperature",
        doc: "Scale on the probabilistic drafter chain's temperature (`0.5` = half, `2` = twice; a non-positive value means 1; spec S06 Part B, upstream's switch). Draft-only.",
    },
    EnvVar {
        name: "STRATA_CACHE_MESSAGE_BOUNDARY",
        default: "unset: the config file's model.cache_message_boundary decides (off by default)",
        doc: "1 saves an extra prompt-cache checkpoint at the turn boundary before a short final message, 0 keeps it off (spec S10-R011, upstream's opt-in switch). `strata serve` reads it at startup.",
    },
    EnvVar {
        name: "STRATA_NO_SIMD",
        default: "unset: the AVX2 integer kernels are used when the CPU has AVX2",
        doc: "1 makes the engine use the scalar integer kernels (bit-identical results, slower). Read once per process by `strata-gguf` (spec S11-R010).",
    },
    EnvVar {
        name: "STRATA_PLE_STREAM",
        default: "on: the qwen4exp PLE/ngram table is streamed from SSD",
        doc: "0 keeps the qwen4exp PLE/ngram table on the OS page cache; any other value (or unset) streams it: disables readahead, drops each read row's pages from the page cache and keeps an optional bounded dequantised row cache (Q1/Q2 in ai-docs/research/qwen4exp-ssd-queue.md). Read by `strata-engine` at model load; process-wide.",
    },
    EnvVar {
        name: "STRATA_PLE_CACHE_MIB",
        default: "0 when STRATA_PLE_STREAM is on (row cache disabled)",
        doc: "Dequantised PLE row cache size in MiB (0-4096) when the PLE streamer is on; ignored otherwise. The measured default is 0: the 1 GiB cache was slower than no cache in the 64k Q8 A/B.",
    },
    EnvVar {
        name: "STRATA_HOST_EXPERT_CACHE",
        default: "on (Q5 host LRU expert cache)",
        doc: "0 keeps the cold routed experts in the per-expert placement's pinned host homes on HIP; on Vulkan it turns the Qwen4 host RAM cache off, so device misses use the mapped GGUF. Any other value (or unset) leaves them in the GGUF on SSD and stages the selected experts into an on-demand pinned host LRU on HIP, or preloads the profile's non-resident experts into the Vulkan host cache (`qwen4_host_cache.rs`, `STRATA_HOST_EXPERT_PRELOAD_MIB`). Read by `strata-server` for `qwen4exp`; process-wide.",
    },
    EnvVar {
        name: "STRATA_HOST_EXPERT_CACHE_SOFT_PCT",
        default: "65",
        doc: "Soft ceiling of the host LRU expert cache, in percent of `MemTotal` (1-100). The cache starts empty and grows in chunks on demand up to this; the hard ceiling is used only while the host hit rate is below `STRATA_HOST_EXPERT_CACHE_HIT_PCT`. 65% is the default because a 39.8 GiB cold set (Swift IQ3_S) must fit on this 62 GiB machine: at the old 40% ceiling it thrashed (Q7/Q8 sweep, ~8 s TTFT per distinct prompt).",
    },
    EnvVar {
        name: "STRATA_HOST_EXPERT_CACHE_HARD_PCT",
        default: "85",
        doc: "Hard ceiling of the host LRU expert cache, in percent of `MemTotal` (1-100), used only after the soft ceiling is reached and the host hit rate is below `STRATA_HOST_EXPERT_CACHE_HIT_PCT`; always bounded by `MemAvailable` minus the reserve and by the cold expert set.",
    },
    EnvVar {
        name: "STRATA_GDN_ROW_SPLIT",
        default: "4",
        doc: "Blocks per value head of the HIP prompt-path delta rule (`k_gdn_delta_rows_x4`, dense Ternary Bonsai prefill): 1, 2 or 4, each block owning 128 / N of the head's state rows. Every row's arithmetic is its own, so the output is the same bits for any value; 4 measured +3.5% prompt tokens per second against 1 (pp2048, RX 9070 XT). Read by `strata-hip` at the first launch; process-wide.",
    },
    EnvVar {
        name: "STRATA_SNAPSHOT_MIB",
        default: "a quarter of `MemAvailable` at load, clamped to 1-8 GiB",
        doc: "Byte budget in MiB of the saved sessions a device engine (HIP, Vulkan, wgpu) keeps for prefix reuse (S19-R105/R118/R119): the turn-boundary, pin, prompt-end and reply-end sessions of recurrent models. A session over the budget is not read back or kept; 0 turns reuse off. Read by `strata-server` at model load.",
    },
    EnvVar {
        name: "STRATA_HOST_EXPERT_CACHE_RESERVE_MIB",
        default: "2048",
        doc: "Host memory kept free from the host LRU expert cache, in MiB: the cache never grows past `MemAvailable` minus this reserve, so the desktop and page cache keep headroom.",
    },
    EnvVar {
        name: "STRATA_HOST_EXPERT_CACHE_HIT_PCT",
        default: "80",
        doc: "Host LRU hit-rate threshold in percent (1-100): at the soft ceiling, the cache may grow toward the hard ceiling while the measured host hit rate stays below this value.",
    },
    EnvVar {
        name: "STRATA_HOST_EXPERT_PRELOAD_MIB",
        default: "16384",
        doc: "MiB of the expert profile's hottest non-resident experts staged into the host LRU expert cache at load (upstream's `--resident-budget-gib`), so the first requests after a load do not stage them one miss at a time; 0 disables. Bounded by the cache's ceilings and `MemAvailable` reserve like any growth. Measured on Swift IQ2_XS 8k from an empty page cache: first-pass decode 15.0/18.5 -> 24.0/27.1 tok/s, load ~10 s longer, five requests 7 s sooner; warm decode unchanged. Only applies when the host LRU expert cache is on.",
    },
    EnvVar {
        name: "STRATA_SMALLK_ROWS",
        default: "on",
        doc: "0 runs the small-K native matvecs (a Q8_0 row under 1,024 inputs, a Q4_0/Q5_0/IQ4_NL row under 2,048) on the four-warps-per-four-rows block kernel instead of the kernel where every warp computes its own rows (S19-R146). The same bits either way; measured 8,192 x 256 Q8_0 16.5 -> 7.7 us a launch (the Qwen4 hyper-connection up matrix).",
    },
    EnvVar {
        name: "STRATA_Q6K_ROW16",
        default: "on",
        doc: "0 runs the two-block Q6_K rows (a routed expert's down projection at 512 inputs) on the one-wave-per-row kernel with byte loads instead of the 16-lanes-per-block kernel with wide loads (S19-R174). The same bits either way; measured on Qwen4-35B-A3B decode 19.5 -> 15.9 us a launch, about 1% of a token.",
    },
    EnvVar {
        name: "STRATA_HOST_EXPERT_SPARE_SLOTS",
        default: "8",
        doc: "Free pinned slots per routed matrix given to the host LRU expert cache at load, after the preload (S19-R142), so the first request's misses take a free slot instead of allocating pinned memory mid-request; 0 disables. Bounded by the cache's ceilings like any growth. Only applies when the host LRU expert cache is on.",
    },
    EnvVar {
        name: "STRATA_EXPERT_LEARNED_PLACEMENT",
        default: "on",
        doc: "0 places every HIP load and reload by `device.expert_profile` alone, as before. Otherwise, once route counts exist (this process's, or `<device.expert_profile_save>.counts` from an earlier run), the placement blends their never-decayed totals over the profile (weight 0.5). Evidence is an offline replay of real routing (device coverage 0.302 -> 0.378); tok/s was not measured.",
    },
    EnvVar {
        name: "STRATA_CPU_EXPERTS",
        default: "auto: 3 for a served `qwen4exp` model on a host with 8 or more hardware threads and no draft source, else 0 (off)",
        doc: "CPU expert pool (S08-R014, upstream's CPU pool): on a one-token `qwen4exp` HIP step with the host expert cache on, the CPU computes up to this many of each layer's host-resident routed experts (the highest slots) while the device computes the rest; on the Vulkan engine the synchronous host path is slower and the server's automatic default is 0. A set value (0 included) overrides the server's automatic choice. The CPU sums in another order, so text can differ from the pool-off path. Measured +5-10% decode at 3 on Qwen4 Q5_K_XL and Q6_K (s10/s12 in `research/qwen4-35b-a3b.md`) and +4% on IQ2_XS; 2 was slower on IQ2_XS.",
    },
    EnvVar {
        name: "STRATA_ROUTE_COUNT_PROMPT",
        default: "off",
        doc: "1 counts the prompt's routed experts in the `qwen4exp` HIP route counts again (the placement, the adaptive tier and the saved profile all rank those counts). Off by default: a replay of a real Qwen4 trace (10 chat requests, 2-4k-token prompts, 400 generated tokens) measured the decode hit rate 0.674 with prompt counts and 0.774 without, and the live server 0.539 -> 0.654 at a 5632 MiB cache (ADR 0051 step 2). A prompt then no longer brings an adaptive pass nearer either.",
    },
    EnvVar {
        name: "STRATA_CPU_SPIN",
        default: "on",
        doc: "0 runs the CPU expert pool's jobs on rayon instead of the persistent spinning pool (a coordinator thread plus `STRATA_CPU_SPIN_THREADS` helpers, default 5, that spin for 4 ms after the last job and then park). Same output bits either way (tests in `strata-hip/tests/cpu_pool_hip.rs`); measured +3.5-4.4% decode on Qwen4 Q5_K_XL (ADR 0051 step 3).",
    },
    EnvVar {
        name: "STRATA_KFAST",
        default: "on",
        doc: "0 keeps the one-thread-per-block routed gate/up pair kernel (Q4_K/Q5_K, at most eight blocks per row) and the Q6_K lanes kernel instead of the wave-per-row ones (four lanes per block, bit-identical to the CPU engine; test `the_routed_pair_launch_is_the_cpu_engines_bit_for_bit`; decode +8% on Qwen4 Q5_K_XL). ADR 0051 step 3.",
    },
    EnvVar {
        name: "STRATA_FUSE_SILU_Q8K",
        default: "on",
        doc: "0 runs a `qwen4exp` decode step's routed SwiGLU and the down matrix's Q8_K quantisation (Q5_K/Q6_K down) as two launches instead of one fused launch. Same output bytes either way (test `silu_mul_with_the_q8_k_quantiser_equals_the_two_launches`). ADR 0051.",
    },
    EnvVar {
        name: "STRATA_SPLIT_SHADOW",
        default: "off",
        doc: "1 runs the device expert split (ADR 0053 step 1c) beside the host's CPU/device pick on every one-token Qwen4 layer and fails the request if they differ. A diagnostic: it synchronises every layer, so decode is slower. Read at model load.",
    },
    EnvVar {
        name: "STRATA_SMALL_GRID_PAD",
        default: "on: native mmvq grids within three blocks of a multiple of 512 get one spare block",
        doc: "0 launches the native one-token mmvq kernels (small-K, multi-column, Q8_0/Bonsai pair and triple; S19-R148) with their exact grids. On gfx1201 a grid of exactly 512 or 1024 blocks runs ~12 us slower than one block more (measured 16.5 vs 3.7 us for a 512 x 2048 Q8_0 matrix); the spare block returns at once and no result changes. Read once per process by the HIP library.",
    },
    EnvVar {
        name: "STRATA_ATTN_WIDE",
        default: "on",
        doc: "0 runs the one-token decode attention over an int8 KV cache (at most 2,304 cells, e.g. a QSA selection) with the 256-thread block and the global-memory V loop instead of the 1,024-thread block with the V rows staged in shared memory (four threads per output dimension, one per accumulator group). Same output bits either way; `k_attention` 157.6 -> 60.7 us per layer at a 5k prompt (ADR 0051).",
    },
    EnvVar {
        name: "STRATA_ATTN_GRP",
        default: "8",
        doc: "The most heads of one KV group a prompt-row attention block serves over an int8 KV cache (S19-R120): 8, 4 or 2 (the largest that divides the group), 1 for the one-head kernel. Same output bits either way; 8k prefill on Qwen4-35B-A3B 943 -> 1,104 tok/s (ADR 0051). `STRATA_ATTN_WIDE=0` also keeps one head.",
    },
    EnvVar {
        name: "STRATA_CHUNK_ARENA",
        default: "on",
        doc: "0 gives every per-row buffer of a HIP `qwen4exp` prompt chunk its own device allocation. On (default) the buffers only one phase of a layer uses (hyper-connection mix, PLE step, attention, delta-net, routed experts) share one allocation as wide as the widest phase (S19-R124): ~212 KB a chunk row instead of ~590 KB on Qwen4-35B-A3B. Same output bits either way; the switch is the diagnostic for a suspected aliasing fault. Read when a model loads.",
    },
    EnvVar {
        name: "STRATA_ATTN_QK_LDS",
        default: "on",
        doc: "0 keeps the score phase of the grouped prompt-row attention (`STRATA_ATTN_GRP`) reading each query value from global memory and each key byte with its own load. On (default) the block's queries are staged in shared memory and each key row is read 32 bytes at a time; every score keeps its terms, fma order and reduction tree (same output bits). Qwen4-35B-A3B 8k prefill: 3.54 -> 2.99 ms a launch, ~-0.14 s a pass (ADR 0051). Read once per process by the HIP library.",
    },
    EnvVar {
        name: "STRATA_FAST_TILE",
        default: "on",
        doc: "0 keeps the one-value-per-block kernels for the HIP fast-mode BF16 and f32 matvecs of 16 or more token rows. On (default) such a launch runs 8-output by 8-row tiles: each weight group is loaded once for 8 rows and each activation group once for 8 outputs, with every value's fma chain and reduction tree unchanged (same output bits). 8k prefill on Qwen4-35B-A3B 1,178 -> 1,251 tok/s, mostly the 2,048 -> 8,192 PLE key projection (ADR 0051).",
    },
    EnvVar {
        name: "STRATA_PREFILL_STAGE_MIB",
        default: "0 (off)",
        doc: "Device scratch in MiB of the HIP `qwen4exp` prompt-chunk expert staging (S19-R121): while one layer of a chunk of at least 256 rows runs, the next layer's host-cached experts are copied into the scratch on a second stream, so the grouped expert launches read device memory instead of pulling them across PCIe. Same output bits either way. 768 holds a layer's host experts at the 8,192 MiB expert cache: 8k prefill pass 6.15 -> 5.79 s at 2,048-row chunks, a wash at 4,096-row chunks; off by default for its VRAM (ADR 0051).",
    },
    EnvVar {
        name: "STRATA_UPLOAD_BOUNCE",
        default: "on",
        doc: "0 copies every HIP upload straight from its source. On (default), an upload of 64 KiB or more from pageable memory (a weight read through the GGUF mapping at load) goes through two pinned 8 MiB bounce buffers (S19-R173): a direct copy that large makes the ROCm runtime pin the source in place, and the pinned mapping then stays in the process's resident set (the runtime repopulates it after `MADV_DONTNEED`; ~10 GiB of the Qwen4-35B-A3B pack at a 7 GiB expert cache). Same bytes on the device either way.",
    },
    EnvVar {
        name: "STRATA_ANY_ORDER",
        default: "on",
        doc: "0 launches every kernel of the `qwen4exp` one-token decode path in stream order. On (default) the second and later members of each group of independent native matvecs (attention q/k/v, the delta-net projections, the shared expert's gate/up beside the router) are `hipExtAnyOrderLaunch` launches that skip the stream barrier (~3.5 us each). Same output bits either way. ADR 0051.",
    },
    EnvVar {
        name: "STRATA_CPU_EARLY",
        default: "on",
        doc: "0 starts the CPU expert pool's job after the host has queued the device experts' launches (the previous order). On (default) it starts right after the host picks the CPU's experts, so the pool has the host's enqueue time as a head start on the join. Same job, same inputs, same output bits. ADR 0051.",
    },
    EnvVar {
        name: "STRATA_DEVICE_TOPK",
        default: "on",
        doc: "0 copies the whole logits row back for each plain-decoding token on the HIP `qwen4exp` engine instead of selecting the sampler's top-K candidates on the device (same tokens; S05-R014).",
    },
    EnvVar {
        name: "STRATA_SUM_TRIPLE",
        default: "on",
        doc: "0 keeps the decode FFN's stream sum and its Q8_0/Q8_1/Q8_K quantiser as two launches on the HIP `qwen4exp` engine instead of one (same bits; S19-R169).",
    },
    EnvVar {
        name: "STRATA_QSA_ROWS",
        default: "on",
        doc: "0 keeps the per-token sparse-attention loop for a `qwen4exp` prompt chunk past the indexer's window instead of the row-batched indexer, selection and cell-attention kernels (bit-equal; tests `qsa_rows_device.rs`). ADR 0051 step 3.",
    },
    EnvVar {
        name: "STRATA_GROUPED_R4",
        default: "on",
        doc: "0 keeps the one-row-per-warp grouped expert kernel for formats with a decode-once trait instead of the four-rows-per-warp one (same results, fewer activation reads). Prompt chunks on the HIP engine.",
    },
    EnvVar {
        name: "STRATA_GROUPED_WMMA",
        default: "on",
        doc: "0 keeps the dp4a grouped expert kernels for Q5_K and Q6_K instead of the gfx12 int8 matrix-core kernel (relative difference 1e-7; 8k prefill on Qwen4 Q5_K_XL 791 -> 888 tok/s). ADR 0051 step 3.",
    },
    EnvVar {
        name: "STRATA_CPU_SPIN_THREADS",
        default: "5",
        doc: "Helper threads of the spinning CPU expert pool (the calling thread works too; 0-31). The DRAM ceiling on this host is reached by two threads (`research/memory-utilization-audit.md`), so a handful is enough.",
    },
    EnvVar {
        name: "STRATA_Q4_SPIN_THREADS",
        default: "one fewer than the configured workers, capped at 7 helpers (8 threads with the caller)",
        doc: "Helper threads of the Vulkan Qwen4 CPU-miss spin pool (the calling thread works too). Read on the first CPU miss through the engine's persistent pool (`qwen4.rs`); process-wide.",
    },
    EnvVar {
        name: "STRATA_FUSE_QUANT",
        default: "on",
        doc: "0 turns off two launch fusions of the one-token `qwen4exp` HIP step (host expert cache, no CPU pool): the decode FFN input's Q8_1 and Q8_K rows from one launch (`Hip::quantize_triple`), and the shared expert's gated add inside the routed combine (`Hip::combine_pairs_gate`). Both give the same bytes as the separate launches (tests in `tests/quantize_triple_hip.rs`). About +1.1% decode together (interleaved pairs, `research/upstream-speed-gap.md`).",
    },
    EnvVar {
        name: "STRATA_SPEC_OVERLAP",
        default: "1",
        doc: "Speculative decoding with an MTP drafter proposes on a second thread while the decoder feeds the token just sampled, then verifies the drafts against that feed's logits and a window of the drafts alone (S06). The emitted text is identical; 0 restores the serial round (propose, then feed [token, drafts...]).",
    },
    EnvVar {
        name: "STRATA_WINDOW_OVERLAP",
        default: "1",
        doc: "A speculative verify window on the per-token expert path (`STRATA_WINDOW_SEQ`) reads its routed ids back while the shared expert runs for every row, as a one-token step does. Bit-identical; 0 keeps the blocking read-back.",
    },
    EnvVar {
        name: "STRATA_WINDOW_SEQ",
        default: "8",
        doc: "The longest speculative verify window (tokens) whose routed experts run token by token through the one-token expert path (`qwen4exp` HIP, the fused pair launch, SwiGLU quantisation, down and combine of plain decode) instead of the grouped tile kernels (ADR 0034). Each token's expert output is the bytes plain decode makes; 0 keeps the grouped kernels for every window. See `research/upstream-speed-gap.md` (MTP on the converged build).",
    },
    EnvVar {
        name: "STRATA_HC_Q8_0",
        default: "on",
        doc: "0 keeps the BF16 hyper-connection down/up matrices of `qwen4exp` packs as the file stores them; any other value (or unset) requantises them to Q8_0 at load (the Swift packs store them as BF16; the official unsloth packs already use Q8_0, so nothing changes for those). Saves 768 MiB of video memory on the IQ3_S pack and adds a measured mean KLD of 0.0245 against the unmodified pack (top-1 agreement 94.2%); not bit-identical. Applies in the fast matvec mode only (the exact kernels keep every weight as stored, bit for bit with the CPU engine). Read by `strata-hip` at open; process-wide (ai-docs/research/vram-reduction.md).",
    },
    EnvVar {
        name: "STRATA_DUMP_ACT",
        default: "unset (no dump)",
        doc: "A directory: the HIP `qwen4exp` engine writes the activation dump of the `strata actstat` analysis there (every token's router record and, for the sampled tokens, the mixer, output-projection and FFN inputs and the selected experts' gate/up outputs, as f16; about 2.3 MB per sampled token). A developer tool for `strata kld --dump-only`; only the batched path may run under it. Read by `strata-hip` at model load.",
    },
    EnvVar {
        name: "STRATA_ROUTE_TRACE",
        default: "unset (no trace)",
        doc: "A directory: the HIP `qwen4exp` engine appends **every** router decision (per token and layer the selected expert ids and gate weights as f16, plus a token record with the token id) to `DIR/route-<unix seconds>-<n>.bin`, one file per model load and a new one every 1 GiB; about 2.2 KB per token on the 48-layer, 10-expert Swift pack. Meant to stay on under a live service (ADR 0044): it never fails a request (an I/O error stops the trace and is logged once), it stops at the size cap, and the chunk and one-token device paths are both covered; the CPU-layer one-token path (`step`) is not. The trace holds token ids, so it is a record of what was asked: keep the directory private. Read back with `strata_engine::routetrace::read`. Read by `strata-hip` at model load.",
    },
    EnvVar {
        name: "STRATA_PHASE_PROFILE",
        default: "unset (off)",
        doc: "`1`: print, every 64 tokens, the per-token wall time of each phase of a decode step (`strata_engine::prof`; `nemochonk` only so far; phases that run at the same time are each counted in full). Changes no result.",
    },
    EnvVar {
        name: "STRATA_SPEC_TIMING",
        default: "unset (no timing)",
        doc: "Any value but 0: the speculative decode loop prints one `spec-timing:` block per request on stderr (time in the draft proposal, the verify window, single-token feeds, the checkpoint restore and replay, and the loop total). A diagnostic for MTP and prompt-lookup speed (`ai-docs/research/upstream-speed-gap.md`).",
    },
    EnvVar {
        name: "STRATA_ROUTE_TRACE_MAX_GIB",
        default: "200",
        doc: "With `STRATA_ROUTE_TRACE`: the cap, in GiB, on the bytes under the trace directory (earlier runs count). The trace stops, with one log line, when the next record would pass it.",
    },
    EnvVar {
        name: "STRATA_DUMP_STRIDE",
        default: "2",
        doc: "With `STRATA_DUMP_ACT`: a token whose position is a multiple of this has its activations dumped (1 = every token); the router records are always written for every token.",
    },
    EnvVar {
        name: "STRATA_EMU_UP_TAU",
        default: "unset (off)",
        doc: "A file of per-layer thresholds (`strata-up-tau v1`, written by `strata actstat --tau-out`): the HIP `qwen4exp` engine zeroes every routed expert channel whose |up| is under its layer's threshold before the SiLU, emulating a skipped read of that channel's gate, up and down rows. A quality-analysis switch for `strata kld`, not a speed-up; only the batched path may run under it, and the measured zeroed fraction is logged after a scoring run. Read by `strata-hip` at model load.",
    },
    EnvVar {
        name: "STRATA_INSTALL_DIR",
        default: "the data directory's models folder",
        doc: "Directory `strata models list` searches exclusively when set.",
    },
    EnvVar {
        name: "STRATA_DEBUG",
        default: "unset: MCP server stderr is kept only for error messages",
        doc: "1 logs the stderr lines of MCP servers at debug level (spec S12g-R006); the last 40 lines are kept for error text either way.",
    },
];

/// How this build treats an upstream `STRATA_*` switch (spec S13-R012, O2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpstreamClass {
    /// Read by this build: listed in [`REGISTRY`].
    Honoured,
    /// Not read by name; this build covers the same knob under another name (the note names it).
    Mapped(&'static str),
    /// Not implemented; the note says why (another backend, a diagnostic, a subsystem this build does not have).
    Dropped(&'static str),
}

/// The upstream switches whose behaviour this build covers under another name (S13-R012), each with the note
/// `strata env --upstream` prints.
static MAPPED: &[(&str, &str)] = &[
    (
        "STRATA_MODEL",
        "our `--model` / the config file's `model.path` (S13-R001)",
    ),
    ("STRATA_PORT", "our `--port` / `server.port` (S13-R001)"),
];

/// The ordered prefix rules of the "dropped" reason (S13-R012): the first group whose needle the name contains wins.
/// Every other upstream name falls back to the generic reason.
static DROP_RULES: &[(&[&str], &str)] = &[
    (
        &[
            "CUDA", "HIP", "ROCM", "HIPBLAS", "CUBLAS", "SYCL", "METAL", "VULKAN", "WMMA", "MFMA",
            "DP4A", "AMX", "GFX", "NVIDIA", "SLANG", "DX12", "D3D", "OPENCL",
        ],
        "another backend or its tuning; this build uses the CPU integer kernels or the wgpu device path, which read no tuning switches",
    ),
    (
        &["TRACE", "DEBUG", "DBG", "PROBE", "DUMP", "TRAP", "ASSERT"],
        "an upstream diagnostic switch; ours are `STRATA_LOG` and `STRATA_DEBUG`",
    ),
    (
        &[
            "BENCH",
            "TUNE",
            "CALIB",
            "PROFILE",
            "PERF",
            "STAT",
            "LAT",
            "THROUGHPUT",
        ],
        "an upstream benchmark or autotuning switch; this build has no runtime tuning",
    ),
    (
        &[
            "ARENA", "CVEC", "BATCH", "JOB", "POOL", "ADAPT", "PRIORITY", "EVICT", "PREFETCH",
            "DMA", "PIN", "MMAP",
        ],
        "an upstream scheduler or memory-subsystem switch; this build has no such subsystem",
    ),
];

/// The class of an upstream switch, or `None` when `name` is not one of the upstream names in
/// [`crate::upstream_env::UPSTREAM`] (our own variables such as `STRATA_LOG` are [`UpstreamClass::Honoured`] only when
/// they appear upstream too; `strata env` lists them from [`REGISTRY`]).
#[must_use]
pub fn upstream_class(name: &str) -> Option<UpstreamClass> {
    if !UPSTREAM.contains(&name) {
        return None;
    }
    if REGISTRY.iter().any(|v| v.name == name) {
        return Some(UpstreamClass::Honoured);
    }
    if let Some((_, note)) = MAPPED.iter().find(|(n, _)| *n == name) {
        return Some(UpstreamClass::Mapped(note));
    }
    Some(UpstreamClass::Dropped(reason_of(name)))
}

/// The "dropped" reason of `name`, from [`DROP_RULES`] (the generic reason when no rule matches).
#[must_use]
fn reason_of(name: &str) -> &'static str {
    for (needles, reason) in DROP_RULES {
        if needles.iter().any(|n| name.contains(n)) {
            return reason;
        }
    }
    "an upstream engine switch this build does not implement (S13-R007: only the registered variables are read)"
}

/// The set upstream switches present in `vars` that this build does not read (S13-R012), as `(name, note)` in name
/// order. `vars` is an environment snapshot (`std::env::vars`); only names in the inventory are reported, so an
/// unrelated `STRATA_*` variable of another program is never mentioned.
#[must_use]
pub fn unimplemented_switches(
    vars: impl Iterator<Item = (String, String)>,
) -> Vec<(String, &'static str)> {
    let mut out: Vec<(String, &'static str)> = vars
        .filter_map(|(name, _)| match upstream_class(&name) {
            Some(UpstreamClass::Honoured) | None => None,
            Some(UpstreamClass::Mapped(note)) | Some(UpstreamClass::Dropped(note)) => {
                Some((name, note))
            }
        })
        .collect();
    out.sort();
    out
}

/// One stderr line per set-but-unread upstream switch, for the server's startup (S13-R012):
/// `{name} is an upstream switch this build does not read ({note}); ignored`.
#[must_use]
pub fn unimplemented_notice(vars: impl Iterator<Item = (String, String)>) -> Vec<String> {
    unimplemented_switches(vars)
        .into_iter()
        .map(|(name, note)| {
            format!("{name} is an upstream switch this build does not read ({note}); ignored")
        })
        .collect()
}

/// Reads a registered variable through `lookup` (normally `std::env::var(..).ok()`); empty counts as unset.
///
/// # Errors
/// [`ConfigError::Invalid`] when `name` is not in [`REGISTRY`].
pub fn get(
    name: &str,
    lookup: &dyn Fn(&str) -> Option<String>,
) -> Result<Option<String>, ConfigError> {
    if !REGISTRY.iter().any(|v| v.name == name) {
        return Err(ConfigError::Invalid(format!(
            "{name} is not a supported environment variable (see `strata env`)"
        )));
    }
    Ok(lookup(name).filter(|v| !v.is_empty()))
}

/// Reads a finite number, for a variable such as `STRATA_SPEC_MIN_TEMP`.
///
/// # Errors
/// [`ConfigError::Invalid`] naming `name` for text that is not a finite number.
pub fn parse_f32(name: &str, text: &str) -> Result<f32, ConfigError> {
    let v: f32 = text
        .trim()
        .parse()
        .map_err(|_| ConfigError::Invalid(format!("{name}: expected a number, not {text:?}")))?;
    if !v.is_finite() {
        return Err(ConfigError::Invalid(format!(
            "{name}: expected a finite number, not {text:?}"
        )));
    }
    Ok(v)
}

/// Reads a `1` or `0` switch value, for a variable such as `STRATA_SPEC_GUMBEL`.
///
/// # Errors
/// [`ConfigError::Invalid`] naming `name` for any other text.
pub fn parse_switch(name: &str, text: &str) -> Result<bool, ConfigError> {
    match text.trim() {
        "1" => Ok(true),
        "0" => Ok(false),
        other => Err(ConfigError::Invalid(format!(
            "{name}: expected 1 or 0, not {other:?}"
        ))),
    }
}
