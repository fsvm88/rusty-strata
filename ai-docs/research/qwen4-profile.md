# Qwen4-35B-A3B HIP profile pass

The user asked: "profile the Qwen4 kernel and correct any performance issues: fix any underutilized resource, any register
spills, any potential issues with locking and waiting". This note records the method, what was found, what was fixed
(S19-R161..R167) and what was left open. All runs: UD-Q5_K_XL pack, RX 9070 XT (gfx1201), `cfgP7.toml` with the
frozen learned profile restored before each server start (`ai-docs/research/qwen4-parity-harness/`).

## Method

- **Static resource audit:** each HIP source compiled as `build.rs` does, plus `-Rpass-analysis=kernel-resource-usage`
  (VGPRs, SGPRs, scratch bytes per lane, spills, occupancy), 995 functions. Then each spiller checked against a kernel
  trace to see whether the Qwen4 path runs it.
- **Kernel trace:** `rocprofv3 --kernel-trace --memory-copy-trace` (and `--hip-runtime-trace` for host attribution) of
  the server under `strata bench --prompt-tokens 8192 --gen 200 --reps 2`; decode windows taken from the last request,
  GPU-idle gaps grouped by (previous op, next op).
- **Host:** `perf record` (decode thread, spin pool), `top -H` on an idle loaded server, and temporary timers
  (removed before each commit) around the logits path, the PLE gather and the row reads.
- **Every fix A/B'd** with `realreq.py` (three 8k requests, reply text hashes) in alternated rounds; hashes identical in
  every arm of every fix (`d1b8db37e454`, `94219ba94c87`, `69667ed50083`).

## Static audit

Spilling or scratch-using functions after the pass (none of them run on the Qwen4 path except the one fixed):

| kernel | scratch B/lane | VGPR spill | SGPR spill | on the Qwen4 path? |
|---|---|---|---|---|
| `k_gdn_delta_chunk` | 2,024 | 505 | 0 | no (not in the trace; the decode/prefill use `k_gdn_delta_rows_regs`) |
| `native_mmq128_kernel<64,8,4>` | 196 | 48 | 0 | no |
| `native_mmq_wmma_kernel<128,8>` / `<64,8>` | 140 / 124 | 34 / 30 | 0 | no |
| `k_attn_wmma2_part` | 80 | 31 | 0 | no |
| `k_route_ds2` | 272 | 0 | 7 | no (DeepSeek2 routing) |
| `k_indexer_scores_rows` | 0 | 0 | 2 | **yes**: fixed as an underused-lanes problem (R167) |

Fixed on the way: `k_attention_grp` (Qwen4 prefill attention) staged its V loads through 48 B/lane of scratch (an
indexed `uint4 v[2]`); now registers (R161). The R165 unroll was checked: no spill, occupancy unchanged.

## Findings and fixes

| id | what | before -> after |
|---|---|---|
| R161 | `k_attention_grp` V loads in scratch | 48 -> 0 B/lane scratch |
| R162 | adaptive swap pass re-staged demoted experts from the file (inside TTFT) | 850-swap pass 322 -> 171 ms; 193-swap 88 -> 39 ms |
| R163 | logits `finite` check and greedy argmax were scalar scans of 248k values | 102 -> ~15 us; 78 -> 45 us; decode +1.3% |
| R164 | idle CPU expert pool re-spun 4 ms of every 54 ms forever | idle server 44% -> 0.2% of a core |
| R165 | long-K native Q8_0 matvec: eight dependent K iterations | 2,048 x 8,192 23.1 -> 19.1 us (x40 a token); decode +1.7% |
| R166 | streamed PLE rows read through the mapping then `MADV_DONTNEED` (~8 us TLB shootdown a row) | decode gather 93-106 -> 30-42 us; prefill PLE stalls 138 -> ~44 ms |
| R167 | QSA block scores as one single-lane workgroup each | rows kernel 2,389 -> 245 us; TTFT -0.27 s at 8k |

R166 also corrected a long-standing belief: `MADV_DONTNEED` on a file mapping does not evict the page cache, so the
"streamed" PLE table was always served from the page cache (see the correction in `qwen4exp-ssd-queue.md`).

## Decode token anatomy after the pass (8k, kernel trace, profiler on)

~14.3 ms span, ~11.1 ms of kernels, ~3.1 ms of gaps. The kernels: `native_small_mmvq` 4.5 ms (the LM head reads ~630 GB/s,
the 8,192 x 2,048 matvecs ~560 GB/s: at the bus), the Q6_K/Q8_K expert matvecs ~1.5 ms, `k_hc_up_silu_q80` 0.72 ms,
`k_route_pub` 0.48 ms (10 us a launch: a 5.7 us router matvec, then a one-wave selection and publish), `k_attention` 0.41 ms,
`k_combine_join_gate` 0.38 ms (the device waiting on the CPU expert pool). The gaps: ~1,155 launches at a uniform
1.4-3.6 us (launch submission; graphs, software PDL and persistent kernels measured as no gain earlier) plus one
~240 us token boundary: ~41 us for the 1 MB logits copy to land (the copy kernel ends before the PCIe writes drain) and
~164 us of host work (the logits copies, check and greedy pick ~94 us, the rest server per-token work and the next step's
prologue).

## Open (not done, with the reason)

- **QSA rank kernels were O(n^2) in the blocks**: done in S19-R168 (radix select, one workgroup a selection; at 64k a
  decode call ~634 -> ~27 us kernel time (~35 us wall), a 256-row prefill call 117 -> 0.17-0.23 ms). Real-model A/B
  (8k): hashes equal, TTFT -4%, decode +1.3% (S19-R168). **Multi-workgroup decode selection: rejected
  (by arithmetic, not built).** Ten calls a token at 13.8 / 27.2 / 80 us (8k / 64k / 256k) are 1.1% / 1.8% /
  4.4% of a token (decode 69.5 / 67.4 / 55.5 tok/s, ADR 0056 G5 rerun). Only the radix part (8.9 / 16.6 / 46.8 us) can be
  spread over workgroups (the ordered list pass, ~40%, stays), and the four digit passes need a grid-wide sync: a
  cooperative launch or 4+ launches at ~1 us of gap plus ~2 us of run each, an 8-12 us floor. Expected: a loss at 8k
  unless gated, ~0.4% at 64k, ~1.5-2% at 256k only; not worth a second bit-exact selection path.
- **Device-side greedy pick**: built as a device top-K for plain decoding (S05-R014; greedy and the sampled defaults),
  after S05-R013 cut the host sampler at the GGUF defaults from ~420 to ~78 us a token (the sampled path, not greedy,
  was the larger cost). Against this trace's ~94 us (greedy) and ~170 us (defaults) the new path's ~60-67 us (synthetic
  loop) suggested ~35 and ~100 us a token saved; the real-model A/B measured +3.4% greedy and +3.2% sampled
  decode (~0.4 ms a token), hashes equal (S05-R014).
- **The `set_last` clone** (~17 us a token): gone on the Qwen4 HIP plain-decode path with S05-R014 (`feed_top` keeps
  the row on the device; `sync_last` reads it once at the end). The other engines keep the clone (an ownership change in
  the `Decoder` interface across all backends; not worth it alone).
- **Launch gaps, re-run** (warm decode trace at 8k, 1,146 launches a token, 11.04 ms of kernels): the profiler
  inflates gaps to ~3.7 us a launch; unprofiled the token is ~12.2 ms, so ~1 ms of gaps, ~0.9 us a launch. A fusion
  pays only where a small kernel's own run time goes too. Kept: the FFN stream sum + triple quantiser (S19-R169, decode
  +1.2%). Rejected: the shared expert's silu·up + Q8_0 down in one kernel (measured: two launches 11.0 us, fused 9.6 us
  in isolation, but the real A/B lost 1.7%, 84.4 -> 83.0 tok/s, hashes equal: the shared expert runs off the critical
  path, overlapping `k_route_pub` and the routed experts, and the heavier kernel takes compute units from them);
  routed-expert silu-quantise into the Q6_K down (est. <= 0.3%) and the attention-side `quantize_q8_1` (1.8 us, 17 a
  token): not built. The large warm gaps left are the token boundary (~51 us) and the routed experts' host routing
  round trip (~47 + 30 us), not launch overhead. The ~169 us PLE gap in the first trace was a cold page cache after a
  reboot (gather 200-300 us from the SSD; ~27 us warm), not a code cost. Earlier notes (pre): Graphs, software PDL and a
  persistent kernel were measured earlier as no gain or not buildable without rewriting the decode path
  (`qwen4-35b-a3b.md`, the ADR 0051 profiling sections); the lever left is fewer launches (fusion), kernel by kernel.
- **CPU expert pool spinning while active** (~78% of its samples in the spin loop during decode): by design (the device
  waits on it in `k_combine_join_gate`); idle burn is fixed (R164).
- **`k_hc_up_silu_q80`** (9 us x 80 a token, ~245 GB/s on 8,192 x 256 Q8_0): studied. At rank 256 only the
  first of the kernel's four virtual waves has a block (8 Q8_0 blocks a row, four lanes a block), and the 34-byte blocks
  force 16-bit loads. Rows a wave (same lane mapping and sum order, so the same bits), kernel time with `rocprofv3` over
  8,000 calls of `small_k_rows_tests::probe_fused_hc_up_time`: R = 2: 13.0 us, **4 (built): 9.84 us**, 8: 9.60 us,
  16: 12.24 us. The best gains ~0.24 us a call (~0.15% of a token), below what the end-to-end harness resolves: not
  changed. What is left is the launch and the per-block silu/quantiser prologue, not bandwidth.
- **Host expert LRU copy** (`host_cache.rs` `copy`): it reads the expert through the mapping and then calls
  `drop_tensor_range`, whose comment claimed the page cache was kept from growing. On a file mapping that call only
  unmaps the pages (the page cache keeps them, reclaimable), as S19-R166 found for the PLE rows; the comment is
  corrected. A `pread` into the pinned slot (no page-table entries, no shootdown) or a real eviction
  (`POSIX_FADV_DONTNEED`) would change the cold-miss behaviour and needs a run on the LRU pack. **Done
  (S19-R170):** `pread` into the slot, 105 vs 215 us per 2.3 MB expert; on the real model with a cap forced low enough
  to miss, first-request staging 2.3 -> 0.56 s, TTFT 8.7 -> 6.8 s, decode +2-3%, hashes equal. That run found a
  correctness bug (S19-R171): a miss could evict an expert of the running layer, so the device read zeros for it and the
  CPU pool failed the request; fixed, with forced growth past the soft cap when a layer's working set needs it (at a 15%
  cap the cache settled at 14.5 GB against a 9.6 GB soft limit). At the default caps the Qwen4 harness has no misses.
