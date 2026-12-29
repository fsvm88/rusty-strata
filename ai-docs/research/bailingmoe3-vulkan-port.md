# `bailingmoe3` on the native Vulkan engine (queue item 16)

Status: **done synthetic + real-file gate 2026-12-29.** CPU engine `strata-engine/src/bailingmoe3.rs` + `deltanet.rs` (S17-R010)
is the oracle; the HIP reference is `strata-hip/src/bailing.rs` + `mla.rs` + KDA kernels. Real file
`ling-3-tiny/Ling-3.0-tiny-Q4_K_M.gguf` (4.82 GB, 24 layers, 6 absorbed-MLA + 18 KDA, 128 experts top-8 in 8 groups,
Q4_K/Q6_K/Q5_0/F32) fits the card and uses supported matrix kinds, so a real-file gate is planned.

## Graph and implementation (`strata-vulkan/src/bailing.rs`, `BailingVk`)

Exact host-stateful split (device only does matrix products; CPU-exact public `deltanet`/`ops` functions do the stateful
core):

- **Device matvecs** through the shared `Pipes`/`ActScratch` (`dev_matvec` uploads an activation, records one
  `matvec_rows`, waits, downloads the output; one sync pair per matrix product for a simple first slice):
  KDA `wq`/`wk`/`wv`/`f_a`/`beta`/`g_a`/`wo`, MLA query (`q_a`/norm/`q_b` or plain `q`), `wkv_a`, `gate`, `wo`,
  dense and routed/shared SwiGLU FFN matrices, output head.
- **KDA core on the host** via public `strata_engine::deltanet::{conv_step, kda_step}` and `ops::{rms_norm_weighted,
  sigmoid}` with host `conv_w`/`dt_b`/`a`/`o_norm`; state lives in the engine's `SeqState` `LinearState`.
- **MLA core on the host**: query/kv projections on device, `rope_text_interleaved_scaling` on the rope tails, per-head
  `attn_k_b`/`attn_v_b` viewed as the CPU engine's typed `Matrix` (`matvec_seq`, exact integer kernels for quant types),
  latent cache in the engine's `SeqState` `KvCache` (keys only), softmax over cached cells, latent accumulation,
  `attn_v_b` expansion, sigmoid output gate, then device `wo`.
- **Routing on the host** (CPU-exact grouped sigmoid/softmax top-k with selection bias, normalisation with
  `6.1035e-5` floor and weight scale), experts on device with host slot-order weighted sum and shared SwiGLU expert.
- Matrix kinds F32/F16/BF16, Q8_0, Q5_0 repack, Q4_K/Q5_K/Q6_K/IQ4_XS/IQ4_NL; per-head MLA matrices run through the CPU
  engine's typed matvec (Q5_0 supported). Slots use CPU `Slot::encode_bailingmoe3`/`into_bailingmoe3`; state is host memory
  (`KvUsage { device: None, host: Some(...) }` in the server).
- Server: `VulkanModel::Bailing` for `Arch::Bailingmoe3` (f32 KV only, lazy load, slots/resave, repeat sessions,
  lookup snapshots, typed context overflow); `device_select` accepts `bailingmoe3` with f32 KV only; `tests/moe_real.rs`
  got `STRATA_REAL_BAILING`.

## Evidence

- `cargo test -p strata-vulkan --lib bailing`: **4 passed**.
  - F32 decode 4 tokens worst rel **1.95e-6**, prefill 3 tokens **1.69e-6**, greedy equal.
  - `tiny_bailingmoe3_q8` (Q8_0 experts + per-head MLA matrices) worst rel **2.15e-7**.
  - 70-token prefill (KDA + MLA + MoE) vs CPU, slot decode/restore/resave identity, next-token continuation
    <2e-4, bad-token/context/empty-prefill refusals.
- `cargo test -p strata-server --features vulkan --test vulkan_bailing --test device_select`: **6 passed** server tests
  (CPU greedy parity with 4 device layers, context-full, lazy load, slot save/restore/resave identity, repeat reuse,
  lookup drafts) and **41 passed** `device_select` tests. Clippy clean.
- Real file `ling-3-tiny/Ling-3.0-tiny-Q4_K_M.gguf` (`STRATA_REAL_BAILING`, `STRATA_REAL_TOKENS=760,6511,314,9338`,
  ctx 2048, f32 KV): prefill **rel 3.074e-2** of row max, top-1 `198` equal, **4 greedy continuation tokens equal**;
  calibrated **385.85 ms/token** -> 25 steps/run, 3x **9.151 / 8.760 / 8.768 s = 366.06 / 350.39 / 350.73 ms/token
  (2.73 / 2.85 / 2.85 tok/s)**. The shared 5-token prompt (`...369`) has rel 5.486e-2, top-1 `233` equal, but greedy
  step 2 diverges (`351` CPU vs `198` Vulkan) on quant noise; interactive prompt alternatives also diverge at step 2.
  The slow speed is expected from the first unoptimized host-stateful split (one upload/submit/download per matrix).
- Combined item 14 + 15 full `scripts/ci.sh` green on `ec210303`: **552 s, 2,897 default passed (205 skipped), 1,110
  device passed (8 skipped), 760/780 requirements**. Item 16 full `scripts/ci.sh` green on `67cbaf9e`: **550 s, 2,902
  default passed (2 slow, 206 skipped), 1,117 device passed (8 skipped), 760/780 requirements**.
