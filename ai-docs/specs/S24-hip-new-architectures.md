# S24 Vulkan device paths for gpt-oss, DeepSeek-2/3.2 and the hybrid architectures (ADR 0025, ADR 0061)

The device engines of these architectures are in `strata-vulkan` (`--device vulkan`); the CPU engine is the oracle. The file name
keeps the retired backend's name because code and tests cite these ids. Ids R002-R006, R024, R025, R027, R028 and R031 belonged
to the HIP engines and are retired. `deepseek4` / `deepseek41` have a matvec offload on the host-stateful path
(`strata-vulkan/src/deepseek4_offload.rs`), with no requirement here. Real-file evidence: `../research/vulkan-engines.md`.

## Requirements

- **S24-R001 Legacy-quant and MXFP4 matvecs.** Matrices of `Q4_0`, `Q5_0` and `MXFP4` weights with `Q8_0` activations run on
  the device with the CPU engine's bits (`strata_gguf::vecdot`). `Q5_0` is repacked to the `Q8_0` layout and takes the `Q8_0`
  kernel; `MXFP4` has its own expert kernels.
  **Not met:** `Q4_0` as a general weight kind (projections are refused; only the folded `qwen35` MTP head has a `Q4_0`
  kernel, `matvec_q4_q8`). There is also no matvec for `IQ2_S`, `IQ3_S` or `IQ1_M`, and `Q2_0` runs only in the folded
  `qwen35` engine. Untested: a bit comparison of `Q5_0` alone. `IQ1_S` has no kernel.
- **S24-R007 gpt-oss in the server.** `VulkanBackedEngine` serves `gpt-oss` with the CPU engine's greedy tokens, prefix reuse and
  slots (synthetic MXFP4 file).
- **S24-R011 gpt-oss chunked prefill.** Prompt tokens run in chunks of 64; a prompt over one chunk matches the CPU within 2e-4.
- **S24-R012 deepseek2 chunked prefill.** A prompt over one chunk (128 rows) is prefilled in chunks and matches the CPU within
  2e-4, as does the decode step after it.
- **S24-R013 gpt-oss device attention.** Biases, rope, KV append and sink-softmax attention run on the device for decode and
  prefill; slot state round-trips.
- **S24-R014 deepseek2 device routing, experts and MLA attention.** Routing, experts and MLA run on the device within 2e-4 of
  the CPU.
- **S24-R015 gpt-oss MXFP4 prompt chunks.** Grouped MXFP4 experts take prompt chunks and match the CPU within 2e-4.
- **S24-R016 deepseek2 grouped prompt chunks.** Device MLA, routing and grouped experts take the prompt in chunks of up to 128
  rows.
- **S24-R031 deepseek2 device attention buffers.** Up to 1 GiB of cache, weights and scratch go on the card as before;
  up to 2.5 GiB only if every expert still fits beside them above the floor, else attention runs on the host. A refused
  allocation there also leaves it on the host. The refusal path is untested. The paths also need every expert resident,
  so at the margin one governor shrink puts the rest of a request on the host. A device prompt chunk is sized for
  0.35 s a submission. Real V2-Lite (2027-01-02, 16 GB card, desktop in use): at a 12,300 context a 12,099-token prompt
  took 155 s with the longest submission 0.77 s; 16,384 (1,325 MiB) does not fit beside the 10,296 MiB of experts, so
  32k is out of reach on this card.
- **S24-R032 gemma4 head widths up to 512** run a sink-attention kernel whose threads own two dimensions each
  (synthetic parity at 512; the real 26B file answers on the card).
- **S24-R033 `IQ4_NL` experts on the id kernels.** The one-row kernel steps each slot's activation by 32-value blocks
  (until 2027-01-02 by 256, so every slot after the first read another's activations; device parity test). The batched
  kernel has no `IQ4_NL` branch, so a `deepseek2` file with such experts takes its prompt token by token.
- S24-R034 (informative) `deepseek2` picks experts on the card only up to 256 of them: above that `route_ds2` can pick
  one twice (found by reading, not reproduced), so the host routes.
- **S24-R017 lfm2moe on the device.** The whole model runs on the Vulkan device with the CPU engine's greedy tokens (synthetic
  file); non-f32 KV and `qwen4exp`-only options are refused.
- **S24-R018 granitehybrid on the device.** As R017.
- **S24-R019 bailingmoe3 on the device.** As R017.
- **S24-R020 nemotron_h_moe on the device.** As R017.
- **S24-R021 gemma4 on the device.** As R017.
- **S24-R022 deepseek2 legacy `attn_kv_b`.** The unsplit tensor is split at load and runs the device MLA path.
- **S24-R023 Split-KV attention.** Decode and chunk attention over long f32 caches run as partials plus a merge, within 2e-4 of
  an f64 CPU softmax.
- **S24-R026 deepseek32 indexer on the device.** The device key cache, scoring and top-k select the cells the CPU engine
  attends; slots round-trip. **Not met:** on Vulkan the indexer normalisation, rotation and top-k run on the host
  (`deepseek2.rs`), and indexer models take no device attention path.
- **S24-R029 CPU batched forward for nemotron_h_moe and gemma4.** `forward_batch` over a 150-token prompt gives the logits and
  state of the one-token path bit for bit. Untested: the chunk size of 64.
- **S24-R030 CPU batched forward for granitehybrid and lfm2moe.** As R029.

## Limits

- There is no device/CPU layer split: apart from the expert pools (ADR 0063) and the host copy of `bailingmoe3`'s latent rows,
  these engines hold the model on the device.
- The evidence for the requirements above is synthetic files.
