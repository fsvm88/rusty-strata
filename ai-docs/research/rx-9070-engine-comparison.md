# RX 9070 XT: Strata, RustingStrata and this engine

Question (user, 2026-12-26): what do Strata and RustingStrata reach on this card, for Qwen4, Bonsai and NemoChonk?

**The other engines' figures below are published or reported by users, not reproduced here**, unless a row says "measured here". Files, KV
formats, hosts, prompts and drafting differ, so a row is an orientation and not a like-for-like. Read on 2026-12-26 from the public
repositories: Strata `464a7bde8c` (release 0.2.44), RustingStrata `212de55d96` (release 1.9.0). A general web search gave nothing on these models.

**Clean room (ADR 0051).** Only RustingStrata's user documentation, pull-request texts and issues were read, for their numbers. No source file or
diff was opened. Those texts also describe parts of its design in prose (its NemoChonk options among them), so that has been seen. The rule stays:
no code is copied, its source stays closed while we write code, and what we build follows our own specs.

## Qwen4-35B-A3B

| Engine | File, conditions | Decode, tok/s | Prompt, tok/s |
|---|---|---|---|
| Strata engine 0.1.75.1, HIP [1] | UD-Q4_K_XL, int8 KV, **MTP on**, 7800X3D, 96 GB | 113.3 short, 94.7 at 4K, 88.0 at 16K | 5,248 at 4K, 5,838 at 16K |
| the same [1] | UD-IQ3_XXS, MTP on | 122.3, 101.9, 101.2 | 3,574, 3,932 |
| RustingStrata, HIP [2] | UD-Q4_K_XL, no MTP, 64 tokens after 4,096 | 91.8 | 2,494 |
| RustingStrata 1.5.2, HIP, **measured here** (ADR 0051) | UD-Q5_K_XL, no MTP, 8K real text | 78.4, 79.4 | 1,843-1,848 |
| This engine, HIP, measured (`README.md`, "Current state") | UD-Q5_K_XL, no MTP, 8K, 7,168 MiB of experts | 83-86 | about 2,000 settled |

- Against the version of RustingStrata measured here we are level. Its newer releases were not run.
- Strata's prompts are 2.5-3 times as fast on a smaller file and another host. Nothing here says how much of that is the engine.

## NemoChonk Nano (`nemochonk`)

| Engine | File, conditions | Decode, tok/s | Prompt, tok/s |
|---|---|---|---|
| RustingStrata, Vulkan, `STRATA_NEMO_FAST=1 --arena`, RADV's transfer queue [3] | file not stated | not stated | **3,874 at 8K, 3,776 at 64K** (2,190 and 2,095 without the transfer queue) |
| RustingStrata, HIP, a pull request [4] | MXFP4, MTP head file present, PCIe 3.0 x16 | 25-29 after 512, 20-22 after 3,000 | 157-234 |
| RustingStrata, Vulkan, a developer's unreleased build [5] | MXFP4, some dense weights as MXFP8, context 128K | 46 on average | about 3,400 |
| llama.cpp, one user's figure [5] | not stated | 23 | 812 |
| This engine, HIP / Vulkan (ADR 0058, "Long context") | UD-Q4_K_XL, `f32` KV, store 6,000 MiB | 26.1 / 27.0 after 7,024; 19.2 / 19.3 after 65,024 | 112.7 / 114.4 at 7,024; 79.3 / 79.3 at 65,024 |

- **Decode is in the same range as the released versions. Prompts are 30-50 times slower than the fast mode**, and about 7 times slower than the
  llama.cpp figure. At 65,024 tokens ours takes 13.7 minutes; at the published rate it would be about 17 seconds.
- The fast mode is off by default there and, in its documentation's words, "can alter token choices". It keeps the experts in RAM (48 GB
  for the MXFP4 file, by the developer's account).
- Strata supports the model, but no result on a 9070 was found. The nearest is an RX 6800 XT with the "Compact" pack [6]: 36.1 tok/s decode, 570.5 at an
  8K prompt.

**Why the gap is where it is (our own arithmetic, not measured).** The routed experts are 47.9 GB (14,336 of 3,342,336 bytes). The link to
the card was measured at 28.7 GB/s from pinned memory (`memory-utilization-audit.md`). If every pass of a prompt has to send all of
them once, a pass costs at least 1.67 s, whatever its length:

| Tokens a pass | 256 | 1,024 | 2,048 | 4,096 | 8,192 |
|---|---|---|---|---|---|
| Upper bound, tok/s | 153 | 610 | 1,230 | 2,450 | 4,900 |

So the pass length is the first lever. ADR 0058's estimate of 100-250 tok/s for prompts on the card (D8) assumed 256. Today a pass is at most
64 tokens and the CPU computes what the store does not hold, so long passes only pay once the whole pass runs on the card. The bound
leaves out compute, the copy into pinned memory when the experts are not pinned, and the card memory a long pass needs; the store's
experts, which need no transfer, are left out in the other direction.

## Ternary Bonsai

| Engine | File | Decode, tok/s | Prompt, tok/s |
|---|---|---|---|
| Strata | not supported; the request was closed as not planned [7] | - | - |
| RustingStrata, HIP [2] | **Bonsai 2 9B** Q2_0, not our model | none found for this card | 3,295 at 512, 3,196 at 4,096 |
| PrismML's llama.cpp fork, measured here (`bonsai-2-5-hip.md`, ADR 0047) | Bonsai 2.5 27B Q2_0 | 50.8 HIP, 55.1 Vulkan | 1,319 at 512 (HIP) |
| This engine, Vulkan, measured (ADR 0047) | Bonsai 2.5 27B Q2_0, `f16` KV | 61.6 | 1,529 at 1,024 and 2,048 |

RustingStrata lists the 2B and 9B of Bonsai 2 only. Whether it runs the 27B was not tried.

## Sources

1. <https://github.com/Niko1221/Strata/blob/main/docs/bench-results/2026-12-05-community-rx-9070-xt-linux-hip/README.md> (a user's report)
2. <https://github.com/RustingStudio/RustingStrata/blob/main/docs/HIP.md> ("Every number in this file was measured on" an RX 9070 XT)
3. <https://github.com/RustingStudio/RustingStrata/blob/main/docs/AMD.md>
4. <https://github.com/RustingStudio/RustingStrata/pull/589>
5. <https://github.com/RustingStudio/RustingStrata/issues/498> (comments)
6. <https://github.com/Niko1221/Strata/issues/10629> (a user's report)
7. <https://github.com/Niko1221/Strata/issues/8074>
