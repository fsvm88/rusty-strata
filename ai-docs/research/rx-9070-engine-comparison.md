# RX 9070 XT: other engines' published figures

Question: what do Strata and RustingStrata reach on this card for Qwen4, Bonsai and NemoChonk? **The other engines'
figures are published or user-reported, not reproduced here**, unless a row says "measured here". Files, KV formats,
hosts, prompts and drafting differ, so rows orient and do not compare like for like. Read from the public repositories:
Strata `464a7bde8c` (0.2.44), RustingStrata `212de55d96` (1.9.0).

**Clean room (ADR 0051).** For this survey only RustingStrata's user documentation, pull-request texts and issues were
read, for numbers; no source file or diff was opened (those texts describe parts of its design in prose). Earlier, at
the user's explicit request, its source was read while working on Qwen4 (`qwen4-35b-a3b.md`, "Provenance"). Its source stays
closed while we write code; no code is copied, and what we build follows our own specs.

## Qwen4-35B-A3B

| Engine | File, conditions | Decode tok/s | Prompt tok/s |
|---|---|---|---|
| Strata 0.1.75.1, HIP [1] | UD-Q4_K_XL, int8 KV, MTP on, 7800X3D | 113.3 short, 94.7 at 4K, 88.0 at 16K | 5,248 / 5,838 |
| the same [1] | UD-IQ3_XXS, MTP on | 122.3 / 101.9 / 101.2 | 3,574 / 3,932 |
| RustingStrata, HIP [2] | UD-Q4_K_XL, no MTP, 64 tokens after 4,096 | 91.8 | 2,494 |
| RustingStrata 1.5.2, HIP, measured here (ADR 0051) | UD-Q5_K_XL, no MTP, 8K real text | 78.4-79.4 | 1,843-1,848 |

This engine's current Vulkan figures are in `README.md` and `vulkan-engines.md`.

## NemoChonk Nano

| Engine | File, conditions | Decode tok/s | Prompt tok/s |
|---|---|---|---|
| RustingStrata Vulkan, `STRATA_NEMO_FAST=1 --arena`, RADV transfer queue [3] | not stated | not stated | 3,874 at 8K, 3,776 at 64K (2,190 / 2,095 without the queue) |
| RustingStrata HIP, a pull request [4] | MXFP4, PCIe 3.0 | 25-29 after 512, 20-22 after 3,000 | 157-234 |
| RustingStrata Vulkan, unreleased build [5] | MXFP4, part MXFP8, 128K | 46 | ~3,400 |
| llama.cpp, one user [5] | not stated | 23 | 812 |

Ours (UD-Q4_K_XL, `f32` KV, store 6,000 MiB; ADR 0058, "Long context"): Vulkan 27.0 decode after 7,024 tokens and 19.3
after 65,024; prompts 114.4 and 79.3 tok/s. Decode is in range; prompts are far slower than the published fast mode,
which is off by default there, "can alter token choices" in its own words, and keeps the experts in RAM.

Arithmetic (not measured): the 47.9 GB of routed experts over a 28.7 GB/s link cost at least 1.67 s a pass whatever the
pass length, so pass length is the first lever (upper bound 153 tok/s at 256 tokens a pass, 4,900 at 8,192).

Strata supports the model but no RX 9070 result was found; an RX 6800 XT report gives 36.1 decode, 570.5 at an 8K prompt [6].

## Ternary Bonsai

| Engine | File | Decode tok/s | Prompt tok/s |
|---|---|---|---|
| Strata | unsupported; request closed as not planned [7] | - | - |
| RustingStrata HIP [2] | Bonsai 2 **9B** Q2_0 (lists 2B and 9B only) | none found | 3,295 at 512 |
| PrismML llama.cpp fork, measured here (ADR 0047) | Bonsai 2.5 27B Q2_0 | 55.1 Vulkan | - |
| This engine, Vulkan (ADR 0047) | Bonsai 2.5 27B Q2_0, `f16` KV | 61.6 | 1,529 at 1,024-2,048 |

## Sources

1. <https://github.com/Niko1221/Strata/blob/main/docs/bench-results/2026-12-05-community-rx-9070-xt-linux-hip/README.md>
2. <https://github.com/RustingStudio/RustingStrata/blob/main/docs/HIP.md>
3. <https://github.com/RustingStudio/RustingStrata/blob/main/docs/AMD.md>
4. <https://github.com/RustingStudio/RustingStrata/pull/589>
5. <https://github.com/RustingStudio/RustingStrata/issues/498>
6. <https://github.com/Niko1221/Strata/issues/10629>
7. <https://github.com/Niko1221/Strata/issues/8074>
