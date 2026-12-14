# rusty-strata

A pure-Rust reimplementation of [Strata](https://github.com/Niko1221/Strata), a local LLM engine for running large
mixture-of-experts (MoE) models on a consumer GPU: hot experts stay in VRAM, the rest live in host memory (or on the SSD)
and are computed on the CPU in place. One binary, `strata`, holds the engine, an OpenAI- and Anthropic-compatible server and
the CLI.

This is a personal research project, built and measured on one machine: an AMD RX 9070 XT (16 GB, gfx1201, ROCm 7), a
16-core Ryzen and 62 GB of RAM, on Linux. Numbers below are measurements on that machine, not benchmarks.

## How it differs from the engines it learned from

We studied upstream Strata, llama.cpp, a llama.cpp fork tuned for Qwen4 on a 12 GB card
([notes](ai-docs/research/betelgeuse.md)) and another Rust port of Strata used as a black-box speed reference.

- **One Rust program.** Upstream Strata is a C++/CUDA engine driven by a Python server; llama.cpp and its forks are
  C/C++. Here the engine, server and CLI are Rust. The GPU kernels are HIP C++ (the quantised matvecs vendored from
  upstream Strata), WGSL and GLSL.
- **A reference engine as the oracle.** A plain CPU engine defines the expected output and is checked against llama.cpp
  on real model files (for `qwen2moe` at Q8_0 bit for bit). The GPU engines have an exact mode
  (`STRATA_HIP_EXACT=1`) that matches it bit for bit; the default fast mode stays within a measured tolerance. Every speed
  change is held to the same bits as the code it replaces, with reply hashes as the gate.
- **AMD first.** HIP/ROCm on RDNA4 is the main device path, with Vulkan and wgpu beside it. There is **no CUDA**, so no
  native NVIDIA support (upstream Strata has CUDA, HIP, SYCL and Metal); the wgpu path could in principle run on an
  NVIDIA card through Vulkan but has never been tried on one.
- **Expert placement that learns.** Routing counts are collected while serving, experts are re-placed between requests
  and the profile is saved for the next start; the llama.cpp fork we studied uses a fixed offline layout.
- **Built to share the machine.** A VRAM governor keeps a reserve free for the desktop and resizes the expert cache in
  place; cold experts can stay in the GGUF on the SSD behind a host LRU, so packs larger than RAM (68-84 GB on 62 GB) run;
  the model file's pages are released from memory once copied to the card.
- **Specified and tested claim by claim.** Every behaviour has a requirement ID in `ai-docs/specs/` and a test (733 of
  753 requirements have one).

## State of things

- **Most tested: Qwen4-35B-A3B on HIP.** UD-Q5_K_XL is the configuration in daily use (64K context, int8 KV, a governed
  expert cache): decode about 83-86 tok/s and prefill about 2,000 tok/s at an 8K prompt with a 7 GB expert cache. It has
  a like-for-like speed harness, quality gates and most of the kernel work.
- **Well tested:** the Qwen3.8 "Swift" packs (`qwen4exp`) including the SSD tier; Qwen3-30B-A3B on the CPU and HIP engines;
  Qwen3.5/3.6 MoE on the CPU engine (checked against llama.cpp); Ternary Bonsai 27B on Vulkan and HIP.
- **Implemented, barely tested:**
  - DeepSeek: V2-Lite checked on a real file; V3 not run; V3.2's indexer on a 4-layer file; V4-Flash on five tokens;
    V4.1 up to 1,100 tokens against llama.cpp. On the GPU, V4/V4.1 are slower than the CPU engine.
  - gpt-oss: one real 20B file.
  - `qwen2moe` and `mixtral`: one small Q2_K file each.
  - Ling 3, Granite 4.0-H, Nemotron-H, LFM2.5 and Gemma 4: one real file each with a short logit check on the CPU; their
    HIP engines are fast mode only, checked on synthetic models and one short real run each.
- **Slower than plain decoding here:** MTP drafting and DSpark are exact but do not pay on this machine; both are off by
  default.
- **Not supported:** NVIDIA CUDA, Apple Metal, Intel SYCL, Windows and macOS; dense `llama`-family models; vision input.
  CPU kernels are AVX2 with a scalar fallback (no AVX-512, no ARM NEON).

## What's in it

**Engines**

- **CPU reference engine.** GGUF loading, all common quant types (AVX2 integer kernels bit-identical to the scalar
  path), the model graphs, sampling, prefix cache and session slots.
- **HIP (ROCm) engine,** `--device hip`. Layer split with the CPU taking the rest, per-expert placement with a device
  expert cache, a pinned host LRU tier for cold experts read from the GGUF on demand, the VRAM governor, and a CPU
  expert pool that computes host-resident experts beside the device.
- **wgpu engine** (WGSL), `--device gpu`, and a **native Vulkan engine** for the dense Ternary Bonsai 27B family.
  `--device auto` tries HIP, then Vulkan, then wgpu, then the CPU, and logs why it skipped each one.

**Model architectures** (how well each is tested: [State of things](#state-of-things))

| Family | GGUF arch | CPU | Device |
| --- | --- | --- | --- |
| Qwen4-35B-A3B, Qwen3.8 (Swift) | `qwen4exp` | yes | HIP, wgpu |
| Qwen3.5 / Qwen3.6 MoE | `qwen35moe` | yes | HIP, wgpu |
| Qwen3 MoE (30B-A3B, Coder) | `qwen3moe` | yes | HIP, wgpu |
| Qwen1.5/2 MoE, Mixtral | `qwen2moe`, `mixtral` | yes | HIP, wgpu |
| Qwen3 / Qwen3.5 dense, Ternary Bonsai | `qwen3`, `qwen35` | yes | HIP, wgpu, Vulkan (Bonsai) |
| DeepSeek V2/V3, GLM-4.7-Flash, V3.2 | `deepseek2`, `deepseek32` | yes | HIP |
| DeepSeek V4 / V4.1 Flash | `deepseek4`, `deepseek41` | yes | HIP offload (slower than the CPU here, so `auto` keeps them on the CPU) |
| gpt-oss | `gpt-oss` | yes | HIP |
| Gemma 4, Nemotron-H | `gemma4`, `nemotron_h_moe` | yes | HIP (fast mode) |
| Ling 3, Granite 4.0-H, LFM2.5 | `bailingmoe3`, `granitehybrid`, `lfm2moe` | yes | HIP (fast mode, whole model on the card) |

**Server and tools**

- OpenAI Chat Completions, Anthropic Messages (with `count_tokens`) and OpenAI Responses; streaming, tool calls,
  structured output (`response_format`), thinking blocks.
- Prefix cache and slot save/restore, speculative decoding (prompt lookup, MTP draft layer; both opt-in).
- MCP client (tools for chat requests) and MCP server (`strata mcp`), a small web app, JSON logs and Prometheus metrics.
- `strata doctor`, `bench`, `tune`, `monitor`, `connect` (settings for OpenCode, Claude Code, Codex and chat apps),
  `models`, `launch`, `update`.

## Build

Rust 1.98 (pinned in `rust-toolchain.toml`).

```sh
cargo build --release -p strata-cli                      # CPU engine only
cargo build --release -p strata-cli --features hip       # + HIP (needs ROCm and hipcc; without hipcc a stub is built)
cargo build --release -p strata-cli --features gpu,hip   # + wgpu
cargo build --release -p strata-cli --features vulkan    # + the Vulkan engine (Bonsai)
```

`scripts/package.sh` makes a release tarball and `scripts/install.sh [PREFIX]` installs the binary and the data assets
(default `/usr/local`).

## Run

```sh
strata doctor                                            # what this machine can run
strata serve --model /path/to/model.gguf --device auto   # OpenAI/Anthropic API on 127.0.0.1
strata serve --config strata.toml                        # or everything from a config file
strata connect                                           # client settings for this server
strata env                                               # every environment switch the program reads
```

`strata serve --help` lists the flags; every flag has a config key (`strata config`).

## Documentation

Design and evidence live in [`ai-docs/`](ai-docs/README.md): the [vision](ai-docs/vision.md), the
[architecture](ai-docs/architecture.md), the specs (`ai-docs/specs/`, one requirement ID per testable claim), the
decision records (`ai-docs/decisions/`) and the research notes with every measurement (`ai-docs/research/`).

## Development

```sh
scripts/ci.sh                 # fmt, clippy (incl. the panic policy), tests, spec coverage
cargo test -p <crate> <name>  # scoped tests; GPU tests one at a time (--test-threads=1)
```

`unsafe` is allowed only in the files listed in `ai-docs/unsafe-allowlist.txt`, each block with a `SAFETY:` comment.

## License and credits

MIT, see [LICENSE](LICENSE). rusty-strata ports kernels and data assets from upstream [Strata](https://github.com/Niko1221/Strata) (MIT,
Copyright (c) 2026 Niko1221 and the Strata contributors) and follows llama.cpp/ggml's quant formats; attributions are in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
