# rusty-strata

A pure-Rust reimplementation of [Strata](https://github.com/Niko1221/Strata), a local LLM engine for running large
mixture-of-experts (MoE) models on a consumer GPU: hot experts stay in VRAM, the rest live in host memory (or on the SSD)
and are computed on the CPU in place. One binary, `strata`, holds the engine, an OpenAI- and Anthropic-compatible server and
the CLI.

This is a personal research project. Everything here was built and measured on one machine (an AMD RX 9070 XT with 16 GB,
gfx1201 on ROCm 7, a 16-core Ryzen and 62 GB of RAM). Numbers below are single-machine measurements, not benchmarks, and
the docs mark what is verified, what is synthetic-only and what is open.

## What works

**Engines**

- **CPU reference engine.** The oracle every other path is checked against: GGUF loading, all common quant types (with
  AVX2 integer kernels bit-identical to the scalar path), the model graphs, sampling, prefix cache and session slots.
  Real model files are checked against llama.cpp.
- **HIP (ROCm) engine,** `--device hip`. Layer split with the CPU taking the rest, per-expert placement with a device
  expert cache, a pinned host LRU tier for cold experts read from the GGUF on demand, a VRAM governor that keeps a reserve
  free for the desktop, and a CPU expert pool that computes host-resident experts beside the device. Kernel changes are
  held bit-identical to the CPU engine.
- **wgpu engine** (WGSL), `--device gpu`, and a **native Vulkan engine** for the dense Ternary Bonsai 27B family.
  `--device auto` tries HIP, then Vulkan, then wgpu, then the CPU, and logs why it skipped each one.

**Model architectures**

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
| Gemma 4, Nemotron-H | `gemma4`, `nemotron_h_moe` | yes | HIP |
| Ling 3, Granite 4.0-H, LFM2.5 | `bailingmoe3`, `granitehybrid`, `lfm2moe` | yes | HIP (whole model on the card) |

Dense `llama`-family models and vision input are not supported. Which files each row was checked on, and how, is in
[ai-docs/README.md](ai-docs/README.md).

**Server and tools**

- OpenAI Chat Completions, Anthropic Messages (with `count_tokens`) and OpenAI Responses; streaming, tool calls,
  structured output (`response_format`), thinking blocks.
- Prefix cache and slot save/restore, speculative decoding (prompt lookup, MTP draft layer; both opt-in).
- MCP client (tools for chat requests) and MCP server (`strata mcp`), a small web app, JSON logs and Prometheus metrics.
- `strata doctor`, `bench`, `tune`, `monitor`, `connect` (settings for OpenCode, Claude Code, Codex and chat apps),
  `models`, `launch`, `update`.

**One measured example.** Qwen4-35B-A3B UD-Q5_K_XL (40 GB) on the 16 GB card with a 7 GB expert cache and int8 KV, 8K
prompt: decode about 83-86 tok/s, prefill about 2,000 tok/s, about 17 GB of host memory in use.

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

MIT. rusty-strata ports kernels and data assets from upstream [Strata](https://github.com/Niko1221/Strata) (MIT,
Copyright (c) 2026 Niko1221 and the Strata contributors) and follows llama.cpp/ggml's quant formats; attributions are in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
