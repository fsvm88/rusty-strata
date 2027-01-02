# rusty-strata

A Rust reimplementation of [Strata](https://github.com/Niko1221/Strata), a local LLM engine for running large
mixture-of-experts (MoE) models on a consumer GPU. An MoE model only uses a few of its "experts" for each token, so the
experts used most often are kept in video memory and the rest stay in system memory (or on the SSD), where the CPU works
on them. A single program, `strata`, contains the engine, a server compatible with the OpenAI and Anthropic APIs, and the
command-line tools.

This is a personal research project. It was built and measured on one Linux machine: an AMD RX 9070 XT graphics card
(16 GB), a 16-core Ryzen CPU and 62 GB of RAM. The numbers below were measured on that machine; they are not
benchmarks.

## How it differs from the engines it learned from

We studied upstream Strata, llama.cpp, a llama.cpp fork tuned for Qwen4 on a 12 GB card
([notes](ai-docs/research/betelgeuse.md)), and another Rust port of Strata that served as a speed reference.

- **One Rust program.** Upstream Strata is a C++/CUDA engine driven by a Python server; llama.cpp and its forks are
  C/C++. Here the engine, the server and the tools are Rust. GPU kernels are Rust (rust-gpu) and GLSL, all compiled to
  SPIR-V and loaded through the native Vulkan backend. Rust is the default for a kernel (ADR 0061); much of the set,
  including the integer-dot-product and cooperative-matrix kernels, is GLSL.
- **A reference engine to check against.** A plain, slow CPU engine defines the correct output, and it is itself
  compared with llama.cpp on real model files (for one model, bit for bit). The Vulkan paths are checked against it,
  bit-identical where the format admits it and within a measured tolerance otherwise. A change made for speed must give
  exactly the same output as the code it replaces.
- **Native Vulkan, no NVIDIA.** The GPU backend is the native Vulkan engine on the RX 9070 XT (RADV). There is no CUDA
  (upstream Strata has CUDA, HIP, SYCL and Metal), no ROCm/HIP and no wgpu backend (ADR 0061).
- **Expert placement that learns.** For `qwen4exp` the engine counts which experts requests use, can move the busiest
  ones onto the GPU while it runs (`device.expert_adapt_every`) and can save the counts for the next start
  (`device.expert_profile_save`). The llama.cpp fork we studied uses a fixed layout computed offline.
- **Built to share the machine.** The engine keeps a set amount of video memory free for the desktop and shrinks or
  grows the experts it holds there to match (`qwen4exp`, `nemochonk` and the other mixture-of-experts engines), so
  such a model can be larger than the card. Rarely used `qwen4exp` experts can stay in the model file
  on the SSD behind a host RAM cache, so a model larger than the RAM can run. No allocation may leave less than
  768 MiB of video memory free (ADR 0066, 0067): expert pools give way, and a model that cannot is refused at load. The folded Bonsai engine also drops
  the tensors it uploads to the GPU from the process's resident memory; the other Vulkan engines do not.
- **Specified claim by claim.** Each behaviour has a numbered requirement in `ai-docs/specs/`; 732 of the 745
  requirements have a test (`cargo run -q -p xtask -- spec-coverage`).

## State of things

| Model | How well it is tested |
| --- | --- |
| **Qwen4-35B-A3B** on Vulkan | **The most tested.** It is the model in daily use (the UD-Q5_K_XL quantisation, 64K context). Paired real-prompt harness: decode 63-90 tokens/s and TTFT 4.74-4.92 s; a 64K direct f32 prefill ran at 411.7 tokens/s (figures older than the 768 MiB floor of ADR 0067). Its CPU-order kernels make production decode independent of expert placement and bit-identical across placements; it has its own speed harness and quality checks. |
| Ternary Bonsai 27B (dense `qwen35`) | Runs on Vulkan: server chat 84-86 tokens/s on the Q2_0 file, 91-92 on PTQ1_0. |
| Qwen3.8 "Swift" (`qwen4exp`) | Measured on an earlier build and backend; the model file is no longer on this machine. |
| Mistral 5 Nano (NemoChonk) | Well tested with one file (UD-Q4_K_XL): checked against llama.cpp on the CPU engine, and Vulkan gives the same replies as the CPU. About 29 tokens/s decode; the 2,624-token prompt runs at 99 tokens/s. **Long prompts are slow** (about 79 tokens/s at 65K). |
| Qwen3.5 / Qwen3.6 MoE, Qwen3 and Qwen3.5 dense | Checked against llama.cpp on the CPU engine; Vulkan checked on synthetic models and on a short real-file prompt (Qwen3.6-35B-A3B, Qwen3-4B). |
| DeepSeek V2 to V4.1 | **Implemented, barely tested.** V2-Lite checked on a real file, on the CPU and Vulkan; V3 never run; V3.2 partly, on a 4-layer file (CPU), Vulkan synthetic-only; V4-Flash on five tokens; V4.1 up to 1,100 tokens against llama.cpp. V4 and V4.1 have a host-stateful Vulkan matvec offload, synthetic-only. |
| gpt-oss, Qwen1.5/2 MoE | Barely tested: one real file each (gpt-oss 20B; a small Qwen1.5-MoE), on the CPU and a short Vulkan run. |
| Qwen3 MoE, Mixtral | Checked on the CPU against llama.cpp; on Vulkan synthetic models and short real-file replies. |
| Ling 3, Granite 4.0-H, LFM2.5 | Barely tested: one real file each, a short check on the CPU and on Vulkan. |
| Nemotron-H, Gemma 4 | Barely tested: one real file each; on Vulkan a short reply, slower there than on the CPU. |

- **Speculative decoding** (drafting several tokens ahead with MTP) works and gives the same text, but it is
  slower than plain decoding on this machine, so it is off unless a draft file or `--lookup-draft` is given.
- **Not supported:** NVIDIA (CUDA), Apple (Metal), Intel (SYCL), Windows and macOS; dense Llama-family models; image
  input. The CPU kernels use AVX2, with a slower plain fallback (no AVX-512, no ARM).

## What's in it

**Engines**

- **CPU engine.** Reads GGUF model files and all common quantisation types, and runs every supported model. It is the
  reference the others are checked against.
- **Vulkan engine** (`--device vulkan`), the only GPU backend (ADR 0047, ADR 0061). It runs every supported family:
  whole-model engines for the dense and MoE architectures, the Qwen4 expert slot pool with host RAM cache and VRAM
  governor, and the `nemochonk` matvec offload with an expert store under the CPU engine. `--device auto` tries Vulkan,
  then the CPU engine, and logs why it skipped Vulkan; for `nemochonk` it tries Vulkan again at every load.

**Model architectures** (how well each is tested: [State of things](#state-of-things))

| Family | GGUF architecture | CPU | GPU |
| --- | --- | --- | --- |
| Qwen4-35B-A3B, Qwen3.8 (Swift) | `qwen4exp` | yes | Vulkan |
| Qwen3.5 / Qwen3.6 MoE | `qwen35moe` | yes | Vulkan |
| Qwen3 MoE (30B-A3B, Coder) | `qwen3moe` | yes | Vulkan |
| Qwen1.5/2 MoE, Mixtral | `qwen2moe`, `llama` with experts | yes | Vulkan |
| Qwen3 / Qwen3.5 dense, Ternary Bonsai | `qwen3`, `qwen35` | yes | Vulkan |
| DeepSeek V2/V3, GLM-4.7-Flash, DeepSeek V3.2 | `deepseek2`, `deepseek32` | yes | Vulkan |
| DeepSeek V4 / V4.1 Flash | `deepseek4`, `deepseek41` | yes | Vulkan (host-stateful matvec offload) |
| gpt-oss | `gpt-oss` | yes | Vulkan |
| Gemma 4, Nemotron-H | `gemma4`, `nemotron_h_moe` | yes | Vulkan |
| Ling 3, Granite 4.0-H, LFM2.5 | `bailingmoe3`, `granitehybrid`, `lfm2moe` | yes | Vulkan |
| Mistral 5 Nano | `nemochonk` | yes | Vulkan: the matrices, and as many experts as the free card memory allows (`device.expert_cache_mib` limits them, 0 is none) |

**Server and tools**

- The OpenAI Chat Completions, Anthropic Messages (with `count_tokens`) and OpenAI Responses APIs, with streaming,
  tool calls, structured output (`response_format`) and thinking blocks.
- Prompt caching and saved sessions; speculative decoding (prompt lookup and MTP).
- MCP in both directions: tools for chat requests, and `strata mcp` to offer Strata to an assistant. A small web app,
  JSON logs and Prometheus metrics.
- Commands: `serve`, `launch` (background server), `doctor` (what this machine can run), `bench`, `tune`, `monitor`,
  `connect` (settings for OpenCode, Claude Code, Codex and chat apps), `models`, `config import`, `env`, `update`,
  `mcp`; developer commands `generate`, `assets`, `kld` and `actstat`.

## Build

Linux. Rust 1.98.1 (pinned in `rust-toolchain.toml`).

```sh
cargo build --release -p strata-cli                      # CPU engine only
cargo build --release -p strata-cli --features vulkan    # CPU + Vulkan (every architecture)
```

The Vulkan build needs `glslc` (on `PATH` or in `GLSLC`); without it the build succeeds but the GLSL kernels are
missing. The Rust kernels are built by `cargo-gpu-install`, which installs rust-gpu's pinned nightly in
`~/.cache/rust-gpu` on first use. `scripts/package.sh` builds the release with `--features vulkan` and makes a tarball,
and `scripts/install.sh [PREFIX]` installs it (default `/usr/local`).

## Run

```sh
strata doctor                                            # what this machine can run
strata serve --model /path/to/model.gguf --device auto   # the API on http://127.0.0.1:8080
strata serve --config strata.toml                        # or every setting from a config file
strata connect                                           # settings for client apps
strata env                                               # every environment variable the program reads
```

`strata serve --help` lists the options, with the config-file key of many of them; `--set KEY=VALUE` overrides a key
for one run, and `strata config import` converts an upstream run config to TOML.

## Documentation

The design and the evidence are in [`ai-docs/`](ai-docs/README.md): the [vision](ai-docs/vision.md), the
[architecture](ai-docs/architecture.md), the specs (`ai-docs/specs/`), the decision records (`ai-docs/decisions/`) and
the research notes with the measurements (`ai-docs/research/`).

## Development

```sh
scripts/ci.sh                 # formatting, lints, all tests, spec coverage
cargo test -p <crate> <name>  # a subset; run GPU tests one at a time (--test-threads=1)
```

`unsafe` code is allowed only in the files listed in `ai-docs/unsafe-allowlist.txt`, and each block explains why it is
safe in a `SAFETY:` comment.

## License and credits

MIT, see [LICENSE](LICENSE). rusty-strata reuses the web app and data files from upstream
[Strata](https://github.com/Niko1221/Strata) (MIT, Copyright (c) 2026 Niko1221 and the Strata contributors) and code and
formats from [ggml/llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT, Copyright (c) 2023-2026 The ggml authors).
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) lists every item and its license.
