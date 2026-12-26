# rusty-strata

A Rust reimplementation of [Strata](https://github.com/Niko1221/Strata), a local LLM engine for running large
mixture-of-experts (MoE) models on a consumer GPU. An MoE model only uses a few of its "experts" for each token, so the
experts used most often are kept in video memory and the rest stay in system memory (or on the SSD), where the CPU works
on them. A single program, `strata`, contains the engine, a server compatible with the OpenAI and Anthropic APIs, and the
command-line tools.

This is a personal research project. It was built and measured on one Linux machine: an AMD RX 9070 XT graphics card
(16 GB, ROCm 7), a 16-core Ryzen CPU and 62 GB of RAM. The numbers below were measured on that machine; they are not
benchmarks.

## How it differs from the engines it learned from

We studied upstream Strata, llama.cpp, a llama.cpp fork tuned for Qwen4 on a 12 GB card
([notes](ai-docs/research/betelgeuse.md)), and another Rust port of Strata that served as a speed reference.

- **One Rust program.** Upstream Strata is a C++/CUDA engine driven by a Python server; llama.cpp and its forks are
  C/C++. Here the engine, the server and the tools are Rust. Only the GPU kernels are in other languages: HIP C++ (the
  quantised matrix kernels started as copies of upstream Strata's), WGSL and GLSL.
- **A reference engine to check against.** A plain, slow CPU engine defines the correct output, and it is itself
  compared with llama.cpp on real model files (for one model, bit for bit). The GPU engines have an exact mode
  (`STRATA_HIP_EXACT=1`) that reproduces it bit for bit; the default fast mode stays within a measured tolerance. A
  change made for speed must give exactly the same output as the code it replaces.
- **AMD first, no NVIDIA.** The main GPU path is HIP/ROCm on AMD's RDNA4 cards, with Vulkan and wgpu as alternatives.
  There is no CUDA (upstream Strata has CUDA, HIP, SYCL and Metal). The wgpu engine might run on an NVIDIA card through
  Vulkan, but nobody has tried.
- **Expert placement that learns.** The server counts which experts each request uses, moves the busiest ones onto the
  GPU between requests, and saves the counts for the next start. The llama.cpp fork we studied uses a fixed layout
  computed offline.
- **Built to share the machine.** The engine keeps a set amount of video memory free for the desktop and shrinks or
  grows its expert cache to match. Rarely used experts can stay in the model file on the SSD, so models larger than the
  RAM run (68-84 GB files on 62 GB). Once the model is on the GPU, its file is released from memory.
- **Specified claim by claim.** Each behaviour has a numbered requirement in `ai-docs/specs/`; 769 of the 790
  requirements have a test.

## State of things

| Model | How well it is tested |
| --- | --- |
| **Qwen4-35B-A3B** on the AMD GPU | **The most tested.** It is the model in daily use (the UD-Q5_K_XL quantisation, 64K context). Decode about 83-86 tokens/s and prompt processing about 2,000 tokens/s with an 8K-token prompt and 7 GB of the card for experts. It has its own speed harness and quality checks, and most of the kernel work went into it. |
| Qwen3.8 "Swift", Qwen3-30B-A3B, Ternary Bonsai 27B | Well tested: Swift including running from the SSD; Qwen3-30B on the CPU and the GPU; Bonsai on Vulkan and HIP. |
| Mistral 5 Nano (NemoChonk) | Well tested with one file (UD-Q4_K_XL): checked against llama.cpp on the CPU engine, and HIP and Vulkan give the same replies as the CPU. Decode about 26 tokens/s after a 7K-token prompt and 19 after 65K. **Long prompts are slow**, 113 down to 79 tokens/s: a 65K-token prompt takes about 14 minutes. Moving that work to the GPU is next. |
| Qwen3.5 / Qwen3.6 MoE | Checked against llama.cpp on the CPU engine; not run on the GPU with a real file. |
| DeepSeek V2 to V4.1 | **Implemented, barely tested.** V2-Lite checked on a real file; V3 never run; V3.2 partly, on a 4-layer file; V4-Flash on five tokens; V4.1 up to 1,100 tokens against llama.cpp. On the GPU, V4 and V4.1 are slower than on the CPU. |
| gpt-oss, Qwen1.5/2 MoE, Mixtral | Barely tested: one real file each (gpt-oss 20B; small 2-bit Qwen and Mixtral files). |
| Ling 3, Granite 4.0-H, Nemotron-H, LFM2.5, Gemma 4 | Barely tested: one real file each, with a short check on the CPU. Their GPU engines exist only in fast mode, tested on small synthetic models and one short real run each. |

- **Speculative decoding** (drafting several tokens ahead with MTP or DSpark) works and gives the same text, but it is
  slower than plain decoding on this machine, so it is off by default.
- **Not supported:** NVIDIA (CUDA), Apple (Metal), Intel (SYCL), Windows and macOS; dense Llama-family models; image
  input. The CPU kernels use AVX2, with a slower plain fallback (no AVX-512, no ARM).

## What's in it

**Engines**

- **CPU engine.** Reads GGUF model files and all common quantisation types, and runs every supported model. It is the
  reference the others are checked against.
- **HIP engine** (`--device hip`, AMD/ROCm). Puts as many layers as fit on the GPU and leaves the rest to the CPU. It
  places experts one by one, keeps a GPU expert cache and a memory cache of experts read from the model file on demand,
  keeps the reserved video memory free, and lets the CPU compute the experts that are not on the GPU at the same time.
- **wgpu engine** (`--device gpu`) and a **Vulkan engine** (`--device vulkan`: Ternary Bonsai 27B, and the matrices of
  `nemochonk` under the CPU engine). `--device auto` tries HIP, Vulkan, wgpu and the CPU in that order, for `nemochonk`
  HIP, Vulkan and the CPU, and logs why it skipped each one.

**Model architectures** (how well each is tested: [State of things](#state-of-things))

| Family | GGUF architecture | CPU | GPU |
| --- | --- | --- | --- |
| Qwen4-35B-A3B, Qwen3.8 (Swift) | `qwen4exp` | yes | HIP, wgpu |
| Qwen3.5 / Qwen3.6 MoE | `qwen35moe` | yes | HIP, wgpu |
| Qwen3 MoE (30B-A3B, Coder) | `qwen3moe` | yes | HIP, wgpu |
| Qwen1.5/2 MoE, Mixtral | `qwen2moe`, `mixtral` | yes | HIP, wgpu |
| Qwen3 / Qwen3.5 dense, Ternary Bonsai | `qwen3`, `qwen35` | yes | HIP, wgpu, Vulkan (Bonsai) |
| DeepSeek V2/V3, GLM-4.7-Flash, DeepSeek V3.2 | `deepseek2`, `deepseek32` | yes | HIP |
| DeepSeek V4 / V4.1 Flash | `deepseek4`, `deepseek41` | yes | HIP, slower than the CPU (1) |
| gpt-oss | `gpt-oss` | yes | HIP |
| Gemma 4, Nemotron-H | `gemma4`, `nemotron_h_moe` | yes | HIP, fast mode only |
| Ling 3, Granite 4.0-H, LFM2.5 | `bailingmoe3`, `granitehybrid`, `lfm2moe` | yes | HIP, fast mode only, whole model on the card |
| Mistral 5 Nano | `nemochonk` | yes | HIP, Vulkan: the matrices, and as many experts as the free card memory allows (`device.expert_cache_mib` limits them, 0 is none) |

(1) `--device auto` therefore keeps these models on the CPU.

**Server and tools**

- The OpenAI Chat Completions, Anthropic Messages (with `count_tokens`) and OpenAI Responses APIs, with streaming,
  tool calls, structured output (`response_format`) and thinking blocks.
- Prompt caching and saved sessions; speculative decoding (prompt lookup and MTP, both off by default).
- MCP in both directions: tools for chat requests, and `strata mcp` to offer Strata to an assistant. A small web app,
  JSON logs and Prometheus metrics.
- Commands: `doctor` (what this machine can run), `bench`, `tune`, `monitor`, `connect` (settings for OpenCode, Claude
  Code, Codex and chat apps), `models`, `launch`, `update`.

## Build

Rust 1.98 (pinned in `rust-toolchain.toml`).

```sh
cargo build --release -p strata-cli                      # CPU engine only
cargo build --release -p strata-cli --features hip       # CPU + HIP (needs ROCm and hipcc)
cargo build --release -p strata-cli --features gpu,hip   # CPU + HIP + wgpu
cargo build --release -p strata-cli --features vulkan    # CPU + Vulkan (Bonsai, Mistral 5 Nano)
```

Without `hipcc`, the `hip` feature builds a linkable stub of the whole HIP ABI and `--device hip` refuses with `NotBuiltHip`.
`cargo test -p xtask --test hip_abi` checks the stub's names and parameter lists without hardware. `scripts/package.sh` makes
a release tarball, and `scripts/install.sh [PREFIX]` installs it (default `/usr/local`).

## Run

```sh
strata doctor                                            # what this machine can run
strata serve --model /path/to/model.gguf --device auto   # the API on http://127.0.0.1:8080
strata serve --config strata.toml                        # or every setting from a config file
strata connect                                           # settings for client apps
strata env                                               # every environment variable the program reads
```

`strata serve --help` lists the options; each one also has a config-file key (`strata config`).

## Documentation

The design and the evidence are in [`ai-docs/`](ai-docs/README.md): the [vision](ai-docs/vision.md), the
[architecture](ai-docs/architecture.md), the specs (`ai-docs/specs/`), the decision records (`ai-docs/decisions/`) and
the research notes with every measurement (`ai-docs/research/`).

## Development

```sh
scripts/ci.sh                 # formatting, lints, all tests, spec coverage
cargo test -p <crate> <name>  # a subset; run GPU tests one at a time (--test-threads=1)
```

`unsafe` code is allowed only in the files listed in `ai-docs/unsafe-allowlist.txt`, and each block explains why it is
safe in a `SAFETY:` comment.

## License and credits

MIT, see [LICENSE](LICENSE). rusty-strata reuses kernels, the web app and data files from upstream
[Strata](https://github.com/Niko1221/Strata) (MIT, Copyright (c) 2026 Niko1221 and the Strata contributors) and code and
formats from [ggml/llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT, Copyright (c) 2023-2026 The ggml authors).
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) lists every item and its license.
