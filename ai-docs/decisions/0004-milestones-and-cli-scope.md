# 0004: Milestone order, first real model, CLI scope

Status: accepted (autonomous decision under the `/goal`; revisit on user objection).

**Context.** The target model (Swift 1.5 IQ2_XS, `qwen4exp`, 64 GB) is too large for fast iteration and its graph has three novel parts. A smaller sibling architecture, `qwen35moe`, is on disk (`Qwen3.6-35B-A3B-UD-IQ2_M.gguf`, 11.5 GB, same tokenizer/DeltaNet/IMRoPE/shared-expert, plain RMS norms). The upstream CLI is ~1 MB of Python, mostly tuning/updating/benchmark machinery tied to upstream's CUDA/HIP knobs and release feed.

**Decision.**
1. Milestones: **M0** synthetic tiny models + all shared blocks (CPU reference, N0/N1 tests, no real weights); **M1** `qwen35moe` real model end-to-end on CPU (parity vs llama.cpp-fork oracle, then server+mock→real engine, `launch` minimal); **M2** `qwen4exp` (HC, QSA, PLE, MTP) on CPU, then the Swift pack; **M3** HIP backend + expert cache + spec decoding + prefill/caches (performance); **M4** more MoE architectures (S17) and CLI niceties (monitor TUI, presets polish).
2. Server (S12) is built against a mock engine from day one and gets the real engine at M1.
3. CLI scope per S14: `launch/connect/models/doctor` first; no tuning/benchmark/update-feed/DeepSeek/Windows/Mac-specific parts; interactive screens later.
4. Web UI and desktop app: out of scope (UI deferred, app dropped).

**Alternatives considered.** Going straight to qwen4exp (long feedback loop, three unknown mechanisms at once); porting the CLI wholesale (large, low-value, tied to engine internals we do not replicate).

**What would invalidate it.** User wants qwen4exp speed first (then reorder M1/M2 but keep the synthetic M0); `qwen35moe` oracle parity proves unachievable (then M1 becomes black-box differential testing); the user needs tuning/update features.
