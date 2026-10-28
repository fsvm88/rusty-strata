# Roadmap (plan, nothing started)

Each phase ends with a measurable exit criterion; no phase is "done" without it.

0. **Conformance oracle.** Rust workspace skeleton + `strata-conformance`. Capture from running upstream (`localhost:8080`):
   fixed-seed greedy token sequences, top-k logprobs, API response shapes. Reuse upstream `serve/test_*.py` and
   `chat_golden.json` as spec. Exit: recorded corpus + replay tool, committed with provenance.
1. **GGUF + tokenizer + chat template.** Exit: tokenize/detokenize and render chat template byte-identical to the corpus; read the Swift IQ2_XS pack's metadata/tensors.
2. **Server.** axum implementation of OpenAI chat/completions, Anthropic messages, Responses, SSE, tools, structured output, slots, Prometheus, driving upstream's engine as a subprocess (protocol to be reverse-engineered first). Exit: upstream's server tests ported and passing against it.
3. **CPU reference engine** for Qwen3.x MoE (attention, DeltaNet, router, experts, IQ2_XS/Q2_0 dequant). Exit: top-1 token parity with oracle on the corpus (tiny model first, then real pack, slowly).
4. **HIP backend** (kernel-language spike -> ADR). Exit: parity + measured tok/s on RX 9070 XT vs upstream, reported honestly.
5. **Offload machinery:** expert cache, pinned RAM experts, CPU/GPU co-compute, MTP + prompt-lookup speculation, conversation cache, long-context prefill.
6. **CLI/TUI** (`launch/status/stop/connect/monitor`).
7. **Desktop app** (optional; upstream's host is Node, Tauri shell is already Rust).

Open questions for the user: which model/pack is the first parity target (suggest Swift 1.5 IQ2_XS, already on disk); whether Phase 2 may depend on the upstream engine binary; DeepSeek V4.1 in scope or not.
