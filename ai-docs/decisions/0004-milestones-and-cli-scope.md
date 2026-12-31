# 0004: Model order and CLI scope

Status: accepted. The milestones are done.

**Context:** the first target model (`qwen4exp`, 64 GB) was too large for fast iteration and its graph has several novel
parts. The smaller sibling `qwen35moe` shares the tokenizer, DeltaNet, IMRoPE and shared expert.

**Decision:** build synthetic tiny models and shared blocks first, then `qwen35moe` end to end against the llama.cpp
oracle, then `qwen4exp`, then device performance and more architectures. The server is built against a mock engine from
the start. The CLI starts with `launch/connect/models/doctor`; `bench`, `tune`, `update` and `monitor` came later
(S14). Upstream's DeepSeek-, Windows- and Mac-specific CLI parts are not ported.

**Alternatives:** `qwen4exp` first (long feedback loop, three unknown mechanisms at once); porting the upstream CLI
wholesale (large, tied to engine internals we do not replicate).

**Invalidated if** the user needs a feature of the upstream CLI that was left out.
