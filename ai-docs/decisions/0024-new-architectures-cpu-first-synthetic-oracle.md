# 0024: New architectures (gpt-oss, DeepSeek) arrive CPU-first, proven on synthetic files against llama.cpp

Status: accepted. Opened by the maintainer's go-ahead for deepseek2/3/4 and gpt-oss after S17-R004's "blocked" note
(S17 pass 6: no MLA or sink attention, no spec delta, no oracle vectors, no fixture, no tokenizer `pre`).

**Decision.** Each new architecture is built in this order, one commit per step: (1) any new tensor type or primitive it needs, tested
against ggml fixtures; (2) the CPU model module with its own spec file (S17e, ...), unit tests, and mutation checks; (3) a committed
synthetic-file oracle against the same libllama build as the other architectures (`tools/oracle`, same harness), within 1e-4 absolute on
every logit; (4) the registry entry and the server's CPU engine, with the device engines refusing the architecture by name; (5) the tokenizer
`pre` and chat template, tested against llama.cpp over a synthetic vocabulary. The device backends (wgpu, HIP) are not extended: a new
architecture has no device path until a later decision says otherwise, and every device entry point refuses it with a sentence that names it.

**Why.** The earlier architectures were proven this way (ADR 0005, 0008); it needs no model file, runs in CI, and pins each rule (window,
sink, activation, routing) with a mutation check. The machine has no gpt-oss or DeepSeek file, and the largest of them do not fit this machine
at any quantisation worth running, so real-file evidence would come later and from small variants (gpt-oss-20b, DeepSeek-V2-Lite) at most.
Doing the CPU engine first keeps the numerics reference small; device kernels for MXFP4, sinks and MLA are a separate, measurable project.

**Alternatives.** Port the device kernels together with the CPU model (rejected: no reference to check them against yet, and ADR 0019's
experience is that device paths need real files to be trusted); wait for a model file (rejected: nothing to verify against in the meantime, and
the synthetic oracle catches the same class of errors).

**Honest limits.** A synthetic 4-layer model proves the rules, not the real file's shapes, quantisation mixes, tokenizer or template. Each spec
lists what no real file has shown. Speed is unmeasured: the first gpt-oss module has no batched prefill.

**Invalidated if** a model file arrives that disagrees with llama.cpp on the real shapes (then the file wins), or if a device path is
wanted for one of these architectures (then a new ADR scopes the kernels).

**Addendum (evening): what followed.** The order above was followed for gpt-oss (S17e), DeepSeek V2/V3 (S17f), V3.2 (S17g) and
V4 (S17h), each with a committed llama.cpp oracle and mutation checks; the V4 oracle needed a long-sequence harness (`oracle_rows.c`, 300 tokens)
because its compressed blocks close only after 4 or 128 positions. Two things the oracle taught that the specs record: the indexer's top-k
ties follow libstdc++'s `std::partial_sort` (a ReLU makes exact-zero ties common; "lowest index first" fails the oracle), and llama.cpp's
Hadamard rotations around the sparse attention are mathematically inert, so they are not applied. The tokenizer and template step was done
for the `gpt-4o` and `deepseek-llm|coder|v3` pre-tokenizers (checked against libllama's own splitter over every code point) and for the
gpt-oss and DeepSeek chat templates (against the Python reference). Still true: no real file of any of these architectures has been run here;
speed is unmeasured (no batched prefill; heads run as rayon tasks); device paths refuse by name; session files exist for all of them (S17f-R012, S17h-R012).
