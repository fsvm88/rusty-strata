# 0005: Test oracles, fixtures and provenance

Status: accepted.

**Context:** the engine's numbers need an independent reference; two implementations written from the same spec can share
a misreading.

**Decision:**
1. The primary model oracle is the llama.cpp fork vendored in the upstream checkout
   (`/var/lib/strata/strata/third_party/llama.cpp`, MIT), built CPU-only from a copy in a scratch directory. The
   harnesses are `tools/oracle/`, the recorded outputs `testdata/oracle/`. `deepseek41` uses a llama.cpp master build
   instead (0024, addendum).
2. Upstream's Python code (tokenizer, `serve/*.py` and their tests, fixtures) is the behaviour reference. `strata.service`
   on testbox runs this repo's binary, so it is not an upstream oracle.
3. Ops with an easy independent formula are checked against hand-checkable constructions.
4. Fixtures carry their provenance (generator, oracle commit or tree digest, input SHA-256, as a `#` header in small text
   fixtures or a sidecar). No model weights are committed. Tests that need real files are `#[ignore]` and take paths from
   environment variables.
5. Upstream's MIT notices are kept in `THIRD_PARTY_NOTICES.md`; upstream Python/C++ sources are not copied into the repo. (Ported and transcribed pieces are listed there.)
6. When two oracles disagree, record the disagreement as a spec finding; do not trust one implementation.

One llama.cpp behaviour found this way: for text, imrope pairs on the fourth track rotate by position 0 (S04-R021); the
engine reads `rope.dimension_sections` and does the same.

**Alternatives:** upstream Strata as the only oracle (needs its GPU service, cannot dump internals); self-written numpy
only (puts our misunderstanding in both code and test).

**Invalidated if** the reference cannot build or run an architecture within this machine's memory (then that
architecture's model-level oracle falls back to layer-level vectors of shared ops).
