# ADR 0040: panic policy and boundary validation

Status: accepted (user request: "harden things the best we can ... remove as much unsafe rust as possible (expects, unwraps, etc), and do input validation for everything").

## Decision
1. **No panicking shortcuts in production code.** `unwrap_used`, `expect_used`, `panic`, `unreachable`, `todo`, `unimplemented` are `warn` in the workspace lint table and **denied** on lib and bin targets (all features) by the `clippy-panic-policy` step of `scripts/ci.sh`. Tests, test helpers and build scripts may use them (`clippy.toml` plus `-A` on the all-targets steps).
2. **A remaining `expect`/`unreachable!` must be a local invariant, and say so.** It carries `#[allow(clippy::..., reason = "...")]` naming the invariant, scoped to the statement or function. File-level allows are used only where one invariant covers a whole module: "layer kind and state kind are built together" (engine layer/state enums, `unreachable`) and "plans and per-layer state are created before these paths run" (device engines, `expect`). Anything derived from file contents, a request, an environment variable or the OS is an error, not a panic.
3. **Poisoned locks are recovered** (`engine::lock_recover`, `PoisonError::into_inner`): one panicking request must not make every later request panic.
4. **Kernels are validated once at load, not at every index.** About 2,200 indexing/slicing and 4,000 arithmetic sites in the dot-product, dequantisation and model-forward code are not rewritten with `.get()`/checked math: the GGUF loader checks counts, offsets, sizes and alignment up front (S01-R025, `tests/hostile.rs`), and the kernels then index by construction. Checked math there would cost speed and risk the bit-identical guarantees for little safety gain.
5. **Unsafe** stays limited to the audited allowlist (`ai-docs/unsafe-allowlist.txt`); no `env::set_var` exists. Nothing was added.

## Alternatives considered
Deny `indexing_slicing`/`arithmetic_side_effects` workspace-wide (thousands of sites, slower kernels); panic = abort (loses the per-request panic containment the server relies on); no allows at all (would force `Result` through hot loops).

## What would invalidate it
A kernel index that a hostile GGUF can reach without the load-time checks (fix the check, add a `hostile.rs` case); a fuzzer finding in the parser (cargo-fuzz was **not** added: new component, needs a user decision).

## Not done / not measured
The 63 inner `expect`s kept under file-level allows were reviewed by reading the call sites, not proven. HTTP body limit is axum's implicit default (S12h-R009).
