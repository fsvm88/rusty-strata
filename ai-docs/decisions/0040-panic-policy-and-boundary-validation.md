# ADR 0040: panic policy and boundary validation

Status: accepted.

## Context
The user asked for hardening: no panicking shortcuts, and validation of everything that comes from outside.

## Decision
1. **No panicking shortcuts in production code.** `unwrap_used`, `expect_used`, `panic`, `unreachable`, `todo` and
   `unimplemented` are `warn` in the workspace lint table and denied on lib and bin targets (with the `vulkan` features) by
   the `clippy-panic-policy` step of `scripts/ci.sh`. Tests and build scripts may use them.
2. **A remaining `expect`/`unreachable!` states a local invariant** in `#[allow(clippy::..., reason = "...")]`, scoped to
   the statement or function; file-level allows only where one invariant covers a module. Anything derived from file
   contents, a request, an environment variable or the OS is an error, not a panic.
3. **Poisoned locks are recovered** (`engine::lock_recover`), so one panicking request does not fail every later one.
4. **Kernels are validated once at load, not at every index.** The GGUF loader checks counts, offsets, sizes and alignment
   up front (S01-R025, `tests/hostile.rs`) and the kernels index by construction.
5. **Unsafe** is limited to `ai-docs/unsafe-allowlist.txt`; there is no `env::set_var`.

## Alternatives
Deny `indexing_slicing`/`arithmetic_side_effects` workspace-wide (thousands of sites, slower kernels, risk to
bit-identity); `panic = abort` (loses per-request containment); no allows at all.

## Consequences and invalidation
A kernel index that a hostile GGUF reaches without a load check invalidates point 4 (fix the check and add a hostile
case). The parsers are fuzzed by the targets in `fuzz/` (local, not in CI). The `expect`s under file-level allows were
reviewed by reading, not proven. HTTP body limits are explicit (`DefaultBodyLimit` in `strata-server/src/router.rs`).
