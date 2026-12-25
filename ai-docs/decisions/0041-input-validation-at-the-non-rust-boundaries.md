# ADR 0041: input validation at the non-Rust boundaries

Status: accepted (user request: "go through all HIP/WGSL/non-rust code, and make sure that any
user-supplied input is validated properly, in each function ... if a weight file is corrupt, the model should never be
able to reach 'run it on HIP' moment ... uniquely identifying exit code or at least warning/error text").

## Context
ADR 0040 fixed the policy inside Rust: no panicking shortcuts and no hostile index is reached in the kernels because the
GGUF loader checks counts, offsets, sizes and alignment first. Three boundaries were outside that audit: the C ABI of
`strata-hip` (130 `extern "C"` entry points in `kernels.hip` and `blas.hip`), the 79 WGSL shaders behind `strata-gpu`'s
`Ops` builders (which cannot return a `Result`), and the non-Rust tooling (`scripts/`, `tools/`, `build.rs`). A corrupt
file or a bad flag must not reach any of them silently.

## Decision
1. **Every C entry point checks its arguments before it launches anything or computes a size.** The checks live in
   `hip/include/strata/kernels/validate.h`: required pointers non-null, counts positive where a kernel divides by them
   (non-negative where zero is a valid no-op), documented ranges (`ncols` 1..=8, `n <= 512` for the router, `hd <= 256`
   for attention, `dk <= 256` for KDA), block alignment (`n_in % 32`/`256`, `total % 8`), stride/offset relations
   (`RowSel` covers its rows, `slot < wts_stride`, `score_stride >= n_pos + rows - 1`, `stride >= cols`), known weight
   kinds and KV formats, and `size_t` overflow in every product that sizes a buffer.
2. **A rejection is a stable code, not a `hipError_t`.** Codes 2001..2011 name the class (null, positive, non-negative,
   range, overflow, stride, kind, alignment, shape, index, buffer). `strata_hip_error_string` returns their text and the
   Rust wrappers map the range to `HipError::Invalid` with the operation name: `matvec_q8_0_rows: invalid argument: a
   stride does not cover its rows (code 2006)`. `hip/README.md` has the table. `blas.hip`'s `-1` returns became typed
   errors too.
3. **A tensor's geometry is checked at every HIP load path, not only in `load_in`.** `Mat::row_bytes_checked` refuses a
   partial block and an overflow, `Mat::tensor_bytes` refuses an overflowing `rows x cols x experts`, `load_planned`
   applies the same kind/alignment/byte-count checks as `load_in` before it publishes expert addresses, and
   `Mat::assemble` refuses a per-copy size that is not exactly one copy of the shape. `HipOffload::load` uses checked
   arithmetic for its candidate sizes. A corrupt tensor description is therefore refused before an upload or a segment
   allocation, so it cannot reach a launch.
4. **A device logit that is not finite fails the request.** The CPU engine checks finiteness inside every layer; the HIP
   kernels have no per-layer gate. The shared device host layer (`strata-server/src/device_seq.rs`) checks every logits
   row, verify window, residual and restored-session logits with `ModelError::DeviceNonFinite`, which names the value,
   its index and the row length. This covers HIP, wgpu and any future device backend.
5. **A dispatch cannot silently compute nothing.** `Step::new` is the single place every WGSL dispatch goes through; it
   refuses a zero or over-limit workgroup count and records a `GpuError::Shape` that `Gpu::check` returns (which now also
   drains the host-side pending error, so a builder outside a `scoped` block cannot hide one). The `quantize`, `matvec`,
   `rmsnorm`, `attention` and `gather` builders check their width/head/block relations with a specific message.
6. **Device-side index reads are bounded in WGSL.** WGSL has no trapping out-of-bounds access, so the embedding gather
   (one-token and chunk) refuses a token row past the table, the expert matvecs treat an expert id past `slot_map` as not
   resident, and the attention mask ignores a rank block that is not in the buffer. These are the only indices in the
   shaders that come from device data rather than a validated uniform.
7. **The non-Rust tooling validates the values that name paths.** `scripts/package.sh` refuses a VERSION that is not a
   release tag (it becomes a directory name and is followed by `rm -rf`); `scripts/install.sh` refuses a relative,
   `/` or `..`-containing PREFIX and requires exactly one `strata-*` directory in the tarball; `build.rs` refuses a
   `STRATA_HIP_ARCH` that is not a gfx name and warns when a set `ROCM_PATH`/`HIP_PATH` has no `hipcc`; the developer
   tools exit with a usage line on a wrong argument count.

## Alternatives considered
Validating only in Rust (the ABI stays callable by anything and a future embedder would bypass the checks); one error
code per argument site (about 400 constants, no clearer than the `(operation, class)` pair the message already prints);
rejecting every zero count (some shapes are legitimately empty: a zero `di` in `mamba2_conv`, an empty session restore);
checking weight values at load (a full pass over 100+ GB per load; the runtime finite check catches the same condition);
a WGSL clamp on every array read (a per-element cost in the inner loops, and the uniform-derived indices are already
checked on the host).

## What would invalidate it
An argument that reaches a launch without one of the checks above (add the case to `ffi.rs`'s tests); a WGSL shader that
indexes a buffer with device data and has no guard; a new `extern "C"` entry point without a guard (the
`STRATA_REQUIRE` pattern is one line); a tool that writes or deletes outside its own tree from an unvalidated argument.

## Addendum, 2026-12-24: the arithmetic of the Rust-side guards
The Rust wrappers' own range checks added and multiplied caller-given values unchecked, so an extreme value could wrap and pass.
Every such guard in `strata-hip` and `strata-vulkan` now uses checked or saturating arithmetic (`fits`, `f32_fits`, `cells_fit`,
`product`). Real holes among them: `f32_fits` took an offset in values for one in bytes, so six functions accepted a range past the
end of a buffer (no caller passed one); the position sums of `indexer_pool_chunk`, `attention_rows`, `indexer_scores_rows` and
`qsa_select_rows` could wrap. Checked: old and new build give the same greedy replies on HIP for Bonsai and Qwen4-35B (two prompts
each, 160 tokens) and NemoChonk (`651008b22b23`), whose decode speed is unchanged (three alternated pairs). Most converted guards
have no wrap test of their own.

## Addendum, 2026-12-25: the remaining safe-edge guards
The HIP wrappers check every previously unbounded argument before offset arithmetic or its C `int` conversion, through one shared helper;
`RowSel` keeps an overflow representable as a negative sentinel and the matvec launch refuses it. `rope_cfg_step` checks the last row's
position with checked arithmetic before the foreign-theta early return; zero and one row ignore the step. Vulkan validates every dispatch
binding and its storage-offset alignment before recording anything. `copy_range` keeps the first invalid range in the recorder, records no
such copy, and `finish`/`start` return the error. The `deepseek4`/`deepseek41` leading-layer load now uses the same actual-allocation
accounting as the NemoChonk load and gates each whole layer on it.

Evidence: the serial HIP argument/rope and edge tests and the Vulkan recorder tests pass on the RX 9070 XT; the HIP VRAM file has five passes
and one real-file test ignored; `xtask` has 20 passes, including the complete stub ABI check. An isolated `ROCM_PATH=/nonexistent` CLI build
links, its stub FFI test passes, and both the normal and NemoChonk `--device hip` paths refuse with `NotBuiltHip`, with option validation
keeping its established priority. On the real NemoChonk UD-Q4_K_XL file with `expert_cache_mib = 6000`, the 2,624-token prompt plus 96-token
decode gave `bdfbeb6fc90b` for saved base `strata-p2` and the new binary on both HIP and Vulkan (one run per binary and backend; no timing
comparison). Full `scripts/ci.sh` exit 0 (418 s; 2,335 default + 910 device-feature tests; spec coverage 766/788, S27 25/26). The director also
moved the crate-internal argument tests under `tests/modules/` so the production registry scan stays test-only, and the direct-C
accepted-boundary and overflow probe passed.

## Not done / not measured
- Weight **values** are not checked at load; a NaN weight is caught when the logits (or a residual) become non-finite,
  not at upload time.
- Device-produced indices that are bounded by construction (router ids from a scan of `n` logits, cell lists from the
  indexer's own budget) are not re-checked on the device; the host code that computes the budget is the guard.
- The web app's chat rendering (`answerHtml`) turns model output into HTML by design; its server-derived strings are
  escaped with `esc`, but no dedicated XSS test exists.
- The new checks are exercised by `crates/strata-hip/src/ffi.rs` (the raw ABI), `mat.rs` unit tests and the
  `device_seq` mock; the WGSL guards are exercised by the existing 225 shader-compiling GPU tests, with no test that feeds
  an out-of-range token id or expert id on purpose.
