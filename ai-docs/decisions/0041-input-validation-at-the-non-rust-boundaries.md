# ADR 0041: input validation at the non-Rust boundaries

Status: accepted; the HIP C ABI and WGSL parts are retired with those backends (ADR 0061).

## Context
ADR 0040 covers Rust. The device boundary and the tooling are outside it: a corrupt file or bad flag must not reach
either silently.

## Decision
1. Sizes and offsets given to device code are checked with checked arithmetic before anything is recorded or launched;
   a refused dispatch or copy is an error. The Vulkan layer validates every binding and its offset alignment before
   recording (`strata-vulkan`, `tests/recorder.rs`).
2. Tensor geometry is checked on every load path through one view (`GgufSet::view`, ADR 0059).
3. A device logit, verify window, residual or restored-session logit that is not finite fails the request with
   `ModelError::DeviceNonFinite` (`strata-server/src/device_seq.rs`).
4. Scripts validate the values that name paths: `scripts/package.sh` refuses a VERSION that is not a release tag;
   `scripts/install.sh` refuses an unsafe PREFIX.

## Alternatives
Scanning every weight value at load (a full pass over the file; the runtime finite check catches the result); per-element
clamps inside shaders.

## Consequences and invalidation
Weight values are not checked at load. A device path that reaches a dispatch with an unchecked caller-given size, or
reads a buffer out of bounds from device-produced data without a bound, invalidates this.
