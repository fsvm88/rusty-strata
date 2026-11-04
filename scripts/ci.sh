#!/bin/sh
# Single CI entry point (global convention): fmt, clippy, tests, spec coverage.
# Each step prints its wall time; the total is printed at the end.
set -eu
cd "$(dirname "$0")/.."

cargo nextest --version >/dev/null 2>&1 || {
    echo "ci: cargo-nextest is required (Arch: sudo pacman -S cargo-nextest; else: cargo install cargo-nextest --locked)" >&2
    exit 1
}

T0=$(date +%s)
step() {
    name=$1
    shift
    s=$(date +%s)
    "$@"
    echo "ci: ${name}: $(($(date +%s) - s))s"
}

step fmt cargo fmt --all -- --check
step clippy-default cargo clippy --workspace --all-targets -- -D warnings
# cargo-nextest runs the test binaries in parallel (.config/nextest.toml caps the device tests); it does not run doctests
step test-default cargo nextest run --workspace --no-tests=pass
step test-doc cargo test --workspace --doc

# The optional device paths. Both features are exercised in ONE build and ONE test pass (they unify), instead of one
# pass per feature: the optional wgpu path (S19-R068..R074; skips cleanly without an adapter or with STRATA_TEST_GPU=0)
# and the native AMD path (S11-R013, ADR 0019; builds a stub without ROCm's hipcc and skips without a device).
DEV="gpu,strata-server/hip,strata-cli/hip"
step clippy-device cargo clippy -p strata-hip -p strata-server -p strata-cli --all-targets --features "$DEV" -- -D warnings
# each feature must still build alone (features unify above, so a missing `cfg` or dependency would hide there)
step check-gpu-alone cargo check -q -p strata-server -p strata-cli --features gpu
step check-hip-alone cargo check -q -p strata-server -p strata-cli --features strata-server/hip,strata-cli/hip
# strata-hip has no features, so its tests already ran in test-default: not repeated here
step test-device cargo nextest run -p strata-server -p strata-cli --features "$DEV" --no-tests=pass

step spec-coverage cargo run -q -p xtask -- spec-coverage
echo "ci: total: $(($(date +%s) - T0))s"
