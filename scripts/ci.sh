#!/bin/sh
# Single CI entry point (global convention): fmt, clippy, tests, spec coverage.
set -eu
cd "$(dirname "$0")/.."
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
# the optional device path (S19-R068..R074); skips cleanly without an adapter or with STRATA_TEST_GPU=0
cargo clippy -p strata-server -p strata-cli --all-targets --features gpu -- -D warnings
cargo test -p strata-server -p strata-cli --features gpu
# the native AMD path (S11-R013, ADR 0019); builds a stub without ROCm's hipcc and skips without a device
cargo clippy -p strata-hip -p strata-server -p strata-cli --all-targets --features strata-server/hip,strata-cli/hip -- -D warnings
cargo test -p strata-hip
cargo test -p strata-server -p strata-cli --features hip
cargo run -q -p xtask -- spec-coverage
