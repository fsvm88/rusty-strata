#!/bin/sh
# Single CI entry point (global convention): fmt, clippy, tests, spec coverage.
set -eu
cd "$(dirname "$0")/.."
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo run -q -p xtask -- spec-coverage
