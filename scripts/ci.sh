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

# The nemochonk device tests fail, instead of skipping, for the backends listed here (S27-R026): those whose compiler (found
# as the build scripts find it) and driver are on this machine. A value from the caller stays, also an empty one.
if [ -z "${STRATA_REQUIRE_DEVICE+set}" ]; then
    STRATA_REQUIRE_DEVICE=
    if [ -x "${ROCM_PATH:-${HIP_PATH:-/opt/rocm}}/bin/hipcc" ] && [ -e /dev/kfd ]; then
        STRATA_REQUIRE_DEVICE=hip
    fi
    if { [ -n "${GLSLC:-}" ] || command -v glslc >/dev/null; } && ls /dev/dri/renderD* >/dev/null 2>&1 &&
        [ -n "$(ls /usr/share/vulkan/icd.d/*.json /usr/local/share/vulkan/icd.d/*.json /etc/vulkan/icd.d/*.json 2>/dev/null)" ]; then
        STRATA_REQUIRE_DEVICE="${STRATA_REQUIRE_DEVICE:+$STRATA_REQUIRE_DEVICE,}vulkan"
    fi
fi
export STRATA_REQUIRE_DEVICE
echo "ci: STRATA_REQUIRE_DEVICE=$STRATA_REQUIRE_DEVICE"

step fmt cargo fmt --all -- --check
# Panic policy (ADR 0040): the panic-family lints are warn in the workspace table; tests and integration-test helpers
# may use them, production code (lib + bin targets, all features) may not.
PANIC_LINTS="-D clippy::unwrap_used -D clippy::expect_used -D clippy::panic -D clippy::unreachable -D clippy::todo -D clippy::unimplemented"
TEST_ALLOW="-A clippy::unwrap_used -A clippy::expect_used -A clippy::panic -A clippy::unreachable -A clippy::todo -A clippy::unimplemented"
# shellcheck disable=SC2086
step clippy-default cargo clippy --workspace --all-targets -- -D warnings $TEST_ALLOW
# shellcheck disable=SC2086
step clippy-panic-policy cargo clippy --workspace --lib --bins --features "gpu,strata-server/hip,strata-cli/hip,strata-server/vulkan,strata-cli/vulkan" -- -D warnings $PANIC_LINTS
# cargo-nextest runs the test binaries in parallel (.config/nextest.toml caps the device tests); it does not run doctests
step test-default cargo nextest run --workspace --no-tests=pass
step test-doc cargo test --workspace --doc

# The optional device paths. Both features are exercised in ONE build and ONE test pass (they unify), instead of one
# pass per feature: the optional wgpu path (S19-R068..R074; skips cleanly without an adapter or with STRATA_TEST_GPU=0)
# and the native AMD path (S11-R013, ADR 0019; builds a stub without ROCm's hipcc and skips without a device).
DEV="gpu,strata-server/hip,strata-cli/hip,strata-server/vulkan,strata-cli/vulkan"
# shellcheck disable=SC2086
step clippy-device cargo clippy -p strata-hip -p strata-server -p strata-cli --all-targets --features "$DEV" -- -D warnings $TEST_ALLOW
# each feature must still build alone (features unify above, so a missing `cfg` or dependency would hide there)
step check-gpu-alone cargo check -q -p strata-server -p strata-cli --features gpu
step check-hip-alone cargo check -q -p strata-server -p strata-cli --features strata-server/hip,strata-cli/hip
step check-vulkan-alone cargo check -q -p strata-server -p strata-cli --features strata-server/vulkan,strata-cli/vulkan
# strata-hip has no features, so its tests already ran in test-default: not repeated here
step test-device cargo nextest run -p strata-server -p strata-cli --features "$DEV" --no-tests=pass

step hip-layout cargo run -q -p xtask -- hip-layout
step spec-coverage cargo run -q -p xtask -- spec-coverage
echo "ci: total: $(($(date +%s) - T0))s"
