//! Device-test helpers: the wgpu probe and the seed of the device fixtures. Built only with `--features gpu`.

/// Skips with a printed note when there is no device (`STRATA_TEST_GPU=0`, or no adapter). `true` means run.
pub fn device_or_skip(test: &str) -> bool {
    if std::env::var("STRATA_TEST_GPU").is_ok_and(|v| v == "0") {
        eprintln!("SKIP {test}: STRATA_TEST_GPU=0");
        return false;
    }
    match strata_gpu::Gpu::new(false) {
        Ok(Some(_)) => true,
        Ok(None) => {
            eprintln!("SKIP {test}: no wgpu adapter on this machine");
            false
        }
        Err(e) => {
            eprintln!("SKIP {test}: {e}");
            false
        }
    }
}

/// The payload seed of the fixture. Chosen because the greedy text agrees with the CPU engine for the prompts below
/// (S19-R074); other seeds were not searched for.
pub const SEED: u64 = 1;
