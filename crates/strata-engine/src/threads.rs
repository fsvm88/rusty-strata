//! The CPU worker-thread count (spec S08-R014, S13 `model.threads`).
//!
//! Every parallel kernel in this crate runs on rayon's global pool, which is fixed at its first use. The count is set
//! once, at process start, before any model work. Output does not depend on the count: each output element is computed
//! by one worker in a fixed order (S11-R010, reproducible-order float).

/// Builds rayon's global pool with `n` worker threads. Call once, before the first matrix product.
///
/// # Errors
/// `n == 0`, or the global pool already exists (parallel work ran first, or the count was set before).
pub fn init_global_pool(n: usize) -> Result<(), String> {
    if n == 0 {
        return Err("threads must be at least 1".to_owned());
    }
    // the CLI documents 1 to 256 (`--threads`, config `model.threads`); a huge value used to reach rayon, which then
    // tried to spawn that many OS threads
    if n > 256 {
        return Err("threads must be at most 256".to_owned());
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .build_global()
        .map_err(|e| format!("cannot set the worker thread count: {e}"))
}
