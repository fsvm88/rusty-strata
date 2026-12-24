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

/// The worker threads of the global pool (the calling thread's pool inside another one). As a first use it starts rayon's
/// default pool, so call it after [`init_global_pool`].
#[must_use]
pub fn workers() -> usize {
    rayon::current_num_threads()
}

/// The size of [`side_pool`] beside `workers` worker threads: at most half of them and at most six; 0 is no side pool.
#[must_use]
pub fn side_threads(workers: usize) -> usize {
    (workers / 2).min(6)
}

/// A second, small pool for a parallel kernel that runs at the same time as a large one on the global pool (`nemochonk`'s
/// sparse attention beside its routed experts): queued behind the large kernel's tasks it would wait, and slow them.
/// [`side_threads`] of [`workers`], fixed at the first call, which must come after [`init_global_pool`]. `None` with one
/// worker, or when the pool cannot be built: the caller runs serially.
#[must_use]
pub fn side_pool() -> Option<&'static rayon::ThreadPool> {
    static SIDE: std::sync::OnceLock<Option<rayon::ThreadPool>> = std::sync::OnceLock::new();
    SIDE.get_or_init(|| {
        // rayon reads 0 as "one per logical CPU"
        let n = Some(side_threads(workers())).filter(|&n| n > 0)?;
        rayon::ThreadPoolBuilder::new().num_threads(n).build().ok()
    })
    .as_ref()
}
