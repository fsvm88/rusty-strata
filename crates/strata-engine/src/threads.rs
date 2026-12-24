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

/// A second, small pool for a parallel kernel that runs at the same time as a large one on the global pool (`nemochonk`'s
/// sparse attention beside its routed experts): queued behind the large kernel's tasks it would wait, and slow them. At most
/// four threads, and no more than half the logical CPUs. `None` when the pool cannot be built: the caller runs serially.
#[must_use]
pub fn side_pool() -> Option<&'static rayon::ThreadPool> {
    static SIDE: std::sync::OnceLock<Option<rayon::ThreadPool>> = std::sync::OnceLock::new();
    SIDE.get_or_init(|| {
        let cpus = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
        rayon::ThreadPoolBuilder::new()
            .num_threads((cpus / 2).clamp(1, 4))
            .build()
            .ok()
    })
    .as_ref()
}
