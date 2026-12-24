//! Matrix-vector offload: lets an optional device run chosen weight matrices of the CPU engines unchanged (spec S24, ADR 0025).
//!
//! A device backend registers a [`MatvecOffload`]. [`crate::linear::Matrix::matvec`] and `matvec_seq` ask the registered offloads
//! first; an offload that holds the matrix (it recognises the weight bytes' address) computes the product and the CPU code
//! carries on with the result. An offload that does not hold it returns `false` and the CPU computes as always. The device kernels
//! reproduce the CPU's summation order bit for bit, so the engine's results do not change whichever side ran a matrix.
//!
//! `matmul` (the batched prefill) is not offloaded: it reads each weight once for many rows on the CPU. With nothing registered
//! the cost is one relaxed atomic load per product.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, PoisonError, RwLock};

use strata_gguf::GgmlType;

/// One product of a group: the matrix as [`MatvecOffload::matvec`] takes it, and where its result goes.
pub struct Job<'a> {
    /// The matrix's stored bytes.
    pub data: &'a [u8],
    /// Its type.
    pub ty: GgmlType,
    /// Its rows.
    pub rows: usize,
    /// Its row length.
    pub cols: usize,
    /// `rows` values.
    pub out: &'a mut [f32],
}

/// The most activations one group takes: the CPU engine's prompt chunk (S27-R016) and what the devices size their buffers for.
/// One constant, because a chunk larger than a device's limit would fall back to one submission per token without a word.
pub const BATCH_MAX: usize = 32;

/// A stored matrix, as [`MatvecOffload::matvec`] takes it.
#[derive(Clone, Copy)]
pub struct Stored<'a> {
    /// Its stored bytes.
    pub data: &'a [u8],
    /// Its type.
    pub ty: GgmlType,
    /// Its rows.
    pub rows: usize,
    /// Its row length.
    pub cols: usize,
}

/// A fused stack of routed experts: `n` matrices of `rows x cols`, one after the other.
#[derive(Clone, Copy)]
pub struct Stack<'a> {
    /// The stored bytes of all of them.
    pub data: &'a [u8],
    /// Their type.
    pub ty: GgmlType,
    /// Rows of one.
    pub rows: usize,
    /// Row length.
    pub cols: usize,
    /// How many.
    pub n: usize,
}

/// What a device did with routed experts: which items it held, and `down.rows` values for every one of `ids` in
/// their order (filled for the held ones). `None` outputs mean it failed and the caller computes the held ones too.
pub type ExpertRuns = (Vec<bool>, Option<Vec<f32>>);

/// Routed experts of one or more tokens, `down(relu_sq(up x))` each.
pub struct Experts<'a> {
    /// The `up` stack.
    pub up: Stack<'a>,
    /// The `down` stack.
    pub down: Stack<'a>,
    /// The chosen experts, one item each.
    pub ids: &'a [usize],
    /// The token of each item.
    pub token: &'a [usize],
    /// The tokens' inputs, `up.cols` values each.
    pub x: &'a [f32],
    /// The activation is `max(tanh(v * inv) * clamp, 0)^2`.
    pub inv: f32,
    /// See `inv`.
    pub clamp: f32,
}

/// A device holding some weight matrices.
pub trait MatvecOffload: Send + Sync {
    /// Runs the experts of `job` this device holds (S27-R018) while `rest`, given which those are, computes the others on the
    /// caller's thread. `None` (and `rest` not called) when it holds no experts at all.
    fn experts(&self, _job: &Experts<'_>, _rest: &mut dyn FnMut(&[bool])) -> Option<ExpertRuns> {
        None
    }

    /// Computes `out = W * x` for the matrix whose stored bytes are `data` (`rows` rows of `cols` values of `ty`) and returns `true`,
    /// or returns `false` (leaving `out` untouched) when this offload does not hold exactly that matrix.
    fn matvec(
        &self,
        data: &[u8],
        ty: GgmlType,
        rows: usize,
        cols: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> bool;

    /// Computes every job on the `n` activations in `x` (`n` rows of the jobs' `cols`; each `out` holds `n` rows of its `rows`)
    /// in one device submission and returns `true`; or returns `false` (no
    /// output touched) when it does not hold all of them or cannot group them, and the caller runs them one by one.
    fn matvec_group(&self, _jobs: &mut [Job<'_>], _x: &[f32]) -> bool {
        false
    }

    /// `out = down * f(up * x)` for the `n` activations in `x`, with `f(v) = max(tanh(v * inv) * clamp, 0)^2` as the CPU
    /// computes it, in one device submission; `false` (nothing written) when it does not do that for these matrices.
    fn ffn(
        &self,
        _up: Stored<'_>,
        _down: Stored<'_>,
        _x: &[f32],
        _inv: f32,
        _clamp: f32,
        _out: &mut [f32],
    ) -> bool {
        false
    }
}

static ACTIVE: AtomicUsize = AtomicUsize::new(0);
static NEXT_ID: AtomicUsize = AtomicUsize::new(1);
type Entry = (usize, Arc<dyn MatvecOffload>);
static REGISTRY: RwLock<Vec<Entry>> = RwLock::new(Vec::new());

/// The registration of an offload; dropping it removes the offload (always drop it before the weights it recognises are unmapped).
#[must_use = "dropping the registration unregisters the offload"]
pub struct Registration(usize);

/// Registers `offload` for every CPU engine in the process.
pub fn register(offload: Arc<dyn MatvecOffload>) -> Registration {
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    REGISTRY
        .write()
        .unwrap_or_else(PoisonError::into_inner)
        .push((id, offload));
    ACTIVE.fetch_add(1, Ordering::Release);
    Registration(id)
}

impl Drop for Registration {
    fn drop(&mut self) {
        let mut reg = REGISTRY.write().unwrap_or_else(PoisonError::into_inner);
        let before = reg.len();
        reg.retain(|(id, _)| *id != self.0);
        if reg.len() < before {
            ACTIVE.fetch_sub(1, Ordering::Release);
        }
    }
}

/// Whether any offload is registered.
#[inline]
pub(crate) fn active() -> bool {
    ACTIVE.load(Ordering::Acquire) != 0
}

/// The first registered offload that keeps experts runs its share of `job`; see [`MatvecOffload::experts`].
pub(crate) fn try_experts(job: &Experts<'_>, rest: &mut dyn FnMut(&[bool])) -> Option<ExpertRuns> {
    if !active() {
        return None;
    }
    // not under the registry's lock: `rest` multiplies matrices, which reads the registry again
    let list: Vec<Arc<dyn MatvecOffload>> = {
        let reg = REGISTRY.read().unwrap_or_else(PoisonError::into_inner);
        reg.iter().map(|(_, o)| o.clone()).collect()
    };
    list.iter().find_map(|o| o.experts(job, rest))
}

/// Asks the registered offloads for [`MatvecOffload::ffn`]; `true` when one did it.
pub(crate) fn try_ffn(
    up: Stored<'_>,
    down: Stored<'_>,
    x: &[f32],
    inv: f32,
    clamp: f32,
    out: &mut [f32],
) -> bool {
    let reg = REGISTRY.read().unwrap_or_else(PoisonError::into_inner);
    reg.iter().any(|(_, o)| o.ffn(up, down, x, inv, clamp, out))
}

/// Asks the registered offloads to compute all `jobs` on `x` at once; `true` when one did.
pub(crate) fn try_matvec_group(jobs: &mut [Job<'_>], x: &[f32]) -> bool {
    let reg = REGISTRY.read().unwrap_or_else(PoisonError::into_inner);
    reg.iter().any(|(_, o)| o.matvec_group(jobs, x))
}

/// Asks the registered offloads to compute `out = W * x`; `true` when one did.
#[inline]
pub(crate) fn try_matvec(
    data: &[u8],
    ty: GgmlType,
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> bool {
    if ACTIVE.load(Ordering::Acquire) == 0 {
        return false;
    }
    let reg = REGISTRY.read().unwrap_or_else(PoisonError::into_inner);
    reg.iter()
        .any(|(_, o)| o.matvec(data, ty, rows, cols, x, out))
}
