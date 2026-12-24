//! A device holding weight matrices of a CPU engine (spec S24, ADR 0025): [`strata_engine::offload::MatvecOffload`] over [`Mat`]'s exact
//! kernels. `deepseek4` and `deepseek41` use it: their CPU engines run unchanged and every product of a registered matrix runs on the
//! device, with the CPU's bits (the kernels are the ones the other HIP engines use, tested against the CPU engine kind by kind).
//!
//! A matrix is recognised by the address of its weight bytes inside the mapped file: a tensor of `copies` equal matrices (a fused expert
//! stack, the grouped `wo_a`) is registered once and a product on copy `c` finds it by its offset. A view that does not cover exactly one
//! copy (a row subset) is not held and the CPU computes it. Tensors of a type with no exact kernel (IQ1_S) are not
//! registered, so those matrices stay on the CPU.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use strata_engine::arch::Arch;
use strata_engine::deepseek4::Deepseek4;
use strata_engine::deepseek41::Deepseek41;
use strata_engine::model::{ModelError, SeqState};
use strata_engine::offload::{BATCH_MAX, Job, MatvecOffload, Registration, Stored, register};
use strata_gguf::{GgmlType, GgufSet};

use crate::mat::{Mat, exact_kind, model_error};
use crate::shared_impl::{install_slot_state_fn, kv_usage_fn};
use crate::{Buffer, Hip, HipError, f32_buffer};

/// A tensor that may be registered: its name, columns, rows per copy, copies, kind and bytes.
type Candidate = (String, usize, usize, usize, GgmlType, u64);

/// One registered tensor: where its bytes are mapped and the device matrix holding them.
struct Held {
    start: usize,
    len: usize,
    /// Bytes of one copy.
    per_copy: usize,
    rows: usize,
    cols: usize,
    ty: GgmlType,
    mat: Mat,
}

struct Scratch {
    x: Buffer,
    y: Buffer,
    q8d: Buffer,
    q8s: Buffer,
    /// For grouped products: one output buffer per job, and the buffer they are gathered into for one read-back.
    ys: Vec<Buffer>,
    gather: Buffer,
    pinned: Buffer,
}

/// Jobs a grouped product takes at most.
const GROUP_MAX: usize = 8;

/// The weight matrices of the first layers of a CPU engine, on the device.
pub struct HipOffload {
    hip: Hip,
    held: Vec<Held>,
    scratch: Mutex<Scratch>,
    bytes: u64,
    layers: usize,
    calls: AtomicU64,
    groups_run: AtomicU64,
    batches_run: AtomicU64,
    ffns_run: AtomicU64,
    /// Products the device could not compute and the CPU took over (a lost device, an OOM).
    failed: AtomicU64,
}

impl HipOffload {
    /// Loads onto the device the exact-kernel matrices of the leading layers of `set` that fit `budget` bytes. `layer_of` maps a tensor
    /// name to its layer (`None` for tensors outside the layers, which stay on the CPU). `shape_of` overrides a tensor's
    /// `(rows, copies)` when its stored dimensions do not say (`deepseek4`'s `wo_a`: `[group dim, o_lora * o_groups]`).
    ///
    /// # Errors
    /// A device allocation or upload error.
    pub fn load(
        hip: Hip,
        set: &GgufSet,
        budget: u64,
        n_layer: usize,
        shape_of: &dyn Fn(&str) -> Option<(usize, usize)>,
    ) -> Result<Self, HipError> {
        let layer_of = |name: &str| -> Option<usize> {
            name.strip_prefix("blk.")?
                .split('.')
                .next()?
                .parse::<usize>()
                .ok()
                .filter(|&l| l < n_layer)
        };
        // the candidates: matrices of a layer with an exact kernel and a block-aligned row
        let mut per_layer: Vec<Vec<Candidate>> = vec![Vec::new(); n_layer];
        for name in set.tensor_names() {
            let Some(il) = layer_of(name) else { continue };
            let Some(info) = set.tensor_info(name) else {
                continue;
            };
            if !exact_kind(info.ty) || info.dims.len() < 2 || info.dims.len() > 3 {
                continue;
            }
            let cols = info.dims[0] as usize;
            if !cols.is_multiple_of(info.ty.block_elems()) {
                continue;
            }
            let (rows, copies) = shape_of(name).unwrap_or(if info.dims.len() == 2 {
                (info.dims[1] as usize, 1)
            } else {
                (info.dims[1] as usize, info.dims[2] as usize)
            });
            let block = info.ty.block_elems();
            let Some(row_bytes) = (info.dims[0] as usize)
                .checked_div(block)
                .and_then(|n| n.checked_mul(info.ty.block_bytes()))
            else {
                return Err(HipError::Invalid(format!(
                    "{name}: {} inputs of {} overflow their row bytes",
                    info.dims[0],
                    info.ty.name()
                )));
            };
            let Some(bytes) = info
                .n_elements()
                .checked_div(block as u64)
                .and_then(|n| n.checked_mul(info.ty.block_bytes() as u64))
            else {
                return Err(HipError::Invalid(format!(
                    "{name}: {} elements of {} overflow their byte count",
                    info.n_elements(),
                    info.ty.name()
                )));
            };
            let Some(shape_bytes) = rows
                .checked_mul(copies)
                .and_then(|n| n.checked_mul(row_bytes))
            else {
                return Err(HipError::Invalid(format!(
                    "{name}: {rows} rows x {copies} copies of {} overflow their byte count",
                    info.ty.name()
                )));
            };
            if shape_bytes != bytes as usize {
                continue;
            }
            per_layer[il].push((name.to_owned(), cols, rows, copies, info.ty, bytes));
        }
        let mut used = 64u64 << 20;
        let mut layers = 0;
        let mut held = Vec::new();
        let (mut max_cols, mut max_rows) = (1usize, 1usize);
        for tensors in &per_layer {
            let need: u64 = tensors.iter().map(|t| t.5).sum();
            if need == 0 {
                // a layer with nothing to offload ends the device prefix; counting it would over-report the layers
                break;
            }
            if used.saturating_add(need) > budget {
                break;
            }
            for (name, cols, rows, copies, ty, bytes) in tensors {
                if *copies == 0 {
                    return Err(HipError::Invalid(format!(
                        "{name}: a tensor with no copies cannot be offloaded"
                    )));
                }
                let data = set
                    .tensor_data(name)
                    .map_err(|e| HipError::Invalid(format!("{name}: {e}")))?;
                let mat = Mat::load(&hip, set, name, *cols, *rows, *copies)?;
                held.push(Held {
                    start: data.as_ptr() as usize,
                    len: data.len(),
                    per_copy: data.len() / copies,
                    rows: *rows,
                    cols: *cols,
                    ty: *ty,
                    mat,
                });
                max_cols = max_cols.max(*cols);
                max_rows = max_rows.max(*rows);
                used += bytes;
            }
            layers += 1;
        }
        if layers == 0 {
            return Err(HipError::Unsupported(format!(
                "not even the first layer's matrices fit the HIP budget of {budget} bytes"
            )));
        }
        Self::finish(hip, held, used, layers, max_cols, max_rows)
    }

    /// Loads exactly the named single-copy matrices `(tensor, rows, cols)`, all of them or none (S27-R007: `nemochonk`'s dense set).
    ///
    /// # Errors
    /// [`HipError::Unsupported`] when they do not fit `budget` bytes (the message carries both figures); [`HipError::Invalid`] for an
    /// empty set or a tensor whose kind has no exact kernel; any device error.
    pub fn load_tensors(
        hip: Hip,
        set: &GgufSet,
        tensors: &[(String, usize, usize)],
        budget: u64,
    ) -> Result<Self, HipError> {
        if tensors.is_empty() {
            return Err(HipError::Invalid("no matrices to offload".into()));
        }
        let mut need = 64u64 << 20;
        let mut found = Vec::with_capacity(tensors.len());
        for (name, rows, cols) in tensors {
            let info = set
                .tensor_info(name)
                .filter(|i| exact_kind(i.ty))
                .ok_or_else(|| {
                    HipError::Invalid(format!("{name}: no tensor with an exact kernel"))
                })?;
            let data = set
                .tensor_data(name)
                .map_err(|e| HipError::Invalid(format!("{name}: {e}")))?;
            need = need.saturating_add(data.len() as u64);
            found.push((name, *rows, *cols, info.ty, data));
        }
        if need > budget {
            return Err(HipError::Unsupported(format!(
                "the dense matrices need {need} bytes of device memory and {budget} are available"
            )));
        }
        let mut held = Vec::with_capacity(found.len());
        let (mut max_cols, mut max_rows) = (1usize, 1usize);
        for (name, rows, cols, ty, data) in found {
            let mat = Mat::load(&hip, set, name, cols, rows, 1)?;
            held.push(Held {
                start: data.as_ptr() as usize,
                len: data.len(),
                per_copy: data.len(),
                rows,
                cols,
                ty,
                mat,
            });
            max_cols = max_cols.max(cols);
            max_rows = max_rows.max(rows);
        }
        Self::finish(hip, held, need, 0, max_cols, max_rows)
    }

    /// The scratch buffers and the address order a loaded set needs.
    fn finish(
        hip: Hip,
        mut held: Vec<Held>,
        bytes: u64,
        layers: usize,
        max_cols: usize,
        max_rows: usize,
    ) -> Result<Self, HipError> {
        let scratch = Scratch {
            x: f32_buffer(&hip, max_cols * BATCH_MAX)?,
            y: f32_buffer(&hip, max_rows)?,
            q8d: hip.alloc(max_cols.div_ceil(32) * 2 * BATCH_MAX)?,
            q8s: hip.alloc(max_cols.div_ceil(32) * 32 * BATCH_MAX)?,
            ys: Vec::new(),
            gather: f32_buffer(&hip, max_rows)?,
            pinned: hip.buffer_host_uninit(max_rows * 4)?,
        };
        held.sort_by_key(|h| h.start);
        Ok(Self {
            hip,
            held,
            scratch: Mutex::new(scratch),
            bytes,
            layers,
            calls: AtomicU64::new(0),
            groups_run: AtomicU64::new(0),
            batches_run: AtomicU64::new(0),
            ffns_run: AtomicU64::new(0),
            failed: AtomicU64::new(0),
        })
    }

    /// The leading layers whose matrices are on the device.
    #[must_use]
    pub fn layers(&self) -> usize {
        self.layers
    }

    /// Matrices held (tensors, counting a fused stack once).
    #[must_use]
    pub fn matrices(&self) -> usize {
        self.held.len()
    }

    /// Device bytes of the weights held.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Products the device has computed.
    #[must_use]
    pub fn calls(&self) -> u64 {
        self.calls.load(Ordering::Relaxed)
    }

    /// Submissions that carried a group of products.
    #[must_use]
    pub fn groups_run(&self) -> u64 {
        self.groups_run.load(Ordering::Relaxed)
    }

    /// FFNs done in one submission.
    #[must_use]
    pub fn ffns_run(&self) -> u64 {
        self.ffns_run.load(Ordering::Relaxed)
    }

    /// Submissions that carried several activations.
    #[must_use]
    pub fn batches_run(&self) -> u64 {
        self.batches_run.load(Ordering::Relaxed)
    }

    /// Products the device could not compute (they ran on the CPU instead).
    #[must_use]
    pub fn failed_calls(&self) -> u64 {
        self.failed.load(Ordering::Relaxed)
    }

    /// The device.
    #[must_use]
    pub fn hip(&self) -> &Hip {
        &self.hip
    }
}

impl HipOffload {
    /// The held matrix (and copy) stored at `data`, if this is one.
    fn find(&self, data: &[u8], ty: GgmlType, rows: usize, cols: usize) -> Option<(&Held, usize)> {
        let addr = data.as_ptr() as usize;
        let i = self.held.partition_point(|h| h.start <= addr);
        let h = &self.held[i.checked_sub(1)?];
        let off = addr - h.start;
        (off < h.len
            && off.is_multiple_of(h.per_copy)
            && data.len() == h.per_copy
            && (h.ty, h.rows, h.cols) == (ty, rows, cols))
            .then(|| (h, off / h.per_copy))
    }

    /// One upload and quantisation of the `n` activations in `x`, a launch per matrix, a gather and one read-back: the
    /// result is each matrix's `n` rows, one matrix after the other.
    fn run_group(
        &self,
        s: &mut Scratch,
        found: &[(&Held, usize)],
        x: &[f32],
        n: usize,
    ) -> Result<Vec<f32>, HipError> {
        let total = found.iter().map(|(h, _)| h.rows).sum::<usize>() * n;
        // grown at first need: a batch is up to `BATCH_MAX` times a single product's output
        if total * 4 > s.gather.bytes() {
            s.gather = f32_buffer(&self.hip, total)?;
            s.pinned = self.hip.buffer_host_uninit(total * 4)?;
        }
        while s.ys.len() < found.len() {
            s.ys.push(f32_buffer(&self.hip, s.y.bytes() / 4)?);
        }
        for ((h, _), y) in found.iter().zip(&mut s.ys) {
            if h.rows * n * 4 > y.bytes() {
                *y = f32_buffer(&self.hip, h.rows * n)?;
            }
        }
        self.hip.upload_f32(&s.x, x)?;
        if found.iter().any(|(h, _)| h.mat.wants_q8_0()) {
            self.hip.quantize_q8_0(&s.x, &s.q8d, &s.q8s, x.len())?;
        }
        let mut at = 0;
        for ((h, copy), y) in found.iter().zip(&s.ys) {
            if n == 1 {
                h.mat
                    .matvec(&self.hip, Some(*copy), &s.x, Some((&s.q8d, &s.q8s)), y)?;
            } else {
                h.mat
                    .matvec_rows(&self.hip, None, &s.x, Some((&s.q8d, &s.q8s)), y, n)?;
            }
            self.hip.copy_at(y, &s.gather, at, h.rows * n)?;
            at += h.rows * n;
        }
        self.hip.download_f32_pinned(&s.gather, at, &s.pinned)
    }

    /// One upload of the `n` activations in `x`, the `up` product, the activation on the device, the `down` product and one
    /// read-back.
    #[allow(clippy::too_many_arguments)]
    fn run_ffn(
        &self,
        s: &mut Scratch,
        up: (&Held, usize),
        down: (&Held, usize),
        x: &[f32],
        n: usize,
        inv: f32,
        clamp: f32,
    ) -> Result<Vec<f32>, HipError> {
        let (hidden, total) = (up.0.rows * n, down.0.rows * n);
        while s.ys.len() < 2 {
            s.ys.push(f32_buffer(&self.hip, s.y.bytes() / 4)?);
        }
        for (y, need) in s.ys.iter_mut().zip([hidden, total]) {
            if need * 4 > y.bytes() {
                *y = f32_buffer(&self.hip, need)?;
            }
        }
        if total * 4 > s.pinned.bytes() {
            s.pinned = self.hip.buffer_host_uninit(total * 4)?;
        }
        let one = |m: &(&Held, usize), x: &Buffer, y: &Buffer| {
            let q8 = Some((&s.q8d, &s.q8s));
            if n == 1 {
                m.0.mat.matvec(&self.hip, Some(m.1), x, q8, y)
            } else {
                m.0.mat.matvec_rows(&self.hip, None, x, q8, y, n)
            }
        };
        self.hip.upload_f32(&s.x, x)?;
        if up.0.mat.wants_q8_0() {
            self.hip.quantize_q8_0(&s.x, &s.q8d, &s.q8s, x.len())?;
        }
        one(&up, &s.x, &s.ys[0])?;
        self.hip.relu_sq_clamped(&s.ys[0], hidden, inv, clamp)?;
        if down.0.mat.wants_q8_0() {
            self.hip.quantize_q8_0(&s.ys[0], &s.q8d, &s.q8s, hidden)?;
        }
        one(&down, &s.ys[0], &s.ys[1])?;
        self.hip.download_f32_pinned(&s.ys[1], total, &s.pinned)
    }
}

impl MatvecOffload for HipOffload {
    fn ffn(
        &self,
        up: Stored<'_>,
        down: Stored<'_>,
        x: &[f32],
        inv: f32,
        clamp: f32,
        out: &mut [f32],
    ) -> bool {
        let n = x.len() / up.cols.max(1);
        if n == 0
            || n > BATCH_MAX
            || n * up.cols != x.len()
            || up.rows != down.cols
            || out.len() != n * down.rows
        {
            return false;
        }
        let held = |m: Stored<'_>| {
            self.find(m.data, m.ty, m.rows, m.cols)
                .filter(|(h, copy)| *copy == 0 && h.len == h.per_copy)
        };
        let (Some(u), Some(d)) = (held(up), held(down)) else {
            return false;
        };
        let mut s = self.scratch.lock().unwrap_or_else(PoisonError::into_inner);
        // the quantisation buffers hold `BATCH_MAX` of the widest input; a wider hidden layer runs in two submissions
        if down.cols.div_ceil(32) * 32 * n > s.q8s.bytes() {
            return false;
        }
        let span = strata_engine::prof::span(strata_engine::prof::Phase::Device);
        let done = self.run_ffn(&mut s, u, d, x, n, inv, clamp);
        drop(span);
        match done {
            Ok(y) => {
                out.copy_from_slice(&y);
                self.calls.fetch_add(2, Ordering::Relaxed);
                self.ffns_run.fetch_add(1, Ordering::Relaxed);
                true
            }
            Err(e) => {
                if self.failed.fetch_add(2, Ordering::Relaxed) == 0 {
                    tracing::warn!(target: "strata::device",
                        "a device FFN failed ({e}); the CPU engine computes it instead");
                }
                false
            }
        }
    }

    fn matvec_group(&self, jobs: &mut [Job<'_>], x: &[f32]) -> bool {
        let Some(cols) = jobs.first().map(|j| j.cols) else {
            return false;
        };
        let n = x.len() / cols.max(1);
        if jobs.len() > GROUP_MAX || n == 0 || n > BATCH_MAX || n * cols != x.len() {
            return false;
        }
        let Some(found) = jobs
            .iter()
            .map(|j| {
                (j.cols == cols && j.out.len() == n * j.rows)
                    .then(|| self.find(j.data, j.ty, j.rows, j.cols))
                    .flatten()
                    // a batch reads one stored matrix, not a copy of a fused stack
                    .filter(|(_, copy)| n == 1 || *copy == 0)
                    .filter(|(h, _)| n == 1 || h.len == h.per_copy)
            })
            .collect::<Option<Vec<_>>>()
        else {
            return false;
        };
        let mut s = self.scratch.lock().unwrap_or_else(PoisonError::into_inner);
        let span = strata_engine::prof::span(strata_engine::prof::Phase::Device);
        let done = self.run_group(&mut s, &found, x, n);
        drop(span);
        let count = jobs.len() as u64;
        match done {
            Ok(y) => {
                let mut at = 0;
                for j in jobs {
                    let len = j.out.len();
                    j.out.copy_from_slice(&y[at..at + len]);
                    at += len;
                }
                self.calls.fetch_add(count, Ordering::Relaxed);
                self.groups_run.fetch_add(1, Ordering::Relaxed);
                if n > 1 {
                    self.batches_run.fetch_add(1, Ordering::Relaxed);
                }
                true
            }
            Err(e) => {
                if self.failed.fetch_add(count, Ordering::Relaxed) == 0 {
                    tracing::warn!(target: "strata::device",
                        "a device matvec group failed ({e}); the CPU engine computes those products instead");
                }
                false
            }
        }
    }

    fn matvec(
        &self,
        data: &[u8],
        ty: GgmlType,
        rows: usize,
        cols: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> bool {
        let Some((h, copy)) = self.find(data, ty, rows, cols) else {
            return false;
        };
        let s = self.scratch.lock().unwrap_or_else(PoisonError::into_inner);
        let run = || -> Result<Vec<f32>, HipError> {
            self.hip.upload_f32(&s.x, x)?;
            if h.mat.wants_q8_0() {
                self.hip.quantize_q8_0(&s.x, &s.q8d, &s.q8s, cols)?;
            }
            h.mat
                .matvec(&self.hip, Some(copy), &s.x, Some((&s.q8d, &s.q8s)), &s.y)?;
            self.hip.download_f32_pinned(&s.y, rows, &s.pinned)
        };
        let span = strata_engine::prof::span(strata_engine::prof::Phase::Device);
        let done = run();
        drop(span);
        match done {
            Ok(y) => {
                out.copy_from_slice(&y);
                self.calls.fetch_add(1, Ordering::Relaxed);
                true
            }
            // a device failure leaves the CPU to compute the product (same bits), but the caller must be able to see
            // that the device path stopped: a silent fallback turns a device run into a slow CPU run
            Err(e) => {
                if self.failed.fetch_add(1, Ordering::Relaxed) == 0 {
                    tracing::warn!(target: "strata::device",
                        "a device matvec failed ({e}); the CPU engine computes that product from now on");
                }
                false
            }
        }
    }
}

/// The CPU engine a [`HipDeepseek4x`] runs.
enum Cpu<'a> {
    V4(Box<Deepseek4<'a>>),
    V41(Box<Deepseek41<'a>>),
}

/// `deepseek4` or `deepseek41` with the matrices of its leading layers on the device (spec S24, ADR 0025): the CPU engine runs
/// unchanged, and every product of a registered matrix is computed by the device through [`HipOffload`]. The files are far larger than
/// video memory, so the device holds only the first layers; the rest, the stateful core and the batched prefill stay on the CPU.
pub struct HipDeepseek4x<'a> {
    cpu: Cpu<'a>,
    state: SeqState,
    // field order: unregister before the offload (and the mapping the caller owns) can go away
    _registration: Registration,
    offload: Arc<HipOffload>,
    pos: usize,
    context: usize,
}

impl<'a> HipDeepseek4x<'a> {
    /// Loads the CPU engine and the leading layers' matrices that fit `budget` bytes onto the device.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a file the CPU engine refuses, an architecture that is not `deepseek4` or `deepseek41`, or a zero
    /// context; [`HipError::Unsupported`] when not even the first layer fits `budget`; any device error.
    pub fn load(hip: Hip, set: &'a GgufSet, context: usize, budget: u64) -> Result<Self, HipError> {
        if context == 0 {
            return Err(HipError::Invalid("a zero context".into()));
        }
        let arch = Arch::from_gguf(set).map_err(|e| HipError::Invalid(e.to_string()))?;
        let (cpu, n_layer, o_lora, o_groups) = match arch {
            Arch::Deepseek4 => {
                let mut m = Deepseek4::load(set).map_err(model_error)?;
                let scaling = hip.resolve_rope(&m.rope_scaling())?;
                m.set_rope_scaling(scaling).map_err(model_error)?;
                let hp = m.hp.clone();
                (Cpu::V4(Box::new(m)), hp.n_layer, hp.o_lora, hp.o_groups)
            }
            Arch::Deepseek41 => {
                let mut m = Deepseek41::load(set).map_err(model_error)?;
                let scaling = hip.resolve_rope(&m.rope_scaling())?;
                m.set_rope_scaling(scaling).map_err(model_error)?;
                let hp = m.hp.clone();
                (Cpu::V41(Box::new(m)), hp.n_layer, hp.o_lora, hp.o_groups)
            }
            other => {
                return Err(HipError::Invalid(format!(
                    "{} is not a deepseek4 or deepseek41 model",
                    other.name()
                )));
            }
        };
        let kv = hip.kv_format();
        let offload = Arc::new(HipOffload::load(hip, set, budget, n_layer, &|name| {
            name.ends_with(".attn_output_a.weight")
                .then_some((o_lora, o_groups))
        })?);
        let state = match &cpu {
            Cpu::V4(m) => m.new_state_with(kv),
            Cpu::V41(m) => m.new_state_with(kv),
        };
        let registration = register(offload.clone());
        Ok(Self {
            cpu,
            state,
            _registration: registration,
            offload,
            pos: 0,
            context,
        })
    }

    /// The offload (matrices, bytes, products computed).
    #[must_use]
    pub fn offload(&self) -> &HipOffload {
        &self.offload
    }

    /// The layers whose matrices are on the device.
    #[must_use]
    pub fn device_layers(&self) -> usize {
        self.offload.layers()
    }

    /// The layers of the model.
    #[must_use]
    pub fn total_layers(&self) -> usize {
        match &self.cpu {
            Cpu::V4(m) => m.hp.n_layer,
            Cpu::V41(m) => m.hp.n_layer,
        }
    }

    /// The device.
    #[must_use]
    pub fn hip(&self) -> &Hip {
        self.offload.hip()
    }

    /// Tokens consumed so far.
    #[must_use]
    pub fn position(&self) -> usize {
        self.pos
    }

    /// Forgets the sequence.
    pub fn reset(&mut self) {
        let kv = self.offload.hip().kv_format();
        self.state = match &self.cpu {
            Cpu::V4(m) => m.new_state_with(kv),
            Cpu::V41(m) => m.new_state_with(kv),
        };
        self.pos = 0;
    }

    fn check(&self, n: usize) -> Result<(), HipError> {
        if self.pos + n > self.context {
            return Err(HipError::Invalid(format!(
                "context {} is full",
                self.context
            )));
        }
        Ok(())
    }

    /// One token: the logits for the next.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a token outside the vocabulary, a non-finite value or a full context.
    pub fn forward(&mut self, token: u32) -> Result<Vec<f32>, HipError> {
        self.check(1)?;
        let r: Result<Vec<f32>, ModelError> = match &self.cpu {
            Cpu::V4(m) => m.forward(&mut self.state, token),
            Cpu::V41(m) => m.forward(&mut self.state, token),
        };
        let logits = r.map_err(model_error)?;
        self.pos += 1;
        Ok(logits)
    }

    /// Consumes `tokens` (the CPU engine's batched prefill: the matrices it reads are the CPU's, not the device's).
    ///
    /// # Errors
    /// As [`Self::forward`].
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<(), HipError> {
        if tokens.is_empty() {
            return Ok(());
        }
        self.check(tokens.len())?;
        let r: Result<Vec<f32>, ModelError> = match &self.cpu {
            Cpu::V4(m) => m.forward_batch(&mut self.state, tokens),
            Cpu::V41(m) => m.forward_batch(&mut self.state, tokens),
        };
        r.map_err(model_error)?;
        self.pos += tokens.len();
        Ok(())
    }

    /// The whole sequence as one host state, for a slot file or a saved session.
    ///
    /// # Errors
    /// Never.
    pub fn slot_state(&self) -> Result<SeqState, HipError> {
        Ok(self.state.clone())
    }

    /// The architecture's slot bytes of `st`.
    #[must_use]
    pub fn encode_slot(&self, id: &str, ids: &[u32], st: &SeqState, logits: &[f32]) -> Vec<u8> {
        match &self.cpu {
            Cpu::V4(_) => strata_engine::slotfile::Slot::encode_deepseek4(id, ids, st, logits),
            Cpu::V41(_) => strata_engine::slotfile::Slot::encode_deepseek41(id, ids, st, logits),
        }
    }

    /// Binds decoded slot bytes to this model's state.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a slot of another shape.
    pub fn decode_slot(&self, slot: strata_engine::slotfile::Slot) -> Result<SeqState, HipError> {
        match &self.cpu {
            Cpu::V4(m) => slot.into_deepseek4(m),
            Cpu::V41(m) => slot.into_deepseek41(m),
        }
        .map_err(|e| HipError::Invalid(e.to_string()))
    }

    install_slot_state_fn!();

    kv_usage_fn! {
    /// The KV bytes held now: all on the host.
    #[must_use]
    }

    /// The rope scaling and hyperparameters are the CPU engine's; true when this is `deepseek41`.
    #[must_use]
    pub fn is_v41(&self) -> bool {
        matches!(self.cpu, Cpu::V41(_))
    }
}
