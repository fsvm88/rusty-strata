//! Host side of the device top-K (S05-R014): dispatches `topk::topk` over a logits row and merges the per-slice lists.
//! The kernel's order and layout are in `shaders/rust/src/topk.rs`.

use std::cell::Cell;

use crate::{Bind, Buffer, HostBuffer, Pipeline, Recorder, VkError, Vulkan, rust_shader};

/// Values per workgroup of the kernel.
const SLICE: usize = 2048;

/// The candidates of a logits row.
#[derive(Debug, Clone, PartialEq)]
pub struct Top {
    /// (value, id) in the sampler's selection order: larger first, lower id on ties, NaN and -inf left out.
    pub candidates: Vec<(f32, u32)>,
    /// The row's first non-finite value (id, value).
    pub first_bad: Option<(usize, f32)>,
}

/// The pipeline and result buffer for rows of up to `n_max` values and up to [`TopK::MAX_K`] candidates.
pub struct TopK {
    pipe: Pipeline,
    out: Buffer,
}

impl TopK {
    /// The largest `k` (the sampler never asks for more, S05-R014).
    pub const MAX_K: usize = 64;

    /// Bytes of kernel output for a row of `n` values and `k` candidates.
    #[must_use]
    pub fn out_bytes(n: usize, k: usize) -> u64 {
        (n.div_ceil(SLICE) * (2 + 2 * k) * 4) as u64
    }

    /// # Errors
    /// The pipeline or buffer could not be made.
    pub fn new(vk: &Vulkan, n_max: usize) -> Result<Self, VkError> {
        let spv = rust_shader("topk::topk").ok_or_else(|| VkError::new("no topk kernel".into()))?;
        Ok(Self {
            pipe: vk.pipeline_named("topk::topk", spv, 2, 8, None)?,
            out: vk.buffer(Self::out_bytes(n_max, Self::MAX_K))?,
        })
    }

    /// The kernel output buffer ([`Self::out_bytes`] of it are written).
    #[must_use]
    pub fn output(&self) -> &Buffer {
        &self.out
    }

    /// Records the selection over the first `n` values of `row`; `1 <= k <= MAX_K`.
    ///
    /// # Errors
    /// `k` or `n` out of range, or the dispatch cannot be recorded.
    pub fn record(
        &self,
        vk: &Vulkan,
        rec: &mut Recorder,
        row: &Buffer,
        n: usize,
        k: usize,
    ) -> Result<(), VkError> {
        if k == 0 || k > Self::MAX_K || n == 0 || Self::out_bytes(n, k) > self.out.size() {
            return Err(VkError::new(format!(
                "top-{k} of {n} values is out of range"
            )));
        }
        let mut push = [0u8; 8];
        push[..4].copy_from_slice(&(n as u32).to_le_bytes());
        push[4..].copy_from_slice(&(k as u32).to_le_bytes());
        vk.dispatch(
            rec,
            &self.pipe,
            &[Bind::all(row), Bind::all(&self.out)],
            &push,
            [n.div_ceil(SLICE) as u32, 1, 1],
        )
    }

    /// The row's candidates from the kernel's output words.
    #[must_use]
    pub fn merge(words: &[u32], k: usize) -> Top {
        // the order key of the kernel: larger value, then lower id
        let key = |bits: u32| match bits {
            0x8000_0000 => 0x8000_0000,
            b if b >> 31 == 1 => !b,
            b => b | 0x8000_0000,
        };
        let mut all = Vec::new();
        let mut bad = u32::MAX;
        for part in words.chunks_exact(2 + 2 * k) {
            bad = bad.min(part[0]);
            let count = (part[1] as usize).min(k);
            all.extend(
                part[2..2 + 2 * count]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&[i, b]| (i, b)),
            );
        }
        all.sort_unstable_by_key(|&(id, bits)| (std::cmp::Reverse(key(bits)), id));
        all.truncate(k);
        // the value of the first non-finite id is not in the list when it is NaN or -inf: the caller reads it
        Top {
            candidates: all
                .iter()
                .map(|&(id, bits)| (f32::from_bits(bits), id))
                .collect(),
            first_bad: (bad != u32::MAX).then_some((bad as usize, f32::NAN)),
        }
    }

    /// Selects from `row` in a submission of its own (tests).
    ///
    /// # Errors
    /// As [`Self::record`], or a device failure.
    pub fn run(&self, vk: &Vulkan, row: &Buffer, n: usize, k: usize) -> Result<Top, VkError> {
        let mut rec = vk.record()?;
        let done = self
            .record(vk, &mut rec, row, n, k)
            .and_then(|()| vk.finish(&rec))
            .and_then(|()| vk.submit(&rec));
        vk.free_recorder(rec);
        done?;
        let bytes = vk.download(&self.out, Self::out_bytes(n, k))?;
        let words: Vec<u32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect();
        let mut top = Self::merge(&words, k);
        if let Some((i, v)) = &mut top.first_bad {
            let at = vk.download(row, (n * 4) as u64)?;
            *v = f32::from_le_bytes([at[*i * 4], at[*i * 4 + 1], at[*i * 4 + 2], at[*i * 4 + 3]]);
        }
        Ok(top)
    }
}
/// The last step of a head's recording (S05-R014): the logit row goes to the host, or through the top-K kernel when a
/// `k` was asked for, and only its candidates do.
/// What an engine does to a logit on the host after reading it. Both keep the order, so the candidates chosen on the
/// device are the right ones and only their values change.
#[derive(Clone, Copy)]
pub(crate) enum Finish {
    None,
    /// `v * factor`, `factor > 0` (`granite`).
    Scale(f32),
    /// `tanh(v / c) * c`, `c > 0` (`gemma4`).
    Softcap(f32),
}

impl Finish {
    fn of(self, v: f32) -> f32 {
        match self {
            Self::None => v,
            Self::Scale(f) => v * f,
            Self::Softcap(c) => (v / c).tanh() * c,
        }
    }
}

pub(crate) struct TopOut {
    /// `None` without the kernel (a build with no Rust shaders): the engine then has no device top-K.
    topk: Option<TopK>,
    host: HostBuffer,
    /// The `k` of the token being recorded; 0 for the whole row.
    want: Cell<usize>,
    n: usize,
    finish: Finish,
}

impl TopOut {
    pub(crate) fn new(vk: &Vulkan, n: usize) -> Result<Self, VkError> {
        Ok(Self {
            topk: TopK::new(vk, n).ok(),
            host: vk.host_readback_mapped(TopK::out_bytes(n, TopK::MAX_K))?,
            want: Cell::new(0),
            n,
            finish: Finish::None,
        })
    }

    /// A transform that would not keep the order turns the device path off.
    pub(crate) fn set_finish(&mut self, finish: Finish) {
        if let Finish::Scale(f) | Finish::Softcap(f) = finish
            && (!f.is_finite() || f <= 0.0)
        {
            self.topk = None;
        }
        self.finish = finish;
    }

    /// The whole row of `logits`, as the engine's `step` returns it.
    pub(crate) fn row(&self, vk: &Vulkan, logits: &Buffer) -> Result<Vec<f32>, VkError> {
        let mut out = row(vk, logits, self.n)?;
        out.iter_mut().for_each(|v| *v = self.finish.of(*v));
        Ok(out)
    }

    pub(crate) fn available(&self) -> bool {
        self.topk.is_some()
    }

    /// Whether the token being recorded takes candidates: the row is then not copied out.
    pub(crate) fn wants(&self) -> bool {
        self.want.get() != 0
    }

    /// Records where the row in `logits` goes, after the dispatches that write it: into `row_host`, or the candidates.
    pub(crate) fn record(
        &self,
        vk: &Vulkan,
        rec: &mut Recorder,
        logits: &Buffer,
        row_host: &HostBuffer,
    ) -> Result<(), VkError> {
        let (k, Some(topk)) = (self.want.get(), self.topk.as_ref()) else {
            crate::seq::record_logits_readback(vk, rec, logits, row_host, self.n);
            return Ok(());
        };
        if k == 0 {
            crate::seq::record_logits_readback(vk, rec, logits, row_host, self.n);
            return Ok(());
        }
        vk.barrier(rec);
        topk.record(vk, rec, logits, self.n, k)?;
        vk.barrier(rec);
        vk.copy_range(
            rec,
            Bind::all(topk.output()),
            Bind::all(self.host.buffer()),
            TopK::out_bytes(self.n, k),
        );
        vk.barrier(rec);
        Ok(())
    }

    /// Asks the next recording for `k` candidates; [`Self::take`] reads them and asks for whole rows again.
    pub(crate) fn ask(&self, k: usize) -> Result<(), VkError> {
        if !self.available() || k == 0 || k > TopK::MAX_K {
            return Err(VkError::new(format!("top-{k} is not available")));
        }
        self.want.set(k);
        Ok(())
    }

    /// The candidates of the token just run (`done` is its outcome), with the value of a first non-finite id read from
    /// `logits`.
    pub(crate) fn take<T>(
        &self,
        vk: &Vulkan,
        logits: &Buffer,
        done: Result<T, VkError>,
    ) -> Result<Top, VkError> {
        let k = self.want.replace(0);
        done?;
        let words = (TopK::out_bytes(self.n, k) / 4) as usize;
        let words: Vec<u32> = self
            .host
            .read_f32(words)?
            .into_iter()
            .map(f32::to_bits)
            .collect();
        let mut top = TopK::merge(&words, k);
        for (v, _) in &mut top.candidates {
            *v = self.finish.of(*v);
        }
        if let Some((i, v)) = &mut top.first_bad {
            *v = self.row(vk, logits)?[*i];
        }
        Ok(top)
    }
}

fn row(vk: &Vulkan, logits: &Buffer, n: usize) -> Result<Vec<f32>, VkError> {
    Ok(vk
        .download(logits, 4 * n as u64)?
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect())
}
