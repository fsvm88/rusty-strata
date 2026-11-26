//! The head of a dense or MoE `qwen35` model on the device (S19-R099): the final RMS norm, the Hadamard input transform of a folded
//! file, and the output projection into the logits, appended to the graph of the device layers when all `N` layers are on the
//! device. The CPU head costs most of a token's time on a ternary file (39 of 132 ms per token for `PTQ1_0` on the 27B model, the
//! 248,320 x 5,120 output matrix on the CPU); the device reads back the logits (1 MB) instead of the residual stream. A file whose
//! output type has no device kernel keeps the CPU head (the load answers `None`, not an error).

use strata_engine::model::Qwen35Moe;
use strata_gguf::GgufSet;

use crate::delta::{act_in, quantise};
use crate::gpu::{Gpu, GpuError};
use crate::graph::Graph;
use crate::hdplan::HdPlan;
use crate::kquant::{WeightKind, device_form};
use crate::layer4::{f32_of, kind_of, matrix};
use crate::ops::{HadamardSite, Ops};
use crate::scratch::QuantPair;

/// The output projection and its norm on the device, with the logits buffer and its readback.
pub(crate) struct DeviceHead {
    norm_w: wgpu::Buffer,
    kind: WeightKind,
    w: wgpu::Buffer,
    eps: f32,
    e: usize,
    vocab: usize,
    normed: wgpu::Buffer,
    /// The transform of a folded head and its output buffer (`None`: the head reads the normed state as it is).
    site: Option<(HadamardSite, wgpu::Buffer)>,
    hq: QuantPair,
    logits: wgpu::Buffer,
    staging: wgpu::Buffer,
}

impl DeviceHead {
    /// The device head of `model`, or `None` when its output matrix has no device kernel (the CPU head then stays).
    ///
    /// # Errors
    /// [`GpuError`] for an allocation or an upload the device refuses.
    pub(crate) fn load(
        gpu: &Gpu,
        ops: &Ops,
        set: &GgufSet,
        model: &Qwen35Moe<'_>,
        hd: Option<&HdPlan>,
    ) -> Result<Option<Self>, GpuError> {
        let hp = &model.hp;
        let name = Self::tensor_name(set);
        let Ok(m) = matrix(set, name, hp.n_embd, hp.n_vocab) else {
            return Ok(None);
        };
        if kind_of(
            name,
            set.tensor_info(name)
                .map_or(strata_gguf::GgmlType::F32, |i| i.ty),
        )
        .is_err()
        {
            return Ok(None);
        }
        let (kind, bytes) = device_form(m.kind, m.bytes, hp.n_embd);
        if bytes.len() as u64 > gpu.max_storage_binding() {
            return Ok(None);
        }
        let Ok(norm) = f32_of(set, "output_norm.weight", hp.n_embd) else {
            return Ok(None);
        };
        let e = hp.n_embd;
        let site = match hd.and_then(|h| h.head.as_ref()) {
            Some(s) => Some((s.clone(), ops.buf_zero(e as u64 * 4)?)),
            None => None,
        };
        let (hq, _) = QuantPair::new(gpu, e)?;
        let vocab_bytes = hp.n_vocab as u64 * 4;
        Ok(Some(Self {
            norm_w: ops.buf_f32(&norm)?,
            kind,
            w: gpu.upload(&bytes),
            eps: hp.eps,
            e,
            vocab: hp.n_vocab,
            normed: ops.buf_zero(e as u64 * 4)?,
            site,
            hq,
            logits: ops.buf_zero(vocab_bytes)?,
            staging: gpu.staging(vocab_bytes),
        }))
    }

    /// The tensor the output projection reads: `output.weight`, or the tied token embedding.
    pub(crate) fn tensor_name(set: &GgufSet) -> &'static str {
        if set.tensor_info("output.weight").is_some() {
            "output.weight"
        } else {
            "token_embd.weight"
        }
    }

    /// Appends the head to `g`: the logits of the residual `stream` (`e` f32) land in the logits buffer.
    pub(crate) fn push(&self, ops: &Ops, g: &mut Graph, stream: &wgpu::Buffer) {
        g.push(ops.rmsnorm(
            stream,
            &self.norm_w,
            &self.normed,
            self.e as u32,
            1,
            self.eps,
        ));
        let input = match &self.site {
            Some((site, out)) => {
                g.push(ops.hadamard(site, &self.normed, out, 1));
                out
            }
            None => &self.normed,
        };
        quantise(ops, g, &self.hq, input, &[self.kind.act()], self.e);
        let (qa, da) = act_in(&self.hq, input, self.kind.act());
        g.push(ops.matvec_kind(
            self.kind,
            &self.w,
            qa,
            da,
            &self.logits,
            self.vocab as u32,
            self.e as u32,
        ));
    }

    /// The logits buffer, its readback buffer and the byte count of the logits (for `Graph::execute`).
    pub(crate) fn readback(&self) -> (&wgpu::Buffer, &wgpu::Buffer, u64) {
        (&self.logits, &self.staging, 4 * self.vocab as u64)
    }

    /// The vocabulary size.
    pub(crate) fn vocab(&self) -> usize {
        self.vocab
    }
}
