//! What several engines' sequences do the same way: the token checks, matrix loading, the attention-KV state and the
//! dense output head.

use strata_engine::attention::{KvCache, KvFormat, KvStore};
use strata_engine::model::{LayerState, SeqState};
use strata_gguf::{GgmlType, GgufSet};

use crate::HostBuffer;
use crate::qwen35::{
    ActScratch, Dev, Mat, bytes_f32, err, f32s, matvec_rows, rmsnorm, vec_f32, zero,
};
use crate::topk::TopOut;
use crate::weights::{PreparedKind, PreparedMat, WKind, prep_rows};
use crate::{Bind, Buffer, Recorder, VkError, Vulkan};

/// The checks every prompt and decode step makes before touching the device. The server tells a full context apart by
/// the words "leave the context of", so the texts must not change.
pub(crate) fn validate_tokens(
    tokens: &[u32],
    n_vocab: usize,
    pos: usize,
    max_ctx: usize,
) -> Result<(), VkError> {
    if tokens.is_empty() {
        return Err(err("no tokens"));
    }
    if let Some(&t) = tokens.iter().find(|&&t| t as usize >= n_vocab) {
        return Err(err(format!(
            "token {t} outside the vocabulary of {n_vocab}"
        )));
    }
    if pos + tokens.len() > max_ctx {
        return Err(err(format!(
            "{pos} + {} tokens leave the context of {max_ctx} cells",
            tokens.len()
        )));
    }
    Ok(())
}

/// Which types one engine accepts for a weight, and how its refusal names it.
pub(crate) struct WeightRule<'a> {
    pub(crate) arch: &'a str,
    pub(crate) role: &'a str,
    pub(crate) allowed: &'a dyn Fn(GgmlType) -> bool,
}

/// What a weight of the engines with no role of their own is used as. `qwen35` accepts more types and `qwen4exp` checks its own.
#[derive(Clone, Copy)]
pub(crate) enum Role {
    Matrix,
    Router,
}

impl Role {
    pub(crate) fn allowed(self, ty: GgmlType) -> bool {
        match self {
            Self::Matrix => matches!(
                ty,
                GgmlType::F32
                    | GgmlType::F16
                    | GgmlType::Bf16
                    | GgmlType::Q8_0
                    | GgmlType::Q4K
                    | GgmlType::Q5K
                    | GgmlType::Q6K
                    | GgmlType::Q5_0
                    | GgmlType::Q5_1
                    | GgmlType::Iq4Xs
                    | GgmlType::Iq4Nl
            ),
            Self::Router => ty == GgmlType::F32,
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Matrix => "matrix",
            Self::Router => "F32 router",
        }
    }
}

/// [`load_checked`] under the shared [`Role`] of `arch`.
pub(crate) fn load_role(
    vk: &Vulkan,
    set: &GgufSet,
    arch: &str,
    role: Role,
    name: &str,
    shape: MatShape,
) -> Result<Mat, VkError> {
    let rule = WeightRule {
        arch,
        role: role.name(),
        allowed: &|ty| role.allowed(ty),
    };
    load_checked(vk, set, name, shape, &rule)
}

/// The rows of a tensor one matrix is made of.
#[derive(Clone, Copy)]
pub(crate) struct MatShape {
    pub(crate) cols: usize,
    pub(crate) rows: usize,
    pub(crate) base_row: usize,
    /// `(expert, n_expert)` for one expert's slice of an `_exps` tensor.
    pub(crate) expert: Option<(usize, usize)>,
}

/// Checks the tensor's type against `rule`, prepares its rows and uploads them.
pub(crate) fn load_checked(
    vk: &Vulkan,
    set: &GgufSet,
    name: &str,
    shape: MatShape,
    rule: &WeightRule<'_>,
) -> Result<Mat, VkError> {
    let info = set
        .tensor_info(name)
        .ok_or_else(|| err(format!("missing tensor {name}")))?;
    if !(rule.allowed)(info.ty) {
        return Err(err(format!(
            "{name}: {:?} is not supported as a {} weight for {} on Vulkan",
            info.ty, rule.role, rule.arch
        )));
    }
    let p = prep_rows(
        set,
        name,
        shape.cols,
        shape.rows,
        shape.base_row,
        shape.expert,
    )?;
    let mat = upload_prepared(vk, name, shape.cols, shape.rows, p)?;
    if shape.expert.is_none() {
        release_uploaded(set, name);
    }
    Ok(mat)
}

/// Drops the mapped pages of a whole tensor once its bytes are on the device, so a loaded engine does not keep the file
/// resident (advisory: a set without a mapping or a refusing OS is not an error; a later read just re-faults).
///
/// Callers must only pass tensors the mapping is never read for again. Skipped by design: `token_embd.weight`, which
/// the host `embed` reads per token (also when it is the tied output head); expert tensors, which a pool reloads from the
/// mapping on a miss; and the host-side attention tensors of `deepseek2`, which the CPU reads each step.
pub(crate) fn release_uploaded(set: &GgufSet, name: &str) {
    if name == "token_embd.weight" {
        return;
    }
    let _ = set.advise_tensor(name, strata_gguf::TensorAdvice::DontNeed);
}

/// The device kind of prepared rows, with the F32 size checked.
pub(crate) fn device_kind(
    name: &str,
    rows: usize,
    cols: usize,
    p: &PreparedMat,
) -> Result<WKind, VkError> {
    Ok(match p.kind {
        PreparedKind::F32 => {
            if p.bytes.len() != rows * cols * 4 {
                return Err(err(format!(
                    "{name}: prepared {} bytes, expected {}",
                    p.bytes.len(),
                    rows * cols * 4
                )));
            }
            WKind::F32
        }
        PreparedKind::Q8_0 => WKind::Q8_0,
        PreparedKind::Quant(k) => WKind::Quant(k),
    })
}

/// Uploads prepared rows as a `rows` by `cols` matrix.
pub(crate) fn upload_prepared(
    vk: &Vulkan,
    name: &str,
    cols: usize,
    rows: usize,
    p: PreparedMat,
) -> Result<Mat, VkError> {
    let kind = device_kind(name, rows, cols, &p)?;
    if p.bytes.is_empty() {
        return Err(err(format!("{name}: prepared no bytes")));
    }
    let buf = vk.weight_buffer(p.bytes.len() as u64)?;
    vk.upload(&buf, &p.bytes)?;
    Ok(Mat {
        buf,
        rows,
        cols,
        kind,
        round: p.round,
    })
}

/// One attention layer's f32 KV buffers on the device.
#[derive(Clone, Copy)]
pub(crate) struct AttnKv<'a> {
    pub(crate) kc: &'a Buffer,
    pub(crate) vc: &'a Buffer,
    /// Values per cell: KV heads times the head dimension.
    pub(crate) width: usize,
}

/// Reads the first `pos` cells of every layer back as a state of attention layers only.
pub(crate) fn download_attn(
    vk: &Vulkan,
    layers: &[AttnKv<'_>],
    pos: usize,
) -> Result<SeqState, VkError> {
    let mut parts: Vec<(&Buffer, u64)> = Vec::new();
    for l in layers {
        let cells = pos * l.width;
        if cells > 0 {
            parts.push((l.kc, (4 * cells) as u64));
            parts.push((l.vc, (4 * cells) as u64));
        }
    }
    let mut got = vk.download_many(&parts)?.into_iter();
    let mut out = Vec::with_capacity(layers.len());
    for l in layers {
        let (k, v) = if pos * l.width > 0 {
            (
                bytes_f32(&got.next().unwrap_or_default()),
                bytes_f32(&got.next().unwrap_or_default()),
            )
        } else {
            (Vec::new(), Vec::new())
        };
        out.push(LayerState::Attn(KvCache {
            format: KvFormat::F32,
            k: KvStore::F32(k),
            v: KvStore::F32(v),
            index: Default::default(),
        }));
    }
    Ok(SeqState {
        pos: pos as u32,
        layers: out,
    })
}

/// The position of `st`, after checking it against the cache and the model's layer count.
pub(crate) fn check_state_shape(
    st: &SeqState,
    n_layer: usize,
    max_ctx: usize,
) -> Result<usize, VkError> {
    let pos = st.pos as usize;
    if pos > max_ctx {
        return Err(err(format!(
            "the state holds {pos} positions, the cache {max_ctx}"
        )));
    }
    if st.layers.len() != n_layer {
        return Err(err(format!(
            "the state has {} layers, the model {n_layer}",
            st.layers.len()
        )));
    }
    Ok(pos)
}

/// Layer `il` as an attention cache of `pos` cells of `width` values, without indexer keys.
pub(crate) fn check_attn_layer(
    il: usize,
    ls: &LayerState,
    pos: usize,
    width: usize,
) -> Result<&KvCache, VkError> {
    let LayerState::Attn(c) = ls else {
        return Err(err(format!("layer {il} is not an attention cache")));
    };
    if c.index.dim != 0 || !c.index.raw.is_empty() || !c.index.pooled.is_empty() {
        return Err(err(format!(
            "attention layer {il} carries indexer keys this model has no use for"
        )));
    }
    let n = pos * width;
    if c.k.as_f32().len() != n || c.v.as_f32().len() != n {
        return Err(err(format!(
            "the KV of attention layer {il} does not hold {pos} cells of {width}"
        )));
    }
    Ok(c)
}

/// Writes one checked layer's cache to its buffers; an empty state clears them.
pub(crate) fn upload_kv(
    vk: &Vulkan,
    kc: &Buffer,
    vc: &Buffer,
    c: &KvCache,
    pos: usize,
) -> Result<(), VkError> {
    if pos == 0 {
        vk.fill_zero(kc)?;
        vk.fill_zero(vc)?;
    } else {
        vk.upload(kc, &f32s(&c.k.as_f32()))?;
        vk.upload(vc, &f32s(&c.v.as_f32()))?;
    }
    Ok(())
}

/// Installs a state of attention layers only and returns its position. Every layer is checked before the first is
/// written.
pub(crate) fn install_attn(
    vk: &Vulkan,
    layers: &[AttnKv<'_>],
    st: &SeqState,
    max_ctx: usize,
) -> Result<usize, VkError> {
    let pos = check_state_shape(st, layers.len(), max_ctx)?;
    let checked = layers
        .iter()
        .zip(&st.layers)
        .enumerate()
        .map(|(il, (l, ls))| check_attn_layer(il, ls, pos, l.width))
        .collect::<Result<Vec<_>, _>>()?;
    for (l, c) in layers.iter().zip(checked) {
        upload_kv(vk, l.kc, l.vc, c, pos)?;
    }
    Ok(pos)
}

/// Records with `f`, then ends and submits the recording and waits for it; the recorder is freed on every path.
pub(crate) fn submit_with(
    vk: &Vulkan,
    f: impl FnOnce(&mut Recorder) -> Result<(), VkError>,
) -> Result<(), VkError> {
    let mut rec = vk.record()?;
    let res = f(&mut rec)
        .and_then(|()| vk.finish(&rec))
        .and_then(|()| vk.submit(&rec));
    vk.free_recorder(rec);
    res
}

/// The output norm and head of a dense engine, for one position.
pub(crate) struct Head {
    pub(crate) x: Buffer,
    pub(crate) norm: Buffer,
    pub(crate) normed: Buffer,
    pub(crate) output: Mat,
    pub(crate) scratch: ActScratch,
    pub(crate) logits: Buffer,
    /// `logits` as the host reads them: the head's recording copies the row here, so reading needs no submission.
    host: HostBuffer,
    /// Token selection on the device instead of that copy (S05-R014).
    pub(crate) top: TopOut,
}

impl Head {
    /// Loads `output_norm.weight` and takes the already loaded output matrix (`e` columns, one row per token).
    pub(crate) fn load(vk: &Vulkan, set: &GgufSet, output: Mat, e: usize) -> Result<Self, VkError> {
        Self::load_with_norm(vk, set, "output_norm.weight", output, e)
    }

    /// As [`Self::load`] for a file that names its output norm `norm`.
    pub(crate) fn load_with_norm(
        vk: &Vulkan,
        set: &GgufSet,
        norm: &str,
        output: Mat,
        e: usize,
    ) -> Result<Self, VkError> {
        let n_vocab = output.rows;
        Ok(Self {
            x: zero(vk, 4 * e as u64)?,
            norm: vec_f32(vk, set, norm, e)?,
            normed: zero(vk, 4 * e as u64)?,
            scratch: ActScratch::new(vk, e, 1)?,
            logits: zero(vk, 4 * n_vocab as u64)?,
            host: vk.host_readback_mapped(4 * n_vocab as u64)?,
            top: TopOut::new(vk, n_vocab)?,
            output,
        })
    }

    /// The logits of the hidden state `x`.
    pub(crate) fn run(&self, dev: &Dev, x: &[f32], eps: f32) -> Result<Vec<f32>, VkError> {
        dev.vk.upload(&self.x, &f32s(x))?;
        let mut rec = dev.vk.record()?;
        let res = self
            .record_logits(dev, &mut rec, eps)
            .and_then(|()| dev.vk.finish(&rec))
            .and_then(|()| dev.vk.submit(&rec));
        dev.vk.free_recorder(rec);
        res?;
        self.read_logits()
    }

    /// Records the copy of the row at byte `offset` of `hidden` into the head, then the norm and output matrix over it.
    /// Nothing is submitted: the caller ends and submits `rec`, then reads the logits with [`Self::read_logits`].
    /// Ordered after earlier compute writes to `hidden` in the same recording (the copy barriers compute to transfer).
    pub(crate) fn record_rows(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        hidden: &Buffer,
        offset: u64,
        eps: f32,
    ) -> Result<(), VkError> {
        let bytes = 4 * self.output.cols as u64;
        dev.vk.copy_range(
            rec,
            Bind::range(hidden, offset, bytes),
            Bind::all(&self.x),
            bytes,
        );
        dev.vk.barrier(rec);
        self.record_logits(dev, rec, eps)
    }

    /// Records the output norm and the output matrix over `self.x`.
    fn record_logits(&self, dev: &Dev, rec: &mut Recorder, eps: f32) -> Result<(), VkError> {
        self.record_logits_of(dev, rec, &self.x, eps)
    }

    /// Records the output norm and the output matrix over the row in `x`.
    pub(crate) fn record_logits_of(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        x: &Buffer,
        eps: f32,
    ) -> Result<(), VkError> {
        rmsnorm(
            dev.vk,
            rec,
            &dev.pipes.rmsnorm,
            x,
            &self.norm,
            &self.normed,
            self.output.cols,
            1,
            eps,
        )?;
        matvec_rows(
            dev,
            &self.scratch,
            rec,
            &self.output,
            Bind::all(&self.normed),
            Bind::all(&self.logits),
            1,
        )?;
        self.top.record(dev.vk, rec, &self.logits, &self.host)
    }

    /// The logits last written by [`Self::record_rows`] or [`Self::run`] once their submission has finished.
    /// Empty when the recording took candidates instead of the row.
    pub(crate) fn read_logits(&self) -> Result<Vec<f32>, VkError> {
        if self.top.wants() {
            return Ok(Vec::new());
        }
        Ok(bytes_f32(&self.host.read(0, 4 * self.output.rows)?))
    }
}

/// Records the copy of `n` logits to the mapped `host` buffer, after the dispatches that write them.
pub(crate) fn record_logits_readback(
    vk: &Vulkan,
    rec: &mut Recorder,
    logits: &Buffer,
    host: &HostBuffer,
    n: usize,
) {
    let bytes = 4 * n as u64;
    vk.barrier(rec);
    vk.copy_range(
        rec,
        Bind::range(logits, 0, bytes),
        Bind::range(host.buffer(), 0, bytes),
        bytes,
    );
    vk.barrier(rec);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_shared_roles_accept_their_types_and_name_themselves() {
        use GgmlType as T;
        for ty in [
            T::F32,
            T::F16,
            T::Bf16,
            T::Q8_0,
            T::Q4K,
            T::Q5K,
            T::Q6K,
            T::Q5_0,
            // no kernel: dequantised to f32 at upload (Nemotron 3 Nano's shared expert)
            T::Q5_1,
            T::Iq4Xs,
            T::Iq4Nl,
        ] {
            assert!(Role::Matrix.allowed(ty), "{ty:?}");
            assert_eq!(Role::Router.allowed(ty), ty == T::F32, "{ty:?}");
        }
        for ty in [T::Q4_0, T::Iq2Xxs, T::Iq3Xxs] {
            assert!(!Role::Matrix.allowed(ty), "{ty:?}");
        }
        assert_eq!(Role::Matrix.name(), "matrix");
        assert_eq!(Role::Router.name(), "F32 router");
    }

    fn what(r: Result<impl Sized, VkError>) -> String {
        r.err().map(|e| e.what).unwrap_or_default()
    }

    #[test]
    fn token_checks_keep_their_texts() {
        assert!(validate_tokens(&[1, 2], 8, 6, 8).is_ok());
        assert_eq!(what(validate_tokens(&[], 8, 0, 8)), "no tokens");
        assert_eq!(
            what(validate_tokens(&[8], 8, 0, 8)),
            "token 8 outside the vocabulary of 8"
        );
        assert_eq!(
            what(validate_tokens(&[1, 2], 8, 7, 8)),
            "7 + 2 tokens leave the context of 8 cells"
        );
    }

    fn attn(cells: usize) -> LayerState {
        LayerState::Attn(KvCache {
            format: KvFormat::F32,
            k: KvStore::F32(vec![0.0; cells]),
            v: KvStore::F32(vec![0.0; cells]),
            index: Default::default(),
        })
    }

    #[test]
    fn a_state_is_checked_against_the_cache_and_the_layers() {
        let st = SeqState {
            pos: 3,
            layers: vec![attn(6)],
        };
        assert_eq!(check_state_shape(&st, 1, 8).ok(), Some(3));
        assert_eq!(
            what(check_state_shape(&st, 1, 2)),
            "the state holds 3 positions, the cache 2"
        );
        assert_eq!(
            what(check_state_shape(&st, 2, 8)),
            "the state has 1 layers, the model 2"
        );
        assert!(check_attn_layer(0, &st.layers[0], 3, 2).is_ok());
        assert_eq!(
            what(check_attn_layer(0, &st.layers[0], 3, 4)),
            "the KV of attention layer 0 does not hold 3 cells of 4"
        );
    }
}
