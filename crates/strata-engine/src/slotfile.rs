//! Session snapshot files (spec S10-R004/R006): a prompt's token ids, the sequence state after it and the logits
//! after its last token, in a versioned, checksummed, model-bound format.
//!
//! Layout (little endian): magic `STRATASLOT`, version u8, model id (u32 length + text), kind u8 (1 = qwen35moe,
//! 2 = qwen4exp, 3 to 6 the attention-only MoEs, 7 = deepseek2/deepseek32, 8 = deepseek4, 9 = deepseek41), ids (u32 count + u32s), logits (u32 count + f32s), state, SHA-256 of everything before.
#![allow(
    clippy::unreachable,
    reason = "layer kind and state kind are built together by the same constructor, so the mismatch arms cannot run; the trait and hot-path signatures carry no error (ADR 0040)"
)]

use sha2::{Digest, Sha256};

use crate::attention::{KvCache, KvFormat, KvStore};
use crate::bailingmoe3::BailingMoe3;
use crate::deepseek2::Deepseek2;
use crate::deepseek4::{Deepseek4, Dsv4Flat, Dsv4Layer};
use crate::deepseek41::{Deepseek41, Dsv41Flat, Dsv41Layer};
use crate::deltanet::LinearState;
use crate::gemma4::Gemma4;
use crate::gptoss::GptOss;
use crate::granitehybrid::GraniteHybrid;
use crate::lfm2::Lfm2Moe;
use crate::mixtral::Mixtral;
use crate::model::{LayerState, ModelError, Qwen35Moe, SeqState};
use crate::model4::{Qwen4Exp, SeqState4};
use crate::nemochonk::NemoChonk;
use crate::nemotron_h::NemotronH;
use crate::qwen2moe::Qwen2Moe;
use crate::qwen3moe::Qwen3Moe;

const MAGIC: &[u8] = b"STRATASLOT";
const VERSION: u8 = 3; // 2: attention layers also carry their QSA indexer keys; 3: and may store their KV in its own format (layer tag 2)
/// The oldest version [`Slot::decode`] still reads (a v2 file has only layer tag 1: KV as f32).
const MIN_VERSION: u8 = 2;
/// State kinds, one per architecture. Kinds 1 and 2 predate kinds 3 to 5; the encoding of the attention-only state is
/// the one of `qwen35moe` (position and per-layer `LayerState`s), with no linear layers (S17b-R009, S17c-R010,
/// S17d-R010).
const KIND_QWEN35: u8 = 1;
const KIND_QWEN4: u8 = 2;
const KIND_QWEN3MOE: u8 = 3;
const KIND_QWEN2MOE: u8 = 4;
const KIND_MIXTRAL: u8 = 5;
const KIND_GPTOSS: u8 = 6;
/// `deepseek2` and `deepseek32`: attention layers with a key row of `kv_lora + rope` (+ the indexer key) values per cell and no value
/// side (S17f-R012, S17g-R006).
const KIND_DEEPSEEK2: u8 = 7;
/// `deepseek4`: per layer the raw window and the compressors' pooling rows and blocks (S17h-R012).
const KIND_DEEPSEEK4: u8 = 8;
/// `deepseek41`: per layer the raw window, the open and closed blocks of a compressor, and (layer 0) the token history (S17i-R012).
const KIND_DEEPSEEK41: u8 = 9;
const KIND_BAILINGMOE3: u8 = 10;
const KIND_GRANITEHYBRID: u8 = 11;
const KIND_NEMOTRONH: u8 = 12;
const KIND_LFM2: u8 = 13;
const KIND_GEMMA4: u8 = 14;
const KIND_NEMOCHONK: u8 = 15;

/// Why a session file cannot be used.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum SlotError {
    /// Truncated, checksum mismatch, wrong magic or version.
    #[error("the saved session is damaged or not a session file ({0})")]
    Damaged(String),
    /// Written by another model.
    #[error(
        "the saved session belongs to another model (model fingerprint {found} is not {expected})"
    )]
    WrongModel {
        /// What the file says.
        found: String,
        /// This model.
        expected: String,
    },
    /// Valid file whose state does not fit the model's shape.
    #[error("the saved session does not fit this model: {0}")]
    Mismatch(String),
}

/// A decoded session, not yet bound to a model.
#[derive(Debug)]
pub struct Slot {
    /// Prompt token ids the state was built from.
    pub ids: Vec<u32>,
    /// Logits after the last of them.
    pub logits: Vec<f32>,
    kind: u8,
    state: Vec<u8>,
}

struct W(Vec<u8>);
impl W {
    fn u32(&mut self, v: u32) {
        self.0.extend(v.to_le_bytes());
    }
    /// A length-prefixed array of raw bytes.
    fn bytes(&mut self, v: &[u8]) {
        self.u32(v.len() as u32);
        self.0.extend_from_slice(v);
    }
    /// A length-prefixed array of u16 (f16 bit patterns), little-endian; parallel like [`W::f32s`].
    fn u16s(&mut self, v: &[u16]) {
        use rayon::prelude::*;
        const CHUNK: usize = 1 << 19;
        self.u32(v.len() as u32);
        let at = self.0.len();
        self.0.resize(at + 2 * v.len(), 0);
        let dst = &mut self.0[at..];
        let fill = |d: &mut [u8], s: &[u16]| {
            for (b, x) in d.as_chunks_mut::<2>().0.iter_mut().zip(s) {
                *b = x.to_le_bytes();
            }
        };
        if v.len() < 2 * CHUNK {
            fill(dst, v);
        } else {
            dst.par_chunks_mut(2 * CHUNK)
                .zip(v.par_chunks(CHUNK))
                .for_each(|(d, s)| fill(d, s));
        }
    }
    /// A length-prefixed f32 array. A session's KV cache is gigabytes at depth, so large arrays convert in parallel into space
    /// reserved once (an element-by-element `extend` ran at about 1 GB/s).
    fn f32s(&mut self, v: &[f32]) {
        use rayon::prelude::*;
        /// Elements per parallel task.
        const CHUNK: usize = 1 << 18;
        self.u32(v.len() as u32);
        let at = self.0.len();
        self.0.resize(at + 4 * v.len(), 0);
        let dst = &mut self.0[at..];
        let fill = |d: &mut [u8], s: &[f32]| {
            for (b, x) in d.as_chunks_mut::<4>().0.iter_mut().zip(s) {
                *b = x.to_le_bytes();
            }
        };
        if v.len() < 2 * CHUNK {
            fill(dst, v);
        } else {
            dst.par_chunks_mut(4 * CHUNK)
                .zip(v.par_chunks(CHUNK))
                .for_each(|(d, s)| fill(d, s));
        }
    }
}

struct R<'a>(&'a [u8]);
impl R<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8], SlotError> {
        if self.0.len() < n {
            return Err(SlotError::Damaged("ends early".into()));
        }
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        Ok(a)
    }
    fn array<const N: usize>(&mut self) -> Result<[u8; N], SlotError> {
        self.take(N)?
            .try_into()
            .map_err(|_| SlotError::Damaged("ends early".into()))
    }
    fn u32(&mut self) -> Result<u32, SlotError> {
        Ok(u32::from_le_bytes(self.array()?))
    }
    fn u8(&mut self) -> Result<u8, SlotError> {
        Ok(self.take(1)?[0])
    }
    fn bytes(&mut self) -> Result<Vec<u8>, SlotError> {
        let n = self.u32()? as usize;
        Ok(self.take(n)?.to_vec())
    }
    fn u16s(&mut self) -> Result<Vec<u16>, SlotError> {
        use rayon::prelude::*;
        const CHUNK: usize = 1 << 19;
        let n = self.u32()? as usize;
        let raw = self.take(
            n.checked_mul(2)
                .ok_or_else(|| SlotError::Damaged("length".into()))?,
        )?;
        let mut out = vec![0u16; n];
        let fill = |d: &mut [u16], s: &[u8]| {
            for (o, c) in d.iter_mut().zip(s.as_chunks::<2>().0) {
                *o = u16::from_le_bytes(*c);
            }
        };
        if n < 2 * CHUNK {
            fill(&mut out, raw);
        } else {
            out.par_chunks_mut(CHUNK)
                .zip(raw.par_chunks(2 * CHUNK))
                .for_each(|(d, s)| fill(d, s));
        }
        Ok(out)
    }
    fn f32s(&mut self) -> Result<Vec<f32>, SlotError> {
        use rayon::prelude::*;
        /// Elements per parallel task.
        const CHUNK: usize = 1 << 18;
        let n = self.u32()? as usize;
        let raw = self.take(
            n.checked_mul(4)
                .ok_or_else(|| SlotError::Damaged("length".into()))?,
        )?;
        // a restored session's KV is gigabytes at depth: convert in parallel, into zeroed pages that the worker threads touch
        let mut out = vec![0f32; n];
        let fill = |d: &mut [f32], s: &[u8]| {
            for (o, c) in d.iter_mut().zip(s.as_chunks::<4>().0) {
                *o = f32::from_le_bytes(*c);
            }
        };
        if n < 2 * CHUNK {
            fill(&mut out, raw);
        } else {
            out.par_chunks_mut(CHUNK)
                .zip(raw.par_chunks(4 * CHUNK))
                .for_each(|(d, s)| fill(d, s));
        }
        Ok(out)
    }
}

/// One side of a KV cache in its own format (layer tag 2): a variant byte, then the variant's arrays.
fn store_to(w: &mut W, s: &KvStore) {
    match s {
        KvStore::F32(v) => {
            w.0.push(0);
            w.f32s(v);
        }
        KvStore::F16(v) => {
            w.0.push(1);
            w.u16s(v);
        }
        KvStore::Int8 { q, scales } => {
            w.0.push(2);
            // an i8 as its byte, through the same bulk path as the Q4 bytes
            let b: Vec<u8> = q.iter().map(|&x| x as u8).collect();
            w.bytes(&b);
            w.f32s(scales);
        }
        KvStore::Q4 { q, scales, row_len } => {
            w.0.push(3);
            w.u32(*row_len as u32);
            w.bytes(q);
            w.f32s(scales);
        }
    }
}

/// The inverse of [`store_to`], checked against the layer's row width `row` (the shape of every variant, so a damaged file cannot
/// build a store whose `len()` or dequantisation would panic).
fn store_from(r: &mut R, row: usize) -> Result<KvStore, SlotError> {
    let bad = |m: &str| Err(SlotError::Damaged(m.into()));
    match r.u8()? {
        0 => Ok(KvStore::F32(r.f32s()?)),
        1 => Ok(KvStore::F16(r.u16s()?)),
        2 => {
            let q: Vec<i8> = r.bytes()?.into_iter().map(|x| x as i8).collect();
            let scales = r.f32s()?;
            if row == 0 || q.len() != scales.len() * row {
                return bad("an int8 KV store is not whole rows with one scale each");
            }
            Ok(KvStore::Int8 { q, scales })
        }
        3 => {
            let row_len = r.u32()? as usize;
            let q = r.bytes()?;
            let scales = r.f32s()?;
            if row == 0 || row_len != row || q.len() != scales.len() * row_len.div_ceil(2) {
                return bad("a 4-bit KV store is not whole rows with one scale each");
            }
            Ok(KvStore::Q4 { q, scales, row_len })
        }
        v => Err(SlotError::Damaged(format!("unknown KV store variant {v}"))),
    }
}

/// Whether `k` and `v` are the stores a cache of `format` holds (F32/F16/Int8/Q4: both sides the same; K8V4: int8 keys, 4-bit values).
fn stores_match(format: KvFormat, k: &KvStore, v: &KvStore) -> bool {
    matches!(
        (format, k, v),
        (KvFormat::F32, KvStore::F32(_), KvStore::F32(_))
            | (KvFormat::F16, KvStore::F16(_), KvStore::F16(_))
            | (KvFormat::Int8, KvStore::Int8 { .. }, KvStore::Int8 { .. })
            | (KvFormat::Q4, KvStore::Q4 { .. }, KvStore::Q4 { .. })
            | (KvFormat::K8V4, KvStore::Int8 { .. }, KvStore::Q4 { .. })
    )
}

fn layers_to(w: &mut W, layers: &[LayerState]) {
    // reserve the body once: growing a multi-gigabyte buffer by doubling copies it several times
    let hint: usize = layers
        .iter()
        .map(|l| match l {
            LayerState::Linear(s) => 4 * (s.conv.len() + s.s.len()) + 16,
            LayerState::Attn(k) => {
                let side = |s: &KvStore| match s {
                    KvStore::F32(v) => 4 * v.len(),
                    KvStore::F16(v) => 2 * v.len(),
                    KvStore::Int8 { q, scales } => q.len() + 4 * scales.len(),
                    KvStore::Q4 { q, scales, .. } => q.len() + 4 * scales.len(),
                };
                side(&k.k) + side(&k.v) + 4 * (k.index.raw.len() + k.index.pooled.len()) + 64
            }
            _ => 0,
        })
        .sum();
    w.0.reserve(hint + 64);
    w.u32(layers.len() as u32);
    for l in layers {
        match l {
            LayerState::Linear(s) => {
                w.0.push(0);
                w.f32s(&s.conv);
                w.f32s(&s.s);
            }
            LayerState::Attn(k) => {
                // tag 2: the stores in their own format (f16 is half the bytes of the f32 form, int8 a quarter, 4-bit an eighth; the
                // round trip is exact). Tag 1, the f32 form, is still read.
                w.0.push(2);
                w.0.push(match k.format {
                    KvFormat::F32 => 0,
                    KvFormat::F16 => 1,
                    KvFormat::Int8 => 2,
                    KvFormat::Q4 => 3,
                    KvFormat::K8V4 => 4,
                });
                store_to(w, &k.k);
                store_to(w, &k.v);
                w.u32(k.index.dim as u32);
                w.u32(k.index.ratio as u32);
                w.f32s(&k.index.raw);
                w.f32s(&k.index.pooled);
            }
            // the server refuses to save a deepseek4 session before it gets here (S17h-U3)
            LayerState::Dsv4(_) => unreachable!("deepseek4 sessions have no slot-file layout"),
            LayerState::Dsv41(_) => unreachable!("deepseek41 sessions use their own encoder"),
        }
    }
}

fn layers_from(r: &mut R, row_len: usize) -> Result<Vec<LayerState>, SlotError> {
    layers_from_with(r, |_| row_len)
}

/// As [`layers_from`], with a row width per layer (models whose layers differ, such as gemma4's sliding and full
/// attention layers): a quantised KV store's scale rows are built with the width the live cache uses.
fn layers_from_with(
    r: &mut R,
    row_len: impl Fn(usize) -> usize,
) -> Result<Vec<LayerState>, SlotError> {
    let n = r.u32()? as usize;
    layers_from_n(r, n, row_len)
}

/// As [`layers_from_with`], with the layer count already read and checked by the caller (a per-layer width closure may
/// index the model's layer list, so the count must match before it runs).
fn layers_from_n(
    r: &mut R,
    n: usize,
    row_len: impl Fn(usize) -> usize,
) -> Result<Vec<LayerState>, SlotError> {
    let mut out = Vec::new();
    for i in 0..n {
        let layer_row = row_len(i);
        out.push(match r.u8()? {
            0 => LayerState::Linear(LinearState {
                conv: r.f32s()?,
                s: r.f32s()?,
            }),
            tag @ (1 | 2) => {
                let format = match r.u8()? {
                    0 => KvFormat::F32,
                    1 => KvFormat::F16,
                    2 => KvFormat::Int8,
                    3 => KvFormat::Q4,
                    4 => KvFormat::K8V4,
                    f => return Err(SlotError::Damaged(format!("unknown KV format {f}"))),
                };
                if tag == 2 {
                    let (k, v) = (store_from(r, layer_row)?, store_from(r, layer_row)?);
                    if !stores_match(format, &k, &v) {
                        return Err(SlotError::Damaged(
                            "the KV stores do not match the cache format".into(),
                        ));
                    }
                    let (dim, ratio) = (r.u32()? as usize, r.u32()? as usize);
                    let (raw, pooled) = (r.f32s()?, r.f32s()?);
                    let consistent = if dim == 0 {
                        ratio == 0 && raw.is_empty() && pooled.is_empty()
                    } else {
                        ratio > 0
                            && raw.len().is_multiple_of(dim)
                            && pooled.len() == raw.len() / dim / ratio * dim
                    };
                    if !consistent {
                        return Err(SlotError::Damaged("indexer keys do not add up".into()));
                    }
                    out.push(
                        KvCache {
                            format,
                            k,
                            v,
                            index: crate::qsa::IndexCache {
                                dim,
                                ratio,
                                raw,
                                pooled,
                            },
                        }
                        .into_layer(),
                    );
                    continue;
                }
                let (k, v) = (r.f32s()?, r.f32s()?);
                // a quantised store's `len()` counts whole rows (Q4) or derives its row from the scales (Int8): a
                // short tail would become a phantom cell or panic in `to_f32`. F32/F16 are exact, and the shape
                // check below reports their mismatch as `Mismatch` (a foreign architecture).
                let quantised = matches!(format, KvFormat::Int8 | KvFormat::Q4 | KvFormat::K8V4);
                if quantised
                    && (layer_row == 0
                        || !k.len().is_multiple_of(layer_row)
                        || !v.len().is_multiple_of(layer_row))
                {
                    return Err(SlotError::Damaged(
                        "the KV values are not a whole number of rows".into(),
                    ));
                }
                let (dim, ratio) = (r.u32()? as usize, r.u32()? as usize);
                let (raw, pooled) = (r.f32s()?, r.f32s()?);
                let consistent = if dim == 0 {
                    ratio == 0 && raw.is_empty() && pooled.is_empty()
                } else {
                    ratio > 0
                        && raw.len().is_multiple_of(dim)
                        && pooled.len() == raw.len() / dim / ratio * dim
                };
                if !consistent {
                    return Err(SlotError::Damaged("indexer keys do not add up".into()));
                }
                KvCache {
                    format,
                    k: KvStore::from_f32(format, &k, layer_row),
                    v: KvStore::values_from_f32(format, &v, layer_row),
                    index: crate::qsa::IndexCache {
                        dim,
                        ratio,
                        raw,
                        pooled,
                    },
                }
                .into_layer()
            }
            t => return Err(SlotError::Damaged(format!("unknown layer tag {t}"))),
        });
    }
    Ok(out)
}

trait IntoLayer {
    fn into_layer(self) -> LayerState;
}
impl IntoLayer for KvCache {
    fn into_layer(self) -> LayerState {
        LayerState::Attn(self)
    }
}

/// Checks a position-and-layers state against the model's shape directly: the layer count and every layer an
/// attention cache of `pos` cells of `kv_dim` values (S19-R103, the device engines' binding).
fn check_shape(
    got: &[LayerState],
    n_layer: usize,
    pos: u32,
    kv_dim: usize,
) -> Result<(), SlotError> {
    let bad = |m: String| Err(SlotError::Mismatch(m));
    if got.len() != n_layer {
        return bad(format!("{} layers, the model has {n_layer}", got.len()));
    }
    for (i, g) in got.iter().enumerate() {
        match g {
            LayerState::Attn(a)
                if a.k.len() == a.v.len()
                    && a.k.len() == pos as usize * kv_dim
                    && (a.index.dim == 0 || a.index.cells() == pos as usize) => {}
            _ => return bad(format!("layer {i} has the wrong kind or size")),
        }
    }
    Ok(())
}

/// Checks `got` has the structure of a fresh state and consistent attention lengths.
fn check_layers(
    got: &[LayerState],
    fresh: &[LayerState],
    pos: u32,
    kv_dim: usize,
) -> Result<(), SlotError> {
    let bad = |m: String| Err(SlotError::Mismatch(m));
    if got.len() != fresh.len() {
        return bad(format!(
            "{} layers, the model has {}",
            got.len(),
            fresh.len()
        ));
    }
    for (i, (g, f)) in got.iter().zip(fresh).enumerate() {
        match (g, f) {
            (LayerState::Linear(a), LayerState::Linear(b))
                if a.conv.len() == b.conv.len() && a.s.len() == b.s.len() => {}
            (LayerState::Attn(a), LayerState::Attn(_))
                if a.k.len() == a.v.len()
                    && a.k.len() == pos as usize * kv_dim
                    && (a.index.dim == 0 || a.index.cells() == pos as usize) => {}
            _ => return bad(format!("layer {i} has the wrong kind or size")),
        }
    }
    Ok(())
}

fn header(model_id: &str, kind: u8, ids: &[u32], logits: &[f32]) -> W {
    let mut w = W(Vec::new());
    w.0.extend(MAGIC);
    w.0.push(VERSION);
    w.u32(model_id.len() as u32);
    w.0.extend(model_id.as_bytes());
    w.0.push(kind);
    w.u32(ids.len() as u32);
    ids.iter().for_each(|i| w.u32(*i));
    w.f32s(logits);
    w
}

/// Bytes of the body hashed per task by [`body_sum`].
const SUM_CHUNK: usize = 4 << 20;

/// The trailer of a slot: SHA-256 over a domain tag and the SHA-256 of every 4 MiB chunk of the body (the chunks hash in
/// parallel: a recurrent session is 150+ MB, and one thread hashing it took about 0.1 s per save). Files written before
/// this form carry the plain SHA-256 of the body; [`Slot::decode`] still accepts them.
fn body_sum(body: &[u8]) -> [u8; 32] {
    use rayon::prelude::*;
    let parts: Vec<[u8; 32]> = body
        .par_chunks(SUM_CHUNK)
        .map(|c| Sha256::digest(c).into())
        .collect();
    let mut h = Sha256::new();
    h.update(b"STRATASLOT-CHUNKED-SHA256");
    for p in &parts {
        h.update(p);
    }
    h.finalize().into()
}

fn seal(mut w: W) -> Vec<u8> {
    let sum = body_sum(&w.0);
    w.0.extend(sum);
    w.0
}

impl Slot {
    /// Encodes a `qwen35moe` session.
    #[must_use]
    pub fn encode_qwen35(model_id: &str, ids: &[u32], st: &SeqState, logits: &[f32]) -> Vec<u8> {
        Self::encode_seq(model_id, KIND_QWEN35, ids, st, logits)
    }

    /// Encodes a `qwen3moe` session (S17b-R009): its state is the attention-only [`SeqState`].
    #[must_use]
    pub fn encode_qwen3(model_id: &str, ids: &[u32], st: &SeqState, logits: &[f32]) -> Vec<u8> {
        Self::encode_seq(model_id, KIND_QWEN3MOE, ids, st, logits)
    }

    /// Encodes a `qwen2moe` session (S17c-R010): its state is the attention-only [`SeqState`].
    #[must_use]
    pub fn encode_qwen2(model_id: &str, ids: &[u32], st: &SeqState, logits: &[f32]) -> Vec<u8> {
        Self::encode_seq(model_id, KIND_QWEN2MOE, ids, st, logits)
    }

    /// Encodes a Mixtral session (S17d-R010): its state is the attention-only [`SeqState`].
    #[must_use]
    pub fn encode_mixtral(model_id: &str, ids: &[u32], st: &SeqState, logits: &[f32]) -> Vec<u8> {
        Self::encode_seq(model_id, KIND_MIXTRAL, ids, st, logits)
    }

    /// Encodes a `bailingmoe3` session (S17-R010): recurrent layers and MLA caches of latent rows.
    #[must_use]
    pub fn encode_bailingmoe3(
        model_id: &str,
        ids: &[u32],
        st: &SeqState,
        logits: &[f32],
    ) -> Vec<u8> {
        Self::encode_seq(model_id, KIND_BAILINGMOE3, ids, st, logits)
    }

    /// Encodes a `granitehybrid` session (S17-R011): recurrent layers and attention caches.
    #[must_use]
    pub fn encode_granitehybrid(
        model_id: &str,
        ids: &[u32],
        st: &SeqState,
        logits: &[f32],
    ) -> Vec<u8> {
        Self::encode_seq(model_id, KIND_GRANITEHYBRID, ids, st, logits)
    }

    /// Encodes a `nemotron_h_moe` session (S17-R011): recurrent layers and attention caches.
    #[must_use]
    pub fn encode_nemotron_h(
        model_id: &str,
        ids: &[u32],
        st: &SeqState,
        logits: &[f32],
    ) -> Vec<u8> {
        Self::encode_seq(model_id, KIND_NEMOTRONH, ids, st, logits)
    }

    /// Encodes a `nemochonk` session (S26): recurrent layers and attention caches with their indexer keys.
    #[must_use]
    pub fn encode_nemochonk(model_id: &str, ids: &[u32], st: &SeqState, logits: &[f32]) -> Vec<u8> {
        Self::encode_seq(model_id, KIND_NEMOCHONK, ids, st, logits)
    }

    /// Encodes an `lfm2moe` session (S17-R012): convolution windows and attention caches.
    #[must_use]
    pub fn encode_lfm2(model_id: &str, ids: &[u32], st: &SeqState, logits: &[f32]) -> Vec<u8> {
        Self::encode_seq(model_id, KIND_LFM2, ids, st, logits)
    }

    /// Encodes a `gemma4` session (S17-R013): an attention cache per layer, of that layer's row width.
    #[must_use]
    pub fn encode_gemma4(model_id: &str, ids: &[u32], st: &SeqState, logits: &[f32]) -> Vec<u8> {
        Self::encode_seq(model_id, KIND_GEMMA4, ids, st, logits)
    }

    /// Encodes a `gpt-oss` session (S17e-R009): its state is the attention-only [`SeqState`].
    #[must_use]
    pub fn encode_gptoss(model_id: &str, ids: &[u32], st: &SeqState, logits: &[f32]) -> Vec<u8> {
        Self::encode_seq(model_id, KIND_GPTOSS, ids, st, logits)
    }

    /// Encodes a `deepseek2` / `deepseek32` session (S17f-R012): its state is the attention-only [`SeqState`] with key rows only.
    #[must_use]
    pub fn encode_deepseek2(model_id: &str, ids: &[u32], st: &SeqState, logits: &[f32]) -> Vec<u8> {
        Self::encode_seq(model_id, KIND_DEEPSEEK2, ids, st, logits)
    }

    /// Encodes a `deepseek4` session (S17h-R012): per layer the raw window, the pooling rows and the closed blocks.
    #[must_use]
    pub fn encode_deepseek4(model_id: &str, ids: &[u32], st: &SeqState, logits: &[f32]) -> Vec<u8> {
        let mut w = header(model_id, KIND_DEEPSEEK4, ids, logits);
        w.u32(st.pos);
        w.u32(st.layers.len() as u32);
        for l in &st.layers {
            let LayerState::Dsv4(l) = l else {
                unreachable!("a deepseek4 state holds only Dsv4 layers")
            };
            let f = l.to_flat();
            w.f32s(&f.raw);
            for c in [&f.comp, &f.lid] {
                w.u32(c.first_pos);
                w.f32s(&c.kv);
                w.f32s(&c.score);
                w.f32s(&c.blocks);
            }
        }
        seal(w)
    }

    /// Encodes a `deepseek41` session (S17i-R012): per layer the raw window, the open block's rows, the closed blocks and the
    /// token history of the n-gram hash.
    #[must_use]
    pub fn encode_deepseek41(
        model_id: &str,
        ids: &[u32],
        st: &SeqState,
        logits: &[f32],
    ) -> Vec<u8> {
        let mut w = header(model_id, KIND_DEEPSEEK41, ids, logits);
        w.u32(st.pos);
        w.u32(st.layers.len() as u32);
        for l in &st.layers {
            let LayerState::Dsv41(l) = l else {
                unreachable!("a deepseek41 state holds only Dsv41 layers")
            };
            let f = l.to_flat();
            w.f32s(&f.raw);
            w.f32s(&f.pend_kv);
            w.f32s(&f.pend_score);
            w.f32s(&f.rows);
            w.u32(f.hist.len() as u32);
            for t in &f.hist {
                w.u32(*t);
            }
        }
        seal(w)
    }

    /// Encodes a `qwen4exp` session.
    #[must_use]
    pub fn encode_qwen4(model_id: &str, ids: &[u32], st: &SeqState4, logits: &[f32]) -> Vec<u8> {
        let mut w = header(model_id, KIND_QWEN4, ids, logits);
        w.u32(st.pos);
        layers_to(&mut w, &st.layers);
        w.f32s(&st.ple_hist);
        w.u32(st.prev.len() as u32);
        for p in &st.prev {
            w.0.extend(p.to_le_bytes());
        }
        seal(w)
    }

    /// Encodes a state that is a position and per-layer [`LayerState`]s (kinds 1 and 3 to 5).
    fn encode_seq(model_id: &str, kind: u8, ids: &[u32], st: &SeqState, logits: &[f32]) -> Vec<u8> {
        let mut w = header(model_id, kind, ids, logits);
        w.u32(st.pos);
        layers_to(&mut w, &st.layers);
        seal(w)
    }

    /// Verifies checksum, version and model, and reads the header.
    ///
    /// # Errors
    /// [`SlotError::Damaged`] or [`SlotError::WrongModel`].
    pub fn decode(bytes: &[u8], model_id: &str) -> Result<Self, SlotError> {
        if bytes.len() < MAGIC.len() + 1 + 32 || !bytes.starts_with(MAGIC) {
            return Err(SlotError::Damaged("wrong magic".into()));
        }
        let (body, sum) = bytes.split_at(bytes.len() - 32);
        // the chunked trailer, or the plain SHA-256 of the body that earlier versions wrote
        if body_sum(body).as_slice() != sum && Sha256::digest(body).as_slice() != sum {
            return Err(SlotError::Damaged("checksum mismatch".into()));
        }
        let mut r = R(&body[MAGIC.len()..]);
        let version = r.u8()?;
        if !(MIN_VERSION..=VERSION).contains(&version) {
            return Err(SlotError::Damaged(format!(
                "version {version}, expected {MIN_VERSION} to {VERSION}"
            )));
        }
        let n = r.u32()? as usize;
        let found = String::from_utf8_lossy(r.take(n)?).into_owned();
        if found != model_id {
            return Err(SlotError::WrongModel {
                found,
                expected: model_id.to_owned(),
            });
        }
        let kind = r.u8()?;
        let n_ids = r.u32()? as usize;
        let mut ids = Vec::new();
        for _ in 0..n_ids {
            ids.push(r.u32()?);
        }
        let logits = r.f32s()?;
        Ok(Self {
            ids,
            logits,
            kind,
            state: r.0.to_vec(),
        })
    }

    /// Binds the state to a `qwen35moe` model, checking its shape.
    ///
    /// # Errors
    /// [`SlotError::Mismatch`].
    pub fn into_qwen35(self, m: &Qwen35Moe) -> Result<SeqState, SlotError> {
        self.into_seq(KIND_QWEN35, m.hp.head_dim, m.hp.n_head_kv, m.new_state())
    }

    /// Binds the state to a `qwen3moe` model, checking its shape (S17b-R009).
    ///
    /// # Errors
    /// [`SlotError::Mismatch`].
    pub fn into_qwen3(self, m: &Qwen3Moe) -> Result<SeqState, SlotError> {
        self.into_seq(KIND_QWEN3MOE, m.hp.head_dim, m.hp.n_head_kv, m.new_state())
    }

    /// Binds the state to a `qwen2moe` model, checking its shape (S17c-R010).
    ///
    /// # Errors
    /// [`SlotError::Mismatch`].
    pub fn into_qwen2(self, m: &Qwen2Moe) -> Result<SeqState, SlotError> {
        self.into_seq(KIND_QWEN2MOE, m.hp.head_dim, m.hp.n_head_kv, m.new_state())
    }

    /// Binds the state to a Mixtral model, checking its shape (S17d-R010).
    ///
    /// # Errors
    /// [`SlotError::Mismatch`].
    pub fn into_mixtral(self, m: &Mixtral) -> Result<SeqState, SlotError> {
        self.into_seq(KIND_MIXTRAL, m.hp.head_dim, m.hp.n_head_kv, m.new_state())
    }

    /// Binds the state to a `gpt-oss` model, checking its shape (S17e-R009).
    ///
    /// # Errors
    /// [`SlotError::Mismatch`].
    pub fn into_gptoss(self, m: &GptOss) -> Result<SeqState, SlotError> {
        self.into_seq(KIND_GPTOSS, m.hp.head_dim, m.hp.n_head_kv, m.new_state())
    }

    /// As [`Slot::into_qwen3`], with the model's shape given instead of a CPU model (`n_layer`, `head_dim` and
    /// `n_head_kv`). The device engines bind a restored session with these numbers (S19-R103).
    ///
    /// # Errors
    /// [`SlotError::Mismatch`].
    pub fn into_qwen3_shape(
        self,
        n_layer: usize,
        head_dim: usize,
        n_head_kv: usize,
    ) -> Result<SeqState, SlotError> {
        self.into_seq_shape(KIND_QWEN3MOE, n_layer, head_dim, n_head_kv)
    }

    /// As [`Slot::into_qwen3_shape`] for `qwen2moe`.
    ///
    /// # Errors
    /// [`SlotError::Mismatch`].
    pub fn into_qwen2_shape(
        self,
        n_layer: usize,
        head_dim: usize,
        n_head_kv: usize,
    ) -> Result<SeqState, SlotError> {
        self.into_seq_shape(KIND_QWEN2MOE, n_layer, head_dim, n_head_kv)
    }

    /// As [`Slot::into_qwen3_shape`] for Mixtral.
    ///
    /// # Errors
    /// [`SlotError::Mismatch`].
    pub fn into_mixtral_shape(
        self,
        n_layer: usize,
        head_dim: usize,
        n_head_kv: usize,
    ) -> Result<SeqState, SlotError> {
        self.into_seq_shape(KIND_MIXTRAL, n_layer, head_dim, n_head_kv)
    }

    /// The shared decoder of the position-and-layers kinds: the shape comes from a fresh state of the CPU model.
    fn into_seq(
        self,
        kind: u8,
        head_dim: usize,
        n_head_kv: usize,
        fresh: SeqState,
    ) -> Result<SeqState, SlotError> {
        if self.kind != kind {
            return Err(SlotError::Mismatch(
                "it holds another architecture's state".into(),
            ));
        }
        let mut r = R(&self.state);
        let pos = r.u32()?;
        let layers = layers_from(&mut r, head_dim)?;
        check_layers(&layers, &fresh.layers, pos, n_head_kv * head_dim)?;
        if pos as usize != self.ids.len() {
            return Err(SlotError::Mismatch(
                "position and prompt length differ".into(),
            ));
        }
        Ok(SeqState { pos, layers })
    }

    /// As [`Slot::into_seq`], with the model's shape given directly instead of a fresh state: the layer count,
    /// `head_dim` and `n_head_kv`. Every layer must be an attention cache, so this binds the kinds of the
    /// attention-only engines; the device engines use it for a restored session (S19-R103).
    ///
    /// # Errors
    /// [`SlotError::Mismatch`].
    pub fn into_seq_shape(
        self,
        kind: u8,
        n_layer: usize,
        head_dim: usize,
        n_head_kv: usize,
    ) -> Result<SeqState, SlotError> {
        if self.kind != kind {
            return Err(SlotError::Mismatch(
                "it holds another architecture's state".into(),
            ));
        }
        let mut r = R(&self.state);
        let pos = r.u32()?;
        let layers = layers_from(&mut r, head_dim)?;
        check_shape(&layers, n_layer, pos, n_head_kv * head_dim)?;
        if pos as usize != self.ids.len() {
            return Err(SlotError::Mismatch(
                "position and prompt length differ".into(),
            ));
        }
        Ok(SeqState { pos, layers })
    }

    /// Binds the state to a `deepseek2` / `deepseek32` model: every layer a cache of `pos` key rows of the model's row width and an
    /// empty value side.
    ///
    /// # Errors
    /// [`SlotError::Mismatch`] / [`SlotError::Damaged`].
    pub fn into_deepseek2(self, m: &Deepseek2) -> Result<SeqState, SlotError> {
        if self.kind != KIND_DEEPSEEK2 {
            return Err(SlotError::Mismatch(
                "it holds another architecture's state".into(),
            ));
        }
        let width = m.cache_row_width();
        let mut r = R(&self.state);
        let pos = r.u32()?;
        let layers = layers_from(&mut r, width)?;
        if layers.len() != m.hp.n_layer {
            return Err(SlotError::Mismatch(format!(
                "{} layers, the model has {}",
                layers.len(),
                m.hp.n_layer
            )));
        }
        for (i, l) in layers.iter().enumerate() {
            match l {
                LayerState::Attn(a)
                    if a.k.len() == pos as usize * width && a.v.is_empty() && a.index.dim == 0 => {}
                _ => {
                    return Err(SlotError::Mismatch(format!(
                        "layer {i} has the wrong kind or size"
                    )));
                }
            }
        }
        if pos as usize != self.ids.len() {
            return Err(SlotError::Mismatch(
                "position and prompt length differ".into(),
            ));
        }
        Ok(SeqState { pos, layers })
    }

    /// Binds the state to a `bailingmoe3` model: each delta-attention layer a recurrent state of the model's size, each MLA
    /// layer a cache of `pos` latent rows (S17-R010).
    ///
    /// # Errors
    /// [`SlotError::Mismatch`] / [`SlotError::Damaged`].
    pub fn into_bailingmoe3(self, m: &BailingMoe3) -> Result<SeqState, SlotError> {
        if self.kind != KIND_BAILINGMOE3 {
            return Err(SlotError::Mismatch(
                "it holds another architecture's state".into(),
            ));
        }
        let width = m.cache_row_width();
        let mut r = R(&self.state);
        let pos = r.u32()?;
        let layers = layers_from(&mut r, width)?;
        let fresh = m.new_state();
        if layers.len() != fresh.layers.len() {
            return Err(SlotError::Mismatch(format!(
                "{} layers, the model has {}",
                layers.len(),
                fresh.layers.len()
            )));
        }
        for (i, (got, want)) in layers.iter().zip(&fresh.layers).enumerate() {
            let fits = match (got, want) {
                (LayerState::Linear(a), LayerState::Linear(b)) => {
                    a.conv.len() == b.conv.len() && a.s.len() == b.s.len()
                }
                (LayerState::Attn(a), LayerState::Attn(_)) => {
                    a.k.len() == pos as usize * width && a.v.is_empty() && a.index.dim == 0
                }
                _ => false,
            };
            if !fits {
                return Err(SlotError::Mismatch(format!(
                    "layer {i} has the wrong kind or size"
                )));
            }
        }
        if pos as usize != self.ids.len() {
            return Err(SlotError::Mismatch(
                "position and prompt length differ".into(),
            ));
        }
        Ok(SeqState { pos, layers })
    }

    /// Binds the state to a `granitehybrid` model, checking every layer against the model's shape (S17-R011).
    ///
    /// # Errors
    /// [`SlotError::Mismatch`] / [`SlotError::Damaged`].
    pub fn into_granitehybrid(self, m: &GraniteHybrid) -> Result<SeqState, SlotError> {
        // the live cache is written per `n_head_kv * head_dim` row (granitehybrid's `gqa_attend_window`), so a
        // quantised restore must use that width: `head_dim` alone re-quantises every head with kv head 0's scale
        self.into_seq(KIND_GRANITEHYBRID, m.kv_row_width(), 1, m.new_state())
    }

    /// Binds the state to a `nemotron_h_moe` model: a recurrent state per Mamba2 layer, a cache of `pos` rows per attention
    /// layer, and an empty cache for each feed-forward layer (S17-R011).
    ///
    /// # Errors
    /// [`SlotError::Mismatch`] / [`SlotError::Damaged`].
    pub fn into_nemotron_h(self, m: &NemotronH) -> Result<SeqState, SlotError> {
        if self.kind != KIND_NEMOTRONH {
            return Err(SlotError::Mismatch(
                "it holds another architecture's state".into(),
            ));
        }
        let width = m.kv_row_width();
        let mut r = R(&self.state);
        let pos = r.u32()?;
        let layers = layers_from(&mut r, width.max(1))?;
        let fresh = m.new_state();
        if layers.len() != fresh.layers.len() {
            return Err(SlotError::Mismatch(format!(
                "{} layers, the model has {}",
                layers.len(),
                fresh.layers.len()
            )));
        }
        for (i, (got, want)) in layers.iter().zip(&fresh.layers).enumerate() {
            let fits = match (got, want) {
                (LayerState::Linear(a), LayerState::Linear(b)) => {
                    a.conv.len() == b.conv.len() && a.s.len() == b.s.len()
                }
                (LayerState::Attn(a), LayerState::Attn(_)) => {
                    // an attention layer holds `pos` rows of keys and values; a feed-forward layer holds nothing, and
                    // an empty cache there must not pass for a real attention layer's dropped keys
                    if m.is_attention(i) {
                        a.k.len() == pos as usize * width
                            && a.v.len() == a.k.len()
                            && a.index.dim == 0
                    } else {
                        a.k.is_empty() && a.v.is_empty() && a.index.dim == 0
                    }
                }
                _ => false,
            };
            if !fits {
                return Err(SlotError::Mismatch(format!(
                    "layer {i} has the wrong kind or size"
                )));
            }
        }
        if pos as usize != self.ids.len() {
            return Err(SlotError::Mismatch(
                "position and prompt length differ".into(),
            ));
        }
        Ok(SeqState { pos, layers })
    }

    /// Binds the state to a `nemochonk` model, checking every block against the model's shape (S26).
    ///
    /// # Errors
    /// [`SlotError::Mismatch`] / [`SlotError::Damaged`].
    pub fn into_nemochonk(self, m: &NemoChonk) -> Result<SeqState, SlotError> {
        if self.kind != KIND_NEMOCHONK {
            return Err(SlotError::Mismatch(
                "it holds another architecture's state".into(),
            ));
        }
        let width = m.hp.kv_row_width();
        let mut r = R(&self.state);
        let pos = r.u32()?;
        let layers = layers_from(&mut r, width.max(1))?;
        let fresh = m.new_state();
        if layers.len() != fresh.layers.len() {
            return Err(SlotError::Mismatch(format!(
                "{} layers, the model has {}",
                layers.len(),
                fresh.layers.len()
            )));
        }
        for (i, (got, want)) in layers.iter().zip(&fresh.layers).enumerate() {
            let fits = match (got, want) {
                (LayerState::Linear(a), LayerState::Linear(b)) => {
                    a.conv.len() == b.conv.len() && a.s.len() == b.s.len()
                }
                (LayerState::Attn(a), LayerState::Attn(_)) => {
                    // one key row, one value row and one raw indexer key per position, and no pooled ones
                    let ratio = crate::nemochonk::RAW_ONLY_RATIO;
                    a.k.len() == pos as usize * width
                        && a.v.len() == a.k.len()
                        && (pos == 0 || (a.index.dim, a.index.ratio) == (m.hp.idx_dim, ratio))
                        && a.index.pooled.is_empty()
                        && a.index.raw.len() == pos as usize * m.hp.idx_dim
                }
                _ => false,
            };
            if !fits {
                return Err(SlotError::Mismatch(format!(
                    "block {i} has the wrong kind or size"
                )));
            }
        }
        if pos as usize != self.ids.len() {
            return Err(SlotError::Mismatch(
                "position and prompt length differ".into(),
            ));
        }
        Ok(SeqState { pos, layers })
    }

    /// Binds the state to an `lfm2moe` model, checking every layer against the model's shape (S17-R012).
    ///
    /// # Errors
    /// [`SlotError::Mismatch`] / [`SlotError::Damaged`].
    pub fn into_lfm2(self, m: &Lfm2Moe) -> Result<SeqState, SlotError> {
        // as for granitehybrid: the live row width is `n_head_kv * head_dim`, not one head
        self.into_seq(KIND_LFM2, m.kv_row_width(), 1, m.new_state())
    }

    /// Binds the state to a `gemma4` model: every layer a cache of `pos` rows of that layer's width (S17-R013).
    ///
    /// # Errors
    /// [`SlotError::Mismatch`] / [`SlotError::Damaged`].
    pub fn into_gemma4(self, m: &Gemma4) -> Result<SeqState, SlotError> {
        if self.kind != KIND_GEMMA4 {
            return Err(SlotError::Mismatch(
                "it holds another architecture's state".into(),
            ));
        }
        let mut r = R(&self.state);
        let pos = r.u32()?;
        // Check the count before reading any layer: the per-layer width closure indexes the model's own layer list, so
        // a file with more layers than the model must be a `Mismatch`, not an index panic (ADR 0040).
        let n = r.u32()? as usize;
        if n != m.hp.n_layer {
            return Err(SlotError::Mismatch(format!(
                "{n} layers, the model has {}",
                m.hp.n_layer
            )));
        }
        // the cache rows differ between the layer kinds: build each layer's scale rows with its own width (using one
        // global width re-quantises a layer's keys with another layer's scale)
        let layers = layers_from_n(&mut r, n, |i| m.kv_row_width(i))?;
        for (i, l) in layers.iter().enumerate() {
            match l {
                LayerState::Attn(a)
                    if a.k.len() == pos as usize * m.kv_row_width(i)
                        && a.v.len() == a.k.len()
                        && a.index.dim == 0 => {}
                _ => {
                    return Err(SlotError::Mismatch(format!(
                        "layer {i} has the wrong kind or size"
                    )));
                }
            }
        }
        if pos as usize != self.ids.len() {
            return Err(SlotError::Mismatch(
                "position and prompt length differ".into(),
            ));
        }
        Ok(SeqState { pos, layers })
    }

    /// Binds the state to a `deepseek4` model, checking every layer's rows against what `pos` positions leave.
    ///
    /// # Errors
    /// [`SlotError::Mismatch`] / [`SlotError::Damaged`].
    pub fn into_deepseek4(self, m: &Deepseek4) -> Result<SeqState, SlotError> {
        if self.kind != KIND_DEEPSEEK4 {
            return Err(SlotError::Mismatch(
                "it holds another architecture's state".into(),
            ));
        }
        let mut r = R(&self.state);
        let pos = r.u32()?;
        if pos as usize != self.ids.len() {
            return Err(SlotError::Mismatch(
                "position and prompt length differ".into(),
            ));
        }
        let n = r.u32()? as usize;
        if n != m.hp.n_layer {
            return Err(SlotError::Mismatch(format!(
                "{n} layers, the model has {}",
                m.hp.n_layer
            )));
        }
        let mut layers = Vec::with_capacity(n);
        for il in 0..n {
            let raw = r.f32s()?;
            let comp = |r: &mut R| -> Result<_, SlotError> {
                Ok(crate::deepseek4::CompFlat {
                    first_pos: r.u32()?,
                    kv: r.f32s()?,
                    score: r.f32s()?,
                    blocks: r.f32s()?,
                })
            };
            let (c, l) = (comp(&mut r)?, comp(&mut r)?);
            let flat = Dsv4Flat {
                raw,
                comp: c,
                lid: l,
            };
            let layer = Dsv4Layer::from_flat(&flat, m.layer_shape(il), m.hp.n_swa, pos)
                .map_err(|e| SlotError::Mismatch(format!("layer {il}: {e}")))?;
            layers.push(LayerState::Dsv4(layer));
        }
        Ok(SeqState { pos, layers })
    }

    /// Binds the state to a `deepseek41` model, checking every layer against what `pos` positions leave.
    ///
    /// # Errors
    /// [`SlotError::Mismatch`] / [`SlotError::Damaged`].
    pub fn into_deepseek41(self, m: &Deepseek41) -> Result<SeqState, SlotError> {
        if self.kind != KIND_DEEPSEEK41 {
            return Err(SlotError::Mismatch(
                "it holds another architecture's state".into(),
            ));
        }
        let mut r = R(&self.state);
        let pos = r.u32()?;
        if pos as usize != self.ids.len() {
            return Err(SlotError::Mismatch(
                "position and prompt length differ".into(),
            ));
        }
        let n = r.u32()? as usize;
        if n != m.hp.n_layer {
            return Err(SlotError::Mismatch(format!(
                "{n} layers, the model has {}",
                m.hp.n_layer
            )));
        }
        let mut layers = Vec::with_capacity(n);
        for il in 0..n {
            let raw = r.f32s()?;
            let pend_kv = r.f32s()?;
            let pend_score = r.f32s()?;
            let rows = r.f32s()?;
            let n_hist = r.u32()? as usize;
            let hist = (0..n_hist)
                .map(|_| r.u32())
                .collect::<Result<Vec<_>, _>>()?;
            let flat = Dsv41Flat {
                raw,
                pend_kv,
                pend_score,
                rows,
                hist,
            };
            let layer =
                Dsv41Layer::from_flat(&flat, m.layer_shape(il), m.hp.n_swa, pos, m.hp.n_vocab)
                    .map_err(|e| SlotError::Mismatch(format!("layer {il}: {e}")))?;
            layers.push(LayerState::Dsv41(layer));
        }
        Ok(SeqState { pos, layers })
    }

    /// Binds the state to a `qwen4exp` model, checking its shape.
    ///
    /// # Errors
    /// [`SlotError::Mismatch`].
    pub fn into_qwen4(self, m: &Qwen4Exp) -> Result<SeqState4, SlotError> {
        if self.kind != KIND_QWEN4 {
            return Err(SlotError::Mismatch(
                "it holds another architecture's state".into(),
            ));
        }
        let mut r = R(&self.state);
        let pos = r.u32()?;
        let layers = layers_from(&mut r, m.hp.head_dim)?;
        let ple_hist = r.f32s()?;
        let n_prev = r.u32()? as usize;
        let mut prev = Vec::new();
        for _ in 0..n_prev {
            prev.push(i64::from_le_bytes(r.array()?));
        }
        let fresh = m.new_state();
        check_layers(&layers, &fresh.layers, pos, m.hp.n_head_kv * m.hp.head_dim)?;
        if ple_hist.len() != fresh.ple_hist.len() || pos as usize != self.ids.len() {
            return Err(SlotError::Mismatch(
                "PLE history or position do not fit".into(),
            ));
        }
        // the n-gram history is exactly the last `ngram - 1` tokens, and every entry is a token id (S04: a slot with
        // more or alien entries would silently change the hash, and `advance`'s `remove(0)` would grow O(n) work)
        match &m.hp.ple {
            Some(p) => {
                if prev.len() != (pos as usize).min(p.ngram - 1) {
                    return Err(SlotError::Mismatch(format!(
                        "expected {} n-gram history tokens, found {}",
                        (pos as usize).min(p.ngram - 1),
                        prev.len()
                    )));
                }
                if let Some(&t) = prev.iter().find(|&&t| t < 0 || t as usize >= m.hp.n_vocab) {
                    return Err(SlotError::Mismatch(format!(
                        "n-gram history token {t} is outside the vocabulary"
                    )));
                }
            }
            None if !prev.is_empty() => {
                return Err(SlotError::Mismatch(
                    "the state carries n-gram history but the model has no per-layer embedding"
                        .into(),
                ));
            }
            None => {}
        }
        Ok(SeqState4 {
            pos,
            layers,
            ple_hist,
            prev,
        })
    }
}

impl From<SlotError> for ModelError {
    fn from(e: SlotError) -> Self {
        Self::Unsupported(e.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::{R, W, layers_from_with, layers_to};
    use crate::attention::{KvCache, KvFormat, KvStore};
    use crate::deltanet::LinearState;
    use crate::model::LayerState;

    /// The byte layout `f32s` has always written: a u32 count, then each value little-endian.
    fn naive(v: &[f32]) -> Vec<u8> {
        let mut out = (v.len() as u32).to_le_bytes().to_vec();
        for x in v {
            out.extend(x.to_le_bytes());
        }
        out
    }

    #[test]
    fn f32s_writes_the_same_bytes_serially_and_in_parallel() {
        // empty, tiny, just under and over the parallel threshold (2 chunks of 2^18), and a length that is not a chunk multiple
        for n in [
            0usize,
            1,
            7,
            (1 << 19) - 1,
            1 << 19,
            (1 << 19) + 12_345,
            3 << 18,
        ] {
            let v: Vec<f32> = (0..n)
                .map(|i| f32::from_bits((i as u32).wrapping_mul(2_654_435_761)))
                .collect();
            let mut w = W(vec![9, 8, 7]);
            w.f32s(&v);
            w.f32s(&v[..n / 2]);
            let mut want = vec![9u8, 8, 7];
            want.extend(naive(&v));
            want.extend(naive(&v[..n / 2]));
            assert!(w.0 == want, "n = {n}");
            // and back: the reader returns the same values bit for bit (a NaN payload included)
            let mut r = R(&w.0[3..]);
            let a = r.f32s().unwrap();
            let b = r.f32s().unwrap();
            assert!(a.len() == n && b.len() == n / 2, "n = {n}");
            assert!(
                a.iter().zip(&v).all(|(x, y)| x.to_bits() == y.to_bits()),
                "n = {n}"
            );
            assert!(
                b.iter().zip(&v).all(|(x, y)| x.to_bits() == y.to_bits()),
                "n = {n}"
            );
        }
    }

    const ROW: usize = 8;

    fn cache(format: KvFormat, cells: usize) -> KvCache {
        let x = |seed: f32| -> Vec<f32> {
            (0..cells * ROW)
                .map(|i| ((i as f32 + seed) * 0.37).sin() * 3.0)
                .collect()
        };
        KvCache {
            format,
            k: KvStore::from_f32(format, &x(1.0), ROW),
            v: KvStore::values_from_f32(format, &x(7.0), ROW),
            index: Default::default(),
        }
    }

    fn state_layers(format: KvFormat, cells: usize) -> Vec<LayerState> {
        vec![
            LayerState::Linear(LinearState {
                conv: vec![0.5, -1.0, 2.0],
                s: vec![0.25; 5],
            }),
            LayerState::Attn(cache(format, cells)),
        ]
    }

    #[test]
    fn every_kv_format_round_trips_in_its_own_stores_and_bytes() {
        for format in [
            KvFormat::F32,
            KvFormat::F16,
            KvFormat::Int8,
            KvFormat::Q4,
            KvFormat::K8V4,
        ] {
            // 3 cells and 700,000 (above the parallel thresholds of the bulk writers and readers)
            for cells in [3usize, 90_000] {
                let layers = state_layers(format, cells);
                let mut w = W(Vec::new());
                layers_to(&mut w, &layers);
                let mut r = R(&w.0);
                let back = layers_from_with(&mut r, |_| ROW).unwrap();
                assert!(r.0.is_empty(), "{format:?}: bytes left over");
                // the stores come back exactly (same variant, same bytes), so re-encoding gives the same bytes
                let mut w2 = W(Vec::new());
                layers_to(&mut w2, &back);
                assert!(w2.0 == w.0, "{format:?} {cells} cells");
                let (LayerState::Attn(a), LayerState::Attn(b)) = (&layers[1], &back[1]) else {
                    panic!("an attention layer");
                };
                assert_eq!(a.format as u8, b.format as u8);
                assert!(a.k.to_f32() == b.k.to_f32() && a.v.to_f32() == b.v.to_f32());
            }
        }
    }

    #[test]
    fn a_native_f16_slot_is_half_the_f32_form() {
        let layers = state_layers(KvFormat::F16, 4096);
        let mut w = W(Vec::new());
        layers_to(&mut w, &layers);
        let f32_form = 2 * 4 * 4096 * ROW; // k and v as f32 (what tag 1 wrote)
        let native = w.0.len();
        assert!(native < f32_form * 6 / 10, "{native} against {f32_form}");
    }

    #[test]
    fn the_old_f32_layer_form_still_reads() {
        for format in [
            KvFormat::F32,
            KvFormat::F16,
            KvFormat::Int8,
            KvFormat::Q4,
            KvFormat::K8V4,
        ] {
            let c = cache(format, 5);
            // what a version-2 file held: tag 1, the format byte, K and V as f32, the (empty) indexer
            let mut w = W(Vec::new());
            w.u32(1);
            w.0.push(1);
            w.0.push(match format {
                KvFormat::F32 => 0,
                KvFormat::F16 => 1,
                KvFormat::Int8 => 2,
                KvFormat::Q4 => 3,
                KvFormat::K8V4 => 4,
            });
            w.f32s(&c.k.to_f32());
            w.f32s(&c.v.to_f32());
            w.u32(0);
            w.u32(0);
            w.f32s(&[]);
            w.f32s(&[]);
            let mut r = R(&w.0);
            let back = layers_from_with(&mut r, |_| ROW).unwrap();
            let LayerState::Attn(b) = &back[0] else {
                panic!("an attention layer");
            };
            assert!(
                b.k.to_f32() == c.k.to_f32() && b.v.to_f32() == c.v.to_f32(),
                "{format:?}"
            );
        }
    }

    #[test]
    fn a_native_store_that_does_not_fit_its_format_or_rows_is_damaged() {
        let layers = state_layers(KvFormat::Int8, 6);
        let mut w = W(Vec::new());
        layers_to(&mut w, &layers);
        // wrong row width for the int8 store: the scales no longer divide it
        assert!(layers_from_with(&mut R(&w.0), |_| ROW + 1).is_err());
        // a format byte that says f16 over int8 stores
        let at = w.0.windows(2).position(|p| p == [2, 2]).unwrap();
        let mut bad = w.0.clone();
        bad[at + 1] = 1;
        assert!(layers_from_with(&mut R(&bad), |_| ROW).is_err());
        // a truncated file
        assert!(layers_from_with(&mut R(&w.0[..w.0.len() - 9]), |_| ROW).is_err());
    }
}
