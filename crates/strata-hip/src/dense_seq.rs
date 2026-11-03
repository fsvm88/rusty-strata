//! Sequence-state helpers shared by the attention-only HIP models (`qwen3moe`, `qwen2moe`, `mixtral`): position
//! rollback, and the whole sequence as one host [`SeqState`] (device KV read back, CPU tail taken as it is) for slot
//! files and saved sessions (S19-R101/R103 on the HIP path, ADR 0019). The device KV layout is `[cell][n_kv * head_dim]`
//! f32 for keys and for values, the same width the CPU engine's f32 cache uses, so a state round trip is bit-exact.

use strata_engine::attention::{KvCache, KvFormat, KvStore};
use strata_engine::model::{LayerState, SeqState};

use crate::{Buffer, Hip, HipError, f32_buffer};

/// One layer's KV cache on the device: the full cache, or (a window) a ring of the newest `ring` cells with the full
/// history mirrored in pinned host memory (`--kv-resident`, S07-R005 on HIP).
pub(crate) struct Kv {
    pub k: Buffer,
    pub v: Buffer,
    /// The host mirror (keys, values) of a windowed cache.
    pub host: Option<(Buffer, Buffer)>,
    /// Ring size in cells; 0 for a full cache.
    pub ring: usize,
}

impl Kv {
    /// A cache for `context` cells of `width` values, windowed when the device has a KV window set.
    pub(crate) fn new(hip: &Hip, context: usize, width: usize) -> Result<Self, HipError> {
        match hip.kv_window() {
            Some(n) if n < context => Ok(Self {
                k: f32_buffer(hip, n * width)?,
                v: f32_buffer(hip, n * width)?,
                host: Some((
                    hip.buffer_host_coherent(context * width * 4)?,
                    hip.buffer_host_coherent(context * width * 4)?,
                )),
                ring: n,
            }),
            _ => Ok(Self {
                k: f32_buffer(hip, context * width)?,
                v: f32_buffer(hip, context * width)?,
                host: None,
                ring: 0,
            }),
        }
    }
}

/// After the position moved back (or a state was installed), the ring must hold the newest `ring` cells before `pos`:
/// the cells come from the host mirror.
pub(crate) fn refill_rings(
    hip: &Hip,
    kv: &[KvRef<'_>],
    split: usize,
    width: usize,
    pos: usize,
) -> Result<(), HipError> {
    for r in kv.iter().take(split) {
        let Some((hk, hv)) = r.host else { continue };
        let from = pos.saturating_sub(r.ring);
        for c in from..pos {
            let at = (c % r.ring) * width;
            for (host, ring) in [(hk, r.k), (hv, r.v)] {
                let cell = hip.host_read_f32(host, c * width, width)?;
                let bytes: Vec<u8> = cell.iter().flat_map(|x| x.to_le_bytes()).collect();
                hip.upload_at(ring, at * 4, &bytes)?;
            }
        }
    }
    Ok(())
}

/// One layer's device KV buffers.
pub(crate) struct KvRef<'a> {
    pub k: &'a Buffer,
    pub v: &'a Buffer,
    pub host: Option<(&'a Buffer, &'a Buffer)>,
    pub ring: usize,
}

/// Rolls the CPU tail's caches back to `n` cells. The device cells past `n` stay dead: attention reads `pos + 1` cells.
pub(crate) fn truncate_cpu(state: &mut SeqState, n: usize, width: usize) {
    for l in &mut state.layers {
        if let LayerState::Attn(c) = l {
            c.truncate(n * width, n);
        }
    }
    state.pos = n as u32;
}

/// The whole sequence as one host state: layers `0..split` read back from the device (`pos` cells), the others taken from
/// the CPU tail.
pub(crate) fn read_state(
    hip: &Hip,
    kv: &[KvRef<'_>],
    split: usize,
    width: usize,
    pos: usize,
    tail: &SeqState,
) -> Result<SeqState, HipError> {
    let mut layers = Vec::with_capacity(tail.layers.len());
    for (l, t) in tail.layers.iter().enumerate() {
        if l < split {
            let (k, v) = match kv[l].host {
                Some((hk, hv)) => (
                    hip.host_read_f32(hk, 0, pos * width)?,
                    hip.host_read_f32(hv, 0, pos * width)?,
                ),
                None => (
                    hip.download_f32(kv[l].k, pos * width)?,
                    hip.download_f32(kv[l].v, pos * width)?,
                ),
            };
            layers.push(LayerState::Attn(KvCache {
                format: KvFormat::F32,
                k: KvStore::from_f32(KvFormat::F32, &k, width),
                v: KvStore::values_from_f32(KvFormat::F32, &v, width),
                index: strata_engine::qsa::IndexCache::default(),
            }));
        } else {
            layers.push(t.clone());
        }
    }
    Ok(SeqState {
        pos: pos as u32,
        layers,
    })
}

/// Installs `state` (from [`read_state`] or a decoded slot): uploads the device layers' cells and replaces the tail's
/// layers. `tail` is a fresh state of the model on entry; the device layers stay empty in it.
pub(crate) fn install_state(
    hip: &Hip,
    kv: &[KvRef<'_>],
    split: usize,
    width: usize,
    context: usize,
    state: SeqState,
    tail: &mut SeqState,
) -> Result<(), HipError> {
    if state.layers.len() != tail.layers.len() {
        return Err(HipError::Invalid(format!(
            "the slot has {} layers, the model {}",
            state.layers.len(),
            tail.layers.len()
        )));
    }
    let pos = state.pos as usize;
    if pos > context {
        return Err(HipError::Invalid(format!(
            "the slot holds {pos} cells, the context is {context}"
        )));
    }
    for (l, layer) in state.layers.iter().enumerate().take(split) {
        let LayerState::Attn(c) = layer else {
            return Err(HipError::Invalid(format!(
                "layer {l} of the slot is not an attention cache"
            )));
        };
        let (k, v) = (c.k.to_f32(), c.v.to_f32());
        if k.len() != pos * width || v.len() != pos * width {
            return Err(HipError::Invalid(format!(
                "layer {l} of the slot holds {} values, expected {}",
                k.len(),
                pos * width
            )));
        }
        if let Some((hk, hv)) = kv[l].host {
            hip.host_write_f32(hk, 0, &k)?;
            hip.host_write_f32(hv, 0, &v)?;
            continue;
        }
        for (buf, data) in [(kv[l].k, &k), (kv[l].v, &v)] {
            let mut bytes = Vec::with_capacity(data.len() * 4);
            for x in data {
                bytes.extend_from_slice(&x.to_le_bytes());
            }
            if !bytes.is_empty() {
                hip.upload_at(buf, 0, &bytes)?;
            }
        }
    }
    refill_rings(hip, kv, split, width, pos)?;
    for (l, layer) in state.layers.into_iter().enumerate() {
        if l >= split {
            tail.layers[l] = layer;
        }
    }
    tail.pos = pos as u32;
    Ok(())
}
