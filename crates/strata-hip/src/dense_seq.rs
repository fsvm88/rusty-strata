//! Sequence-state helpers shared by the attention-only HIP models (`qwen3moe`, `qwen2moe`, `mixtral`): position
//! rollback, and the whole sequence as one host [`SeqState`] (device KV read back, CPU tail taken as it is) for slot
//! files and saved sessions (S19-R101/R103 on the HIP path, ADR 0019). The device KV layout is `[cell][n_kv * head_dim]`
//! f32 for keys and for values, the same width the CPU engine's f32 cache uses, so a state round trip is bit-exact.

use strata_engine::attention::{KvCache, KvFormat, KvStore};
use strata_engine::model::{LayerState, SeqState};

use crate::{Buffer, Hip, HipError};

/// One layer's device KV buffers.
pub(crate) struct KvRef<'a> {
    pub k: &'a Buffer,
    pub v: &'a Buffer,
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
            let k = hip.download_f32(kv[l].k, pos * width)?;
            let v = hip.download_f32(kv[l].v, pos * width)?;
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
    for (l, layer) in state.layers.into_iter().enumerate() {
        if l >= split {
            tail.layers[l] = layer;
        }
    }
    tail.pos = pos as u32;
    Ok(())
}
