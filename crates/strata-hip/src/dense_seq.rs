//! Sequence-state helpers shared by the attention-only HIP models (`qwen3moe`, `qwen2moe`, `mixtral`): position
//! rollback, and the whole sequence as one host [`SeqState`] (device KV read back, CPU tail taken as it is) for slot
//! files and saved sessions (S19-R101/R103 on the HIP path, ADR 0019). The device KV layout is `[cell][n_kv * head_dim]`
//! f32 for keys and for values, the same width the CPU engine's f32 cache uses, so a state round trip is bit-exact.

use strata_engine::attention::{KvCache, KvFormat, KvStore, KvUsage};
use strata_engine::model::{LayerState, SeqState};

use crate::kvfmt::cell_side_bytes;
use crate::{Buffer, Hip, HipError, KvSide, f32_buffer};

/// Rounds a slot's KV values to the side's configured format, exactly as an append does (`kv_store_row`). A windowed
/// cache's host mirror is f32 storage but must hold the same quantised values its ring gets, or a restored sequence
/// differs from the CPU engine and from the same device run without a restore.
fn rounded_rows(hip: &Hip, side: KvSide, values: &[f32], hd: usize) -> Vec<f32> {
    let fmt = hip.side_format(side);
    if fmt == KvFormat::F32 || hd == 0 {
        return values.to_vec();
    }
    KvStore::from_f32(fmt, values, hd).to_f32()
}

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
    pub(crate) fn new(hip: &Hip, context: usize, nkv: usize, hd: usize) -> Result<Self, HipError> {
        let width = nkv * hd;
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
                k: hip.kv_cache_buffer(context, nkv, hd, KvSide::Keys)?,
                v: hip.kv_cache_buffer(context, nkv, hd, KvSide::Values)?,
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

/// The KV bytes a dense device sequence holds after `pos` tokens, by place (S23-R018 `kv_bytes`). The device half counts
/// the written cells of each device layer: a full cache in its stored format (`codes`, as [`crate::Hip::kv_cache_buffer`]
/// allocates it), a windowed ring as f32 (as [`Kv::new`] allocates it). The host half is the window's host mirror (every
/// written cell, f32) plus the CPU tail's attention KV. `host` is present when a window or a CPU tail exists; `device`
/// is always present (the device caches exist for a dense sequence).
pub(crate) fn kv_usage(
    kv: &[KvRef<'_>],
    split: usize,
    pos: usize,
    shape: (usize, usize),
    codes: (i32, i32),
    tail: &SeqState,
    has_tail: bool,
) -> KvUsage {
    let (nkv, hd) = shape;
    let f32_side = (nkv * hd * 4) as u64;
    let mut device = 0u64;
    let mut mirror = 0u64;
    let mut windowed = false;
    for r in kv.iter().take(split) {
        if r.ring > 0 {
            windowed = true;
            device += pos.min(r.ring) as u64 * 2 * f32_side;
            mirror += pos as u64 * 2 * f32_side;
        } else {
            device += pos as u64
                * (cell_side_bytes(codes.0, nkv, hd) + cell_side_bytes(codes.1, nkv, hd));
        }
    }
    KvUsage {
        device: Some(device),
        host: (windowed || has_tail).then(|| mirror + tail.kv_bytes() as u64),
    }
}

/// The device bytes of one attention layer's keys and values after `pos` cells, in the stored format `codes` (as
/// [`crate::Hip::kv_cache_buffer`] allocates it). The recurrent families count their attention layers with it too
/// (S23-R018 `kv_bytes`).
pub(crate) fn kv_cells_bytes(pos: usize, codes: (i32, i32), nkv: usize, hd: usize) -> u64 {
    pos as u64 * (cell_side_bytes(codes.0, nkv, hd) + cell_side_bytes(codes.1, nkv, hd))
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
    hd: usize,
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
                    hip.kv_read(kv[l].k, pos, width / hd, hd)?,
                    hip.kv_read(kv[l].v, pos, width / hd, hd)?,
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
#[allow(clippy::too_many_arguments)]
pub(crate) fn install_state(
    hip: &Hip,
    kv: &[KvRef<'_>],
    split: usize,
    width: usize,
    hd: usize,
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
    // validate every device layer before writing any: a refusal on layer N must not leave layers 0..N written
    // with the new sequence and N.. with the old one (the position is not advanced either)
    for (l, layer) in state.layers.iter().enumerate().take(split) {
        let LayerState::Attn(c) = layer else {
            return Err(HipError::Invalid(format!(
                "layer {l} of the slot is not an attention cache"
            )));
        };
        if c.k.len() != pos * width || c.v.len() != pos * width {
            return Err(HipError::Invalid(format!(
                "layer {l} of the slot holds {} values, expected {}",
                c.k.len(),
                pos * width
            )));
        }
    }
    // the CPU tail keeps the slot's layers: their kind must be the model's, or a later step would index a mixed state
    for (l, layer) in state.layers.iter().enumerate().skip(split) {
        if std::mem::discriminant(layer) != std::mem::discriminant(&tail.layers[l]) {
            return Err(HipError::Invalid(format!(
                "layer {l} of the slot is of the wrong kind"
            )));
        }
    }
    for (l, layer) in state.layers.iter().enumerate().take(split) {
        let LayerState::Attn(c) = layer else {
            return Err(HipError::Invalid(format!(
                "layer {l} of the slot is not an attention cache"
            )));
        };
        let (k, v) = (c.k.to_f32(), c.v.to_f32());
        if let Some((hk, hv)) = kv[l].host {
            // A windowed cache keeps the full history in f32 host memory but rounds every appended cell to the KV format
            // (`kv_store_row`). Installing raw f32 here left the history unquantised, so the restored sequence differed
            // from both the CPU engine's cache and a device run without a restore. Round the rows before writing.
            let k = rounded_rows(hip, KvSide::Keys, &k, hd);
            let v = rounded_rows(hip, KvSide::Values, &v, hd);
            hip.host_write_f32(hk, 0, &k)?;
            hip.host_write_f32(hv, 0, &v)?;
            continue;
        }
        hip.kv_write(kv[l].k, KvSide::Keys, &k, hd)?;
        hip.kv_write(kv[l].v, KvSide::Values, &v, hd)?;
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
