//! The sequence state of the hybrid engines (`granite`, `nemotron`, `lfm2`; ADR 0065 item 7c), over a view of what each
//! layer keeps on the card: reset, read-back, install and the byte counts.

use strata_engine::attention::{KvCache, KvFormat, KvStore};
use strata_engine::deltanet::LinearState;
use strata_engine::model::{LayerState, SeqState};

use crate::qwen35::{bytes_f32, err, f32s};
use crate::seq::{check_attn_layer, check_state_shape, upload_kv};
use crate::{Buffer, VkError, Vulkan};

/// What one layer keeps between tokens.
pub(crate) enum LayerBufs<'a> {
    Attn {
        kc: &'a Buffer,
        vc: &'a Buffer,
    },
    /// A convolution window, and for `Mamba2` the state-space state; each with its length in values.
    Recurrent {
        conv: (&'a Buffer, usize),
        ssm: Option<(&'a Buffer, usize)>,
    },
    Stateless,
}

fn empty_cache() -> LayerState {
    LayerState::Attn(KvCache {
        format: KvFormat::F32,
        k: KvStore::F32(Vec::new()),
        v: KvStore::F32(Vec::new()),
        index: Default::default(),
    })
}

/// Bytes of attention KV over `pos` cells of `width` values.
pub(crate) fn kv_bytes(layers: &[LayerBufs<'_>], pos: usize, width: usize) -> usize {
    let attention = layers
        .iter()
        .filter(|l| matches!(l, LayerBufs::Attn { .. }))
        .count();
    attention * pos * width * 2 * 4
}

/// Bytes of recurrent state.
pub(crate) fn recurrent_bytes(layers: &[LayerBufs<'_>]) -> usize {
    layers
        .iter()
        .map(|l| match l {
            LayerBufs::Recurrent { conv, ssm } => (conv.1 + ssm.map_or(0, |s| s.1)) * 4,
            _ => 0,
        })
        .sum()
}

/// An upper estimate of a session slot's size.
pub(crate) fn slot_estimate(layers: &[LayerBufs<'_>], pos: usize, width: usize) -> usize {
    let recurrent = 8 * recurrent_bytes(layers);
    1024 + pos * 4 + kv_bytes(layers, pos, width) + recurrent
}

/// Zeroes every layer's state.
pub(crate) fn reset(vk: &Vulkan, layers: &[LayerBufs<'_>]) -> Result<(), VkError> {
    for l in layers {
        match l {
            LayerBufs::Attn { kc, vc } => {
                vk.fill_zero(kc)?;
                vk.fill_zero(vc)?;
            }
            LayerBufs::Recurrent { conv, ssm } => {
                vk.fill_zero(conv.0)?;
                if let Some(s) = ssm {
                    vk.fill_zero(s.0)?;
                }
            }
            LayerBufs::Stateless => {}
        }
    }
    Ok(())
}

/// The sequence as the CPU engine's state, with f32 KV.
pub(crate) fn download(
    vk: &Vulkan,
    layers: &[LayerBufs<'_>],
    pos: usize,
    width: usize,
) -> Result<SeqState, VkError> {
    let read = |b: &Buffer, n: usize| -> Result<Vec<f32>, VkError> {
        Ok(bytes_f32(&vk.download(b, (4 * n) as u64)?))
    };
    let mut out = Vec::with_capacity(layers.len());
    for l in layers {
        out.push(match l {
            LayerBufs::Attn { kc, vc } => {
                let cells = pos * width;
                let (k, v) = if cells > 0 {
                    (read(kc, cells)?, read(vc, cells)?)
                } else {
                    (Vec::new(), Vec::new())
                };
                LayerState::Attn(KvCache {
                    format: KvFormat::F32,
                    k: KvStore::F32(k),
                    v: KvStore::F32(v),
                    index: Default::default(),
                })
            }
            LayerBufs::Recurrent { conv, ssm } => LayerState::Linear(LinearState {
                conv: read(conv.0, conv.1)?,
                s: match ssm {
                    Some((b, n)) => read(b, *n)?,
                    None => Vec::new(),
                },
            }),
            LayerBufs::Stateless => empty_cache(),
        });
    }
    Ok(SeqState {
        pos: pos as u32,
        layers: out,
    })
}

/// Installs `st` and returns its position. Every layer is checked before the first is written.
pub(crate) fn install(
    vk: &Vulkan,
    layers: &[LayerBufs<'_>],
    st: &SeqState,
    max_ctx: usize,
    width: usize,
) -> Result<usize, VkError> {
    let pos = check_state_shape(st, layers.len(), max_ctx)?;
    for (il, (layer, ls)) in layers.iter().zip(&st.layers).enumerate() {
        match (layer, ls) {
            (LayerBufs::Recurrent { conv, ssm }, LayerState::Linear(s)) => {
                if s.conv.len() != conv.1 || s.s.len() != ssm.map_or(0, |x| x.1) {
                    return Err(err(match ssm {
                        Some(_) => format!("the Mamba2 state of layer {il} does not fit the shape"),
                        None => format!("the convolution state of layer {il} does not fit"),
                    }));
                }
            }
            (LayerBufs::Attn { .. }, LayerState::Attn(_)) => {
                check_attn_layer(il, ls, pos, width)?;
            }
            (LayerBufs::Stateless, LayerState::Attn(_)) => {
                check_attn_layer(il, ls, 0, 0)?;
            }
            _ => return Err(err(format!("layer {il} has the wrong state kind"))),
        }
    }
    for (layer, ls) in layers.iter().zip(&st.layers) {
        match (layer, ls) {
            (LayerBufs::Recurrent { conv, ssm }, LayerState::Linear(s)) => {
                vk.upload(conv.0, &f32s(&s.conv))?;
                if let Some((b, _)) = ssm {
                    vk.upload(b, &f32s(&s.s))?;
                }
            }
            (LayerBufs::Attn { kc, vc }, LayerState::Attn(c)) => {
                upload_kv(vk, kc, vc, c, pos)?;
            }
            _ => {}
        }
    }
    Ok(pos)
}
