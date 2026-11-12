//! The device MLA decode step shared by the engines that run absorbed multi-head latent attention on the device (ADR 0033, 0035): the
//! latent norm and the rotated rope key written into the layer's cache cell, the query's nope part absorbed per head, the split-cells
//! attention over the latent cache, and the weighted latent expanded per head. (`deepseek2.rs` keeps its own copy for the chunked prefill;
//! the two could be consolidated.)

use strata_gguf::GgufSet;

use crate::mat::{CHUNK_ROWS, Mat};
use crate::{Buffer, Hip, HipError, f32_buffer};

/// A non-owning view of `n` f32 values at `at` values into `b`.
fn view(b: &Buffer, at: usize, n: usize) -> std::mem::ManuallyDrop<Buffer> {
    Buffer::borrowed(
        (b.address() + at * 4) as *mut std::os::raw::c_void,
        n * 4,
        false,
    )
}

/// The scratch of the MLA step: the nope and rotated rope query parts, the absorbed query, the weighted latent, the split attention's
/// partials and the identity head ids.
pub(crate) struct MlaBufs {
    qn: Buffer,
    qpe: Buffer,
    qa: Buffer,
    lat: Buffer,
    parts: Buffer,
    hids: Buffer,
}

impl MlaBufs {
    pub(crate) fn new(
        hip: &Hip,
        (nh, nope, rp, kl): (usize, usize, usize, usize),
        context: usize,
    ) -> Result<Self, HipError> {
        let hids = hip.alloc(nh.max(1) * 4)?;
        let ids: Vec<u8> = (0..nh as i32).flat_map(i32::to_le_bytes).collect();
        hip.upload(&hids, &ids)?;
        Ok(Self {
            qn: f32_buffer(hip, nh * nope)?,
            qpe: f32_buffer(hip, nh * rp)?,
            qa: f32_buffer(hip, nh * kl)?,
            lat: f32_buffer(hip, nh * kl)?,
            parts: f32_buffer(hip, Hip::mla_part_floats(context, 1, nh, kl))?,
            hids,
        })
    }
}

/// One layer's per-head absorbed matrices and the latent norm.
pub(crate) struct DMlaW {
    pub(crate) kv_a_norm: Buffer,
    /// `attn_k_b`: one `kl x nope` matrix per head.
    pub(crate) wk_b: Mat,
    /// `attn_v_b`: one `vd x kl` matrix per head.
    pub(crate) wv_b: Mat,
}

/// Whether layer `il`'s per-head tensors are of a kind and width the native expert-indexed launch runs.
pub(crate) fn per_head_ok(set: &GgufSet, il: usize, nope: usize, kl: usize) -> bool {
    let ok = |name: String, cols: usize| {
        set.tensor_info(&name).is_some_and(|i| {
            Hip::mmvq_ids_supported(i.ty) && cols.is_multiple_of(i.ty.block_elems().max(32))
        })
    };
    ok(format!("blk.{il}.attn_k_b.weight"), nope) && ok(format!("blk.{il}.attn_v_b.weight"), kl)
}

/// The device MLA attention of one token. `q` and `kv` are the token's raw projections (`n_head * (nope + rp)` and `kl + rp`), `att` receives
/// `n_head * vd` values; `kc` is the layer's latent cache (`[cell][kl + rp]` f32).
#[allow(clippy::too_many_arguments)]
pub(crate) fn mla_decode(
    hip: &Hip,
    (nh, nope, rp, kl): (usize, usize, usize, usize),
    eps: f32,
    theta_scale: f32,
    scale: f32,
    b: &MlaBufs,
    w: &DMlaW,
    kc: &Buffer,
    pos: usize,
    (q, kv, att): (&Buffer, &Buffer, &Buffer),
) -> Result<(), HipError> {
    let row = (kl + rp) * pos;
    hip.rms_norm(&view(kv, 0, kl), &w.kv_a_norm, kl, eps, &view(kc, row, kl))?;
    hip.rope(
        &view(kv, kl, rp),
        1,
        rp,
        rp,
        pos as u32,
        theta_scale,
        true,
        &view(kc, row + kl, rp),
    )?;
    hip.mla_q(q, &b.qn, &b.qpe, nh, nope, rp, (pos, 1), theta_scale)?;
    per_head(hip, &w.wk_b, &b.hids, &b.qn, &b.qa, nh)?;
    hip.mla_attention_split(
        &b.qa,
        &b.qpe,
        kc,
        (pos + 1, 1),
        nh,
        (kl, rp),
        &b.parts,
        &b.lat,
        scale,
    )?;
    per_head(hip, &w.wv_b, &b.hids, &b.lat, att, nh)
}

/// `y = m * x` for the `n` head rows of a per-head matrix (expert `h` reads row `h` of `x`), in launches of at most 16 rows.
fn per_head(
    hip: &Hip,
    m: &Mat,
    hids: &Buffer,
    x: &Buffer,
    y: &Buffer,
    n: usize,
) -> Result<(), HipError> {
    let mut at = 0;
    while at < n {
        let k = (n - at).min(CHUNK_ROWS);
        m.matvec_rows(
            hip,
            Some((&view(hids, at, k), 0, 1)),
            &view(x, at * m.cols, k * m.cols),
            None,
            &view(y, at * m.rows, k * m.rows),
            k,
        )?;
        at += k;
    }
    Ok(())
}
