//! The device MLA decode step shared by the engines that run absorbed multi-head latent attention on the device (ADR 0033, 0035): the
//! latent norm and the rotated rope key written into the layer's cache cell, the query's nope part absorbed per head, the split-cells
//! attention over the latent cache, and the weighted latent expanded per head. (`deepseek2.rs` keeps its own copy for the chunked prefill;
//! the two could be consolidated.)

use strata_gguf::GgufSet;

use crate::chunk::view;
use crate::mat::{CHUNK_ROWS, Mat};
use crate::{Buffer, Hip, HipError, f32_buffer};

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

/// Whether layer `il`'s per-head tensors are of a kind and width the native expert-indexed launch runs; with `grouped` the
/// grouped launch too, which [`mla_rows`] needs (it runs fewer kinds: not Q3_K).
pub(crate) fn per_head_ok(
    set: &GgufSet,
    il: usize,
    (nope, kl): (usize, usize),
    grouped: bool,
) -> bool {
    let ok = |name: String, cols: usize| {
        set.tensor_info(&name).is_some_and(|i| {
            Hip::mmvq_ids_supported(i.ty)
                && (!grouped || Hip::grouped_supported(i.ty))
                && cols.is_multiple_of(i.ty.block_elems().max(32))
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
    // SAFETY: `cells` is `None` (no device cell list); `b` holds the one-row buffers and `kc` has `context` cells.
    unsafe {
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
            None,
        )?;
    }
    per_head(hip, &w.wv_b, &b.hids, &b.lat, att, nh)
}

/// `y = m * x` for the `n` head rows of a per-head matrix (expert `h` reads row `h` of `x`), in launches of at most
/// [`CHUNK_ROWS`] rows.
pub(crate) fn per_head(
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

/// Scratch of the MLA of a prompt chunk of `rows` tokens (ADR 0035): the query parts, the absorbed query and the weighted latent of every
/// (token, head), their Q8_1 rows for the grouped per-head launches, the (token, head) -> head ids, the tile table, and the split attention's
/// partials for 16 rows.
pub(crate) struct MlaChunk {
    qn: Buffer,
    qpe: Buffer,
    qa: Buffer,
    lat: Buffer,
    q81n: Buffer,
    q81l: Buffer,
    mids: Buffer,
    perm: Buffer,
    tiles: Buffer,
    n_tiles: Buffer,
    parts: Buffer,
}

impl MlaChunk {
    pub(crate) fn new(
        hip: &Hip,
        (nh, nope, rp, kl): (usize, usize, usize, usize),
        rows: usize,
        context: usize,
    ) -> Result<Self, HipError> {
        let pairs = (rows * nh).max(1);
        let mids = hip.alloc(pairs * 4)?;
        let ids: Vec<u8> = (0..pairs)
            .flat_map(|p| ((p % nh.max(1)) as i32).to_le_bytes())
            .collect();
        hip.upload(&mids, &ids)?;
        Ok(Self {
            qn: f32_buffer(hip, pairs * nope)?,
            qpe: f32_buffer(hip, pairs * rp)?,
            qa: f32_buffer(hip, pairs * kl)?,
            lat: f32_buffer(hip, pairs * kl)?,
            q81n: hip.alloc(Hip::q8_1_rows_bytes(nope.next_multiple_of(32), pairs))?,
            q81l: hip.alloc(Hip::q8_1_rows_bytes(kl.next_multiple_of(32), pairs))?,
            mids,
            perm: hip.alloc(pairs * 4)?,
            tiles: hip.alloc(Hip::group_tile_bytes(Hip::group_max_tiles(
                pairs,
                nh.max(1),
            )))?,
            n_tiles: hip.alloc(4)?,
            parts: f32_buffer(hip, Hip::mla_part_floats(context, 16, nh, kl))?,
        })
    }
}

/// Whether the per-head matrices can run as grouped launches.
pub(crate) fn per_head_grouped(w: &DMlaW) -> bool {
    w.wk_b.grouped_ok() && w.wv_b.grouped_ok()
}

/// The device MLA attention of a prompt chunk of `t` tokens at positions `base..base + t` (ADR 0034, 0035): the latent cells of every row in one
/// launch, the query's nope part absorbed per head as grouped launches (pair = (token, head), expert = head), the attention in pieces of 16
/// rows, the weighted latent expanded per head the same way. `q` and `kv` are the chunk's raw projections, `att` receives `[row][n_head * vd]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mla_rows(
    hip: &Hip,
    (nh, nope, rp, kl): (usize, usize, usize, usize),
    eps: f32,
    theta_scale: f32,
    scale: f32,
    c: &MlaChunk,
    w: &DMlaW,
    kc: &Buffer,
    (base, t): (usize, usize),
    (q, kv, att): (&Buffer, &Buffer, &Buffer),
) -> Result<(), HipError> {
    hip.mla_cache_rows(kv, &w.kv_a_norm, kc, (kl, rp), eps, (base, t), theta_scale)?;
    hip.mla_q(q, &c.qn, &c.qpe, nh, nope, rp, (base, t), theta_scale)?;
    let np = t * nh;
    let mt = Hip::group_max_tiles(np, nh);
    let tl = (&c.perm, &c.tiles, &c.n_tiles);
    hip.group_build(&c.mids, np, nh, &c.perm, &c.tiles, &c.n_tiles)?;
    hip.quantize_q8_1(&c.qn, &c.q81n, nope, np)?;
    w.wk_b.matvec_grouped(hip, &c.q81n, 1, &c.qa, tl, mt)?;
    let mut r0 = 0;
    while r0 < t {
        let rows = (t - r0).min(16);
        // SAFETY: `cells` is `None` (no device cell list); the views cover `rows` rows and `kc` holds the cells.
        unsafe {
            hip.mla_attention_split(
                &view(&c.qa, r0 * nh * kl, rows * nh * kl),
                &view(&c.qpe, r0 * nh * rp, rows * nh * rp),
                kc,
                (base + r0 + 1, rows),
                nh,
                (kl, rp),
                &c.parts,
                &view(&c.lat, r0 * nh * kl, rows * nh * kl),
                scale,
                None,
            )?;
        }
        r0 += rows;
    }
    hip.quantize_q8_1(&c.lat, &c.q81l, kl, np)?;
    w.wv_b.matvec_grouped(hip, &c.q81l, 1, att, tl, mt)
}

#[cfg(test)]
mod tests {
    use super::*;
    use strata_gguf::GgmlType;
    use strata_gguf::writer::{TensorSpec, write_gguf};

    // covers S24-R005
    #[test]
    fn the_chunked_attention_takes_only_kinds_the_grouped_launch_runs() {
        if !Hip::is_built() {
            eprintln!("SKIP: the real HIP backend is not built");
            return;
        }
        let file = |ty: GgmlType| {
            let tensor = |name: &str, cols: usize| TensorSpec {
                name: format!("blk.0.{name}.weight"),
                dims: vec![cols as u64, 2, 2],
                ty,
                data: vec![0; cols * 4 / ty.block_elems() * ty.block_bytes()],
            };
            let tensors = [tensor("attn_k_b", 256), tensor("attn_v_b", 512)];
            GgufSet::from_bytes(write_gguf(&[], &tensors, 32)).unwrap()
        };
        for (ty, ids, grouped) in [
            (GgmlType::Q8_0, true, true),
            (GgmlType::Q4K, true, true),
            (GgmlType::Q3K, true, false),
            (GgmlType::F32, false, false),
        ] {
            let set = file(ty);
            assert_eq!(
                per_head_ok(&set, 0, (256, 512), false),
                ids,
                "{}",
                ty.name()
            );
            assert_eq!(
                per_head_ok(&set, 0, (256, 512), true),
                grouped,
                "{}",
                ty.name()
            );
        }
        // a width that is not whole blocks, and a layer without the tensors
        let set = file(GgmlType::Q8_0);
        assert!(!per_head_ok(&set, 0, (250, 512), false));
        assert!(!per_head_ok(&set, 1, (256, 512), false));
    }
}
