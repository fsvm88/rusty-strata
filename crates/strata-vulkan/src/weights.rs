//! Device-free weight preparation shared by the Qwen4 and Qwen35 Vulkan engines: GGUF matrix geometry, Q8_0 aligned
//! repacking, k-quant raw bytes with the word pad, and f32 dequantisation for F32/F16/BF16 tensors.

use std::borrow::Cow;

use strata_gguf::{GgmlType, GgufSet, dequantize_row};

use crate::VkError;

pub(crate) fn f32s(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// How one matrix's device bytes are read by `mv`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WKind {
    F32,
    Q8_0,
    Quant(u32),
}

/// The device layout of one routed expert matrix: its shape, read mode and bytes per expert.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MatGeom {
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) round: Option<u32>,
    pub(crate) kind: WKind,
    /// Device bytes of one expert's matrix (the stored bytes for quant kinds plus the word pad).
    pub(crate) per_expert: u64,
}

pub(crate) fn round_mode(ty: GgmlType) -> Option<u32> {
    match ty {
        GgmlType::F16 => Some(0),
        GgmlType::Bf16 => Some(1),
        _ => None,
    }
}

pub(crate) fn row_bytes(ty: GgmlType, cols: usize) -> Result<usize, VkError> {
    let be = ty.block_elems();
    if be == 0 || !cols.is_multiple_of(be) {
        return Err(VkError::new(format!(
            "{cols} columns is not a whole number of {ty:?} blocks"
        )));
    }
    Ok(cols / be * ty.block_bytes())
}

pub(crate) fn quant_kind_of(ty: GgmlType) -> Option<u32> {
    match ty {
        GgmlType::Q4K => Some(0),
        GgmlType::Q5K => Some(1),
        GgmlType::Q6K => Some(2),
        GgmlType::Iq4Xs => Some(3),
        GgmlType::Iq4Nl => Some(4),
        _ => None,
    }
}

/// Packed lookup tables read by the K-quant shaders (`kvt` binding): 16 IQ4_NL values first, then the 256 IQ2_XXS grid
/// entries (two u32 words each), the 256 IQ3_XXS grid entries, and the 128 IQ2_XXS sign masks as u32 values.
pub(crate) fn kquant_tables_words() -> Vec<u32> {
    use strata_gguf::vecdot::{iq2xxs_grid, iq3xxs_grid, ksigns_iq2xs, kvalues_iq4nl};
    let mut words: Vec<u32> = kvalues_iq4nl()
        .iter()
        .map(|&b| u32::from(b as u8))
        .collect();
    for &e in iq2xxs_grid() {
        words.push(e as u32);
        words.push((e >> 32) as u32);
    }
    words.extend_from_slice(iq3xxs_grid());
    words.extend(ksigns_iq2xs().iter().map(|&b| u32::from(b)));
    words
}

/// The device geometry of one matrix tensor (rows x cols) from the GGUF type, without reading its data.
pub(crate) fn mat_geom(
    set: &GgufSet,
    name: &str,
    cols: usize,
    rows: usize,
) -> Result<MatGeom, VkError> {
    let info = set
        .tensor_info(name)
        .ok_or_else(|| VkError::new(format!("missing tensor {name}")))?;
    if info.dims.first().copied() != Some(cols as u64) {
        return Err(VkError::new(format!(
            "{name}: dims {:?}, want first dim {cols}",
            info.dims
        )));
    }
    let ty = info.ty;
    let rb = row_bytes(ty, cols)?;
    if ty == GgmlType::Q8_0 {
        let per_expert = (rows * (cols / 32) * 9 * 4) as u64;
        Ok(MatGeom {
            rows,
            cols,
            round: None,
            kind: WKind::Q8_0,
            per_expert,
        })
    } else if let Some(kind) = quant_kind_of(ty) {
        let byte_len = rows * rb;
        let per_expert = (byte_len.next_multiple_of(4) + 8) as u64;
        Ok(MatGeom {
            rows,
            cols,
            round: None,
            kind: WKind::Quant(kind),
            per_expert,
        })
    } else {
        Ok(MatGeom {
            rows,
            cols,
            round: round_mode(ty),
            kind: WKind::F32,
            per_expert: (rows * cols * 4) as u64,
        })
    }
}

/// A matrix's device bytes prepared on the host before allocation/upload.
#[derive(Debug)]
pub(crate) enum PreparedKind {
    F32,
    Q8_0,
    Quant(u32),
}

#[derive(Debug)]
pub(crate) struct PreparedMat {
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) round: Option<u32>,
    pub(crate) kind: PreparedKind,
    pub(crate) bytes: Vec<u8>,
}

/// What a `qwen35moe` weight tensor is used for, for the device type policy (queue item 3, V1): projections and
/// experts take the kernels the Vulkan path implements, `ssm_alpha`/`ssm_beta` are 16-bit, the router is F32.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Q35Role {
    Matrix,
    Half,
    Router,
}

impl Q35Role {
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
                    | GgmlType::Iq4Xs
                    | GgmlType::Iq4Nl
                    | GgmlType::Iq2Xxs
                    | GgmlType::Iq3Xxs
            ),
            Self::Half => matches!(
                ty,
                GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16 | GgmlType::Q8_0
            ),
            Self::Router => ty == GgmlType::F32,
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Matrix => "matrix",
            Self::Half => "F32/16-bit or Q8_0 ssm gate",
            Self::Router => "F32 router",
        }
    }
}

/// [`prep_rows`] with the qwen35 weight-role type policy checked first, naming the tensor and type on refusal.
pub(crate) fn q35_prep_rows(
    set: &GgufSet,
    name: &str,
    cols: usize,
    rows: usize,
    base_row: usize,
    expert: Option<(usize, usize)>,
    role: Q35Role,
) -> Result<PreparedMat, VkError> {
    let info = set
        .tensor_info(name)
        .ok_or_else(|| VkError::new(format!("missing tensor {name}")))?;
    if !role.allowed(info.ty) {
        return Err(VkError::new(format!(
            "{name}: {:?} is not supported as a {} weight for qwen35moe on Vulkan",
            info.ty,
            role.name()
        )));
    }
    let native = Native {
        iq_xxs: matches!(info.ty, GgmlType::Iq2Xxs | GgmlType::Iq3Xxs),
        ..Native::default()
    };
    prep_rows_impl(set, name, cols, rows, base_row, expert, native)
}

/// Reads rows `[base_row .. base_row + rows]` of a 2-D tensor (or of expert `expert` in a 3-D `[cols, rows, nexp]`
/// tensor) into host bytes in the device form.
pub(crate) fn prep_rows(
    set: &GgufSet,
    name: &str,
    cols: usize,
    rows: usize,
    base_row: usize,
    expert: Option<(usize, usize)>,
) -> Result<PreparedMat, VkError> {
    prep_rows_impl(set, name, cols, rows, base_row, expert, Native::default())
}

/// [`prep_rows`] for the `mixtral` engine, whose matrices all go through `kquant_matvec_t`: Q2_K keeps its blocks
/// (kernel kind 7, S17d-R017) and Q3_K is rewritten as Q6_K with the same values (S17d-R016). The other engines'
/// kernels have no kind 7, so they keep the f32 dequantisation of [`prep_rows`].
pub(crate) fn mixtral_prep_rows(
    set: &GgufSet,
    name: &str,
    cols: usize,
    rows: usize,
    base_row: usize,
    expert: Option<(usize, usize)>,
) -> Result<PreparedMat, VkError> {
    let native = Native {
        k23: true,
        ..Native::default()
    };
    prep_rows_impl(set, name, cols, rows, base_row, expert, native)
}

/// The block types a caller's kernels read beyond the common ones.
#[derive(Clone, Copy, Default)]
struct Native {
    iq_xxs: bool,
    /// Q2_K as it is stored, Q3_K as Q6_K.
    k23: bool,
}

fn prep_rows_impl(
    set: &GgufSet,
    name: &str,
    cols: usize,
    rows: usize,
    base_row: usize,
    expert: Option<(usize, usize)>,
    native: Native,
) -> Result<PreparedMat, VkError> {
    let info = set
        .tensor_info(name)
        .ok_or_else(|| VkError::new(format!("missing tensor {name}")))?;
    let ty = info.ty;
    if info.dims.first().copied() != Some(cols as u64) {
        return Err(VkError::new(format!(
            "{name}: dims {:?}, want first dim {cols}",
            info.dims
        )));
    }
    let rb = row_bytes(ty, cols)?;
    let stride_rows = info.dims.get(1).copied().unwrap_or(0) as usize;
    let start_bytes = match expert {
        Some((e, nexp)) => {
            if info.dims.len() < 3 || info.dims[2] as usize != nexp || base_row + rows > stride_rows
            {
                return Err(VkError::new(format!(
                    "{name}: dims {:?}, want an expert count {nexp}",
                    info.dims
                )));
            }
            if e >= nexp {
                return Err(VkError::new(format!(
                    "{name}: expert {e} outside {nexp} experts"
                )));
            }
            (e * stride_rows + base_row) * rb
        }
        None => {
            if info.dims.len() == 1 {
                if rows != 1 || base_row != 0 || info.dims[0] as usize != cols {
                    return Err(VkError::new(format!(
                        "{name}: 1-D dims {:?}, want [{cols}]",
                        info.dims
                    )));
                }
                0
            } else if info.dims.len() != 2 || base_row + rows > stride_rows {
                return Err(VkError::new(format!(
                    "{name}: dims {:?}, want [{cols}, at least {}]",
                    info.dims,
                    base_row + rows
                )));
            } else {
                base_row * rb
            }
        }
    };
    let data = set
        .tensor_data(name)
        .map_err(|e| VkError::new(format!("{name}: {e}")))?;
    if ty == GgmlType::Q8_0 {
        // Aligned per-row layout: `nb` f32 scale bits, then `nb * 8` int8 words, so a block's words are contiguous and
        // 32-byte aligned for the production column widths (multiples of 256).
        let nb = cols / 32;
        let mut words = Vec::with_capacity(rows * nb * 9);
        for r in 0..rows {
            let from = start_bytes + r * rb;
            if from + rb > data.len() {
                return Err(VkError::new(format!("{name}: data ends before row {r}")));
            }
            for b in 0..nb {
                let blk = &data[from + b * 34..from + b * 34 + 2];
                let d = strata_gguf::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                words.push(d.to_bits());
            }
            for b in 0..nb {
                let blk = &data[from + b * 34..from + b * 34 + 34];
                for w in 0..8 {
                    words.push(u32::from_le_bytes([
                        blk[2 + w * 4],
                        blk[3 + w * 4],
                        blk[4 + w * 4],
                        blk[5 + w * 4],
                    ]));
                }
            }
        }
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        return Ok(PreparedMat {
            rows,
            cols,
            round: None,
            kind: PreparedKind::Q8_0,
            bytes,
        });
    }
    if ty == GgmlType::Q5_0 {
        // Q5_0 blocks (22 bytes: f16 scale, 32 high bits, 16 nibble bytes) repacked to the aligned Q8_0 device layout:
        // its values are 5-bit minus 16, i.e. signed int8 (-16..15), so `matvec_q8_0_exact` computes the dot directly.
        let nb = cols / 32;
        let mut words = Vec::with_capacity(rows * nb * 9);
        for r in 0..rows {
            let from = start_bytes + r * rb;
            if from + rb > data.len() {
                return Err(VkError::new(format!("{name}: data ends before row {r}")));
            }
            for b in 0..nb {
                let blk = &data[from + b * 22..from + b * 22 + 2];
                let d = strata_gguf::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                words.push(d.to_bits());
            }
            for b in 0..nb {
                let blk = &data[from + b * 22..from + b * 22 + 22];
                let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
                let mut vals = [0i8; 32];
                for j in 0..16 {
                    let lo = u32::from(blk[6 + j] & 0xF) | (((qh >> j) & 1) << 4);
                    let hi = u32::from(blk[6 + j] >> 4) | (((qh >> (j + 16)) & 1) << 4);
                    vals[j] = (lo as i8).wrapping_sub(16);
                    vals[j + 16] = (hi as i8).wrapping_sub(16);
                }
                for w in 0..8 {
                    words.push(u32::from_le_bytes([
                        vals[w * 4] as u8,
                        vals[w * 4 + 1] as u8,
                        vals[w * 4 + 2] as u8,
                        vals[w * 4 + 3] as u8,
                    ]));
                }
            }
        }
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        return Ok(PreparedMat {
            rows,
            cols,
            round: None,
            kind: PreparedKind::Q8_0,
            bytes,
        });
    }
    let quant_kind = match ty {
        GgmlType::Q4K => Some(0u32),
        GgmlType::Q5K => Some(1),
        GgmlType::Q6K => Some(2),
        GgmlType::Iq4Xs => Some(3),
        GgmlType::Iq4Nl => Some(4),
        GgmlType::Iq2Xxs if native.iq_xxs => Some(5),
        GgmlType::Iq3Xxs if native.iq_xxs => Some(6),
        GgmlType::Q2K if native.k23 => Some(7),
        // rewritten as Q6_K (kind 2) below
        GgmlType::Q3K if native.k23 => Some(2),
        _ => None,
    };
    if let Some(kind) = quant_kind {
        let byte_len = rows * rb;
        let end = start_bytes + byte_len;
        if end > data.len() {
            return Err(VkError::new(format!(
                "{name}: data ends before the last row"
            )));
        }
        let stored = &data[start_bytes..end];
        let blocks = if ty == GgmlType::Q3K {
            Cow::Owned(strata_gguf::q3_k_to_q6_k(stored))
        } else {
            Cow::Borrowed(stored)
        };
        let padded = blocks.len().next_multiple_of(4) + 8;
        let mut bytes = vec![0u8; padded];
        bytes[..blocks.len()].copy_from_slice(&blocks);
        return Ok(PreparedMat {
            rows,
            cols,
            round: None,
            kind: PreparedKind::Quant(kind),
            bytes,
        });
    }
    let mut out = vec![0f32; rows * cols];
    for r in 0..rows {
        let from = start_bytes + r * rb;
        if from + rb > data.len() {
            return Err(VkError::new(format!("{name}: data ends before row {r}")));
        }
        dequantize_row(
            ty,
            &data[from..from + rb],
            &mut out[r * cols..(r + 1) * cols],
        )
        .map_err(|e| VkError::new(format!("{name}: {e}")))?;
    }
    Ok(PreparedMat {
        rows,
        cols,
        round: round_mode(ty),
        kind: PreparedKind::F32,
        bytes: f32s(&out),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use strata_gguf::GgmlType;
    use strata_testkit::device::qwen4::Kinds4;
    use strata_testkit::device::qwen35::{Cfg35, set_of};

    fn fixture() -> (Cfg35, GgufSet) {
        let kinds = Kinds4 {
            mix: GgmlType::Q8_0,
            exp_gu: GgmlType::Q5K,
            exp_down: GgmlType::Q6K,
            sh_gu: GgmlType::Iq4Xs,
            sh_down: GgmlType::Iq4Nl,
        };
        let cfg = Cfg35::base(0x51a7_0035, kinds, GgmlType::Bf16);
        let set = set_of(&cfg);
        (cfg, set)
    }

    // covers S19-R002
    #[test]
    fn synthetic_qwen35_matrices_prepare_in_device_layout() {
        let (cfg, set) = fixture();
        let e = cfg.e;
        let ff = cfg.ff;
        let ne = cfg.ne;

        // Q8_0 mixer projection: aligned per-row scales then words.
        let g = mat_geom(&set, "blk.0.attn_qkv.weight", e, 384).unwrap();
        assert_eq!(g.kind, WKind::Q8_0);
        assert_eq!(g.per_expert, (384 * (e / 32) * 9 * 4) as u64);
        let q = prep_rows(&set, "blk.0.attn_qkv.weight", e, 384, 0, None).unwrap();
        assert!(matches!(q.kind, PreparedKind::Q8_0));
        assert_eq!(q.bytes.len(), (384 * (e / 32) * 9 * 4));

        // F32 router and BF16 SSM gate rows dequantised to f32.
        let router = prep_rows(&set, "blk.0.ffn_gate_inp.weight", e, ne, 0, None).unwrap();
        assert!(matches!(router.kind, PreparedKind::F32));
        assert_eq!(router.round, None);
        assert_eq!(router.bytes.len(), ne * e * 4);
        let alpha = prep_rows(&set, "blk.0.ssm_alpha.weight", e, cfg.nv, 0, None).unwrap();
        assert!(matches!(alpha.kind, PreparedKind::F32));
        assert_eq!(alpha.round, Some(1));
        assert_eq!(alpha.bytes.len(), cfg.nv * e * 4);
        let raw = set.tensor_data("blk.0.ssm_alpha.weight").unwrap();
        let bits = u16::from_le_bytes([raw[0], raw[1]]);
        let want = f32::from_bits(u32::from(bits) << 16);
        let got = f32::from_le_bytes(alpha.bytes[0..4].try_into().unwrap());
        assert_eq!(got.to_bits(), want.to_bits());

        // Q5_K gate expert and Q6_K down expert keep raw blocks with the word pad, one expert at a time.
        let gate = prep_rows(&set, "blk.0.ffn_gate_exps.weight", e, ff, 0, Some((1, ne))).unwrap();
        assert!(matches!(gate.kind, PreparedKind::Quant(1)));
        let rb_gate = row_bytes(GgmlType::Q5K, e).unwrap();
        assert_eq!(gate.bytes.len(), (ff * rb_gate).next_multiple_of(4) + 8);
        let down = prep_rows(
            &set,
            "blk.0.ffn_down_exps.weight",
            256,
            ff,
            0,
            Some((3, ne)),
        )
        .unwrap();
        assert!(matches!(down.kind, PreparedKind::Quant(2)));
        let rb_down = row_bytes(GgmlType::Q6K, 256).unwrap();
        assert_eq!(down.bytes.len(), (ff * rb_down).next_multiple_of(4) + 8);
        // Shared expert kinds IQ4_XS and IQ4_NL are supported by the same loader.
        let sh_gate = prep_rows(&set, "blk.0.ffn_gate_shexp.weight", e, cfg.shff, 0, None).unwrap();
        assert!(matches!(sh_gate.kind, PreparedKind::Quant(3)));
        let sh_down = prep_rows(&set, "blk.0.ffn_down_shexp.weight", cfg.shff, e, 0, None).unwrap();
        assert!(matches!(sh_down.kind, PreparedKind::Quant(4)));
    }

    #[test]
    fn synthetic_qwen35_bad_geometry_and_types_are_refused() {
        let (cfg, set) = fixture();
        let (e, ff, ne) = (cfg.e, cfg.ff, cfg.ne);

        let missing = mat_geom(&set, "blk.0.missing.weight", e, 1)
            .unwrap_err()
            .to_string();
        assert!(
            missing.contains("missing tensor blk.0.missing.weight"),
            "{missing}"
        );

        let dims = mat_geom(&set, "blk.0.attn_qkv.weight", e + 32, 384)
            .unwrap_err()
            .to_string();
        assert!(dims.contains("want first dim"), "{dims}");

        let blocks = row_bytes(GgmlType::Q5K, 128).unwrap_err().to_string();
        assert!(blocks.contains("not a whole number"), "{blocks}");

        let count = prep_rows(
            &set,
            "blk.0.ffn_gate_exps.weight",
            e,
            ff,
            0,
            Some((0, ne + 1)),
        )
        .unwrap_err()
        .to_string();
        assert!(count.contains("want an expert count"), "{count}");

        let outside = prep_rows(&set, "blk.0.ffn_gate_exps.weight", e, ff, 0, Some((ne, ne)))
            .unwrap_err()
            .to_string();
        assert!(
            outside.contains("expert") && outside.contains("outside"),
            "{outside}"
        );

        let rows = prep_rows(
            &set,
            "blk.0.ffn_gate_exps.weight",
            e,
            ff + 1,
            0,
            Some((0, ne)),
        )
        .unwrap_err()
        .to_string();
        assert!(rows.contains("want"), "{rows}");

        // A router of a non-F32 type is not silent: the raw loader keeps its round mode so a Qwen35 loader can
        // refuse it by policy (the engine policy test is in V1).
        let mut other = Cfg35::base(0x51a7_0036, cfg.kinds, GgmlType::Bf16);
        other.router = GgmlType::F16;
        let set = set_of(&other);
        let router = prep_rows(&set, "blk.0.ffn_gate_inp.weight", e, ne, 0, None).unwrap();
        assert_eq!(router.round, Some(0));
        assert!(matches!(router.kind, PreparedKind::F32));
    }

    // covers S19-R089
    /// A BF16 matrix reaches the device as the exact f32 values of its stored halves.
    #[test]
    fn a_16_bit_matrix_is_uploaded_as_its_exact_f32_values() {
        let (cfg, set) = fixture();
        let name = "blk.0.ssm_alpha.weight";
        let got = prep_rows(&set, name, cfg.e, cfg.nv, 0, None).unwrap();
        assert!(matches!(got.kind, PreparedKind::F32));
        let want: Vec<u8> = set
            .tensor_data(name)
            .unwrap()
            .chunks(2)
            .flat_map(|h| (u32::from(u16::from_le_bytes([h[0], h[1]])) << 16).to_le_bytes())
            .collect();
        assert_eq!(set.tensor_info(name).unwrap().ty, GgmlType::Bf16);
        assert_eq!(got.bytes, want);
    }

    // covers S19-R029
    #[test]
    fn qwen35_role_policy_accepts_the_supported_types_and_refuses_the_rest() {
        let (cfg, set) = fixture();
        let (e, ne, nv) = (cfg.e, cfg.ne, cfg.nv);
        // Matrix (Q8_0), Half (BF16), Router (F32) pass.
        assert!(matches!(
            q35_prep_rows(
                &set,
                "blk.0.attn_qkv.weight",
                e,
                384,
                0,
                None,
                Q35Role::Matrix
            )
            .unwrap()
            .kind,
            PreparedKind::Q8_0
        ));
        assert!(matches!(
            q35_prep_rows(
                &set,
                "blk.0.ssm_alpha.weight",
                e,
                nv,
                0,
                None,
                Q35Role::Half
            )
            .unwrap()
            .kind,
            PreparedKind::F32
        ));
        assert!(matches!(
            q35_prep_rows(
                &set,
                "blk.0.ffn_gate_inp.weight",
                e,
                ne,
                0,
                None,
                Q35Role::Router
            )
            .unwrap()
            .kind,
            PreparedKind::F32
        ));

        // Router must be F32; F16/BF16/quantised are refused naming the tensor and type.
        for ty in [GgmlType::F16, GgmlType::Bf16, GgmlType::Q8_0] {
            let mut c = cfg.clone();
            c.router = ty;
            let s = set_of(&c);
            let err = q35_prep_rows(
                &s,
                "blk.0.ffn_gate_inp.weight",
                e,
                ne,
                0,
                None,
                Q35Role::Router,
            )
            .unwrap_err()
            .to_string();
            assert!(
                err.contains("blk.0.ffn_gate_inp.weight")
                    && err.contains("F32 router")
                    && err.contains(&format!("{ty:?}")),
                "{err}"
            );
        }
        // ssm_alpha/ssm_beta accept F32, 16-bit and Q8_0; a quantised BLAS kind is refused.
        let mut c = cfg.clone();
        c.half = GgmlType::F32;
        let s = set_of(&c);
        assert!(matches!(
            q35_prep_rows(&s, "blk.0.ssm_beta.weight", e, nv, 0, None, Q35Role::Half)
                .unwrap()
                .kind,
            PreparedKind::F32
        ));
        let mut c = cfg.clone();
        c.half = GgmlType::Q4K;
        let s = set_of(&c);
        let err = q35_prep_rows(&s, "blk.0.ssm_beta.weight", e, nv, 0, None, Q35Role::Half)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("blk.0.ssm_beta.weight")
                && err.contains("F32/16-bit or Q8_0 ssm gate")
                && err.contains("Q4K"),
            "{err}"
        );
        // Projections refuse a type the Vulkan kernels do not implement.
        let mut c = cfg.clone();
        c.proj_type = Some(GgmlType::Iq2S);
        let s = set_of(&c);
        let err = q35_prep_rows(
            &s,
            "blk.0.attn_qkv.weight",
            e,
            384,
            0,
            None,
            Q35Role::Matrix,
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("blk.0.attn_qkv.weight") && err.contains("matrix") && err.contains("Iq2S"),
            "{err}"
        );
        let missing = q35_prep_rows(&set, "blk.0.nope.weight", e, 1, 0, None, Q35Role::Matrix)
            .unwrap_err()
            .to_string();
        assert!(
            missing.contains("missing tensor blk.0.nope.weight"),
            "{missing}"
        );
    }

    // covers S17d-R015, S17d-R016, S17d-R017
    /// The mixtral preparation: Q2_K blocks as stored, Q3_K as Q6_K blocks of the same values, an F16 router as f32
    /// with the F16 activation rounding; the shared preparation still dequantises Q2_K and Q3_K.
    #[test]
    fn mixtral_preparation_keeps_q2_k_repacks_q3_k_and_widens_an_f16_router() {
        use strata_testkit::device::fixture::{Cfg, write};
        let c = Cfg::mixtral_q2k(3);
        let set = strata_testkit::parity::set_of(&write(&c));

        let gate = "blk.0.ffn_gate.1.weight";
        let stored = set.tensor_data(gate).unwrap();
        let q2 = mixtral_prep_rows(&set, gate, c.e, c.nff, 0, None).unwrap();
        assert!(matches!(q2.kind, PreparedKind::Quant(7)));
        assert_eq!(q2.bytes.len(), stored.len() + 8);
        assert_eq!(&q2.bytes[..stored.len()], stored);
        assert!(matches!(
            prep_rows(&set, gate, c.e, c.nff, 0, None).unwrap().kind,
            PreparedKind::F32
        ));

        let o = "blk.0.attn_output.weight";
        let stored = set.tensor_data(o).unwrap();
        let q3 = mixtral_prep_rows(&set, o, c.nh * c.hd, c.e, 0, None).unwrap();
        assert!(matches!(q3.kind, PreparedKind::Quant(2)));
        let len = stored.len() / 110 * 210;
        assert_eq!(q3.bytes.len(), len.next_multiple_of(4) + 8);
        let (mut want, mut got) = (vec![0f32; 256], vec![0f32; 256]);
        for (a, b) in stored.chunks(110).zip(q3.bytes[..len].chunks(210)) {
            dequantize_row(GgmlType::Q3K, a, &mut want).unwrap();
            dequantize_row(GgmlType::Q6K, b, &mut got).unwrap();
            assert!(
                want.iter()
                    .zip(&got)
                    .all(|(x, y)| x.to_bits() == y.to_bits())
            );
        }

        let router =
            mixtral_prep_rows(&set, "blk.0.ffn_gate_inp.weight", c.e, c.ne, 0, None).unwrap();
        assert!(matches!(router.kind, PreparedKind::F32));
        assert_eq!(router.round, Some(0));
        assert_eq!(router.bytes.len(), 4 * c.e * c.ne);
    }
}
