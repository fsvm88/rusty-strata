//! Hadamard-folded weights (PrismML `prism.hadamard.*` metadata; Ternary Bonsai; queue item Q6, spec S17-R009).
//!
//! A folded weight `W_f = W * D * H` is the weight `W` with a vector of +1/-1 signs `D` (one per input width) and the
//! normalised blockwise Sylvester-Walsh-Hadamard matrix `H` folded in. Since `H * H = I` and `D * D = I`, `W * x =
//! W_f * (H * (D * x))`: a runtime applies `D`, then `H`, to the input of every folded weight before the matrix product
//! (and before the activation is quantised for the weight's kernel, as llama.cpp's graph does). A token-embedding table
//! stored in the rotated ("latent") basis gets the inverse on the looked-up row, `h = D * (H * z)`. The gated delta net's
//! output projection (`ssm_out`) may have been folded with its value heads in grouped order while the layer produces them
//! tiled (`gdn_v_grouped`): its input is first permuted from `[hd, nk, rep]` to `[hd, rep, nk]` (first index fastest).
//!
//! Reference: PrismML's llama.cpp fork (`src/llama-model.cpp` `load_hparams_hadamard`, `load_tensors_hadamard`,
//! `src/llama-graph.cpp` `build_hadamard_input`, `build_embd_rows`; MIT, see `THIRD_PARTY_NOTICES.md`). The fork's K/V
//! rotations of the attention cache are mathematically neutral and are not implemented here. The transform is computed
//! with a fast Walsh-Hadamard butterfly, not the fork's dense matrix product, so values differ from it at float rounding
//! level only.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Mutex, OnceLock};

use strata_gguf::{GgufSet, Value};

use crate::model::ModelError;

const KEY: &str = "prism.hadamard";

/// The transform tables of one file: the block size, the sign vector of each input width, and which tensors are folded.
#[derive(Debug)]
pub struct Hadamard {
    block: usize,
    /// Sign vectors (`+1.0` / `-1.0`) by input width; empty for `sign_mode = identity`.
    signs: BTreeMap<usize, Vec<f32>>,
    weights: HashSet<String>,
    inverse: HashSet<String>,
    gdn_v_grouped: bool,
    tied_output: bool,
}

/// What a [`crate::linear::Matrix`] applies to an activation before the product (or to a looked-up row).
#[derive(Clone, Copy, Debug)]
pub struct Transform {
    h: &'static Hadamard,
    width: usize,
    /// `(hd, nk, rep)`: the value-head reorder of a `ssm_out` input (`gdn_v_grouped`).
    perm: Option<(usize, usize, usize)>,
    /// `false`: input transform `H (D x)`; `true`: row inverse `D (H z)`.
    inverse: bool,
}

fn bad(msg: impl Into<String>) -> ModelError {
    ModelError::Unsupported(format!("{KEY}: {}", msg.into()))
}

fn strings(set: &GgufSet, key: &str) -> Option<Vec<String>> {
    match set.get(key)? {
        Value::Array(a) => a.iter().map(|v| v.as_str().map(str::to_owned)).collect(),
        _ => None,
    }
}

fn ints(set: &GgufSet, key: &str) -> Option<Vec<i64>> {
    match set.get(key)? {
        Value::Array(a) => a
            .iter()
            .map(|v| match v {
                Value::I32(x) => Some(i64::from(*x)),
                Value::U32(x) => Some(i64::from(*x)),
                Value::I8(x) => Some(i64::from(*x)),
                Value::U8(x) => Some(i64::from(*x)),
                Value::I16(x) => Some(i64::from(*x)),
                Value::U16(x) => Some(i64::from(*x)),
                _ => None,
            })
            .collect(),
        _ => None,
    }
}

/// Is the file declared as Hadamard-folded (`prism.hadamard.version` present)?
#[must_use]
pub fn is_folded(set: &GgufSet) -> bool {
    set.get(&format!("{KEY}.version")).is_some()
}

/// Cache of parsed tables, keyed by a fingerprint of the metadata, so reloading a model does not allocate again. The
/// tables are small (the sign vectors of three widths) and live for the process: [`crate::linear::Matrix`] is `Copy`
/// and borrows them as `'static`.
fn cache() -> &'static Mutex<HashMap<u64, &'static Hadamard>> {
    static C: OnceLock<Mutex<HashMap<u64, &'static Hadamard>>> = OnceLock::new();
    C.get_or_init(|| Mutex::new(HashMap::new()))
}

/// The transforms handed out, interned: a [`crate::linear::Matrix`] holds a reference (it stays small and `Copy`), and a
/// model reload makes no new allocation.
type TxKey = (usize, usize, Option<(usize, usize, usize)>, bool);

fn intern(t: Transform) -> &'static Transform {
    static C: OnceLock<Mutex<HashMap<TxKey, &'static Transform>>> = OnceLock::new();
    let mut c = C
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let key = (std::ptr::from_ref(t.h) as usize, t.width, t.perm, t.inverse);
    c.entry(key).or_insert_with(|| Box::leak(Box::new(t)))
}

impl Hadamard {
    /// Reads and checks the `prism.hadamard.*` keys of `set`; `None` when the file is not folded.
    ///
    /// # Errors
    /// [`ModelError::Unsupported`] naming what is malformed or not implemented (unknown transform, axis, sign mode,
    /// version; a block size that is not a power of two; sign values other than +1 or -1).
    pub fn from_gguf(set: &GgufSet) -> Result<Option<&'static Hadamard>, ModelError> {
        let Some(version) = set.get_u64(&format!("{KEY}.version")) else {
            return Ok(None);
        };
        let tied_output = matches!(
            set.get(&format!("{KEY}.tied_output")),
            Some(Value::Bool(true))
        );
        if version != 1 && version != 2 {
            return Err(bad(format!("unsupported version {version}")));
        }
        if (version == 2) != tied_output {
            return Err(bad(
                "version 2 requires tied_output = true and version 1 forbids it",
            ));
        }
        let block =
            set.get_u64(&format!("{KEY}.block_size"))
                .ok_or_else(|| ModelError::Key(format!("{KEY}.block_size")))? as usize;
        if block < 2 || !block.is_power_of_two() {
            return Err(bad(format!("block_size {block} is not a power of two")));
        }
        let get = |k: &str| set.get_str(&format!("{KEY}.{k}")).unwrap_or_default();
        if get("transform") != "normalized-sylvester-walsh-hadamard" {
            return Err(bad(format!("unsupported transform {:?}", get("transform"))));
        }
        if get("axis") != "input-last-dimension" {
            return Err(bad(format!("unsupported axis {:?}", get("axis"))));
        }
        let sign_mode = get("sign_mode");
        let weights = strings(set, &format!("{KEY}.weight_names"))
            .ok_or_else(|| ModelError::Key(format!("{KEY}.weight_names")))?;
        if weights.is_empty() {
            return Err(bad("weight_names is empty"));
        }
        let inverse = strings(set, &format!("{KEY}.inverse_weight_names")).unwrap_or_default();
        let gdn_v_grouped = matches!(
            set.get(&format!("{KEY}.gdn_v_grouped")),
            Some(Value::Bool(true))
        );
        let mut signs = BTreeMap::new();
        match sign_mode {
            "identity" => {}
            "explicit" => {
                let widths = ints(set, &format!("{KEY}.sign_widths"))
                    .ok_or_else(|| ModelError::Key(format!("{KEY}.sign_widths")))?;
                let values = ints(set, &format!("{KEY}.sign_values"))
                    .ok_or_else(|| ModelError::Key(format!("{KEY}.sign_values")))?;
                if widths.is_empty() {
                    return Err(bad("sign_mode is explicit but sign_widths is empty"));
                }
                let mut at = 0usize;
                for &w in &widths {
                    let w = usize::try_from(w).map_err(|_| bad("negative sign width"))?;
                    if w == 0 || !w.is_multiple_of(block) || signs.contains_key(&w) {
                        return Err(bad(format!("invalid or repeated sign width {w}")));
                    }
                    let chunk = values
                        .get(at..at + w)
                        .ok_or_else(|| bad("sign_values is shorter than sign_widths"))?;
                    if chunk.iter().any(|&v| v != 1 && v != -1) {
                        return Err(bad("sign values must be +1 or -1"));
                    }
                    signs.insert(w, chunk.iter().map(|&v| v as f32).collect());
                    at += w;
                }
                if at != values.len() {
                    return Err(bad("sign_values length does not match sign_widths"));
                }
            }
            other => return Err(bad(format!("unsupported sign_mode {other:?}"))),
        }
        let h = Hadamard {
            block,
            signs,
            weights: weights.into_iter().collect(),
            inverse: inverse.into_iter().collect(),
            gdn_v_grouped,
            tied_output,
        };
        // fingerprint of everything the tables hold
        let mut fp = 0xcbf2_9ce4_8422_2325u64;
        let mut mix = |v: u64| fp = (fp ^ v).wrapping_mul(0x100_0000_01b3);
        mix(block as u64);
        mix(u64::from(gdn_v_grouped) | (u64::from(tied_output) << 1));
        for (w, s) in &h.signs {
            mix(*w as u64);
            for v in s {
                mix(u64::from(v.to_bits()));
            }
        }
        // the two name sets are mixed separately with their lengths: an empty inverse set must not be able to share a
        // fingerprint with a weight set that holds the same names
        let mut weights: Vec<&String> = h.weights.iter().collect();
        weights.sort();
        mix(weights.len() as u64);
        for n in &weights {
            for b in n.bytes() {
                mix(u64::from(b));
            }
        }
        let mut inverse: Vec<&String> = h.inverse.iter().collect();
        inverse.sort();
        mix(inverse.len() as u64);
        for n in &inverse {
            for b in n.bytes() {
                mix(u64::from(b));
            }
        }
        let mut c = cache()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let r: &'static Hadamard = c.entry(fp).or_insert_with(|| Box::leak(Box::new(h)));
        Ok(Some(r))
    }

    /// The input transform of the folded weight `name` whose input width is `width`, or `None` when it is not folded.
    /// `gdn` is `(value heads, key groups)` of the model, used to reorder the input of `ssm_out` when the file says
    /// `gdn_v_grouped`.
    ///
    /// # Errors
    /// [`ModelError::Unsupported`] when no sign vector exists for `width` (in explicit sign mode), the width is not a
    /// multiple of the block, or the delta-net head geometry does not divide the width.
    pub fn input_for(
        &'static self,
        name: &str,
        width: usize,
        gdn: Option<(usize, usize)>,
    ) -> Result<Option<&'static Transform>, ModelError> {
        let folded =
            self.weights.contains(name) || (self.tied_output && name == "token_embd.weight");
        if !folded {
            return Ok(None);
        }
        self.check_width(name, width)?;
        let mut perm = None;
        if self.gdn_v_grouped && name.contains(".ssm_out.") {
            let (n_v, n_k) = gdn.ok_or_else(|| bad(format!("{name}: no delta-net geometry")))?;
            if n_k == 0 || n_v == 0 || !n_v.is_multiple_of(n_k) || !width.is_multiple_of(n_v) {
                return Err(bad(format!("{name}: bad GDN head geometry")));
            }
            perm = Some((width / n_v, n_k, n_v / n_k));
        }
        Ok(Some(intern(Transform {
            h: self,
            width,
            perm,
            inverse: false,
        })))
    }

    /// The row transform of the latent embedding table `name` (`h = D * (H * z)` on each looked-up row), or `None`.
    ///
    /// # Errors
    /// As [`Self::input_for`].
    pub fn row_for(
        &'static self,
        name: &str,
        width: usize,
    ) -> Result<Option<&'static Transform>, ModelError> {
        if !self.inverse.contains(name) {
            return Ok(None);
        }
        self.check_width(name, width)?;
        Ok(Some(intern(Transform {
            h: self,
            width,
            perm: None,
            inverse: true,
        })))
    }

    /// The stored (latent) form of one primal embedding row `h`: `z = H (D h)`, which the engine's row transform inverts
    /// (`h = D (H z)`). For tools and tests that fold a model offline; the runtime never calls it.
    ///
    /// # Panics
    /// If `h.len()` is not a multiple of the block size.
    #[must_use]
    pub fn latent_row(&self, h: &[f32]) -> Vec<f32> {
        let mut v = h.to_vec();
        if let Some(s) = self.signs.get(&h.len()) {
            for (a, &d) in v.iter_mut().zip(s) {
                *a *= d;
            }
        }
        fwht_blocks(&mut v, self.block);
        v
    }

    fn check_width(&self, name: &str, width: usize) -> Result<(), ModelError> {
        if !width.is_multiple_of(self.block) {
            return Err(bad(format!(
                "block size {} does not divide the input width {width} of {name}",
                self.block
            )));
        }
        if !self.signs.is_empty() && !self.signs.contains_key(&width) {
            return Err(bad(format!("no sign vector for width {width} ({name})")));
        }
        Ok(())
    }
}

/// In-place normalised Walsh-Hadamard transform of each `block` of `x` (Sylvester order: entry `(i, j)` of `H` is
/// `(-1)^popcount(i & j) / sqrt(block)`).
fn fwht_blocks(x: &mut [f32], block: usize) {
    let scale = 1.0 / (block as f32).sqrt();
    for b in x.chunks_mut(block) {
        let mut len = 1;
        while len < block {
            for i in (0..block).step_by(2 * len) {
                for j in i..i + len {
                    let (a, c) = (b[j], b[j + len]);
                    b[j] = a + c;
                    b[j + len] = a - c;
                }
            }
            len *= 2;
        }
        for v in b.iter_mut() {
            *v *= scale;
        }
    }
}

impl Transform {
    /// The input width this transform applies to.
    #[must_use]
    pub fn width(&self) -> usize {
        self.width
    }

    /// The Walsh-Hadamard block size.
    #[must_use]
    pub fn block(&self) -> usize {
        self.h.block
    }

    /// The `+1/-1` sign vector for this width, or `None` for `sign_mode = identity`.
    #[must_use]
    pub fn signs(&self) -> Option<&[f32]> {
        self.h.signs.get(&self.width).map(Vec::as_slice)
    }

    /// `(hd, nk, rep)` of the value-head reorder applied first (`ssm_out` with `gdn_v_grouped`), if any.
    #[must_use]
    pub fn perm(&self) -> Option<(usize, usize, usize)> {
        self.perm
    }

    /// Is this the row inverse `D (H z)` (embedding rows) rather than the input transform `H (D x)`?
    #[must_use]
    pub fn is_inverse(&self) -> bool {
        self.inverse
    }

    /// The transformed copy of `x` (`x.len()` is the width this transform was made for).
    ///
    /// # Panics
    /// If `x.len()` differs from the width.
    #[must_use]
    pub fn apply(&self, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.width, "hadamard transform width");
        let signs = self.h.signs.get(&self.width);
        let mut v: Vec<f32>;
        if self.inverse {
            v = x.to_vec();
            fwht_blocks(&mut v, self.h.block);
            if let Some(s) = signs {
                for (a, &d) in v.iter_mut().zip(s) {
                    *a *= d;
                }
            }
            return v;
        }
        v = match self.perm {
            Some((hd, nk, rep)) => {
                let mut o = vec![0f32; x.len()];
                for r in 0..rep {
                    for k in 0..nk {
                        let src = hd * (k + nk * r);
                        let dst = hd * (r + rep * k);
                        o[dst..dst + hd].copy_from_slice(&x[src..src + hd]);
                    }
                }
                o
            }
            None => x.to_vec(),
        };
        if let Some(s) = signs {
            for (a, &d) in v.iter_mut().zip(s) {
                *a *= d;
            }
        }
        fwht_blocks(&mut v, self.h.block);
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn h(block: usize, width: usize, signs: Vec<f32>) -> &'static Hadamard {
        let mut m = BTreeMap::new();
        if !signs.is_empty() {
            m.insert(width, signs);
        }
        Box::leak(Box::new(Hadamard {
            block,
            signs: m,
            weights: HashSet::new(),
            inverse: HashSet::new(),
            gdn_v_grouped: false,
            tied_output: false,
        }))
    }

    // covers S17-R009
    #[test]
    fn the_butterfly_is_the_dense_sylvester_matrix() {
        let (b, w) = (8usize, 16usize);
        let x: Vec<f32> = (0..w).map(|i| (i as f32 * 0.37).sin()).collect();
        let tx = Transform {
            h: h(b, w, vec![]),
            width: w,
            perm: None,
            inverse: false,
        };
        let got = tx.apply(&x);
        for blk in 0..w / b {
            for i in 0..b {
                let mut s = 0f64;
                for j in 0..b {
                    let sign = if (i & j).count_ones() % 2 == 1 {
                        -1.0
                    } else {
                        1.0
                    };
                    s += sign * f64::from(x[blk * b + j]) / (b as f64).sqrt();
                }
                assert!(
                    (f64::from(got[blk * b + i]) - s).abs() < 1e-6,
                    "block {blk} row {i}"
                );
            }
        }
    }

    // covers S17-R009
    #[test]
    fn forward_then_inverse_is_the_identity_and_signs_apply_in_the_documented_order() {
        let (b, w) = (4usize, 8usize);
        let signs: Vec<f32> = [1.0, -1.0, -1.0, 1.0, 1.0, 1.0, -1.0, -1.0].to_vec();
        let hh = h(b, w, signs.clone());
        let fwd = Transform {
            h: hh,
            width: w,
            perm: None,
            inverse: false,
        };
        let inv = Transform {
            h: hh,
            width: w,
            perm: None,
            inverse: true,
        };
        let x: Vec<f32> = (0..w).map(|i| 1.0 + i as f32 * 0.5).collect();
        // forward is H (D x); the inverse is D (H z): the inverse of the forward is the identity
        let back = inv.apply(&fwd.apply(&x));
        for (a, c) in back.iter().zip(&x) {
            assert!((a - c).abs() < 1e-5, "{a} vs {c}");
        }
        // signs go first: an impulse at index 1 (sign -1) transforms to the negated first column of H
        let mut e = vec![0f32; w];
        e[1] = 1.0;
        let y = fwd.apply(&e);
        let col1: Vec<f32> = (0..b)
            .map(|i| {
                if (i & 1).count_ones() % 2 == 1 {
                    -0.5
                } else {
                    0.5
                }
            })
            .collect();
        for i in 0..b {
            assert!((y[i] + col1[i]).abs() < 1e-6);
        }
    }

    // covers S17-R009
    #[test]
    fn the_gdn_permutation_moves_tiled_heads_to_grouped_order() {
        // hd = 2, nk = 2, rep = 3: tiled index h + hd*(k + nk*r) -> grouped h + hd*(r + rep*k)
        let (hd, nk, rep) = (2usize, 2usize, 3usize);
        let w = hd * nk * rep;
        let hh = h(w.next_power_of_two().min(w), w, vec![]);
        let _ = hh;
        let tx = Transform {
            h: Box::leak(Box::new(Hadamard {
                block: 1,
                signs: BTreeMap::new(),
                weights: HashSet::new(),
                inverse: HashSet::new(),
                gdn_v_grouped: true,
                tied_output: false,
            })),
            width: w,
            perm: Some((hd, nk, rep)),
            inverse: false,
        };
        let x: Vec<f32> = (0..w).map(|i| i as f32).collect();
        let y = tx.apply(&x);
        for r in 0..rep {
            for k in 0..nk {
                for h in 0..hd {
                    assert_eq!(y[h + hd * (r + rep * k)], x[h + hd * (k + nk * r)]);
                }
            }
        }
    }
}
