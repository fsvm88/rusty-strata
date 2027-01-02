//! Routed experts a device engine computes on the host during a decode token, because they are not resident (S19-R196):
//! which files that is allowed for, and the experts' feed-forwards with this engine's kernels. No device code.

use rayon::prelude::*;
use strata_gguf::{Dims, GgmlType, GgufSet};

use crate::mixtral::per_expert_name;
use crate::moe::ExpertSet;
use crate::ops::silu_mul;

/// The experts whose three matrices together are at most this many bytes run one per task; larger ones keep the
/// per-matrix parallelism (the same split as the CPU engine's MoE).
const EXPERT_TASK_MAX_BYTES: usize = 8 << 20;

/// Whether the host and a device agree on a routed expert matrix of type `ty`: `Q8_0` rows are the same bits
/// (S19-R004) and these k-quants are within 1e-5 (S19-R023). The type is the file's, not the form a device loader
/// rewrites it to.
#[must_use]
pub fn agrees(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::Q8_0 | GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::Iq4Xs
    )
}

/// Gate, up and down of every layer, as views of the file.
pub struct CpuExperts<'a> {
    layers: Vec<[ExpertSet<'a>; 3]>,
    e: usize,
}

impl<'a> CpuExperts<'a> {
    /// The experts of the layers whose stacked gate, up and down tensors are `names`, of width `ff` over `e`, `n_expert`
    /// a layer. A stack may also be stored as one tensor per expert (the old Mixtral layout).
    ///
    /// # Errors
    /// Why the host cannot compute these experts: a type outside [`agrees`], or a tensor of another shape.
    pub fn open(
        set: &'a GgufSet,
        names: &[[String; 3]],
        (e, ff): (usize, usize),
        n_expert: usize,
    ) -> Result<Self, String> {
        let layers = names
            .iter()
            .map(|[gate, up, down]| {
                Ok([
                    stack(set, gate, (ff, e), n_expert)?,
                    stack(set, up, (ff, e), n_expert)?,
                    stack(set, down, (e, ff), n_expert)?,
                ])
            })
            .collect::<Result<_, String>>()?;
        Ok(Self { layers, e })
    }

    /// The unweighted outputs of the experts `ids` of layer `il` for the one row `x`, `ids.len() * e` values in the
    /// order of `ids`: `down(silu(gate x) * (up x))` with the kernels of [`crate::moe`].
    ///
    /// # Panics
    /// A layer or expert outside the model, or a row of another width (programming errors).
    #[must_use]
    pub fn outputs(&self, il: usize, ids: &[usize], x: &[f32]) -> Vec<f32> {
        let [gate, up, down] = &self.layers[il];
        let one = |id: usize, out: &mut [f32]| {
            let (gate, up, down) = (gate.get(id), up.get(id), down.get(id));
            let mut g = vec![0f32; gate.rows];
            let mut u = vec![0f32; up.rows];
            let small = gate.stored_bytes() + up.stored_bytes() + down.stored_bytes()
                <= EXPERT_TASK_MAX_BYTES;
            if small {
                gate.matvec_seq(x, &mut g);
                up.matvec_seq(x, &mut u);
                silu_mul(&mut g, &u);
                down.matvec_seq(&g, out);
            } else {
                gate.matvec(x, &mut g);
                up.matvec(x, &mut u);
                silu_mul(&mut g, &u);
                down.matvec(&g, out);
            }
        };
        let mut outs = vec![0f32; ids.len() * self.e];
        outs.par_chunks_mut(self.e.max(1))
            .zip(ids.par_iter())
            .for_each(|(out, &id)| one(id, out));
        outs
    }
}

/// One expert stack of `rows` by `cols` matrices.
fn stack<'a>(
    set: &'a GgufSet,
    name: &str,
    (rows, cols): (usize, usize),
    n_expert: usize,
) -> Result<ExpertSet<'a>, String> {
    let allowed = |name: &str, ty: GgmlType| {
        if agrees(ty) {
            Ok(())
        } else {
            Err(format!("{name} is {ty:?}"))
        }
    };
    let bad = |e: &dyn std::fmt::Display| format!("{name}: {e}");
    if set.tensor_info(name).is_some() {
        let v = set
            .view(name, &[cols, rows, n_expert], Dims::Padded)
            .map_err(|e| bad(&e))?;
        allowed(name, v.ty)?;
        return ExpertSet::new(v.data, v.ty, rows, cols, n_expert).map_err(|e| bad(&e));
    }
    let mut parts = Vec::with_capacity(n_expert);
    let mut first = None;
    for ex in 0..n_expert {
        let own = per_expert_name(name, ex).ok_or_else(|| format!("missing tensor {name}"))?;
        let v = set
            .view(&own, &[cols, rows], Dims::Padded)
            .map_err(|e| format!("{own}: {e}"))?;
        allowed(&own, v.ty)?;
        if *first.get_or_insert(v.ty) != v.ty {
            return Err(format!("{own}: the experts of a layer differ in type"));
        }
        parts.push(v.data);
    }
    let ty = first.ok_or_else(|| format!("{name}: no experts"))?;
    ExpertSet::per_expert(parts, ty, rows, cols).map_err(|e| bad(&e))
}
