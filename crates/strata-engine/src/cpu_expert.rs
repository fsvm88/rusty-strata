//! Routed experts a device engine computes on the host during a decode token, because they are not resident (S19-R196):
//! which files that is allowed for, and the experts' feed-forwards with this engine's kernels. No device code.

use std::sync::OnceLock;

use strata_gguf::{Dims, GgmlType, GgufSet};

use crate::linear::{Matrix, QAct};
use crate::mixtral::per_expert_name;
use crate::moe::ExpertSet;
use crate::ops::silu_mul;
use crate::spin_pool::SpinPool;

/// Output rows one task of the pool computes.
const ROWS: usize = 64;

/// The spinning threads the experts run on, besides the caller: a token asks once a layer, too often and too briefly
/// for a sleeping pool's wake-ups. As many as `qwen4exp`'s pool (not measured here).
fn pool() -> &'static SpinPool {
    static POOL: OnceLock<SpinPool> = OnceLock::new();
    POOL.get_or_init(|| SpinPool::new(crate::threads::workers().saturating_sub(1).min(7)))
}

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
        let gates: Vec<Matrix<'_>> = ids.iter().map(|&id| gate.get(id)).collect();
        let ups: Vec<Matrix<'_>> = ids.iter().map(|&id| up.get(id)).collect();
        let downs: Vec<Matrix<'_>> = ids.iter().map(|&id| down.get(id)).collect();
        pooled(&gates, &ups, &downs, x, self.e)
            .unwrap_or_else(|| one_by_one(&gates, &ups, &downs, x, self.e))
    }
}

/// [`CpuExperts::outputs`] on the pool: one region for the rows of every gate and up, one for every down. The matrices
/// are spread over the threads however many experts there are. `None` where a width is not a whole number of tasks.
fn pooled(
    gates: &[Matrix<'_>],
    ups: &[Matrix<'_>],
    downs: &[Matrix<'_>],
    x: &[f32],
    e: usize,
) -> Option<Vec<f32>> {
    let ff = gates.first()?.rows;
    if !ff.is_multiple_of(ROWS) || !e.is_multiple_of(ROWS) {
        return None;
    }
    // gate then up of each expert, `ff` values each
    let mats: Vec<Matrix<'_>> = gates.iter().zip(ups).flat_map(|(&g, &u)| [g, u]).collect();
    // the row is quantised once for each type that reads it
    let mut types: Vec<GgmlType> = mats.iter().map(Matrix::ty).collect();
    types.sort_by_key(|&t| t as u32);
    types.dedup();
    let acts: Vec<(GgmlType, QAct)> = types
        .into_iter()
        .map(|t| Some((t, QAct::for_type(t, x)?)))
        .collect::<Option<_>>()?;
    let act_of: Vec<&QAct> = mats
        .iter()
        .map(|m| acts.iter().find(|(t, _)| *t == m.ty()).map(|(_, a)| a))
        .collect::<Option<_>>()?;
    let mut gu = vec![0f32; mats.len() * ff];
    let per = ff / ROWS;
    pool().par_for_chunks_mut(&mut gu, ROWS, &|i, out| {
        let m = i / per;
        let ok = mats[m].rows_with(act_of[m], (i % per) * ROWS, out);
        debug_assert!(ok, "a checked gate or up refused its rows");
    });
    for pair in gu.chunks_mut(2 * ff) {
        let (g, u) = pair.split_at_mut(ff);
        silu_mul(g, u);
    }
    let down_acts: Vec<QAct> = downs
        .iter()
        .zip(gu.chunks(2 * ff))
        .map(|(d, pair)| QAct::for_type(d.ty(), &pair[..ff]))
        .collect::<Option<_>>()?;
    let mut outs = vec![0f32; downs.len() * e];
    let per = e / ROWS;
    pool().par_for_chunks_mut(&mut outs, ROWS, &|i, out| {
        let m = i / per;
        let ok = downs[m].rows_with(&down_acts[m], (i % per) * ROWS, out);
        debug_assert!(ok, "a checked down refused its rows");
    });
    Some(outs)
}

/// Each expert's three products after one another, each spread over the rows.
fn one_by_one(
    gates: &[Matrix<'_>],
    ups: &[Matrix<'_>],
    downs: &[Matrix<'_>],
    x: &[f32],
    e: usize,
) -> Vec<f32> {
    let mut outs = vec![0f32; downs.len() * e];
    for (((gate, up), down), out) in gates
        .iter()
        .zip(ups)
        .zip(downs)
        .zip(outs.chunks_mut(e.max(1)))
    {
        let mut g = vec![0f32; gate.rows];
        let mut u = vec![0f32; up.rows];
        gate.matvec(x, &mut g);
        up.matvec(x, &mut u);
        silu_mul(&mut g, &u);
        down.matvec(&g, out);
    }
    outs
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
