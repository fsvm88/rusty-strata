//! What the fast-mode engines of the recurrent and small MoE families (`granite`, `lfm2`, `bailing`, `nemotron`, `gemma4`) share, and the
//! file-size sums every planner makes: planning, the guards of a load, the prompt checks and the copies between a device KV cache and a slot.

use strata_engine::attention::{KvCache, KvFormat, KvStore};
use strata_engine::model::SeqState;
use strata_gguf::{GgufSet, TensorInfo};

use crate::dense_seq::Kv;
use crate::{Hip, HipError, KvSide};

fn info_bytes(i: &TensorInfo) -> u64 {
    (i.n_elements() / i.ty.block_elems() as u64) * i.ty.block_bytes() as u64
}

/// The bytes of tensor `name` (0: not in the file).
pub(crate) fn tensor_bytes(set: &GgufSet, name: &str) -> u64 {
    set.tensor_info(name).map_or(0, info_bytes)
}

/// The bytes of all the file's tensors.
pub(crate) fn all_tensor_bytes(set: &GgufSet) -> u64 {
    set.tensor_names().map(|n| tensor_bytes(set, n)).sum()
}

/// The bytes of every tensor of layer `il`. A planner counts them all, whatever their names: a list of names forgets the one
/// that a later loader adds.
pub(crate) fn layer_bytes(set: &GgufSet, il: usize) -> u64 {
    let prefix = format!("blk.{il}.");
    set.tensor_names()
        .filter(|n| n.starts_with(&prefix))
        .map(|n| tensor_bytes(set, n))
        .sum()
}

/// How many leading layers fit `budget` bytes on top of `base`; the last one brings `head` along (what only a whole model puts on
/// the card).
///
/// # Errors
/// The bytes of the first layer when not even it fits.
pub(crate) fn fit_prefix(base: u64, head: u64, layers: &[u64], budget: u64) -> Result<usize, u64> {
    let mut used = base;
    for (il, &layer) in layers.iter().enumerate() {
        let head = if il + 1 == layers.len() { head } else { 0 };
        used = used.saturating_add(layer);
        if used.saturating_add(head) > budget {
            return if il == 0 { Err(layer) } else { Ok(il) };
        }
    }
    Ok(layers.len())
}

/// [`fit_prefix`] with the error every planner of leading layers gives.
pub(crate) fn plan_prefix(
    arch: &str,
    base: u64,
    head: u64,
    layers: &[u64],
    budget: u64,
) -> Result<usize, HipError> {
    fit_prefix(base, head, layers, budget).map_err(|layer| {
        HipError::Unsupported(format!(
            "one {arch} layer needs {layer} bytes and the HIP budget is {budget}"
        ))
    })
}

/// Which layers to take for `budget` bytes on top of `base`, given each layer's (bytes on the card, bytes read per token): all of
/// them when the `head` fits as well, which only a whole model puts there, else those with the most bytes read per byte on
/// the card until the budget is spent, at least one fewer than all. `None` when not one fits.
fn pick_layers(cost: &[(u64, u64)], base: u64, head: u64, budget: u64) -> Option<Vec<bool>> {
    if base + head + cost.iter().map(|c| c.0).sum::<u64>() <= budget {
        return Some(vec![true; cost.len()]);
    }
    let mut order: Vec<usize> = (0..cost.len()).collect();
    // read / bytes, largest first (compared without division); ties by position
    order.sort_by(|&a, &b| {
        let (ca, cb) = (cost[a], cost[b]);
        (u128::from(cb.1) * u128::from(ca.0))
            .cmp(&(u128::from(ca.1) * u128::from(cb.0)))
            .then(a.cmp(&b))
    });
    let mut mask = vec![false; cost.len()];
    let mut used = base;
    let mut last = None;
    for il in order {
        if used + cost[il].0 <= budget {
            mask[il] = true;
            used += cost[il].0;
            last = Some(il);
        }
    }
    if !mask.contains(&false) {
        // every layer without the head: a whole model would bring it, so the least useful layer stays on the host
        mask[last?] = false;
    }
    mask.contains(&true).then_some(mask)
}

/// The head's tensor: `output.weight`, or the embedding table when the file ties them.
pub(crate) fn output_name(set: &GgufSet) -> &'static str {
    if set.tensor_info("output.weight").is_some() {
        "output.weight"
    } else {
        "token_embd.weight"
    }
}

/// The bytes of the output norm and the head.
pub(crate) fn head_bytes(set: &GgufSet) -> u64 {
    tensor_bytes(set, "output_norm.weight") + tensor_bytes(set, output_name(set))
}

/// Which layers go on the device when the whole model does not fit `budget` bytes: the whole model if it fits, else the layers with the most
/// bytes the CPU engine would read per token for each byte of video memory they need (attention, recurrent and dense blocks before the routed
/// experts, of which a token reads only `experts.1 / experts.0`), until the budget is spent. `base` is what any split needs (scratch), and
/// `cache(il)` the KV bytes of a layer. `arch` names the model in the error.
pub(crate) fn plan_layers(
    set: &GgufSet,
    arch: &str,
    n_layer: usize,
    experts: (usize, usize),
    base: u64,
    cache: impl Fn(usize) -> u64,
    budget: u64,
) -> Result<Vec<bool>, HipError> {
    // (device bytes, bytes read per token) of every layer
    let mut cost = Vec::with_capacity(n_layer);
    for il in 0..n_layer {
        let prefix = format!("blk.{il}.");
        let (mut total, mut active) = (0u64, 0u64);
        for n in set.tensor_names().filter(|n| n.starts_with(&prefix)) {
            let b = tensor_bytes(set, n);
            total += b;
            active += if n.ends_with("_exps.weight") && experts.0 > 0 {
                b * experts.1 as u64 / experts.0 as u64
            } else {
                b
            };
        }
        cost.push((total + cache(il), active));
    }
    pick_layers(&cost, base, head_bytes(set), budget).ok_or_else(|| {
        HipError::Unsupported(format!(
            "not one {arch} layer fits the {} MiB of video memory available",
            budget >> 20
        ))
    })
}

/// Refuses what these engines do not run: a zero context, exact mode, a KV window and a KV format other than f32.
pub(crate) fn check_load(hip: &Hip, arch: &str, context: usize) -> Result<(), HipError> {
    if context == 0 {
        return Err(HipError::Invalid("a zero context".into()));
    }
    if !hip.fast_matvec() {
        return Err(HipError::Unsupported(format!(
            "the {arch} HIP engine needs the fast kernels (STRATA_HIP_EXACT is set)"
        )));
    }
    if hip.kv_window().is_some() || hip.kv_format_codes() != (0, 0) {
        return Err(HipError::Unsupported(format!(
            "the {arch} HIP engine keeps an f32 KV cache without a window"
        )));
    }
    Ok(())
}

/// Refuses a head width over `max` or a rotated width the attention kernels do not take.
pub(crate) fn check_head(hd: usize, n_rot: usize, max: usize) -> Result<(), HipError> {
    if hd > max || !hd.is_multiple_of(4) || n_rot > hd || !n_rot.is_multiple_of(2) {
        return Err(HipError::Unsupported(format!(
            "head size {hd} / rotated width {n_rot} is outside the attention kernels' range"
        )));
    }
    Ok(())
}

pub(crate) fn context_full(context: usize) -> HipError {
    HipError::Invalid(format!("context {context} is full"))
}

/// Checks a whole prompt at `pos` before its first chunk: a bad token found in a later chunk would be reported after the earlier ones had
/// committed KV cells and advanced the position (a retry then appends twice).
pub(crate) fn check_prompt(
    tokens: &[u32],
    pos: usize,
    context: usize,
    n_vocab: usize,
) -> Result<(), HipError> {
    if pos + tokens.len() > context {
        return Err(context_full(context));
    }
    match tokens.iter().find(|&&t| t as usize >= n_vocab) {
        Some(t) => Err(HipError::Invalid(format!(
            "token {t} outside the vocabulary {n_vocab}"
        ))),
        None => Ok(()),
    }
}

/// The first `pos` cells of a device cache as a host cache.
pub(crate) fn read_kv(
    hip: &Hip,
    kv: &Kv,
    pos: usize,
    nkv: usize,
    hd: usize,
) -> Result<KvCache, HipError> {
    let (k, v) = (
        hip.kv_read(&kv.k, pos, nkv, hd)?,
        hip.kv_read(&kv.v, pos, nkv, hd)?,
    );
    Ok(KvCache {
        format: KvFormat::F32,
        k: KvStore::from_f32(KvFormat::F32, &k, nkv * hd),
        v: KvStore::values_from_f32(KvFormat::F32, &v, nkv * hd),
        index: strata_engine::qsa::IndexCache::default(),
    })
}

/// Writes a host cache [`check_kv`] accepted into a device cache.
pub(crate) fn write_kv(hip: &Hip, kv: &Kv, c: &KvCache, hd: usize) -> Result<(), HipError> {
    hip.kv_write(&kv.k, KvSide::Keys, &c.k.to_f32(), hd)?;
    hip.kv_write(&kv.v, KvSide::Values, &c.v.to_f32(), hd)
}

/// Refuses a slot layer that does not hold `cells` values a side.
pub(crate) fn check_kv(il: usize, c: &KvCache, cells: usize) -> Result<(), HipError> {
    if c.k.len() != cells || c.v.len() != cells {
        return Err(HipError::Invalid(format!(
            "layer {il}: {} cache values, expected {cells}",
            c.k.len()
        )));
    }
    Ok(())
}

pub(crate) fn wrong_kind(il: usize) -> HipError {
    HipError::Invalid(format!("layer {il} of the slot is of another kind"))
}

/// Refuses a slot longer than the context or with another number of layers; its position otherwise.
pub(crate) fn check_slot(
    state: &SeqState,
    context: usize,
    n_layer: usize,
) -> Result<usize, HipError> {
    let (pos, layers) = (state.pos as usize, state.layers.len());
    if pos > context || layers != n_layer {
        return Err(HipError::Invalid(format!(
            "a state of {pos} positions and {layers} layers does not fit the context {context} and {n_layer} layers"
        )));
    }
    Ok(pos)
}

#[cfg(test)]
mod plan_tests {
    use super::*;

    #[test]
    fn the_leading_layers_are_counted_to_the_byte() {
        let layers = [10, 20, 30];
        for (budget, want) in [
            (104, Err(10)),
            (105, Ok(1)),
            (124, Ok(1)),
            (125, Ok(2)),
            // the last layer brings the head
            (171, Ok(2)),
            (172, Ok(3)),
        ] {
            assert_eq!(fit_prefix(95, 17, &layers, budget), want, "{budget}");
        }
        assert_eq!(
            fit_prefix(5, 5, &[10], 19),
            Err(10),
            "one layer and its head"
        );
        assert_eq!(
            fit_prefix(0, 0, &[u64::MAX, 1], u64::MAX - 1),
            Err(u64::MAX)
        );
        assert_eq!(fit_prefix(0, 7, &[], 0), Ok(0));
    }

    #[test]
    fn a_whole_model_is_taken_only_with_its_head() {
        // (bytes on the card, bytes read per token)
        let cost = [(100, 100), (100, 10), (50, 50)];
        let pick = |budget| pick_layers(&cost, 5, 40, budget);
        assert_eq!(pick(295), Some(vec![true; 3]));
        // the layers fit and the head does not: one stays behind, the one that reads the least per byte
        for budget in [255, 294] {
            assert_eq!(pick(budget), Some(vec![true, false, true]), "{budget}");
        }
        assert_eq!(pick(254), Some(vec![true, false, true]));
        assert_eq!(pick(154), Some(vec![true, false, false]));
        // the best layer does not fit, a smaller one does
        assert_eq!(pick(60), Some(vec![false, false, true]));
        assert_eq!(pick(54), None);
        // one layer that fits without its head is no split
        assert_eq!(pick_layers(&[(10, 1)], 0, 5, 12), None);
    }
}
