//! What the fast-mode engines of the recurrent and small MoE families (`granite`, `lfm2`, `bailing`, `nemotron`, `gemma4`) share, and the
//! file-size sums every planner makes: planning, the guards of a load, the prompt checks and the copies between a device KV cache and a slot.

use std::ops::Range;

use strata_engine::attention::{KvCache, KvFormat, KvStore};
use strata_engine::model::LayerState;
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

/// Refuses a zero context.
pub(crate) fn check_context(context: usize) -> Result<(), HipError> {
    if context == 0 {
        return Err(HipError::Invalid("a zero context".into()));
    }
    Ok(())
}

/// Refuses a split outside `1..=n_layer`.
pub(crate) fn check_split(split: usize, n_layer: usize) -> Result<(), HipError> {
    if split == 0 || split > n_layer {
        return Err(HipError::Invalid(format!(
            "split {split} outside 1..={n_layer}"
        )));
    }
    Ok(())
}

/// Refuses what these engines do not run: a zero context, exact mode, a KV window and a KV format other than f32.
pub(crate) fn check_load(hip: &Hip, arch: &str, context: usize) -> Result<(), HipError> {
    check_context(context)?;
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

/// Refuses a rollback past the sequence's current position, before any cache is touched.
pub(crate) fn check_rollback(pos: usize, n: usize) -> Result<(), HipError> {
    if n > pos {
        return Err(HipError::Invalid(format!(
            "cannot roll back to {n}: the position is {pos}"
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

/// What the cache of an attention layer holds for every position of the sequence.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Cells {
    /// This many key values and as many of the other side.
    Both(usize),
    /// This many key values; the other side is not used (the latent caches of MLA).
    Keys(usize),
    /// The layer has no attention: its cache is a placeholder.
    None,
}

/// Refuses a saved state that this model cannot go on from, before anything of it is written: a state installed in part leaves
/// some layers with the new sequence and the others with the old one. `fresh` is a new state of the model: every layer must be of
/// its kind, and a recurrent one of its size. A layer that stays on the host is held to the same: the CPU engine indexes what it is given.
///
/// Returns the position.
pub(crate) fn check_state(
    (pos, layers): (u32, &[LayerState]),
    fresh: &[LayerState],
    context: usize,
    cells: impl Fn(usize) -> Cells,
) -> Result<usize, HipError> {
    let pos = pos as usize;
    if pos > context || layers.len() != fresh.len() {
        return Err(HipError::Invalid(format!(
            "a state of {pos} positions and {} layers does not fit the context {context} and {} layers",
            layers.len(),
            fresh.len()
        )));
    }
    for (il, (layer, new)) in layers.iter().zip(fresh).enumerate() {
        match (layer, new) {
            (LayerState::Attn(c), LayerState::Attn(_)) => {
                let (k, v) = match cells(il) {
                    Cells::Both(w) => (pos * w, pos * w),
                    Cells::Keys(w) => (pos * w, c.v.len()),
                    Cells::None => continue,
                };
                if (c.k.len(), c.v.len()) != (k, v) {
                    return Err(HipError::Invalid(format!(
                        "layer {il} of the slot holds {} and {} cache values, expected {k} and {v}",
                        c.k.len(),
                        c.v.len()
                    )));
                }
            }
            (LayerState::Linear(s), LayerState::Linear(new)) => {
                if (s.conv.len(), s.s.len()) != (new.conv.len(), new.s.len()) {
                    return Err(HipError::Invalid(format!(
                        "layer {il} of the slot has a recurrent state of {} and {} values, expected {} and {}",
                        s.conv.len(),
                        s.s.len(),
                        new.conv.len(),
                        new.s.len()
                    )));
                }
            }
            _ => return Err(wrong_kind(il)),
        }
    }
    Ok(pos)
}

pub(crate) fn wrong_kind(il: usize) -> HipError {
    HipError::Invalid(format!("layer {il} of the slot is of another kind"))
}

/// Neighbouring layers on one side of a split model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LayerRun {
    /// Its layers in the model.
    pub(crate) layers: Range<usize>,
    /// Their places among the device layers; `None` for host layers.
    pub(crate) device: Option<Range<usize>>,
}

/// The runs of device layers (`true` in `mask`) and of host layers, in model order.
pub(crate) fn layer_runs(mask: &[bool]) -> Vec<LayerRun> {
    let (mut il, mut on_device) = (0, 0);
    let runs = mask.chunk_by(|a, b| a == b).map(|run| {
        let layers = il..il + run.len();
        il = layers.end;
        let device = run[0].then(|| {
            let at = on_device;
            on_device += run.len();
            at..on_device
        });
        LayerRun { layers, device }
    });
    runs.collect()
}

#[cfg(test)]
mod rollback_tests {
    use super::check_rollback;

    #[test]
    fn rollback_checks_the_position_before_touching_state() {
        assert!(check_rollback(3, 0).is_ok());
        assert!(check_rollback(3, 3).is_ok());
        let e = check_rollback(3, 4).unwrap_err().to_string();
        assert!(
            e.contains("cannot roll back to 4: the position is 3"),
            "{e}"
        );
    }
}

#[cfg(test)]
mod run_tests {
    use super::{LayerRun, layer_runs};

    #[test]
    fn the_runs_cover_the_model_in_order() {
        let run = |layers, device| LayerRun { layers, device };
        assert_eq!(layer_runs(&[]), []);
        assert_eq!(layer_runs(&[true; 3]), [run(0..3, Some(0..3))]);
        assert_eq!(layer_runs(&[false; 2]), [run(0..2, None)]);
        assert_eq!(
            layer_runs(&[false, true, true, false, true]),
            [
                run(0..1, None),
                run(1..3, Some(0..2)),
                run(3..4, None),
                run(4..5, Some(2..3)),
            ]
        );
    }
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
    fn context_and_split_checks_keep_their_errors() {
        assert_eq!(check_context(1), Ok(()));
        assert_eq!(
            check_context(0),
            Err(HipError::Invalid("a zero context".into()))
        );
        assert_eq!(check_split(1, 4), Ok(()));
        assert_eq!(check_split(4, 4), Ok(()));
        for (split, n_layer, says) in [
            (0, 4, "split 0 outside 1..=4"),
            (5, 4, "split 5 outside 1..=4"),
            (1, 0, "split 1 outside 1..=0"),
        ] {
            assert_eq!(
                check_split(split, n_layer),
                Err(HipError::Invalid(says.into())),
                "{split}/{n_layer}"
            );
        }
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

#[cfg(test)]
mod state_tests {
    use super::*;
    use strata_engine::attention::KvFormat;
    use strata_engine::deltanet::LinearState;

    fn attn(k: usize, v: usize) -> LayerState {
        let mut c = KvCache::new(KvFormat::F32);
        c.k.push(&vec![0.0; k], k.max(1));
        c.v.push(&vec![0.0; v], v.max(1));
        LayerState::Attn(c)
    }

    fn linear(conv: usize, s: usize) -> LayerState {
        LayerState::Linear(LinearState {
            conv: vec![0.0; conv],
            s: vec![0.0; s],
        })
    }

    // covers S24-R005
    #[test]
    fn a_state_is_taken_only_when_every_layer_fits() {
        let fresh = [attn(0, 0), linear(6, 4), attn(0, 0), attn(0, 0)];
        let cells = |il| [Cells::Both(8), Cells::None, Cells::Keys(5), Cells::None][il];
        let check = |pos, layers: &[LayerState]| {
            check_state((pos, layers), &fresh, 10, cells).map_err(|e| e.to_string())
        };
        let state = |a, b, c| [a, b, c, attn(0, 0)];
        assert_eq!(
            check(3, &state(attn(24, 24), linear(6, 4), attn(15, 0))),
            Ok(3)
        );
        assert_eq!(check(0, &fresh), Ok(0));
        for (pos, layers, says) in [
            (3, state(attn(24, 16), linear(6, 4), attn(15, 0)), "layer 0"),
            (3, state(attn(16, 24), linear(6, 4), attn(15, 0)), "layer 0"),
            (3, state(attn(24, 24), linear(6, 5), attn(15, 0)), "layer 1"),
            (3, state(attn(24, 24), linear(5, 4), attn(15, 0)), "layer 1"),
            (
                3,
                state(attn(24, 24), attn(0, 0), attn(15, 0)),
                "another kind",
            ),
            (3, state(attn(24, 24), linear(6, 4), attn(10, 0)), "layer 2"),
            (
                11,
                state(attn(88, 88), linear(6, 4), attn(55, 0)),
                "context 10",
            ),
        ] {
            let e = check(pos, &layers).unwrap_err();
            assert!(e.contains(says), "{e}");
        }
        assert!(check(0, &fresh[..3]).unwrap_err().contains("3 layers"));
    }
}
