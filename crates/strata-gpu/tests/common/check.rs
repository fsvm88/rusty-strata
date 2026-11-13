//! Checks shared by the layer tests: the quantised-activation flips of S19-R010 check 2 and the routing rule of S19-R019.
//! The CPU side is `strata_engine`; the device side is read back by the callers.
#![allow(dead_code, missing_docs)]

use strata_engine::moe::top_k;
use strata_gpu::ActKind;
use strata_reference::quant::{quantize_q8_0, quantize_q8_k};

/// Quants of activation type `act` that differ between two activation vectors (the device's quantiser against the
/// CPU's), counted per block.
pub fn quant_flips(act: ActKind, cpu_side: &[f32], dev_side: &[f32]) -> usize {
    match act {
        ActKind::F32 => 0,
        ActKind::Q8_0 => {
            let (a, b) = (quantize_q8_0(cpu_side), quantize_q8_0(dev_side));
            a.iter()
                .zip(&b)
                .map(|(x, y)| x.qs.iter().zip(&y.qs).filter(|(p, q)| p != q).count())
                .sum()
        }
        ActKind::Q8K => {
            let (a, b) = (quantize_q8_k(cpu_side), quantize_q8_k(dev_side));
            a.iter()
                .zip(&b)
                .map(|(x, y)| x.qs.iter().zip(&y.qs).filter(|(p, q)| p != q).count())
                .sum()
        }
    }
}

/// The routing rule of S19-R019 for one token: the CPU probabilities `p`, the device's selection and the margin.
pub struct RouteCheck {
    /// `k`-th largest minus `(k+1)`-th largest probability.
    pub gap: f64,
    /// The device's selection is the CPU's exact top-k (as a set).
    pub exact: bool,
}

/// Asserts the device selection `dev_ids` is a top-k of `p` within `margin` (S19-R019), and reports its gap and whether
/// it is the exact top-k.
pub fn check_route(p: &[f32], dev_ids: &[usize], k: usize, margin: f64) -> RouteCheck {
    let n = p.len();
    let order = top_k(p, n);
    let gap = if k < n {
        f64::from(p[order[k - 1]]) - f64::from(p[order[k]])
    } else {
        f64::INFINITY
    };
    let mut distinct = dev_ids.to_vec();
    distinct.sort_unstable();
    distinct.dedup();
    assert_eq!(
        distinct.len(),
        k,
        "device selected {k} distinct experts: {dev_ids:?}"
    );
    assert!(
        dev_ids.iter().all(|&e| e < n),
        "device expert ids in range: {dev_ids:?}"
    );
    let min_sel = dev_ids
        .iter()
        .map(|&e| f64::from(p[e]))
        .fold(f64::INFINITY, f64::min);
    let max_unsel = (0..n)
        .filter(|e| !dev_ids.contains(e))
        .map(|e| f64::from(p[e]))
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(
        min_sel >= max_unsel - margin,
        "device selection is not a top-k within the margin {margin:e}: min selected {min_sel:e}, max unselected {max_unsel:e}, ids {dev_ids:?}"
    );
    let mut want = order[..k].to_vec();
    want.sort_unstable();
    RouteCheck {
        gap,
        exact: distinct == want,
    }
}

/// Routing weights of the CPU probabilities at the device's selection, as the engine's `route_traced`.
pub fn weights_at(p: &[f32], ids: &[usize], norm: bool) -> Vec<f32> {
    let mut w: Vec<f32> = ids.iter().map(|&e| p[e]).collect();
    if norm {
        let sum = w.iter().sum::<f32>().max(6.103_515_6e-5);
        w.iter_mut().for_each(|v| *v /= sum);
    }
    w
}
