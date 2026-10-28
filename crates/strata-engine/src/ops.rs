//! Elementwise and normalisation ops with ggml's exact f32/f64 evaluation order (spec S04, S11 class N1).

/// Eight-lane dot product with a fixed combination order, so results do not depend on SIMD width or thread count.
#[must_use]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = [0f32; 8];
    let (ca, ra) = a.as_chunks::<8>();
    let (cb, rb) = b.as_chunks::<8>();
    for (x, y) in ca.iter().zip(cb) {
        for j in 0..8 {
            acc[j] += x[j] * y[j];
        }
    }
    for (j, (x, y)) in ra.iter().zip(rb).enumerate() {
        acc[j] += x * y;
    }
    ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]))
}

/// `x / (1 + e^-x)`
#[must_use]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// `1 / (1 + e^-x)`
#[must_use]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// ggml's softplus: identity above 20, else `ln(1 + e^x)`.
#[must_use]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { (1.0 + x.exp()).ln() }
}

/// The RMS scale `1/sqrt(mean(x^2) + eps)`; the sum of squares is accumulated in f64 as ggml does.
fn rms_scale(x: &[f32], eps: f32) -> f32 {
    let sum: f64 = x.iter().map(|&v| f64::from(v * v)).sum();
    let mean = (sum / x.len() as f64) as f32;
    1.0 / (mean + eps).sqrt()
}

/// `out = x * rms_scale(x)`
pub fn rms_norm(x: &[f32], eps: f32, out: &mut [f32]) {
    let s = rms_scale(x, eps);
    for (o, &v) in out.iter_mut().zip(x) {
        *o = v * s;
    }
}

/// `out = (x * rms_scale(x)) * w`
pub fn rms_norm_weighted(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let s = rms_scale(x, eps);
    for ((o, &v), &g) in out.iter_mut().zip(x).zip(w) {
        *o = (v * s) * g;
    }
}

/// The L2 normalisation used by gated delta net: `rms_norm(x, eps/n) / sqrt(n)`.
pub fn l2_norm(x: &mut [f32], eps: f32) {
    let n = x.len() as f32;
    let s = rms_scale(x, eps / n);
    let t = 1.0 / n.sqrt();
    for v in x.iter_mut() {
        *v = (*v * s) * t;
    }
}

/// In-place softmax (ggml: f32 exp, f64 sum, scale by `1/sum`).
pub fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0f64;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += f64::from(*v);
    }
    let scale = (1.0 / sum) as f32;
    for v in x.iter_mut() {
        *v *= scale;
    }
}
