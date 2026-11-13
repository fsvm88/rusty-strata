//! Elementwise and normalisation ops with ggml's exact f32/f64 evaluation order (spec S04, S11 class N1).

/// Eight-lane dot product with a fixed combination order, so results do not depend on SIMD width or thread count.
/// Delegates to the AVX2-or-scalar kernel in `strata_gguf::vecdot::dot_f32` (bit-identical either way).
#[must_use]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    strata_gguf::vecdot::dot_f32(a, b)
}

/// `x / (1 + e^-x)`
#[must_use]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// ggml's AVX2 `ggml_v_expf` for one lane: llama.cpp's oracle build computes softmax and SiLU with this polynomial
/// (not libm), with fma contractions and two special-case bit paths. Reproducing it is what makes the grouped
/// softmax/SiLU bit-identical to the oracle (S17c-U12). Per-lane this equals the vector kernel: its only group-level
/// behaviour is a fast path that is the same expression as the per-lane branch.
#[must_use]
pub fn expf_ggml(x: f32) -> f32 {
    const R: f32 = 12_582_912.0; // 0x1.8p23
    // ggml's constants exactly (`0x1.715476p+0` and `0x1.573e2ep-5` in `vec.h`). A decimal literal rounds to the
    // neighbouring float for both, which is a 1-ULP softmax/SiLU divergence from the oracle; `from_bits` keeps them.
    const LOG2E: f32 = f32::from_bits(0x3fb8_aa3b);
    const T1_C: f32 = f32::from_bits(0x3d2b_9f17);
    let z = x.mul_add(LOG2E, R);
    let n = z - R;
    let inner = (-n).mul_add(0.693_145_75, x);
    let b = (-n).mul_add(1.428_606_8e-6, inner);
    let e = z.to_bits() << 23;
    let k = f32::from_bits(e.wrapping_add(0x3f80_0000));
    let c = n.abs() > 126.0;
    let u = b * b;
    let t1 = 0.008_247_39f32.mul_add(b, T1_C);
    let t2 = 0.166_683_96f32.mul_add(b, 0.499_991_27);
    let j = t1.mul_add(u, t2).mul_add(u, 0.999_999_4 * b);
    if !c {
        return j.mul_add(k, k);
    }
    let g = if n <= 0.0 { 0x8200_0000u32 } else { 0 };
    let s1 = f32::from_bits(g.wrapping_add(0x7f00_0000));
    let s2 = f32::from_bits(e.wrapping_sub(g));
    let d = n.abs() > 192.0;
    if d { s1 * s1 } else { s2.mul_add(j, s2) * s1 }
}

/// `silu(gate) * up` in llama.cpp's `ggml_vec_swiglu_f32` form: full 8-element groups use the vector `expf`, the tail
/// uses the libm one (S17c-U12).
pub fn silu_mul(gate: &mut [f32], up: &[f32]) {
    debug_assert_eq!(gate.len(), up.len());
    let n = gate.len();
    let mut i = 0;
    while i + 8 <= n {
        for j in 0..8 {
            let x = gate[i + j];
            gate[i + j] = (x / (1.0 + expf_ggml(-x))) * up[i + j];
        }
        i += 8;
    }
    while i < n {
        gate[i] = silu(gate[i]) * up[i];
        i += 1;
    }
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

/// [`softmax`] over `x` with an attention sink: the sink's logit joins the maximum and the denominator and its weight is
/// dropped (ggml `soft_max_ext` with a `sinks` tensor, as `gpt-oss` uses: the sink absorbs probability mass and adds no
/// value row). The order is ggml's: the maximum over the scores and the sink, the group sums of the scores, then the
/// sink's `expf(sink - max)` added to the double sum before the reciprocal.
pub fn softmax_with_sink(x: &mut [f32], sink: f32) {
    let max = x
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max)
        .max(sink);
    let mut sum = 0f64;
    let mut i = 0;
    while i + 8 <= x.len() {
        for j in 0..8 {
            x[i + j] = expf_ggml(x[i + j] - max);
        }
        let v = &x[i..i + 8];
        sum += f64::from(((v[0] + v[4]) + (v[2] + v[6])) + ((v[1] + v[5]) + (v[3] + v[7])));
        i += 8;
    }
    while i < x.len() {
        let v = (x[i] - max).exp();
        x[i] = v;
        sum += f64::from(v);
        i += 1;
    }
    sum += f64::from((sink - max).exp());
    let scale = (1.0 / sum) as f32;
    for v in x.iter_mut() {
        *v *= scale;
    }
}

/// In-place softmax (ggml: f32 exp, f64 sum, scale by `1/sum`).
pub fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    // llama.cpp's `ggml_vec_soft_max_f32`: full 8-element groups use the vector exp and their f32 horizontal sum is
    // accumulated in double; the tail uses libm exp, also in double. Then `1.0/sum` (double) scales in f32.
    let mut sum = 0f64;
    let mut i = 0;
    while i + 8 <= x.len() {
        for j in 0..8 {
            x[i + j] = expf_ggml(x[i + j] - max);
        }
        let v = &x[i..i + 8];
        sum += f64::from(((v[0] + v[4]) + (v[2] + v[6])) + ((v[1] + v[5]) + (v[3] + v[7])));
        i += 8;
    }
    while i < x.len() {
        let v = (x[i] - max).exp();
        x[i] = v;
        sum += f64::from(v);
        i += 1;
    }
    let scale = (1.0 / sum) as f32;
    for v in x.iter_mut() {
        *v *= scale;
    }
}
