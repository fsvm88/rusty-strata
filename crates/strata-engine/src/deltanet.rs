//! Gated delta net recurrence and causal depthwise convolution (spec S04-R030), one token at a time.

use crate::ops::{l2_norm, silu};

/// Per-sequence recurrent state of one linear-attention layer.
#[derive(Clone)]
pub struct LinearState {
    /// Last `conv_kernel - 1` inputs of the convolution, oldest first: `[kernel-1][conv_dim]`.
    pub conv: Vec<f32>,
    /// `S[v_head][j][i]` with `i` (key dimension) contiguous: `[n_v_heads][dv][dk]`.
    pub s: Vec<f32>,
}

/// Static shape of a linear-attention layer.
#[derive(Clone, Copy, Debug)]
pub struct LinearShape {
    /// Convolution width (4).
    pub conv_kernel: usize,
    /// Key/value head dimension (`ssm.state_size`, 128).
    pub head_dim: usize,
    /// Number of key heads (`ssm.group_count`).
    pub n_k_heads: usize,
    /// Number of value heads (`ssm.time_step_rank`).
    pub n_v_heads: usize,
}

impl LinearShape {
    /// `n_k_heads * head_dim`
    #[must_use]
    pub fn key_dim(&self) -> usize {
        self.n_k_heads * self.head_dim
    }
    /// `n_v_heads * head_dim`
    #[must_use]
    pub fn value_dim(&self) -> usize {
        self.n_v_heads * self.head_dim
    }
    /// Channels of the convolution: `2 * key_dim + value_dim`.
    #[must_use]
    pub fn conv_dim(&self) -> usize {
        2 * self.key_dim() + self.value_dim()
    }
    /// A zero state.
    #[must_use]
    pub fn new_state(&self) -> LinearState {
        LinearState {
            conv: vec![0.0; (self.conv_kernel - 1) * self.conv_dim()],
            s: vec![0.0; self.n_v_heads * self.head_dim * self.head_dim],
        }
    }
}

/// Causal depthwise conv over `[state columns..., qkv]` with kernel `w[ch*kernel + k]`, then SiLU; updates the state.
pub fn conv_step(
    shape: &LinearShape,
    st: &mut LinearState,
    qkv: &[f32],
    w: &[f32],
    out: &mut [f32],
) {
    let (kernel, cd) = (shape.conv_kernel, shape.conv_dim());
    for ch in 0..cd {
        let mut acc = 0f32;
        for k in 0..kernel - 1 {
            acc += st.conv[k * cd + ch] * w[ch * kernel + k];
        }
        acc += qkv[ch] * w[ch * kernel + kernel - 1];
        out[ch] = silu(acc);
    }
    // shift the window: drop the oldest column, append the new input
    st.conv.copy_within(cd.., 0);
    let tail = (kernel - 2) * cd;
    st.conv[tail..tail + cd].copy_from_slice(qkv);
}

/// One recurrence step for all value heads. `conv_out` is the convolved `[q | k | v]`; `g` (log decay) and `beta` are per
/// value head; value head `j` reads key head `j % n_k_heads`. Returns the per-head outputs in `out` (`value_dim`).
pub fn delta_step(
    shape: &LinearShape,
    st: &mut LinearState,
    conv_out: &[f32],
    g: &[f32],
    beta: &[f32],
    eps: f32,
    out: &mut [f32],
) {
    let (dk, kd) = (shape.head_dim, shape.key_dim());
    let mut q = conv_out[..kd].to_vec();
    let mut k = conv_out[kd..2 * kd].to_vec();
    let v = &conv_out[2 * kd..];
    for h in 0..shape.n_k_heads {
        l2_norm(&mut q[h * dk..(h + 1) * dk], eps);
        l2_norm(&mut k[h * dk..(h + 1) * dk], eps);
    }
    let scale = 1.0 / (dk as f32).sqrt();
    for h in 0..shape.n_v_heads {
        let kh = h % shape.n_k_heads;
        let qh: Vec<f32> = q[kh * dk..(kh + 1) * dk]
            .iter()
            .map(|&x| x * scale)
            .collect();
        let kk = &k[kh * dk..(kh + 1) * dk];
        let s = &mut st.s[h * dk * dk..(h + 1) * dk * dk];
        let decay = g[h].exp();
        for x in s.iter_mut() {
            *x *= decay;
        }
        let vh = &v[h * dk..(h + 1) * dk];
        let o = &mut out[h * dk..(h + 1) * dk];
        for j in 0..dk {
            let row = &mut s[j * dk..(j + 1) * dk];
            let sk = crate::ops::dot(row, kk);
            let d = (vh[j] - sk) * beta[h];
            for (sv, &kv) in row.iter_mut().zip(kk) {
                *sv += kv * d;
            }
            o[j] = crate::ops::dot(row, &qh);
        }
    }
}

/// One recurrence step of Kimi Delta Attention (`bailingmoe3`, spec S17-R010) for all heads: [`delta_step`] with the decay
/// per key channel instead of per head. `conv_out` is the convolved `[q | k | v]`; `g` holds the log decay of every key
/// channel (`n_v_heads * head_dim`, head-major) and `beta` the per-head step size. Per head: `S[:, i] *= exp(g[i])`, then
/// `d = (v - S k) * beta`, `S += d k^T`, `out = S (q / sqrt(dk))` (llama.cpp's gated delta net kernel, `kda` branch).
/// Key and value heads are the same heads (`n_k_heads == n_v_heads`).
pub fn kda_step(
    shape: &LinearShape,
    st: &mut LinearState,
    conv_out: &[f32],
    g: &[f32],
    beta: &[f32],
    eps: f32,
    out: &mut [f32],
) {
    assert_eq!(shape.n_k_heads, shape.n_v_heads, "KDA heads are shared");
    let (dk, kd) = (shape.head_dim, shape.key_dim());
    assert_eq!(g.len(), shape.value_dim(), "one log decay per key channel");
    let mut q = conv_out[..kd].to_vec();
    let mut k = conv_out[kd..2 * kd].to_vec();
    let v = &conv_out[2 * kd..];
    for h in 0..shape.n_k_heads {
        l2_norm(&mut q[h * dk..(h + 1) * dk], eps);
        l2_norm(&mut k[h * dk..(h + 1) * dk], eps);
    }
    let scale = 1.0 / (dk as f32).sqrt();
    for h in 0..shape.n_v_heads {
        let qh: Vec<f32> = q[h * dk..(h + 1) * dk].iter().map(|&x| x * scale).collect();
        let kk = &k[h * dk..(h + 1) * dk];
        let s = &mut st.s[h * dk * dk..(h + 1) * dk * dk];
        let decay: Vec<f32> = g[h * dk..(h + 1) * dk].iter().map(|x| x.exp()).collect();
        for row in s.chunks_mut(dk) {
            for (sv, &dv) in row.iter_mut().zip(&decay) {
                *sv *= dv;
            }
        }
        let vh = &v[h * dk..(h + 1) * dk];
        let o = &mut out[h * dk..(h + 1) * dk];
        for j in 0..dk {
            let row = &mut s[j * dk..(j + 1) * dk];
            let sk = crate::ops::dot(row, kk);
            let d = (vh[j] - sk) * beta[h];
            for (sv, &kv) in row.iter_mut().zip(kk) {
                *sv += kv * d;
            }
            o[j] = crate::ops::dot(row, &qh);
        }
    }
}
