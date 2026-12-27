//! Gated delta net recurrence and causal depthwise convolution (spec S04-R030), one token at a time.

use crate::model::{ModelError, dim_add, dim_mul};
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
    /// Values of the convolution window: the last `conv_kernel - 1` inputs of every channel.
    #[must_use]
    pub fn window_len(&self) -> usize {
        (self.conv_kernel - 1) * self.conv_dim()
    }
    /// Values of the recurrent state: a `head_dim` square per value head.
    #[must_use]
    pub fn state_len(&self) -> usize {
        self.value_dim() * self.head_dim
    }
    /// Refuses a shape the layer cannot run, and one whose widths overflow where a load or a state multiplies them (S17-R003,
    /// ADR 0040). The sizes themselves are checked to be positive by the caller.
    ///
    /// # Errors
    /// [`ModelError::Hparam`] naming the first problem.
    pub fn validate(&self) -> Result<(), ModelError> {
        // the window keeps `conv_kernel - 1` columns: a kernel of 1 underflows the shift in `conv_step`
        if self.conv_kernel < 2 {
            return Err(ModelError::Hparam(
                "ssm.conv_kernel must be at least 2".into(),
            ));
        }
        if self.n_k_heads == 0 || !self.n_v_heads.is_multiple_of(self.n_k_heads) {
            return Err(ModelError::Hparam(
                "ssm.time_step_rank is not a multiple of ssm.group_count".into(),
            ));
        }
        let key = dim_mul(
            "ssm.group_count * ssm.state_size",
            self.n_k_heads,
            self.head_dim,
        )?;
        let value = dim_mul(
            "ssm.time_step_rank * ssm.state_size",
            self.n_v_heads,
            self.head_dim,
        )?;
        let conv = dim_add(
            "the linear convolution width",
            dim_mul("2 * the key width", key, 2)?,
            value,
        )?;
        // the kernel weights are the largest product with it: the window holds one column fewer
        dim_mul("the linear convolution kernel", self.conv_kernel, conv)?;
        dim_mul("the linear recurrent state size", value, self.head_dim)?;
        Ok(())
    }

    /// A zero state.
    #[must_use]
    pub fn new_state(&self) -> LinearState {
        LinearState {
            conv: vec![0.0; self.window_len()],
            s: vec![0.0; self.state_len()],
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

/// The per-head update after its decay has been applied: `d = (v - S k) * beta`, `S += d k^T`, `out = S q`.
fn update_head(s: &mut [f32], kk: &[f32], vh: &[f32], qh: &[f32], beta: f32, o: &mut [f32]) {
    let dk = kk.len();
    for j in 0..dk {
        let row = &mut s[j * dk..(j + 1) * dk];
        let sk = crate::ops::dot(row, kk);
        let d = (vh[j] - sk) * beta;
        for (sv, &kv) in row.iter_mut().zip(kk) {
            *sv += kv * d;
        }
        o[j] = crate::ops::dot(row, qh);
    }
}

/// The normed `[q | k]` halves of `conv_out`, with one L2 norm per key head.
fn prepare_qk(shape: &LinearShape, conv_out: &[f32], eps: f32) -> (Vec<f32>, Vec<f32>) {
    let (dk, kd) = (shape.head_dim, shape.key_dim());
    let mut q = conv_out[..kd].to_vec();
    let mut k = conv_out[kd..2 * kd].to_vec();
    for h in 0..shape.n_k_heads {
        l2_norm(&mut q[h * dk..(h + 1) * dk], eps);
        l2_norm(&mut k[h * dk..(h + 1) * dk], eps);
    }
    (q, k)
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
    let (q, k) = prepare_qk(shape, conv_out, eps);
    let v = &conv_out[2 * kd..];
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
        update_head(s, kk, vh, &qh, beta[h], o);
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
    let (q, k) = prepare_qk(shape, conv_out, eps);
    let v = &conv_out[2 * kd..];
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
        update_head(s, kk, vh, &qh, beta[h], o);
    }
}

/// Whether layer `il` of a hybrid model is full attention: the last of every `interval` layers is, the others are recurrent.
#[must_use]
pub fn is_attention_layer(il: usize, interval: usize) -> bool {
    (il + 1).is_multiple_of(interval)
}

#[cfg(test)]
mod interval_tests {
    use super::is_attention_layer;

    #[test]
    fn the_last_layer_of_every_interval_is_attention() {
        let attention = |interval| -> Vec<usize> {
            (0..9)
                .filter(|&il| is_attention_layer(il, interval))
                .collect()
        };
        assert_eq!(attention(4), [3, 7]);
        assert_eq!(attention(1), (0..9).collect::<Vec<_>>());
        assert!(attention(10).is_empty());
    }
}

#[cfg(test)]
mod update_head_tests {
    use super::update_head;

    #[test]
    fn one_head_update_matches_the_hand_computed_state_and_output() {
        let mut s = [1f32, 2.0, 3.0, 4.0];
        let kk = [1f32, 1.0];
        let qh = [1f32, 0.0];
        let mut out = [0f32; 2];
        update_head(&mut s, &kk, &[4.0, 11.0], &qh, 1.0, &mut out);
        assert_eq!(s, [2.0, 3.0, 7.0, 8.0]);
        assert_eq!(out, [2.0, 7.0]);
    }
}

#[cfg(test)]
mod shape_tests {
    use super::LinearShape;

    #[test]
    fn the_state_holds_a_window_and_a_square_per_head() {
        let s = LinearShape {
            conv_kernel: 4,
            head_dim: 8,
            n_k_heads: 2,
            n_v_heads: 6,
        };
        assert_eq!((s.window_len(), s.state_len()), (3 * (2 * 16 + 48), 6 * 64));
        let st = s.new_state();
        assert_eq!((st.conv.len(), st.s.len()), (s.window_len(), s.state_len()));
    }

    // covers S17-R003
    #[test]
    fn a_shape_is_refused_when_a_width_does_not_fit() {
        let shape = |conv_kernel, head_dim, n_k_heads, n_v_heads| LinearShape {
            conv_kernel,
            head_dim,
            n_k_heads,
            n_v_heads,
        };
        assert!(shape(4, 128, 16, 32).validate().is_ok());
        for (s, says) in [
            (shape(1, 8, 2, 4), "at least 2"),
            (shape(4, 8, 3, 4), "not a multiple"),
            (shape(4, 8, 0, 4), "not a multiple"),
            (shape(4, 1 << 63, 2, 2), "ssm.state_size"),
            (
                shape(4, 1 << 63, 1, 2),
                "ssm.time_step_rank * ssm.state_size",
            ),
            (shape(4, 1 << 62, 2, 2), "2 * the key width"),
            (shape(4, 1 << 33, 1, 1), "recurrent state"),
            // three columns fit and four do not: the state would, the kernel's weights would not
            (shape(4, (1 << 62) / 3 + 1, 1, 1), "convolution kernel"),
        ] {
            let e = s.validate().unwrap_err().to_string();
            assert!(e.contains(says), "{s:?}: {e}");
        }
    }
}
