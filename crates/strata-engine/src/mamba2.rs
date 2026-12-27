//! The Mamba2 mixer shared by the hybrid families (`granitehybrid`, `nemotron_h_moe`; spec S17-R011): one token at a time.
//!
//! One input projection makes the gate `z`, the convolution input `xBC` and the step sizes `dt`; `xBC` goes through a
//! depthwise causal convolution (with a bias) and SiLU and is split into the values `x`, and the grouped `B` and `C`; the
//! selective state update runs per head with a scalar decay (`dA = exp(softplus(dt + bias) * A)`); the output is
//! `silu(z) * (y + x * D)`, normalised in groups and projected back. The per-sequence state is a
//! [`LinearState`] (the convolution window and the `[head][dim][state]` state).
//!
//! Reference: llama.cpp `build_mamba2_layer` and the `ssm_scan` CPU kernel (MIT, see `THIRD_PARTY_NOTICES.md`); the graph
//! is re-derived from the spec, not copied.

use strata_gguf::GgufSet;

use crate::deltanet::LinearState;
use crate::keys::Keys;
use crate::linear::Matrix;
use crate::model::{ModelError, f32_tensor, matrix};
use crate::model_support::opt_f32_tensor;
use crate::ops::{rms_norm_weighted, silu, softplus};

/// The static shape of a Mamba2 layer.
#[derive(Clone, Copy, Debug)]
pub struct Mamba2Shape {
    /// Convolution width.
    pub d_conv: usize,
    /// Inner width (`ssm.inner_size`).
    pub d_inner: usize,
    /// State size per channel (`ssm.state_size`).
    pub d_state: usize,
    /// Heads (`ssm.time_step_rank`).
    pub n_head: usize,
    /// Groups of `B`/`C` (`ssm.group_count`).
    pub n_group: usize,
}

impl Mamba2Shape {
    /// The shape a file declares under its `ssm.*` keys (not validated: a file without Mamba2 layers may hold anything).
    pub(crate) fn read(k: &Keys) -> Result<Self, ModelError> {
        Ok(Self {
            d_conv: k.u("ssm.conv_kernel")?,
            d_inner: k.u("ssm.inner_size")?,
            d_state: k.u("ssm.state_size")?,
            n_head: k.u("ssm.time_step_rank")?,
            n_group: k.u("ssm.group_count")?,
        })
    }

    /// Width of one head.
    #[must_use]
    pub fn head_dim(&self) -> usize {
        self.d_inner / self.n_head
    }

    /// Channels of the convolution: `d_inner + 2 * n_group * d_state`.
    #[must_use]
    pub fn conv_dim(&self) -> usize {
        self.d_inner + 2 * self.n_group * self.d_state
    }

    /// Width of the input projection: `2 * d_inner + 2 * n_group * d_state + n_head`.
    #[must_use]
    pub fn in_proj_dim(&self) -> usize {
        2 * self.d_inner + 2 * self.n_group * self.d_state + self.n_head
    }

    /// Values of the convolution window: the last `d_conv - 1` inputs of every channel.
    #[must_use]
    pub fn window_len(&self) -> usize {
        (self.d_conv - 1) * self.conv_dim()
    }

    /// Values of the recurrent state: `d_state` per inner channel.
    #[must_use]
    pub fn state_len(&self) -> usize {
        self.d_inner * self.d_state
    }

    /// A zero state.
    #[must_use]
    pub fn new_state(&self) -> LinearState {
        LinearState {
            conv: vec![0.0; self.window_len()],
            s: vec![0.0; self.state_len()],
        }
    }

    /// Rejects shapes the recurrence cannot run.
    ///
    /// # Errors
    /// A message naming the first inconsistent field.
    pub fn validate(&self) -> Result<(), String> {
        for (name, v) in [
            ("ssm.conv_kernel", self.d_conv),
            ("ssm.inner_size", self.d_inner),
            ("ssm.state_size", self.d_state),
            ("ssm.time_step_rank", self.n_head),
            ("ssm.group_count", self.n_group),
        ] {
            if v == 0 {
                return Err(format!("{name} is zero"));
            }
        }
        if self.d_conv < 2 {
            return Err("ssm.conv_kernel must be at least 2".into());
        }
        // `new_state` and the projections multiply these; a hostile file must get an error, not an overflow panic or a
        // wrapped allocation size (ADR 0040)
        let overflow = |what: &str| format!("{what} overflows");
        let group_state = self
            .n_group
            .checked_mul(self.d_state)
            .ok_or_else(|| overflow("ssm.group_count * ssm.state_size"))?;
        let conv_dim = self
            .d_inner
            .checked_add(
                group_state
                    .checked_mul(2)
                    .ok_or_else(|| overflow("2 * ssm.group_count * ssm.state_size"))?,
            )
            .ok_or_else(|| overflow("ssm.inner_size + 2 * ssm.group_count * ssm.state_size"))?;
        (self.d_conv - 1)
            .checked_mul(conv_dim)
            .ok_or_else(|| overflow("the convolution window size"))?;
        // the loader asks for `conv_dim * d_conv` f32 values (one factor more than the window)
        conv_dim
            .checked_mul(self.d_conv)
            .ok_or_else(|| overflow("the convolution weight width"))?;
        self.d_inner
            .checked_mul(self.d_state)
            .ok_or_else(|| overflow("ssm.inner_size * ssm.state_size"))?;
        self.d_inner
            .checked_mul(2)
            .and_then(|x| x.checked_add(conv_dim - self.d_inner))
            .and_then(|x| x.checked_add(self.n_head))
            .ok_or_else(|| overflow("the input projection width"))?;
        if !self.d_inner.is_multiple_of(self.n_head) || !self.d_inner.is_multiple_of(self.n_group) {
            return Err(
                "ssm.inner_size must be a multiple of ssm.time_step_rank and ssm.group_count"
                    .into(),
            );
        }
        if !self.n_head.is_multiple_of(self.n_group) {
            return Err("ssm.time_step_rank must be a multiple of ssm.group_count".into());
        }
        Ok(())
    }
}

/// One Mamba2 layer's weights.
pub struct Mamba2Weights<'a> {
    /// `ssm_in.weight`: `[n_embd -> in_proj_dim]`.
    pub ssm_in: Matrix<'a>,
    /// `ssm_conv1d.weight`: `d_conv` taps per channel, channel-major.
    pub conv_w: Vec<f32>,
    /// `ssm_conv1d.bias`, when the file has it.
    pub conv_b: Option<Vec<f32>>,
    /// `ssm_dt.bias`: one per head.
    pub dt_b: Vec<f32>,
    /// `ssm_a`: one (negative) value per head.
    pub a: Vec<f32>,
    /// `ssm_d`: one per head.
    pub d: Vec<f32>,
    /// `ssm_norm.weight`: `d_inner` weights of the grouped RMS norm, when the layer has the norm.
    pub norm: Option<Vec<f32>>,
    /// `ssm_out.weight`: `[d_inner -> n_embd]`.
    pub out: Matrix<'a>,
}

impl<'a> Mamba2Weights<'a> {
    /// Loads a Mamba2 layer of a model `e` wide; `t` gives the layer's tensor names.
    pub(crate) fn load(
        set: &'a GgufSet,
        t: &dyn Fn(&str) -> String,
        shape: &Mamba2Shape,
        e: usize,
    ) -> Result<Self, ModelError> {
        let cd = shape.conv_dim();
        Ok(Self {
            ssm_in: matrix(set, &t("ssm_in.weight"), e, shape.in_proj_dim())?,
            conv_w: f32_tensor(set, &t("ssm_conv1d.weight"), cd * shape.d_conv)?,
            conv_b: opt_f32_tensor(set, &t("ssm_conv1d.bias"), cd)?,
            dt_b: f32_tensor(set, &t("ssm_dt.bias"), shape.n_head)?,
            a: f32_tensor(set, &t("ssm_a"), shape.n_head)?,
            d: f32_tensor(set, &t("ssm_d"), shape.n_head)?,
            norm: opt_f32_tensor(set, &t("ssm_norm.weight"), shape.d_inner)?,
            out: matrix(set, &t("ssm_out.weight"), shape.d_inner, e)?,
        })
    }

    /// The mixer on `t` normed tokens (the rows of `xs`, in order): the in and out projections over all the tokens, the convolution
    /// and the state update token by token. Each row has the bits of a call with that token alone.
    #[must_use]
    pub fn tokens(
        &self,
        shape: &Mamba2Shape,
        st: &mut LinearState,
        xs: &[f32],
        t: usize,
        eps: f32,
    ) -> Vec<f32> {
        let zx = self.ssm_in.rows(xs, t, false);
        let mut ys = Vec::with_capacity(t * shape.d_inner);
        for row in zx.chunks(shape.in_proj_dim()) {
            ys.extend(self.scan(shape, st, row, eps));
        }
        self.out.rows(&ys, t, false)
    }

    /// Convolution, state update, gate and norm of one token from its in-projection `zxbcdt`; returns the `d_inner` values before the out projection.
    fn scan(
        &self,
        shape: &Mamba2Shape,
        st: &mut LinearState,
        zxbcdt: &[f32],
        eps: f32,
    ) -> Vec<f32> {
        let (di, ds, nh, ng) = (shape.d_inner, shape.d_state, shape.n_head, shape.n_group);
        let (hd, cd, kernel) = (shape.head_dim(), shape.conv_dim(), shape.d_conv);
        let (z, rest) = zxbcdt.split_at(di);
        let (xbc, dt) = rest.split_at(cd);
        // depthwise causal convolution over [window..., input], bias, SiLU; then slide the window
        let mut conv_out = vec![0f32; cd];
        for (ch, o) in conv_out.iter_mut().enumerate() {
            let mut acc = 0f32;
            for k in 0..kernel - 1 {
                acc += st.conv[k * cd + ch] * self.conv_w[ch * kernel + k];
            }
            acc += xbc[ch] * self.conv_w[ch * kernel + kernel - 1];
            if let Some(b) = &self.conv_b {
                acc += b[ch];
            }
            *o = silu(acc);
        }
        st.conv.copy_within(cd.., 0);
        let tail = (kernel - 2) * cd;
        st.conv[tail..tail + cd].copy_from_slice(xbc);
        let (xs, bc) = conv_out.split_at(di);
        let (b_all, c_all) = bc.split_at(ng * ds);
        // the selective state update, per head
        let mut y = vec![0f32; di];
        for (h, &dt_h) in dt.iter().enumerate().take(nh) {
            let dt_sp = softplus(dt_h + self.dt_b[h]);
            let da = (dt_sp * self.a[h]).exp();
            let g = h / (nh / ng);
            let (b, c) = (&b_all[g * ds..(g + 1) * ds], &c_all[g * ds..(g + 1) * ds]);
            for i in 0..hd {
                let ii = h * hd + i;
                let x_dt = xs[ii] * dt_sp;
                let s = &mut st.s[ii * ds..(ii + 1) * ds];
                let mut sum = 0f32;
                for j in 0..ds {
                    let v = s[j] * da + b[j] * x_dt;
                    s[j] = v;
                    sum += v * c[j];
                }
                y[ii] = sum;
            }
        }
        // y + x * D, gated by silu(z)
        for h in 0..nh {
            for i in 0..hd {
                let ii = h * hd + i;
                y[ii] = silu(z[ii]) * (y[ii] + xs[ii] * self.d[h]);
            }
        }
        if let Some(w) = &self.norm {
            let gw = di / ng;
            let mut normed = vec![0f32; di];
            for g in 0..ng {
                rms_norm_weighted(
                    &y[g * gw..(g + 1) * gw],
                    &w[g * gw..(g + 1) * gw],
                    eps,
                    &mut normed[g * gw..(g + 1) * gw],
                );
            }
            y = normed;
        }
        y
    }
}

#[cfg(test)]
mod tests {
    use super::Mamba2Shape;

    #[test]
    fn absurd_shapes_are_errors_not_overflow_panics() {
        let ok = Mamba2Shape {
            d_conv: 4,
            d_inner: 64,
            d_state: 16,
            n_head: 4,
            n_group: 2,
        };
        ok.validate().unwrap();
        for (what, shape) in [
            (
                "state",
                Mamba2Shape {
                    d_state: usize::MAX,
                    ..ok
                },
            ),
            (
                "kernel",
                Mamba2Shape {
                    d_conv: usize::MAX,
                    ..ok
                },
            ),
            (
                "inner",
                Mamba2Shape {
                    d_inner: usize::MAX / 2,
                    ..ok
                },
            ),
            // the loader asks for `conv_dim * d_conv` values, one factor more than the window `validate` checked
            (
                "conv width",
                Mamba2Shape {
                    d_conv: 2,
                    d_inner: 1,
                    d_state: 1 << 62,
                    n_head: 1,
                    n_group: 1,
                },
            ),
        ] {
            let e = shape.validate().unwrap_err();
            assert!(e.contains("overflows"), "{what}: {e}");
        }
    }
}
