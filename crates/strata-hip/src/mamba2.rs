//! The Mamba2 mixer on the device, shared by the hybrid families (`granitehybrid`, `nemotron_h_moe`; ADR 0035): the input projection, the
//! causal depthwise convolution with SiLU, the selective state update, the grouped RMS norm and the output projection for one token, the
//! recurrent state (the convolution window and the `[d_inner][d_state]` state) in device buffers.

use strata_engine::deltanet::LinearState;
use strata_engine::mamba2::Mamba2Shape;
use strata_gguf::GgufSet;

use crate::chunk::{mm_rows, view};
use crate::mat::{Mat, f32_vec};
use crate::{Buffer, Hip, HipError, f32_buffer, f32_buffer_of};

/// One Mamba2 layer's device weights and state.
pub(crate) struct DMamba2 {
    ssm_in: Mat,
    conv_w: Buffer,
    conv_b: Option<Buffer>,
    dt_b: Buffer,
    a: Buffer,
    d: Buffer,
    norm: Option<Buffer>,
    out: Mat,
    conv_state: Buffer,
    s_state: Buffer,
}

/// Scratch of one Mamba2 token step.
pub(crate) struct MambaWork {
    zxbcdt: Buffer,
    conv_out: Buffer,
    y: Buffer,
    yn: Buffer,
}

impl MambaWork {
    pub(crate) fn new(hip: &Hip, sh: &Mamba2Shape) -> Result<Self, HipError> {
        Ok(Self {
            zxbcdt: f32_buffer(hip, sh.in_proj_dim())?,
            conv_out: f32_buffer(hip, sh.conv_dim())?,
            y: f32_buffer(hip, sh.d_inner)?,
            yn: f32_buffer(hip, sh.d_inner)?,
        })
    }
}

/// Scratch of a Mamba2 prompt chunk of `rows` tokens.
pub(crate) struct MambaChunk {
    zxbcdt: Buffer,
    y: Buffer,
    yn: Buffer,
}

impl MambaChunk {
    pub(crate) fn new(hip: &Hip, sh: &Mamba2Shape, rows: usize) -> Result<Self, HipError> {
        Ok(Self {
            zxbcdt: f32_buffer(hip, rows * sh.in_proj_dim())?,
            y: f32_buffer(hip, rows * sh.d_inner)?,
            yn: f32_buffer(hip, rows * sh.d_inner)?,
        })
    }
}

impl DMamba2 {
    /// Whether the projections have row-batched fast kernels.
    pub(crate) fn rows_ok(&self) -> bool {
        self.ssm_in.fast_rows_ok() && self.out.fast_rows_ok()
    }

    /// The mixer on `t` normed token rows `x` (a prompt chunk, ADR 0035): the projections are row-batched, the convolution, the state update
    /// and the norm run token by token on the device; `out` gets `t` rows of `n_embd`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rows(
        &self,
        hip: &Hip,
        sh: &Mamba2Shape,
        eps: f32,
        q8: (&Buffer, &Buffer),
        (w, c): (&MambaWork, &MambaChunk),
        x: &Buffer,
        out: &Buffer,
        t: usize,
    ) -> Result<(), HipError> {
        let (di, cd, ds, ip) = (sh.d_inner, sh.conv_dim(), sh.d_state, sh.in_proj_dim());
        mm_rows(hip, q8, &self.ssm_in, x, &c.zxbcdt, t)?;
        for r in 0..t {
            let z = view(&c.zxbcdt, r * ip, ip);
            hip.mamba2_conv(
                &z,
                &self.conv_w,
                self.conv_b.as_ref(),
                &self.conv_state,
                &w.conv_out,
                di,
                cd,
                sh.d_conv,
            )?;
            let y = view(&c.y, r * di, di);
            hip.mamba2_scan(
                &z,
                &w.conv_out,
                (&self.dt_b, &self.a, &self.d),
                &self.s_state,
                &y,
                (di, cd, ds),
                (sh.n_head, sh.n_group),
            )?;
            if let Some(nw) = &self.norm {
                hip.group_rms_norm(
                    &y,
                    nw,
                    &view(&c.yn, r * di, di),
                    di / sh.n_group,
                    sh.n_group,
                    eps,
                )?;
            }
        }
        let y = if self.norm.is_some() { &c.yn } else { &c.y };
        mm_rows(hip, q8, &self.out, y, out, t)
    }

    /// Loads layer `il`'s tensors (`ssm_in`, `ssm_conv1d`, `ssm_dt.bias`, `ssm_a`, `ssm_d`, the optional norm, `ssm_out`).
    pub(crate) fn load(
        hip: &Hip,
        set: &GgufSet,
        il: usize,
        sh: &Mamba2Shape,
        e: usize,
    ) -> Result<Self, HipError> {
        let t = |s: &str| format!("blk.{il}.{s}");
        let cd = sh.conv_dim();
        let opt = |name: &str, n: usize| -> Result<Option<Buffer>, HipError> {
            if set.tensor_info(name).is_some() {
                Ok(Some(f32_buffer_of(hip, &f32_vec(set, name, n)?)?))
            } else {
                Ok(None)
            }
        };
        Ok(Self {
            ssm_in: Mat::load(hip, set, &t("ssm_in.weight"), e, sh.in_proj_dim(), 1)?,
            conv_w: f32_buffer_of(hip, &f32_vec(set, &t("ssm_conv1d.weight"), cd * sh.d_conv)?)?,
            conv_b: opt(&t("ssm_conv1d.bias"), cd)?,
            dt_b: f32_buffer_of(hip, &f32_vec(set, &t("ssm_dt.bias"), sh.n_head)?)?,
            a: f32_buffer_of(hip, &f32_vec(set, &t("ssm_a"), sh.n_head)?)?,
            d: f32_buffer_of(hip, &f32_vec(set, &t("ssm_d"), sh.n_head)?)?,
            norm: opt(&t("ssm_norm.weight"), sh.d_inner)?,
            out: Mat::load(hip, set, &t("ssm_out.weight"), sh.d_inner, e, 1)?,
            conv_state: f32_buffer(hip, (sh.d_conv - 1) * cd)?,
            s_state: f32_buffer(hip, sh.d_inner * sh.d_state)?,
        })
    }

    /// `y = m * x` for one token (the Q8_0 activation is made when the kind wants it and the fast kernel does not take the call).
    fn mv(
        hip: &Hip,
        q8: (&Buffer, &Buffer),
        m: &Mat,
        x: &Buffer,
        y: &Buffer,
    ) -> Result<(), HipError> {
        if m.wants_q8_0_matvec() {
            hip.quantize_q8_0(x, q8.0, q8.1, m.cols)?;
        }
        m.matvec(hip, None, x, Some(q8), y)
    }

    /// The mixer on the normed token `x`; `out` gets the `n_embd` output.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn token(
        &self,
        hip: &Hip,
        sh: &Mamba2Shape,
        eps: f32,
        q8: (&Buffer, &Buffer),
        w: &MambaWork,
        x: &Buffer,
        out: &Buffer,
    ) -> Result<(), HipError> {
        let (di, cd, ds) = (sh.d_inner, sh.conv_dim(), sh.d_state);
        Self::mv(hip, q8, &self.ssm_in, x, &w.zxbcdt)?;
        hip.mamba2_conv(
            &w.zxbcdt,
            &self.conv_w,
            self.conv_b.as_ref(),
            &self.conv_state,
            &w.conv_out,
            di,
            cd,
            sh.d_conv,
        )?;
        hip.mamba2_scan(
            &w.zxbcdt,
            &w.conv_out,
            (&self.dt_b, &self.a, &self.d),
            &self.s_state,
            &w.y,
            (di, cd, ds),
            (sh.n_head, sh.n_group),
        )?;
        let y = if let Some(nw) = &self.norm {
            hip.group_rms_norm(&w.y, nw, &w.yn, di / sh.n_group, sh.n_group, eps)?;
            &w.yn
        } else {
            &w.y
        };
        Self::mv(hip, q8, &self.out, y, out)
    }

    /// The state read back.
    pub(crate) fn read_state(&self, hip: &Hip, sh: &Mamba2Shape) -> Result<LinearState, HipError> {
        Ok(LinearState {
            conv: hip.download_f32(&self.conv_state, (sh.d_conv - 1) * sh.conv_dim())?,
            s: hip.download_f32(&self.s_state, sh.d_inner * sh.d_state)?,
        })
    }

    /// Checks a state's widths without writing anything (the validate pass of a slot install).
    pub(crate) fn check_state(&self, sh: &Mamba2Shape, st: &LinearState) -> Result<(), HipError> {
        if st.conv.len() != (sh.d_conv - 1) * sh.conv_dim() || st.s.len() != sh.d_inner * sh.d_state
        {
            return Err(HipError::Invalid(format!(
                "a Mamba2 state of {} and {} values does not fit the layer",
                st.conv.len(),
                st.s.len()
            )));
        }
        Ok(())
    }

    /// Installs a state read by [`Self::read_state`] (or decoded from a slot).
    pub(crate) fn write_state(
        &self,
        hip: &Hip,
        sh: &Mamba2Shape,
        st: &LinearState,
    ) -> Result<(), HipError> {
        self.check_state(sh, st)?;
        hip.upload_f32(&self.conv_state, &st.conv)?;
        hip.upload_f32(&self.s_state, &st.s)
    }

    /// Zeroes the state (a fresh sequence).
    pub(crate) fn zero_state(&self, hip: &Hip, sh: &Mamba2Shape) -> Result<(), HipError> {
        hip.upload_f32(
            &self.conv_state,
            &vec![0f32; (sh.d_conv - 1) * sh.conv_dim()],
        )?;
        hip.upload_f32(&self.s_state, &vec![0f32; sh.d_inner * sh.d_state])
    }
}
