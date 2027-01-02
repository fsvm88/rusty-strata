//! The `Mamba2` mixer and the attention of `t` rows, which `granite` and `nemotron` share (ADR 0065 item 7b): weights,
//! their loading and their recording. The attention runs on the `gpt-oss` kernel with every sink at `-inf`, which is
//! plain causal attention.

use strata_engine::mamba2::Mamba2Shape;
use strata_gguf::GgufSet;

use crate::hybrid::RoutedRow;
use crate::qwen35::matvec_rows_shared;
use crate::qwen35::{Dev, Mat, d, need, pc, vec_f32, zero};
use crate::seq::{MatShape, Role, load_role};
use crate::{Bind, Buffer, Recorder, VkError, Vulkan};

pub(crate) struct MambaW {
    pub(crate) ssm_in: Mat,
    conv_w: Buffer,
    conv_b: Option<Buffer>,
    dt_b: Buffer,
    a: Buffer,
    d: Buffer,
    norm: Option<Buffer>,
    out: Mat,
    pub(crate) conv_state: Buffer,
    pub(crate) s_state: Buffer,
}

impl MambaW {
    /// Layer `il` of `arch`, with an empty state.
    pub(crate) fn load(
        vk: &Vulkan,
        set: &GgufSet,
        arch: &str,
        il: usize,
        e: usize,
        shape: &Mamba2Shape,
    ) -> Result<Self, VkError> {
        let mat = |name: &str, cols, rows| {
            let shape = MatShape {
                cols,
                rows,
                base_row: 0,
                expert: None,
            };
            load_role(vk, set, arch, Role::Matrix, name, shape)
        };
        let t = |s: &str| format!("blk.{il}.{s}");
        let cd = shape.conv_dim();
        let conv_w = vec_f32(vk, set, &t("ssm_conv1d.weight"), cd * shape.d_conv)?;
        let conv_b = if set.tensor_info(&t("ssm_conv1d.bias")).is_some() {
            Some(vec_f32(vk, set, &t("ssm_conv1d.bias"), cd)?)
        } else {
            None
        };
        let dt_b = vec_f32(vk, set, &t("ssm_dt.bias"), shape.n_head)?;
        let a = vec_f32(vk, set, &t("ssm_a"), shape.n_head)?;
        let d = vec_f32(vk, set, &t("ssm_d"), shape.n_head)?;
        let norm = if set.tensor_info(&t("ssm_norm.weight")).is_some() {
            Some(vec_f32(vk, set, &t("ssm_norm.weight"), shape.d_inner)?)
        } else {
            None
        };
        Ok(Self {
            ssm_in: mat(&t("ssm_in.weight"), e, shape.in_proj_dim())?,
            conv_w,
            conv_b,
            dt_b,
            a,
            d,
            norm,
            out: mat(&t("ssm_out.weight"), shape.d_inner, e)?,
            conv_state: zero(vk, (4 * shape.window_len()) as u64)?,
            s_state: zero(vk, (4 * shape.state_len()) as u64)?,
        })
    }
}

pub(crate) struct AttnW {
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    pub(crate) kc: Buffer,
    pub(crate) vc: Buffer,
}

impl AttnW {
    /// Layer `il` of `arch`, with an empty cache of `max_ctx` cells.
    #[allow(
        clippy::too_many_arguments,
        reason = "device, file, names and the four sizes of the layer are all in scope"
    )]
    pub(crate) fn load(
        vk: &Vulkan,
        set: &GgufSet,
        arch: &str,
        il: usize,
        e: usize,
        qdim: usize,
        kvdim: usize,
        max_ctx: usize,
    ) -> Result<Self, VkError> {
        let mat = |name: &str, cols, rows| {
            let shape = MatShape {
                cols,
                rows,
                base_row: 0,
                expert: None,
            };
            load_role(vk, set, arch, Role::Matrix, name, shape)
        };
        let t = |s: &str| format!("blk.{il}.{s}");
        Ok(Self {
            q: mat(&t("attn_q.weight"), e, qdim)?,
            k: mat(&t("attn_k.weight"), e, kvdim)?,
            v: mat(&t("attn_v.weight"), e, kvdim)?,
            o: mat(&t("attn_output.weight"), qdim, e)?,
            kc: zero(vk, (4 * max_ctx * kvdim) as u64)?,
            vc: zero(vk, (4 * max_ctx * kvdim) as u64)?,
        })
    }
}

/// The buffers and sizes [`Mamba2Row`]'s recording reads.
pub(crate) struct MambaParts<'a> {
    pub(crate) shape: Mamba2Shape,
    /// The normed row going into a mixer.
    pub(crate) norm: &'a Buffer,
    /// The mixer's output.
    pub(crate) out: &'a Buffer,
    pub(crate) zero: &'a Buffer,
    pub(crate) zxbcdt: &'a Buffer,
    pub(crate) conv_out: &'a Buffer,
    pub(crate) y: &'a Buffer,
    pub(crate) yn: &'a Buffer,
    pub(crate) qraw: &'a Buffer,
    pub(crate) kraw: &'a Buffer,
    pub(crate) vraw: &'a Buffer,
    pub(crate) qrot: &'a Buffer,
    pub(crate) att: &'a Buffer,
    /// The RoPE table of these positions.
    pub(crate) table: &'a Buffer,
    pub(crate) neg_sinks: &'a Buffer,
    pub(crate) n_head: usize,
    pub(crate) n_head_kv: usize,
    pub(crate) head_dim: usize,
    pub(crate) rope: bool,
    pub(crate) n_rot: usize,
    /// 0 for the default `1 / sqrt(head_dim)`.
    pub(crate) attention_scale: f32,
}

pub(crate) trait Mamba2Row: RoutedRow {
    fn mamba_parts(&self) -> MambaParts<'_>;

    /// The mixer after the input projection of its `t` rows is in `zxbcdt`.
    fn mamba_step(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        m: &MambaW,
        t: usize,
        eps: f32,
    ) -> Result<(), VkError> {
        let p = self.mamba_parts();
        let sh = p.shape;
        let (di, cd, ds, nh, ng) = (sh.d_inner, sh.conv_dim(), sh.d_state, sh.n_head, sh.n_group);
        // one row keeps the token path's kernels
        let dims = [di as u32, cd as u32];
        let stride = sh.in_proj_dim() as u32;
        let (conv, conv_push) = if t == 1 {
            let conv = need(&dev.pipes.mamba2_conv, "mamba2_conv")?;
            (conv, pc(&[dims[0], dims[1], sh.d_conv as u32]))
        } else {
            let conv = need(&dev.pipes.mamba2_conv_t, "mamba2_conv_t")?;
            let push = [dims[0], dims[1], sh.d_conv as u32, t as u32, stride];
            (conv, pc(&push))
        };
        let cb = m.conv_b.as_ref().unwrap_or(p.zero);
        d(
            dev.vk,
            rec,
            conv,
            &[
                Bind::all(p.zxbcdt),
                Bind::all(&m.conv_w),
                Bind::all(cb),
                Bind::all(&m.conv_state),
                Bind::all(p.conv_out),
            ],
            &conv_push,
            [(cd as u32).div_ceil(64).max(1), 1, 1],
        )?;
        let mut scan_push = vec![dims[0], dims[1], ds as u32, nh as u32, ng as u32];
        let scan = if t == 1 {
            need(&dev.pipes.mamba2_scan, "mamba2_scan")?
        } else {
            scan_push.extend([t as u32, stride]);
            need(&dev.pipes.mamba2_scan_t, "mamba2_scan_t")?
        };
        d(
            dev.vk,
            rec,
            scan,
            &[
                Bind::all(p.zxbcdt),
                Bind::all(p.conv_out),
                Bind::all(&m.dt_b),
                Bind::all(&m.a),
                Bind::all(&m.d),
                Bind::all(&m.s_state),
                Bind::all(p.y),
            ],
            &pc(&scan_push),
            [(di as u32).div_ceil(64).max(1), 1, 1],
        )?;
        let ybuf = if let Some(nw) = &m.norm {
            let mut push = vec![(di / ng) as u32, (t * ng) as u32, eps.to_bits()];
            let g = if t == 1 {
                need(&dev.pipes.group_rms_norm, "group_rms_norm")?
            } else {
                push.push(ng as u32);
                need(&dev.pipes.group_rms_norm_t, "group_rms_norm_t")?
            };
            d(
                dev.vk,
                rec,
                g,
                &[Bind::all(p.y), Bind::all(nw), Bind::all(p.yn)],
                &pc(&push),
                [(t * ng) as u32, 1, 1],
            )?;
            p.yn
        } else {
            p.y
        };
        self.mv(dev, rec, &m.out, ybuf, Bind::all(p.out), t)
    }

    /// Attention over the `t` rows in `norm`, the first at `pos`, into `out`.
    fn attn_step(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        a: &AttnW,
        pos: usize,
        t: usize,
    ) -> Result<(), VkError> {
        let p = self.mamba_parts();
        let (nh, nkv, hd) = (p.n_head, p.n_head_kv, p.head_dim);
        let (qdim, kvdim) = (nh * hd, nkv * hd);
        let qkv = [(&a.q, p.qraw), (&a.k, p.kraw), (&a.v, p.vraw)];
        matvec_rows_shared(dev, self.parts().scratch, rec, &qkv, p.norm, t)?;
        let qsrc = if p.rope {
            let rope = need(&dev.pipes.rope_norm, "rope_norm")?;
            d(
                dev.vk,
                rec,
                rope,
                &[Bind::all(p.qraw), Bind::all(p.table), Bind::all(p.qrot)],
                &pc(&[
                    nh as u32,
                    hd as u32,
                    p.n_rot as u32,
                    qdim as u32,
                    0,
                    t as u32,
                ]),
                [((t * qdim) as u32).div_ceil(64).max(1), 1, 1],
            )?;
            d(
                dev.vk,
                rec,
                rope,
                &[Bind::all(p.kraw), Bind::all(p.table), Bind::all(&a.kc)],
                &pc(&[
                    nkv as u32,
                    hd as u32,
                    p.n_rot as u32,
                    kvdim as u32,
                    pos as u32,
                    t as u32,
                ]),
                [((t * kvdim) as u32).div_ceil(64).max(1), 1, 1],
            )?;
            p.qrot
        } else {
            let copy = need(&dev.pipes.copy_rows, "copy_rows")?;
            d(
                dev.vk,
                rec,
                copy,
                &[Bind::all(p.kraw), Bind::all(&a.kc)],
                &pc(&[(t * kvdim) as u32, kvdim as u32, pos as u32]),
                [((t * kvdim) as u32).div_ceil(256).max(1), 1, 1],
            )?;
            p.qraw
        };
        let copy = need(&dev.pipes.copy_rows, "copy_rows")?;
        d(
            dev.vk,
            rec,
            copy,
            &[Bind::all(p.vraw), Bind::all(&a.vc)],
            &pc(&[(t * kvdim) as u32, kvdim as u32, pos as u32]),
            [((t * kvdim) as u32).div_ceil(256).max(1), 1, 1],
        )?;
        let scale = if p.attention_scale == 0.0 {
            1.0f32 / (hd as f32).sqrt()
        } else {
            p.attention_scale
        };
        let attn_pipe = need(&dev.pipes.gptoss_attention, "hybrid attention")?;
        d(
            dev.vk,
            rec,
            attn_pipe,
            &[
                Bind::all(qsrc),
                Bind::all(&a.kc),
                Bind::all(&a.vc),
                Bind::all(p.att),
                Bind::all(p.neg_sinks),
            ],
            &pc(&[
                nh as u32,
                nkv as u32,
                hd as u32,
                pos as u32,
                scale.to_bits(),
                t as u32,
                0,
            ]),
            [nh as u32, t as u32, 1],
        )?;
        self.mv(dev, rec, &a.o, p.att, Bind::all(p.out), t)
    }
}
