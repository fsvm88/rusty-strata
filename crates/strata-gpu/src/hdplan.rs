//! The Hadamard transform sites of a folded dense `qwen35` file (PrismML `prism.hadamard.*`, Ternary Bonsai; spec S17-R009,
//! S19-R073) on the device: one site per distinct activation that a folded matrix reads. The sites of the layers' own graphs
//! (the normed input of the attention, delta-net and FFN projections, the attention output, the delta net's gated output with
//! its value-head reorder, the FFN activation) are built here once and shared by every layer; the embedding rows and the head
//! stay on the CPU engine, which applies its own transforms. Ported from the HIP engine's `HdSites::load`, with the same
//! validation: every weight that reads one activation must be folded, or the shared transform would corrupt the others, and
//! `ssm_alpha`/`ssm_beta` are the format's exception (float kinds, never folded, reading the raw normed activation).

use strata_engine::hadamard::Hadamard;
use strata_engine::model::Qwen35Moe;
use strata_gguf::{GgmlType, GgufSet};

use crate::layer4::Layer4Error;
use crate::ops::{HadamardSite, Ops};

/// The four transform sites of a folded dense `qwen35` file.
#[derive(Clone)]
pub struct HdPlan {
    /// The normed hidden state read by q/k/v, `attn_qkv`/`attn_gate` and the FFN gate/up.
    pub norm: HadamardSite,
    /// The gated attention output read by `attn_output`.
    pub att: HadamardSite,
    /// The delta net's gated head output read by `ssm_out` (with the value-head reorder).
    pub ssm: HadamardSite,
    /// The SwiGLU activation read by `ffn_down`.
    pub ffn: HadamardSite,
    /// The final normed state read by the output projection (`None`: the head is not folded and reads it as it is).
    pub head: Option<HadamardSite>,
}

fn unsupported(msg: impl Into<String>) -> Layer4Error {
    Layer4Error::Unsupported(msg.into())
}

impl HdPlan {
    /// The sites of `set`, or `None` for an unfolded file.
    ///
    /// # Errors
    /// [`Layer4Error::Unsupported`] for a folded MoE file or a folded file where only some weights of one input are folded;
    /// [`Layer4Error::Gpu`] for a site the device cannot run.
    pub fn load(ops: &Ops, set: &GgufSet, model: &Qwen35Moe) -> Result<Option<Self>, Layer4Error> {
        let Some(hd) = Hadamard::from_gguf(set).map_err(|e| unsupported(e.to_string()))? else {
            return Ok(None);
        };
        let hp = &model.hp;
        if hp.n_expert != 0 {
            return Err(unsupported(
                "prism.hadamard: folded expert stacks are not implemented on the device (qwen35moe)",
            ));
        }
        let e = hp.n_embd;
        let gdn = Some((hp.linear.n_v_heads, hp.linear.n_k_heads));
        let (att_w, ssm_w, ffn_w) = (hp.head_dim * hp.n_head, hp.linear.value_dim(), hp.n_ff);
        let transform = |name: &str, width: usize| {
            hd.input_for(name, width, gdn)
                .map_err(|e| unsupported(e.to_string()))?
                .ok_or_else(|| {
                    unsupported(format!(
                        "prism.hadamard: {name} is not listed as folded, but its input shares a transform"
                    ))
                })
        };
        for il in 0..hp.n_layer {
            let t = |n: &str| format!("blk.{il}.{n}.weight");
            let names: &[(&str, usize)] = if model.is_attention_layer(il) {
                &[
                    ("attn_q", e),
                    ("attn_k", e),
                    ("attn_v", e),
                    ("attn_output", att_w),
                    ("ffn_gate", e),
                    ("ffn_up", e),
                    ("ffn_down", ffn_w),
                ]
            } else {
                for n in ["ssm_alpha", "ssm_beta"] {
                    let name = t(n);
                    let float = set.tensor_info(&name).is_some_and(|i| {
                        matches!(i.ty, GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16)
                    });
                    let folded = hd
                        .input_for(&name, e, gdn)
                        .map_err(|e| unsupported(e.to_string()))?
                        .is_some();
                    if !float || folded {
                        return Err(unsupported(format!(
                            "prism.hadamard: {name} must be an unfolded float matrix"
                        )));
                    }
                }
                &[
                    ("attn_qkv", e),
                    ("attn_gate", e),
                    ("ssm_out", ssm_w),
                    ("ffn_gate", e),
                    ("ffn_up", e),
                    ("ffn_down", ffn_w),
                ]
            };
            for (n, w) in names {
                transform(&t(n), *w)?;
            }
        }
        let site = |name: &str, width: usize| -> Result<HadamardSite, Layer4Error> {
            let t = transform(name, width)?;
            Ok(ops.hadamard_site(t.width(), t.block(), t.signs(), t.perm(), false)?)
        };
        let head_name = if set.tensor_info("output.weight").is_some() {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let head = match hd
            .input_for(head_name, e, gdn)
            .map_err(|e| unsupported(e.to_string()))?
        {
            Some(t) => Some(ops.hadamard_site(t.width(), t.block(), t.signs(), t.perm(), false)?),
            None => None,
        };
        let attn_layer = hp.full_attention_interval.saturating_sub(1);
        Ok(Some(Self {
            norm: site("blk.0.ffn_gate.weight", e)?,
            att: site(&format!("blk.{attn_layer}.attn_output.weight"), att_w)?,
            ssm: site("blk.0.ssm_out.weight", ssm_w)?,
            ffn: site("blk.0.ffn_down.weight", ffn_w)?,
            head,
        }))
    }
}
