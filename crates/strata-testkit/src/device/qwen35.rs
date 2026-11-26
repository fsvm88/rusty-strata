//! Synthetic qwen35moe GGUF files for the device layer tests (spec S19-R098). The tensor names, dims and metadata keys are
//! the engine's fixture (`tiny_model_impl` in this crate), copied here because strata-gpu cannot
//! import engine test code, at width 256 so that every K-quant block fits. The projections, experts and shared experts
//! take the quantised kinds of the real pack (`Kinds4`, shared with the qwen4exp builder); `ssm_alpha` and `ssm_beta`
//! are BF16 or F16 (`Cfg35::half`), as the real pack stores them; the router is F32 unless a refusal test changes it
//! (`Cfg35::router`). The layers alternate linear and full attention (`interval = 2`). Payloads are random; the block
//! scales are small (`kquant_rows`), so the stream stays finite over a few tokens.
#![allow(dead_code)]

use strata_gguf::writer::{TensorSpec, write_gguf};
use strata_gguf::{GgmlType, Value};

use super::Rng;
use super::qwen4::{Kinds4, add};

/// A fixture shape and its types.
#[derive(Clone, Debug)]
pub struct Cfg35 {
    /// Layers.
    pub n_layer: usize,
    /// Model width (multiple of 256).
    pub e: usize,
    /// Query heads.
    pub nh: usize,
    /// Key/value heads.
    pub nkv: usize,
    /// Attention head dimension.
    pub hd: usize,
    /// Rotated dimensions per head.
    pub n_rot: usize,
    /// Experts per layer.
    pub ne: usize,
    /// Experts per token.
    pub k: usize,
    /// Routed expert width.
    pub ff: usize,
    /// Shared expert width.
    pub shff: usize,
    /// SSM conv kernel.
    pub conv_kernel: usize,
    /// SSM head dimension (`ssm.state_size`).
    pub state: usize,
    /// SSM key-head groups (`ssm.group_count`).
    pub groups: usize,
    /// SSM value heads (`ssm.time_step_rank`).
    pub nv: usize,
    /// `full_attention_interval`: layer `i` is full attention when `(i + 1) % interval == 0`.
    pub interval: usize,
    /// Vocabulary rows.
    pub vocab: usize,
    /// Quantised kinds by role.
    pub kinds: Kinds4,
    /// Type of `ssm_alpha` and `ssm_beta` (BF16 or F16 for the device; F32 is a refusal test).
    pub half: GgmlType,
    /// Type of the router `ffn_gate_inp` (F32 for the device; F16, BF16 and quantised are refusal tests).
    pub router: GgmlType,
    /// Type of the mixer projections (`attn_q/k/v/output`, `attn_qkv`, `attn_gate`, `ssm_out`) when not the kind of
    /// `kinds.mix`; a refusal test sets it to a type the device has no kernel for.
    pub proj_type: Option<GgmlType>,
    /// `rope.dimension_sections`, when written.
    pub sections: Option<[u32; 4]>,
    /// Scale of the quantised block scales (the f16 `d` magnitude).
    pub qscale: f32,
    /// Seed of the payloads.
    pub seed: u64,
    /// Appends one next-token-prediction block (`block_count` one larger, `nextn_predict_layers = 1`, the block's
    /// `nextn.*` tensors and nothing else), as Ornith-1.5 files carry.
    pub nextn: bool,
    /// Extra metadata keys written after the fixture's own (the server tests add the tokenizer keys).
    pub extra_meta: Vec<(String, Value)>,
    /// Write the dense `qwen35` sibling (S17-R008): no router, experts or shared expert, a dense SwiGLU FFN of width
    /// `ff` in every layer (`ne`, `k` and `shff` are not written).
    pub dense: bool,
    /// Type of `output.weight` (F32 by default: the CPU head; a quantised kind puts the head on the device).
    pub output: GgmlType,
}

impl Cfg35 {
    /// The test shape: 4 layers (linear, attention, linear, attention), width 256, 4 query heads and 2 kv heads of 64,
    /// rotary 32, SSM with state 32, 2 key groups and 8 value heads (value width 256), 8 experts with 2 used of width
    /// 256, shared width 256, vocabulary 96.
    #[must_use]
    pub fn base(seed: u64, kinds: Kinds4, half: GgmlType) -> Self {
        Self {
            n_layer: 4,
            e: 256,
            nh: 4,
            nkv: 2,
            hd: 64,
            n_rot: 32,
            ne: 8,
            k: 2,
            ff: 256,
            shff: 256,
            conv_kernel: 4,
            state: 32,
            groups: 2,
            nv: 8,
            interval: 2,
            vocab: 96,
            kinds,
            half,
            router: GgmlType::F32,
            proj_type: None,
            sections: None,
            qscale: 0.0005,
            seed,
            nextn: false,
            extra_meta: Vec::new(),
            dense: false,
            output: GgmlType::F32,
        }
    }
}

/// Writes the GGUF file of `c` (in memory).
#[must_use]
pub fn write(c: &Cfg35) -> Vec<u8> {
    let mut r = Rng::new(c.seed);
    let e = c.e as u64;
    let kv = |k: &str, v: Value| (k.to_owned(), v);
    let arch = if c.dense { "qwen35" } else { "qwen35moe" };
    let p = |s: &str| format!("{arch}.{s}");
    let key_dim = c.groups * c.state;
    let value_dim = c.nv * c.state;
    let conv_dim = 2 * key_dim + value_dim;
    let mut meta = vec![
        kv("general.architecture", Value::Str(arch.into())),
        kv(
            &p("block_count"),
            Value::U32((c.n_layer + usize::from(c.nextn)) as u32),
        ),
        kv(&p("embedding_length"), Value::U32(c.e as u32)),
        kv(&p("attention.head_count"), Value::U32(c.nh as u32)),
        kv(&p("attention.head_count_kv"), Value::U32(c.nkv as u32)),
        kv(&p("attention.key_length"), Value::U32(c.hd as u32)),
        kv(&p("attention.layer_norm_rms_epsilon"), Value::F32(1e-6)),
        kv(&p("rope.freq_base"), Value::F32(10000.0)),
        kv(&p("rope.dimension_count"), Value::U32(c.n_rot as u32)),
        kv(&p("full_attention_interval"), Value::U32(c.interval as u32)),
        kv(&p("ssm.conv_kernel"), Value::U32(c.conv_kernel as u32)),
        kv(&p("ssm.state_size"), Value::U32(c.state as u32)),
        kv(&p("ssm.group_count"), Value::U32(c.groups as u32)),
        kv(&p("ssm.time_step_rank"), Value::U32(c.nv as u32)),
        kv(&p("ssm.inner_size"), Value::U32(value_dim as u32)),
    ];
    if c.dense {
        meta.push(kv(&p("feed_forward_length"), Value::U32(c.ff as u32)));
    } else {
        meta.push(kv(&p("expert_count"), Value::U32(c.ne as u32)));
        meta.push(kv(&p("expert_used_count"), Value::U32(c.k as u32)));
        meta.push(kv(
            &p("expert_feed_forward_length"),
            Value::U32(c.ff as u32),
        ));
        meta.push(kv(
            &p("expert_shared_feed_forward_length"),
            Value::U32(c.shff as u32),
        ));
    }
    if c.nextn {
        meta.push(kv(&p("nextn_predict_layers"), Value::U32(1)));
    }
    if let Some(s) = c.sections {
        meta.push(kv(
            &p("rope.dimension_sections"),
            Value::Array(s.iter().map(|v| Value::U32(*v)).collect()),
        ));
    }
    meta.sort_by(|a, b| a.0.cmp(&b.0));

    let q = c.qscale;
    let f = GgmlType::F32;
    let mut ts: Vec<TensorSpec> = Vec::new();
    add(
        &mut ts,
        &mut r,
        "token_embd.weight".into(),
        &[e, c.vocab as u64],
        f,
        (0.0, 0.5),
        q,
    );
    add(
        &mut ts,
        &mut r,
        "output_norm.weight".into(),
        &[e],
        f,
        (1.0, 0.1),
        q,
    );
    add(
        &mut ts,
        &mut r,
        "output.weight".into(),
        &[e, c.vocab as u64],
        c.output,
        (0.0, 0.3),
        q,
    );

    let mix = c.proj_type.unwrap_or(c.kinds.mix);
    let half = c.half;
    let (nh, nkv, hd) = (c.nh as u64, c.nkv as u64, c.hd as u64);
    for il in 0..c.n_layer {
        let t = |s: &str| format!("blk.{il}.{s}");
        add(
            &mut ts,
            &mut r,
            t("attn_norm.weight"),
            &[e],
            f,
            (1.0, 0.1),
            q,
        );
        add(
            &mut ts,
            &mut r,
            t("post_attention_norm.weight"),
            &[e],
            f,
            (1.0, 0.1),
            q,
        );
        let attn = (il + 1).is_multiple_of(c.interval);
        if !attn {
            add(
                &mut ts,
                &mut r,
                t("attn_qkv.weight"),
                &[e, conv_dim as u64],
                mix,
                (0.0, 0.25),
                q,
            );
            add(
                &mut ts,
                &mut r,
                t("attn_gate.weight"),
                &[e, value_dim as u64],
                mix,
                (0.0, 0.25),
                q,
            );
            add(
                &mut ts,
                &mut r,
                t("ssm_conv1d.weight"),
                &[c.conv_kernel as u64, conv_dim as u64],
                f,
                (0.0, 0.5),
                q,
            );
            add(
                &mut ts,
                &mut r,
                t("ssm_dt.bias"),
                &[c.nv as u64],
                f,
                (0.0, 0.5),
                q,
            );
            add(
                &mut ts,
                &mut r,
                t("ssm_a"),
                &[c.nv as u64],
                f,
                (-0.6, 0.4),
                q,
            );
            add(
                &mut ts,
                &mut r,
                t("ssm_beta.weight"),
                &[e, c.nv as u64],
                half,
                (0.0, 0.3),
                q,
            );
            add(
                &mut ts,
                &mut r,
                t("ssm_alpha.weight"),
                &[e, c.nv as u64],
                half,
                (0.0, 0.3),
                q,
            );
            add(
                &mut ts,
                &mut r,
                t("ssm_norm.weight"),
                &[c.state as u64],
                f,
                (1.0, 0.1),
                q,
            );
            add(
                &mut ts,
                &mut r,
                t("ssm_out.weight"),
                &[value_dim as u64, e],
                mix,
                (0.0, 0.25),
                q,
            );
        } else {
            add(
                &mut ts,
                &mut r,
                t("attn_q.weight"),
                &[e, 2 * hd * nh],
                mix,
                (0.0, 0.25),
                q,
            );
            add(
                &mut ts,
                &mut r,
                t("attn_k.weight"),
                &[e, hd * nkv],
                mix,
                (0.0, 0.25),
                q,
            );
            add(
                &mut ts,
                &mut r,
                t("attn_v.weight"),
                &[e, hd * nkv],
                mix,
                (0.0, 0.25),
                q,
            );
            add(
                &mut ts,
                &mut r,
                t("attn_output.weight"),
                &[hd * nh, e],
                mix,
                (0.0, 0.25),
                q,
            );
            add(
                &mut ts,
                &mut r,
                t("attn_q_norm.weight"),
                &[hd],
                f,
                (1.0, 0.1),
                q,
            );
            add(
                &mut ts,
                &mut r,
                t("attn_k_norm.weight"),
                &[hd],
                f,
                (1.0, 0.1),
                q,
            );
        }
        let (ne, ff, shff) = (c.ne as u64, c.ff as u64, c.shff as u64);
        if c.dense {
            let kd = c.kinds;
            for (name, dims, kind) in [
                ("ffn_gate.weight", [e, ff], kd.exp_gu),
                ("ffn_up.weight", [e, ff], kd.exp_gu),
                ("ffn_down.weight", [ff, e], kd.exp_down),
            ] {
                add(&mut ts, &mut r, t(name), &dims, kind, (0.0, 0.0), q);
            }
            continue;
        }
        add(
            &mut ts,
            &mut r,
            t("ffn_gate_inp.weight"),
            &[e, ne],
            c.router,
            (0.0, 0.6),
            q,
        );
        let kd = c.kinds;
        add(
            &mut ts,
            &mut r,
            t("ffn_gate_exps.weight"),
            &[e, ff, ne],
            kd.exp_gu,
            (0.0, 0.0),
            q,
        );
        add(
            &mut ts,
            &mut r,
            t("ffn_up_exps.weight"),
            &[e, ff, ne],
            kd.exp_gu,
            (0.0, 0.0),
            q,
        );
        add(
            &mut ts,
            &mut r,
            t("ffn_down_exps.weight"),
            &[ff, e, ne],
            kd.exp_down,
            (0.0, 0.0),
            q,
        );
        add(
            &mut ts,
            &mut r,
            t("ffn_gate_shexp.weight"),
            &[e, shff],
            kd.sh_gu,
            (0.0, 0.0),
            q,
        );
        add(
            &mut ts,
            &mut r,
            t("ffn_up_shexp.weight"),
            &[e, shff],
            kd.sh_gu,
            (0.0, 0.0),
            q,
        );
        add(
            &mut ts,
            &mut r,
            t("ffn_down_shexp.weight"),
            &[shff, e],
            kd.sh_down,
            (0.0, 0.0),
            q,
        );
        add(
            &mut ts,
            &mut r,
            t("ffn_gate_inp_shexp.weight"),
            &[e],
            f,
            (0.0, 0.5),
            q,
        );
    }
    if c.nextn {
        let il = c.n_layer;
        let t = |s: &str| format!("blk.{il}.{s}");
        add(
            &mut ts,
            &mut r,
            t("nextn.eh_proj.weight"),
            &[2 * e, e],
            f,
            (0.0, 0.25),
            q,
        );
        for n in [
            "nextn.enorm.weight",
            "nextn.hnorm.weight",
            "nextn.shared_head_norm.weight",
        ] {
            add(&mut ts, &mut r, t(n), &[e], f, (1.0, 0.1), q);
        }
    }
    meta.extend(c.extra_meta.iter().cloned());
    write_gguf(&meta, &ts, 32)
}

/// The GGUF bytes of the test shape `c`, as a `GgufSet` (the engine's loader and the device loader read it).
pub fn set_of(c: &Cfg35) -> strata_gguf::GgufSet {
    strata_gguf::GgufSet::from_bytes(write(c)).expect("gguf")
}
