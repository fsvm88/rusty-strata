//! Synthetic qwen4exp GGUF files for the device layer tests (spec S19-R093). The tensor names, dims and metadata keys are
//! the engine's fixture (`tiny_qwen4_impl` in this crate), copied here because the device test crate cannot
//! import engine test code. What differs: the width is 256 (so every K-quant block fits), the projections, experts and
//! shared experts take the quantised kinds of the real pack (`Cfg4::kinds`), the hyper-connection and SSM 16-bit
//! tensors are BF16 or F16 (`Cfg4::half`), and the layers alternate linear and full attention (`interval = 2`).
//! Payloads are random; the block scales are small (`kquant_rows`), so the stream stays finite over a few tokens.
#![allow(dead_code)]

use strata_gguf::writer::{TensorSpec, write_gguf};
use strata_gguf::{GgmlType, Value, f32_to_bf16, f32_to_f16};

use super::{Rng, kquant_rows};

/// The weight kinds of one layer's quantised tensors, by role.
#[derive(Clone, Copy, Debug)]
pub struct Kinds4 {
    /// Attention and linear-attention projections (q, k, v, o; qkv, gate, out).
    pub mix: GgmlType,
    /// Routed expert gate and up stacks.
    pub exp_gu: GgmlType,
    /// Routed expert down stack.
    pub exp_down: GgmlType,
    /// Shared expert gate and up.
    pub sh_gu: GgmlType,
    /// Shared expert down.
    pub sh_down: GgmlType,
}

impl Kinds4 {
    /// Q8_0 projections, IQ2_S gate and up with Q2_0 down, IQ4_XS shared gate and up with IQ4_NL down.
    pub fn a() -> Self {
        Self {
            mix: GgmlType::Q8_0,
            exp_gu: GgmlType::Iq2S,
            exp_down: GgmlType::Q2_0,
            sh_gu: GgmlType::Iq4Xs,
            sh_down: GgmlType::Iq4Nl,
        }
    }

    /// Q6_K projections, IQ3_S gate and up with IQ2_XXS down, Q8_0 shared gate and up with Q4_K down.
    pub fn b() -> Self {
        Self {
            mix: GgmlType::Q6K,
            exp_gu: GgmlType::Iq3S,
            exp_down: GgmlType::Iq2Xxs,
            sh_gu: GgmlType::Q8_0,
            sh_down: GgmlType::Q4K,
        }
    }
}

/// A fixture shape and its types.
#[derive(Clone, Debug)]
pub struct Cfg4 {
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
    /// Residual streams.
    pub hc: usize,
    /// Hyper-connection bottleneck rank.
    pub rank: usize,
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
    /// Per-layer kinds overriding `kinds` (entry `il` for layer `il`; missing entries use `kinds`), so tests can mix
    /// expert slot layouts across layers.
    pub layer_kinds: Option<Vec<Kinds4>>,
    /// Type of the hyper-connection and `ssm_alpha`/`ssm_beta` 16-bit tensors (BF16 or F16).
    pub half: GgmlType,
    /// QSA compress ratio of the attention layers (S19-R110; 0 = the file has no indexer).
    pub index_ratio: usize,
    /// A second compress ratio for every other attention layer (the 2nd, 4th, ...; 0 = every one takes `index_ratio`), so
    /// the layers' dense windows (`top_k + ratio - 1`) differ.
    pub index_ratio_alt: usize,
    /// QSA indexer query heads (0 unless `index_ratio > 0`).
    pub index_heads: usize,
    /// QSA indexer key length (0 unless `index_ratio > 0`).
    pub index_dim: usize,
    /// `attention.indexer.top_k` (the cell budget; the dense range is `top_k + ratio - 1`).
    pub index_top_k: usize,
    /// Write the `indexer.*` tensors of the sparse layers (when false the file declares ratios but carries no
    /// indexer weights: the device then has no selection and refuses past the dense range).
    pub index_tensors: bool,
    /// `rope.dimension_sections`, when written.
    pub sections: Option<[u32; 4]>,
    /// The layer carrying a per-layer-embedding block (must be linear), when written.
    pub ple_layer: Option<usize>,
    /// Type of the PLE key and value matrices (F32, BF16 or F16; the real pack's are BF16). The conv and norms are F32.
    pub ple_type: GgmlType,
    /// Scale of the quantised block scales (the f16 `d` magnitude).
    pub qscale: f32,
    /// Seed of the payloads.
    pub seed: u64,
    /// Metadata appended after the architecture keys (the server tests add tokenizer keys here; empty elsewhere).
    pub extra_meta: Vec<(String, Value)>,
    /// Write the `mtp.*` tensors of a draft head (S17-R006, S19-R116): the MTP bind reads them from this same file.
    pub mtp: bool,
    /// Store `attn_qkv`+`attn_gate`, `ssm_beta`+`ssm_alpha` and `hc_*_down`+`hc_*_inject` as one fused tensor each, the way the
    /// Qwen4-35B-A3B GGUFs do (S04-R072/R073; a pair whose two tensors differ in type stays unfused).
    pub pack: bool,
}

impl Cfg4 {
    /// The test shape: 4 layers (linear, attention, linear, attention), width 256, 4 query heads and 2 kv heads of 64,
    /// rotary 32, 4 streams of rank 16, SSM with state 32, 2 key groups and 8 value heads (value width 256), 8 experts
    /// with 2 used of width 256, shared width 256, vocabulary 96.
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
            hc: 4,
            rank: 16,
            conv_kernel: 4,
            state: 32,
            groups: 2,
            nv: 8,
            interval: 2,
            vocab: 96,
            index_ratio: 0,
            index_ratio_alt: 0,
            index_heads: 0,
            index_dim: 0,
            index_top_k: 64,
            index_tensors: true,
            kinds,
            layer_kinds: None,
            half,
            sections: None,
            ple_layer: None,
            ple_type: GgmlType::F32,
            qscale: 0.0005,
            seed,
            extra_meta: Vec::new(),
            mtp: false,
            pack: false,
        }
    }
}

/// The `mtp.*` tensors of a draft head (S17-R006): the shapes `MtpWeights::bind` checks, as F32. The gains are stored
/// without the `+1` the bind folds in.
fn add_mtp(c: &Cfg4, ts: &mut Vec<TensorSpec>, r: &mut Rng) {
    let (e, dh) = (c.e as u64, (c.hc * c.e) as u64);
    let (rank, hc) = (c.rank as u64, c.hc as u64);
    let (nh, hd, nkv) = (c.nh as u64, c.hd as u64, c.nkv as u64);
    let (ne, ff, ffs) = (c.ne as u64, c.ff as u64, c.shff as u64);
    fn one(ts: &mut Vec<TensorSpec>, r: &mut Rng, name: String, dims: &[u64], amp: f32, q: f32) {
        add(ts, r, name, dims, GgmlType::F32, (0.0, amp), q);
    }
    fn hyper(
        ts: &mut Vec<TensorSpec>,
        r: &mut Rng,
        prefix: &str,
        (dh, rank, hc): (u64, u64, u64),
        inject: bool,
        q: f32,
    ) {
        one(ts, r, format!("{prefix}.hc_norm.weight"), &[dh], 0.1, q);
        one(
            ts,
            r,
            format!("{prefix}.input_mix_weight_down.weight"),
            &[dh, rank],
            0.2,
            q,
        );
        one(
            ts,
            r,
            format!("{prefix}.input_mix_weight_up.weight"),
            &[rank, dh],
            0.2,
            q,
        );
        if inject {
            one(
                ts,
                r,
                format!("{prefix}.block_inject_weight.weight"),
                &[dh, hc],
                0.2,
                q,
            );
        }
    }
    let q = c.qscale;
    one(ts, r, "mtp.fc_embedding.weight".into(), &[e, e], 0.25, q);
    one(ts, r, "mtp.fc_hidden.weight".into(), &[e, e], 0.25, q);
    one(
        ts,
        r,
        "mtp.pre_fc_norm_embedding.weight".into(),
        &[e],
        0.1,
        q,
    );
    one(ts, r, "mtp.pre_fc_norm_hidden.weight".into(), &[dh], 0.1, q);
    hyper(
        ts,
        r,
        "mtp.hyper_connection_mixer",
        (dh, rank, hc),
        false,
        q,
    );
    hyper(
        ts,
        r,
        "mtp.layers.0.attn_hyper_connection",
        (dh, rank, hc),
        true,
        q,
    );
    hyper(
        ts,
        r,
        "mtp.layers.0.mlp_hyper_connection",
        (dh, rank, hc),
        true,
        q,
    );
    let l = "mtp.layers.0";
    for (name, dims, amp) in [
        (
            format!("{l}.self_attn.q_proj.weight"),
            vec![e, 2 * hd * nh],
            0.25,
        ),
        (
            format!("{l}.self_attn.k_proj.weight"),
            vec![e, hd * nkv],
            0.25,
        ),
        (
            format!("{l}.self_attn.v_proj.weight"),
            vec![e, hd * nkv],
            0.25,
        ),
        (
            format!("{l}.self_attn.o_proj.weight"),
            vec![hd * nh, e],
            0.25,
        ),
        (format!("{l}.self_attn.q_norm.weight"), vec![hd], 0.1),
        (format!("{l}.self_attn.k_norm.weight"), vec![hd], 0.1),
        (format!("{l}.mlp.gate.weight"), vec![e, ne], 0.6),
        (
            format!("{l}.mlp.experts.gate_up_proj"),
            vec![e, 2 * ff, ne],
            0.25,
        ),
        (format!("{l}.mlp.experts.down_proj"), vec![ff, e, ne], 0.25),
        (
            format!("{l}.mlp.shared_expert.gate_proj.weight"),
            vec![e, ffs],
            0.25,
        ),
        (
            format!("{l}.mlp.shared_expert.up_proj.weight"),
            vec![e, ffs],
            0.25,
        ),
        (
            format!("{l}.mlp.shared_expert.down_proj.weight"),
            vec![ffs, e],
            0.25,
        ),
        (
            format!("{l}.mlp.shared_expert_gate.weight"),
            vec![e, 1],
            0.5,
        ),
    ] {
        one(ts, r, name, &dims, amp, q);
    }
}

/// Appends one tensor: f32, BF16 or F16 values `offset + amp * u` (`u` uniform in [-1, 1)), or a quantised kind with
/// random blocks of scale `qscale`. `dims` is the GGUF order `[cols, rows, ...]`.
pub fn add(
    ts: &mut Vec<TensorSpec>,
    r: &mut Rng,
    name: String,
    dims: &[u64],
    ty: GgmlType,
    (offset, amp): (f32, f32),
    qscale: f32,
) {
    let n: usize = dims.iter().product::<u64>() as usize;
    let cols = dims[0] as usize;
    let data = match ty {
        GgmlType::F32 => (0..n)
            .flat_map(|_| (offset + amp * r.unit()).to_le_bytes())
            .collect(),
        GgmlType::Bf16 => (0..n)
            .flat_map(|_| f32_to_bf16(offset + amp * r.unit()).to_le_bytes())
            .collect(),
        GgmlType::F16 => (0..n)
            .flat_map(|_| f32_to_f16(offset + amp * r.unit()).to_le_bytes())
            .collect(),
        other => kquant_rows(r, other, n / cols, cols, qscale),
    };
    ts.push(TensorSpec {
        name,
        dims: dims.to_vec(),
        ty,
        data,
    });
}

/// The per-layer mixer shape and kinds shared by the qwen35 and qwen4exp fixture writers.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MixerShape {
    /// Model width.
    pub e: u64,
    /// Query heads.
    pub nh: u64,
    /// Key/value heads.
    pub nkv: u64,
    /// Attention head dimension.
    pub hd: u64,
    /// SSM conv kernel.
    pub conv_kernel: u64,
    /// SSM head dimension.
    pub state: u64,
    /// SSM key-head groups.
    pub groups: u64,
    /// SSM value heads.
    pub nv: u64,
    /// Mixer projection kind.
    pub mix: GgmlType,
    /// Kind of `ssm_alpha` and `ssm_beta`.
    pub half: GgmlType,
}

/// Appends the linear-attention or full-attention mixer tensors of layer `il`, in the order both writers use.
pub(crate) fn add_mixer(
    ts: &mut Vec<TensorSpec>,
    r: &mut Rng,
    il: usize,
    attn: bool,
    shape: MixerShape,
    q: f32,
) {
    let MixerShape {
        e,
        nh,
        nkv,
        hd,
        conv_kernel,
        state,
        groups,
        nv,
        mix,
        half,
    } = shape;
    let key_dim = groups * state;
    let value_dim = nv * state;
    let conv_dim = 2 * key_dim + value_dim;
    let f = GgmlType::F32;
    let t = |s: &str| format!("blk.{il}.{s}");
    if !attn {
        add(
            ts,
            r,
            t("attn_qkv.weight"),
            &[e, conv_dim],
            mix,
            (0.0, 0.25),
            q,
        );
        add(
            ts,
            r,
            t("attn_gate.weight"),
            &[e, value_dim],
            mix,
            (0.0, 0.25),
            q,
        );
        add(
            ts,
            r,
            t("ssm_conv1d.weight"),
            &[conv_kernel, conv_dim],
            f,
            (0.0, 0.5),
            q,
        );
        add(ts, r, t("ssm_dt.bias"), &[nv], f, (0.0, 0.5), q);
        add(ts, r, t("ssm_a"), &[nv], f, (-0.6, 0.4), q);
        add(ts, r, t("ssm_beta.weight"), &[e, nv], half, (0.0, 0.3), q);
        add(ts, r, t("ssm_alpha.weight"), &[e, nv], half, (0.0, 0.3), q);
        add(ts, r, t("ssm_norm.weight"), &[state], f, (1.0, 0.1), q);
        add(
            ts,
            r,
            t("ssm_out.weight"),
            &[value_dim, e],
            mix,
            (0.0, 0.25),
            q,
        );
    } else {
        add(
            ts,
            r,
            t("attn_q.weight"),
            &[e, 2 * hd * nh],
            mix,
            (0.0, 0.25),
            q,
        );
        add(
            ts,
            r,
            t("attn_k.weight"),
            &[e, hd * nkv],
            mix,
            (0.0, 0.25),
            q,
        );
        add(
            ts,
            r,
            t("attn_v.weight"),
            &[e, hd * nkv],
            mix,
            (0.0, 0.25),
            q,
        );
        add(
            ts,
            r,
            t("attn_output.weight"),
            &[hd * nh, e],
            mix,
            (0.0, 0.25),
            q,
        );
        add(ts, r, t("attn_q_norm.weight"), &[hd], f, (1.0, 0.1), q);
        add(ts, r, t("attn_k_norm.weight"), &[hd], f, (1.0, 0.1), q);
    }
}

/// Writes the GGUF file of `c` (in memory).
#[must_use]
pub fn write(c: &Cfg4) -> Vec<u8> {
    let mut r = Rng::new(c.seed);
    let (e, dh) = (c.e as u64, (c.hc * c.e) as u64);
    let rank = c.rank as u64;
    let hc = c.hc as u64;
    let kv = |k: &str, v: Value| (k.to_owned(), v);
    let p = |s: &str| format!("qwen4exp.{s}");
    let value_dim = c.nv * c.state;
    let mut meta = vec![
        kv("general.architecture", Value::Str("qwen4exp".into())),
        kv(&p("block_count"), Value::U32(c.n_layer as u32)),
        kv(&p("embedding_length"), Value::U32(c.e as u32)),
        kv(&p("attention.head_count"), Value::U32(c.nh as u32)),
        kv(&p("attention.head_count_kv"), Value::U32(c.nkv as u32)),
        kv(&p("attention.key_length"), Value::U32(c.hd as u32)),
        kv(&p("attention.layer_norm_rms_epsilon"), Value::F32(1e-6)),
        // the dense range of the layers without an indexer (no compress ratios): exactly this many cells
        kv(
            &p("attention.indexer.top_k"),
            Value::U32(c.index_top_k as u32),
        ),
        kv(&p("expert_count"), Value::U32(c.ne as u32)),
        kv(&p("expert_used_count"), Value::U32(c.k as u32)),
        kv(&p("expert_feed_forward_length"), Value::U32(c.ff as u32)),
        kv(
            &p("expert_shared_feed_forward_length"),
            Value::U32(c.shff as u32),
        ),
        kv(&p("rope.freq_base"), Value::F32(10000.0)),
        kv(&p("rope.dimension_count"), Value::U32(c.n_rot as u32)),
        kv(&p("full_attention_interval"), Value::U32(c.interval as u32)),
        kv(&p("hyper_connection.count"), Value::U32(c.hc as u32)),
        kv(&p("hyper_connection.low_rank"), Value::U32(c.rank as u32)),
        kv(&p("ssm.conv_kernel"), Value::U32(c.conv_kernel as u32)),
        kv(&p("ssm.state_size"), Value::U32(c.state as u32)),
        kv(&p("ssm.group_count"), Value::U32(c.groups as u32)),
        kv(&p("ssm.time_step_rank"), Value::U32(c.nv as u32)),
        kv(&p("ssm.inner_size"), Value::U32(value_dim as u32)),
    ];
    if c.index_ratio > 0 {
        // the indexer block of the attention layers: heads, key length and the per-layer compress ratios
        meta.push(kv(
            &p("attention.indexer.head_count"),
            Value::U32(c.index_heads as u32),
        ));
        meta.push(kv(
            &p("attention.indexer.key_length"),
            Value::U32(c.index_dim as u32),
        ));
        meta.push(kv(
            &p("attention.compress_ratios"),
            Value::Array(
                (0..c.n_layer)
                    .map(|il| {
                        if (il + 1).is_multiple_of(c.interval) {
                            // the attention layers' ordinal picks the ratio
                            let odd = ((il + 1) / c.interval - 1) % 2 == 1;
                            let r = if odd && c.index_ratio_alt > 0 {
                                c.index_ratio_alt
                            } else {
                                c.index_ratio
                            };
                            Value::U32(r as u32)
                        } else {
                            Value::U32(0)
                        }
                    })
                    .collect(),
            ),
        ));
    }
    if let Some(s) = c.sections {
        meta.push(kv(
            &p("rope.dimension_sections"),
            Value::Array(s.iter().map(|v| Value::U32(*v)).collect()),
        ));
    }
    if let Some(l) = c.ple_layer {
        let u = |v: &[u64]| Value::Array(v.iter().map(|x| Value::U64(*x)).collect());
        meta.extend([
            kv(&p("ple.layers"), Value::Array(vec![Value::U32(l as u32)])),
            kv(&p("ple.ngram_size"), Value::U32(3)),
            kv(&p("ple.heads_per_ngram"), Value::U32(2)),
            kv(&p("ple.conv_kernel"), Value::U32(3)),
            kv(&p("ple.eos_token_id"), Value::U32(2)),
            kv(
                &p("embedding_length_per_layer_input"),
                Value::U32((c.e / 4) as u32),
            ),
            kv(
                &p("ple.layer_multipliers"),
                u(&[1_000_003, 998_244_353, 19_260_817]),
            ),
            kv(&p("ple.head_offsets"), u(&[0, 100, 200, 300])),
            kv(&p("ple.head_vocab_sizes"), u(&[97, 89, 83, 79])),
        ]);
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
        "output.weight".into(),
        &[e, c.vocab as u64],
        f,
        (0.0, 0.3),
        q,
    );
    if c.ple_layer.is_some() {
        add(
            &mut ts,
            &mut r,
            "per_layer_token_embd.weight".into(),
            &[(c.e / 4) as u64, 400],
            f,
            (0.0, 0.5),
            q,
        );
    }
    add(
        &mut ts,
        &mut r,
        "output_hc_norm.weight".into(),
        &[dh],
        f,
        (1.0, 0.1),
        q,
    );
    add(
        &mut ts,
        &mut r,
        "output_hc_down.weight".into(),
        &[dh, rank],
        f,
        (0.0, 0.2),
        q,
    );
    add(
        &mut ts,
        &mut r,
        "output_hc_up.weight".into(),
        &[rank, dh],
        f,
        (0.0, 0.2),
        q,
    );

    let mix = c.kinds.mix;
    let half = c.half;
    let (nh, nkv, hd) = (c.nh as u64, c.nkv as u64, c.hd as u64);
    let mixer = MixerShape {
        e,
        nh,
        nkv,
        hd,
        conv_kernel: c.conv_kernel as u64,
        state: c.state as u64,
        groups: c.groups as u64,
        nv: c.nv as u64,
        mix,
        half,
    };
    for il in 0..c.n_layer {
        let t = |s: &str| format!("blk.{il}.{s}");
        for hcn in ["hc_attn", "hc_ffn"] {
            add(
                &mut ts,
                &mut r,
                t(&format!("{hcn}_norm.weight")),
                &[dh],
                f,
                (1.0, 0.1),
                q,
            );
            add(
                &mut ts,
                &mut r,
                t(&format!("{hcn}_down.weight")),
                &[dh, rank],
                half,
                (0.0, 0.2),
                q,
            );
            add(
                &mut ts,
                &mut r,
                t(&format!("{hcn}_up.weight")),
                &[rank, dh],
                half,
                (0.0, 0.2),
                q,
            );
            add(
                &mut ts,
                &mut r,
                t(&format!("{hcn}_inject.weight")),
                &[dh, hc],
                half,
                (0.0, 0.2),
                q,
            );
        }
        let attn = (il + 1).is_multiple_of(c.interval);
        add_mixer(&mut ts, &mut r, il, attn, mixer, q);
        if attn && c.index_ratio > 0 && c.index_tensors {
            // the QSA indexer (S19-R110): the query and key projections (the projections' kind) and their gains
            add(
                &mut ts,
                &mut r,
                t("indexer.q_proj.weight"),
                &[e, (c.index_dim * c.index_heads) as u64],
                mix,
                (0.0, 0.25),
                q,
            );
            add(
                &mut ts,
                &mut r,
                t("indexer.k_proj.weight"),
                &[e, c.index_dim as u64],
                mix,
                (0.0, 0.25),
                q,
            );
            add(
                &mut ts,
                &mut r,
                t("indexer.q_norm.weight"),
                &[c.index_dim as u64],
                f,
                (1.0, 0.1),
                q,
            );
            add(
                &mut ts,
                &mut r,
                t("indexer.k_norm.weight"),
                &[c.index_dim as u64],
                f,
                (1.0, 0.1),
                q,
            );
        }
        if c.ple_layer == Some(il) {
            add(
                &mut ts,
                &mut r,
                t("ple_key.weight"),
                &[e, dh],
                c.ple_type,
                (0.0, 0.25),
                q,
            );
            add(
                &mut ts,
                &mut r,
                t("ple_value.weight"),
                &[e, e],
                c.ple_type,
                (0.0, 0.25),
                q,
            );
            add(
                &mut ts,
                &mut r,
                t("ple_norm_key.weight"),
                &[dh],
                f,
                (1.0, 0.1),
                q,
            );
            add(
                &mut ts,
                &mut r,
                t("ple_norm_query.weight"),
                &[dh],
                f,
                (1.0, 0.1),
                q,
            );
            add(
                &mut ts,
                &mut r,
                t("ple_norm_conv.weight"),
                &[dh],
                f,
                (1.0, 0.1),
                q,
            );
            add(
                &mut ts,
                &mut r,
                t("ple_conv1d.weight"),
                &[3, dh],
                f,
                (0.0, 0.5),
                q,
            );
        }
        let (ne, ff, shff) = (c.ne as u64, c.ff as u64, c.shff as u64);
        add(
            &mut ts,
            &mut r,
            t("ffn_gate_inp.weight"),
            &[e, ne],
            f,
            (0.0, 0.6),
            q,
        );
        let kd = c
            .layer_kinds
            .as_ref()
            .and_then(|kinds| kinds.get(il))
            .copied()
            .unwrap_or(c.kinds);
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
    if c.mtp {
        add_mtp(c, &mut ts, &mut r);
    }
    if c.pack {
        ts = fuse_pairs(ts, c.n_layer);
    }
    meta.extend(c.extra_meta.iter().cloned());
    write_gguf(&meta, &ts, 32)
}

/// Fuses the tensor pairs the Qwen4-35B-A3B packing stores as one (rows of the first, then the second) where both have the same type.
fn fuse_pairs(ts: Vec<TensorSpec>, n_layer: usize) -> Vec<TensorSpec> {
    let mut pairs = Vec::new();
    for il in 0..n_layer {
        let t = |s: &str| format!("blk.{il}.{s}");
        pairs.push((
            t("attn_qkv_gate.weight"),
            t("attn_qkv.weight"),
            t("attn_gate.weight"),
        ));
        pairs.push((
            t("ssm_beta_alpha.weight"),
            t("ssm_beta.weight"),
            t("ssm_alpha.weight"),
        ));
        for h in ["hc_attn", "hc_ffn"] {
            pairs.push((
                t(&format!("{h}_down_inject.weight")),
                t(&format!("{h}_down.weight")),
                t(&format!("{h}_inject.weight")),
            ));
        }
    }
    let mut ts = ts;
    for (m, a, b) in pairs {
        let (ia, ib) = (
            ts.iter().position(|x| x.name == a),
            ts.iter().position(|x| x.name == b),
        );
        let (Some(ia), Some(ib)) = (ia, ib) else {
            continue;
        };
        if ts[ia].ty != ts[ib].ty || ts[ia].dims[0] != ts[ib].dims[0] {
            continue;
        }
        let tb = ts[ib].clone();
        ts[ia].data.extend_from_slice(&tb.data);
        ts[ia].dims[1] += tb.dims[1];
        ts[ia].name = m;
        ts.remove(ib);
    }
    ts
}

/// The GGUF bytes of the test shape `c`, as a `GgufSet` (the engine's loader and the device loader read it).
pub fn set_of(c: &Cfg4) -> strata_gguf::GgufSet {
    strata_gguf::GgufSet::from_bytes(write(c)).expect("gguf")
}
