//! Synthetic GGUF files of the three G3b families (spec S19-R056), written with the tensor names and layouts of the
//! engine's fixture writers (`strata-testkit`'s `tiny_model_impl`). Those writers fix the width at 64, too narrow for the
//! 256-value K-quant blocks, and their bytes are pinned by the engine's oracles, so this writer takes the shape as a
//! parameter instead. Random block payloads are valid for every kind: the f16 scales are set small by hand (`d` at the
//! start of the block, at its end for Q6_K, in the top nibbles of the `sc` words for IQ1_M), scaled per kind so the
//! logits stay finite.
#![allow(dead_code)]

use strata_gguf::writer::{TensorSpec, write_gguf};
use strata_gguf::{GgmlType, Value, f32_to_bf16, f32_to_f16};

use super::Rng;

/// The three families of G3b.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    /// qwen3moe: QK-norm, NEOX rope, softmax top-k renormalised, no shared expert.
    Qwen3Moe,
    /// qwen2moe: QKV biases, NEOX rope, unnormalised top-k, shared expert with a sigmoid gate, output required.
    Qwen2Moe,
    /// mixtral (`llama` with experts): optional QKV biases, NORM rope, renormalised top-k, output tied when absent.
    Mixtral,
}

/// A fixture shape and its types.
#[derive(Clone, Debug)]
pub struct Cfg {
    /// The family.
    pub family: Family,
    /// Layers.
    pub n_layer: usize,
    /// Model width.
    pub e: usize,
    /// Query heads.
    pub nh: usize,
    /// Key/value heads.
    pub nkv: usize,
    /// Head dimension.
    pub hd: usize,
    /// Expert width.
    pub nff: usize,
    /// Shared expert width (qwen2moe; 0 for none).
    pub nsh: usize,
    /// Experts per layer.
    pub ne: usize,
    /// Experts per token.
    pub k: usize,
    /// Vocabulary rows.
    pub vocab: usize,
    /// Type of the projections, experts and (untied) head: F32, Q8_0, IQ2_S, Q4_K, ...
    pub weight: GgmlType,
    /// Type of the token embedding table: F32, F16, BF16, Q8_0, a K-quant (Q4_K, Q5_K, Q6_K), or an IQ/Q2_0 kind
    /// (`Q2_0`, `IQ4_NL`, `IQ4_XS`, `IQ2_S`, `IQ2_XXS`, `IQ3_XXS`, `IQ3_S`, `IQ1_M`; S19-R100).
    pub embed: GgmlType,
    /// Type of the norm gains: F32, F16 or BF16.
    pub norm: GgmlType,
    /// Type of the router: F32 or F16.
    pub router: GgmlType,
    /// Write no `output.weight`: the head is the embedding table (qwen3moe and mixtral only).
    pub tied: bool,
    /// Write QKV biases (qwen2moe always, mixtral optionally).
    pub biases: bool,
    /// Per-tensor type overrides for projections and experts, by full tensor name (tests of unsupported types).
    pub overrides: Vec<(String, GgmlType)>,
    /// Seed of the payloads.
    pub seed: u64,
    /// Metadata written as it is, after the architecture keys (the server tests add tokenizer keys here; empty elsewhere).
    pub extra_meta: Vec<(String, Value)>,
    /// Write the dense `qwen3` sibling of `Family::Qwen3Moe` (S17-R008): no router and no experts, a dense SwiGLU FFN of
    /// width `nff` in every layer (`ne` and `k` are not written).
    pub dense: bool,
    /// Write each routed expert stack as one tensor per expert (`blk.N.ffn_{gate,up,down}.E.weight`, S17d-R013) with the
    /// stack's bytes, so the model is the same.
    pub per_expert: bool,
}

impl Cfg {
    /// The G3b test shape: width 256, 4 query heads and 2 kv heads of 64, expert width 256, 8 experts with 2 used,
    /// vocabulary 96, two layers. Every column count is a multiple of 256.
    #[must_use]
    pub fn base(family: Family, seed: u64) -> Self {
        Self {
            family,
            n_layer: 2,
            e: 256,
            nh: 4,
            nkv: 2,
            hd: 64,
            nff: 256,
            nsh: if family == Family::Qwen2Moe { 256 } else { 0 },
            ne: 8,
            k: 2,
            vocab: 96,
            weight: GgmlType::F32,
            embed: GgmlType::F32,
            norm: GgmlType::F32,
            router: GgmlType::F32,
            tied: false,
            biases: family == Family::Qwen2Moe,
            overrides: Vec::new(),
            seed,
            extra_meta: Vec::new(),
            dense: false,
            per_expert: false,
        }
    }

    /// The tensor types of the real `Mixtral-8x7B-Instruct-v0.1` Q2_K file, at the [`Self::base`] widths: Q2_K experts,
    /// query projection and embedding, Q8_0 key and value, Q3_K output projection, F16 router, Q6_K head, one tensor per
    /// expert, no biases.
    #[must_use]
    pub fn mixtral_q2k(seed: u64) -> Self {
        let mut c = Self::base(Family::Mixtral, seed);
        c.weight = GgmlType::Q2K;
        c.embed = GgmlType::Q2K;
        c.router = GgmlType::F16;
        c.per_expert = true;
        c.overrides.push(("output.weight".into(), GgmlType::Q6K));
        for il in 0..c.n_layer {
            for (name, ty) in [
                ("attn_k", GgmlType::Q8_0),
                ("attn_v", GgmlType::Q8_0),
                ("attn_output", GgmlType::Q3K),
            ] {
                c.overrides.push((format!("blk.{il}.{name}.weight"), ty));
            }
        }
        c
    }
}

fn f32_data(r: &mut Rng, n: usize, scale: f32, offset: f32) -> Vec<u8> {
    (0..n)
        .flat_map(|_| (offset + r.unit() * scale).to_le_bytes())
        .collect()
}

/// Half or brain-float values of `n` values (`bf` picks BF16).
fn half_data(r: &mut Rng, n: usize, scale: f32, offset: f32, bf: bool) -> Vec<u8> {
    (0..n)
        .flat_map(|_| {
            let v = offset + r.unit() * scale;
            if bf {
                f32_to_bf16(v).to_le_bytes()
            } else {
                f32_to_f16(v).to_le_bytes()
            }
        })
        .collect()
}

/// A tensor of `n` values of GGML type `ty`, with block payloads that are valid for the kind.
fn payload(r: &mut Rng, ty: GgmlType, n: usize, scale: f32) -> Vec<u8> {
    match ty {
        GgmlType::F32 => f32_data(r, n, scale, 0.0),
        GgmlType::F16 => half_data(r, n, scale, 0.0, false),
        GgmlType::Bf16 => half_data(r, n, scale, 0.0, true),
        GgmlType::Q8_0 => blocks(r, n, 32, 34, 100.0, 0.004),
        GgmlType::Q2_0 => blocks(r, n, 64, 18, 0.0, 0.2),
        GgmlType::Iq4Nl => blocks(r, n, 32, 18, 0.0, 0.004),
        GgmlType::Iq2S => blocks(r, n, 256, 82, 0.0, 0.004),
        GgmlType::Iq2Xxs => blocks(r, n, 256, 66, 0.0, 0.004),
        GgmlType::Iq2Xs => blocks(r, n, 256, 74, 0.0, 0.004),
        GgmlType::Iq3Xxs => blocks(r, n, 256, 98, 0.0, 0.0005),
        GgmlType::Iq3S => blocks(r, n, 256, 110, 0.0, 0.000125),
        GgmlType::Iq1M => blocks_iq1m(r, n),
        GgmlType::Iq4Xs => blocks(r, n, 256, 136, 0.0, 0.000125),
        GgmlType::Q4K => blocks(r, n, 256, 144, 0.0, 0.0002),
        GgmlType::Q5K => blocks(r, n, 256, 176, 0.0, 0.0002),
        GgmlType::Q6K => blocks_q6k(r, n),
        GgmlType::Q2K => blocks_q2k(r, n),
        GgmlType::Q3K => blocks_q3k(r, n),
        // A legacy type the device engines refuse as a weight: the refusal tests (S19-R048) need its bytes.
        GgmlType::Q4_0 => blocks(r, n, 32, 18, 0.0, 0.004),
        GgmlType::Mxfp4 => unreachable!("MXFP4 has no device fixture (CPU engine only)"),
        GgmlType::I32 => unreachable!("an integer table has no device fixture"),
        GgmlType::Q4_1
        | GgmlType::Q5_0
        | GgmlType::Q5_1
        | GgmlType::Iq1S
        | GgmlType::Pq2_0
        | GgmlType::Ptq1_0 => {
            unreachable!("the legacy blocks have no device fixture (S01-R030)")
        }
    }
}

/// Random blocks of `block` values and `bytes` bytes. The f16 scale `d` of each block is small (at offset 0, `base`
/// scaled to `[1, 1.5)` by the RNG); Q4_K and Q5_K also get a small `dmin` at offset 2. `quants` scales the i8 quants
/// of Q8_0 blocks. `base` is chosen per kind so a dequantised value stays around 1 or below (`0.004` for kinds with a
/// factor up to about 200, down to `0.000125` for IQ3_S's `255 * 31`).
fn blocks(r: &mut Rng, n: usize, block: usize, bytes: usize, quants: f32, base: f32) -> Vec<u8> {
    assert!(
        n.is_multiple_of(block),
        "{n} values is not a whole number of {block}-value blocks"
    );
    let mut out = Vec::with_capacity(n / block * bytes);
    for _ in 0..n / block {
        let d = f32_to_f16(base + base * 0.5 * r.unit().abs());
        let start = out.len();
        out.extend(d.to_le_bytes());
        if bytes == 34 {
            // Q8_0: 32 i8 quants
            out.extend((0..32).map(|_| (r.unit() * quants) as i8 as u8));
        } else {
            // IQ2_S and the K-quants: random payload; Q4_K and Q5_K also get a small dmin at offset 2
            if bytes == 144 || bytes == 176 {
                out.extend(f32_to_f16(0.0001 + 0.0001 * r.unit().abs()).to_le_bytes());
            }
            while out.len() - start < bytes {
                out.push(r.next_u64() as u8);
            }
        }
        debug_assert_eq!(out.len() - start, bytes);
    }
    out
}

/// Random IQ1_M blocks (56 bytes, 256 values): random payload with the block scale written into the top nibbles of the
/// four u16 words at 48..56 (the layout `dequant.rs iq1_m` reads), around `2^-10` as [`blocks`] does with its `base`,
/// so a value is at most `7 * 128 * d` and the logits stay in range.
fn blocks_iq1m(r: &mut Rng, n: usize) -> Vec<u8> {
    assert!(
        n.is_multiple_of(256),
        "{n} values is not a whole number of 256-value blocks"
    );
    let mut out = Vec::with_capacity(n / 256 * 56);
    for _ in 0..n / 256 {
        let start = out.len();
        out.extend((0..56).map(|_| r.next_u64() as u8));
        let base = 9.765_625e-4f32; // 2^-10
        let bits = f32_to_f16(base + 0.5 * base * r.unit().abs());
        for k in 0..4 {
            let at = start + 49 + 2 * k;
            let nib = ((bits >> (4 * k)) & 0xF) as u8;
            out[at] = (out[at] & 0x0F) | (nib << 4);
        }
    }
    out
}

/// Random Q6_K blocks (210 bytes). The f16 `d` is at offset 208, small as in [`blocks`]; the sixteen i8 scales are
/// random but divided by 4 (at most 31 in magnitude), so a value is at most `31 * 32 * d` and the logits stay in range.
fn blocks_q6k(r: &mut Rng, n: usize) -> Vec<u8> {
    assert!(
        n.is_multiple_of(256),
        "{n} values is not a whole number of 256-value blocks"
    );
    let mut out = Vec::with_capacity(n / 256 * 210);
    for _ in 0..n / 256 {
        let base = 0.0002f32;
        let d = f32_to_f16(base + base * 0.5 * r.unit().abs());
        out.extend((0..192).map(|_| r.next_u64() as u8)); // ql[128] and qh[64]
        out.extend((0..16).map(|_| ((r.next_u64() as i8) >> 2) as u8)); // scales[16], i8 in -32..=31
        out.extend(d.to_le_bytes());
    }
    out
}

/// Random Q2_K blocks (84 bytes, 256 values). Unlike Q4_K/Q5_K the block's super-scales are at its end: `d` at byte 80
/// and `dmin` at 82, both small as in [`blocks`], so a value is at most `15 * 3 * d`. The CPU reads it
/// (S01-R026) and so does the Mixtral device engine (S17d-R017).
fn blocks_q2k(r: &mut Rng, n: usize) -> Vec<u8> {
    assert!(
        n.is_multiple_of(256),
        "{n} values is not a whole number of 256-value blocks"
    );
    let mut out = Vec::with_capacity(n / 256 * 84);
    for _ in 0..n / 256 {
        out.extend((0..80).map(|_| r.next_u64() as u8)); // scales[16] and qs[64]
        out.extend(f32_to_f16(0.001 + 0.0005 * r.unit().abs()).to_le_bytes()); // d
        out.extend(f32_to_f16(0.0001 + 0.0001 * r.unit().abs()).to_le_bytes()); // dmin
    }
    out
}

/// Random Q3_K blocks (110 bytes, 256 values): `hmask[32]`, `qs[64]`, `scales[12]`, and `d` at byte 108 as in
/// [`blocks_q2k`]. A value is at most `4 * 32 * d` in magnitude. Every type the CPU reads has a builder here.
fn blocks_q3k(r: &mut Rng, n: usize) -> Vec<u8> {
    assert!(
        n.is_multiple_of(256),
        "{n} values is not a whole number of 256-value blocks"
    );
    let mut out = Vec::with_capacity(n / 256 * 110);
    for _ in 0..n / 256 {
        out.extend((0..108).map(|_| r.next_u64() as u8)); // hmask[32], qs[64] and scales[12]
        out.extend(f32_to_f16(0.0002 + 0.0002 * r.unit().abs()).to_le_bytes()); // d
    }
    out
}

struct Writer {
    kv: Vec<(String, Value)>,
    tensors: Vec<TensorSpec>,
}

impl Writer {
    fn tensor(&mut self, r: &mut Rng, name: &str, dims: &[u64], ty: GgmlType, scale: f32) {
        let n: usize = dims.iter().product::<u64>() as usize;
        self.tensors.push(TensorSpec {
            name: name.to_owned(),
            dims: dims.to_vec(),
            ty,
            data: payload(r, ty, n, scale),
        });
    }

    /// A norm gain of `n` values near 1 in type `ty`.
    fn norm(&mut self, r: &mut Rng, name: &str, n: u64, ty: GgmlType) {
        let data = match ty {
            GgmlType::F32 => f32_data(r, n as usize, 0.1, 1.0),
            _ => half_data(r, n as usize, 0.1, 1.0, ty == GgmlType::Bf16),
        };
        self.tensors.push(TensorSpec {
            name: name.to_owned(),
            dims: vec![n],
            ty,
            data,
        });
    }

    /// An f32 vector (biases, shared gate vector).
    fn f32_vec(&mut self, r: &mut Rng, name: &str, n: u64, scale: f32) {
        self.tensors.push(TensorSpec {
            name: name.to_owned(),
            dims: vec![n],
            ty: GgmlType::F32,
            data: f32_data(r, n as usize, scale, 0.0),
        });
    }
}

/// Each `_exps` stack as one 2-D tensor per expert, the bytes split at the expert boundaries.
fn split_experts(tensors: Vec<TensorSpec>) -> Vec<TensorSpec> {
    let mut out = Vec::new();
    for t in tensors {
        let (Some(stem), 3) = (t.name.strip_suffix("_exps.weight"), t.dims.len()) else {
            out.push(t);
            continue;
        };
        let per = t.data.len() / t.dims[2] as usize;
        for (ex, data) in t.data.chunks(per).enumerate() {
            out.push(TensorSpec {
                name: format!("{stem}.{ex}.weight"),
                dims: t.dims[..2].to_vec(),
                ty: t.ty,
                data: data.to_vec(),
            });
        }
    }
    out
}

/// Writes the GGUF bytes of `c`.
///
/// # Panics
/// On a shape the fixture cannot hold (widths that are not multiples of the block sizes).
#[must_use]
pub fn write(c: &Cfg) -> Vec<u8> {
    let mut r = Rng::new(c.seed | 1);
    assert!(
        !c.dense || c.family == Family::Qwen3Moe,
        "only qwen3 has a dense form"
    );
    let prefix = match c.family {
        Family::Qwen3Moe if c.dense => "qwen3",
        Family::Qwen3Moe => "qwen3moe",
        Family::Qwen2Moe => "qwen2moe",
        Family::Mixtral => "llama",
    };
    let p = |s: &str| format!("{prefix}.{s}");
    let mut kv: Vec<(String, Value)> = vec![
        ("general.architecture".into(), Value::Str(prefix.into())),
        (p("block_count"), Value::U32(c.n_layer as u32)),
        (p("context_length"), Value::U32(256)),
        (p("embedding_length"), Value::U32(c.e as u32)),
        (p("attention.head_count"), Value::U32(c.nh as u32)),
        (p("attention.head_count_kv"), Value::U32(c.nkv as u32)),
        (p("attention.key_length"), Value::U32(c.hd as u32)),
        // the engine's default is `embedding_length / head_count`, which is not `hd` at the real qwen3moe shape
        (p("attention.value_length"), Value::U32(c.hd as u32)),
        (p("attention.layer_norm_rms_epsilon"), Value::F32(1e-6)),
        (p("rope.freq_base"), Value::F32(10000.0)),
        (p("rope.dimension_count"), Value::U32(c.hd as u32)),
    ];
    if !c.dense {
        kv.push((p("expert_count"), Value::U32(c.ne as u32)));
        kv.push((p("expert_used_count"), Value::U32(c.k as u32)));
    }
    match c.family {
        Family::Qwen3Moe if c.dense => {
            kv.push((p("feed_forward_length"), Value::U32(c.nff as u32)))
        }
        Family::Qwen3Moe => kv.push((p("expert_feed_forward_length"), Value::U32(c.nff as u32))),
        Family::Qwen2Moe => {
            kv.push((p("expert_feed_forward_length"), Value::U32(c.nff as u32)));
            kv.push((
                p("expert_shared_feed_forward_length"),
                Value::U32(c.nsh as u32),
            ));
            kv.push((p("feed_forward_length"), Value::U32(c.nff as u32)));
        }
        Family::Mixtral => kv.push((p("feed_forward_length"), Value::U32(c.nff as u32))),
    }
    kv.extend(c.extra_meta.iter().cloned());
    kv.sort_by(|a, b| a.0.cmp(&b.0));
    let mut w = Writer {
        kv,
        tensors: Vec::new(),
    };
    let (e, v, hd) = (c.e as u64, c.vocab as u64, c.hd as u64);
    let (qdim, kvdim) = ((c.nh as u64) * hd, (c.nkv as u64) * hd);
    let (ne, nff, nsh) = (c.ne as u64, c.nff as u64, c.nsh as u64);
    let ov = |name: &str, dflt: GgmlType| -> GgmlType {
        c.overrides
            .iter()
            .find(|(n, _)| n == name)
            .map_or(dflt, |(_, t)| *t)
    };
    // embedding and head
    w.tensor(&mut r, "token_embd.weight", &[e, v], c.embed, 0.5);
    w.norm(&mut r, "output_norm.weight", e, c.norm);
    if !c.tied {
        let t = ov("output.weight", c.weight);
        w.tensor(&mut r, "output.weight", &[e, v], t, 0.3);
    }
    for il in 0..c.n_layer {
        let t = |s: &str| format!("blk.{il}.{s}");
        w.norm(&mut r, &t("attn_norm.weight"), e, c.norm);
        let names = [
            ("attn_q.weight", vec![e, qdim]),
            ("attn_k.weight", vec![e, kvdim]),
            ("attn_v.weight", vec![e, kvdim]),
            ("attn_output.weight", vec![qdim, e]),
        ];
        for (s, dims) in names {
            let name = t(s);
            let ty = ov(&name, c.weight);
            w.tensor(&mut r, &name, &dims, ty, 0.25);
        }
        if c.family == Family::Qwen3Moe {
            w.norm(&mut r, &t("attn_q_norm.weight"), hd, c.norm);
            w.norm(&mut r, &t("attn_k_norm.weight"), hd, c.norm);
        }
        if c.biases {
            w.f32_vec(&mut r, &t("attn_q.bias"), qdim, 0.05);
            w.f32_vec(&mut r, &t("attn_k.bias"), kvdim, 0.05);
            w.f32_vec(&mut r, &t("attn_v.bias"), kvdim, 0.05);
        }
        w.norm(&mut r, &t("ffn_norm.weight"), e, c.norm);
        if c.dense {
            for (s, dims) in [
                ("ffn_gate.weight", [e, nff]),
                ("ffn_up.weight", [e, nff]),
                ("ffn_down.weight", [nff, e]),
            ] {
                let name = t(s);
                let ty = ov(&name, c.weight);
                w.tensor(&mut r, &name, &dims, ty, 0.25);
            }
            continue;
        }
        // the router: F32 or F16 values (F16 is dequantised on the host by the loader)
        let router_t = c.router;
        let router = if router_t == GgmlType::F16 {
            half_data(&mut r, (ne * e) as usize, 0.6, 0.0, false)
        } else {
            f32_data(&mut r, (ne * e) as usize, 0.6, 0.0)
        };
        w.tensors.push(TensorSpec {
            name: t("ffn_gate_inp.weight"),
            dims: vec![e, ne],
            ty: router_t,
            data: router,
        });
        let ety = ov(&t("ffn_gate_exps.weight"), c.weight);
        w.tensor(&mut r, &t("ffn_gate_exps.weight"), &[e, nff, ne], ety, 0.25);
        let uty = ov(&t("ffn_up_exps.weight"), c.weight);
        w.tensor(&mut r, &t("ffn_up_exps.weight"), &[e, nff, ne], uty, 0.25);
        let dty = ov(&t("ffn_down_exps.weight"), c.weight);
        w.tensor(&mut r, &t("ffn_down_exps.weight"), &[nff, e, ne], dty, 0.25);
        if c.family == Family::Qwen2Moe {
            w.f32_vec(&mut r, &t("ffn_gate_inp_shexp.weight"), e, 0.5);
            let sg = ov(&t("ffn_gate_shexp.weight"), c.weight);
            w.tensor(&mut r, &t("ffn_gate_shexp.weight"), &[e, nsh], sg, 0.25);
            let su = ov(&t("ffn_up_shexp.weight"), c.weight);
            w.tensor(&mut r, &t("ffn_up_shexp.weight"), &[e, nsh], su, 0.25);
            let sd = ov(&t("ffn_down_shexp.weight"), c.weight);
            w.tensor(&mut r, &t("ffn_down_shexp.weight"), &[nsh, e], sd, 0.25);
        }
    }
    if c.per_expert {
        w.tensors = split_experts(w.tensors);
    }
    write_gguf(&w.kv, &w.tensors, 32)
}
