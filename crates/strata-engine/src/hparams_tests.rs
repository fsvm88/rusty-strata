//! What each loader makes of a file's metadata: its own fallbacks, refusals and derived sizes, on files that hold only
//! metadata and an embedding table. What a missing or damaged key does is `tests/load_golden.rs`.

use strata_gguf::Value;

use crate::keys::{Keys, metadata_file};
use crate::model::ModelError;

type Meta<'a> = Vec<(&'a str, Value)>;

fn u(v: u32) -> Value {
    Value::U32(v)
}

fn us(v: &[u32]) -> Value {
    Value::Array(v.iter().map(|&x| u(x)).collect())
}

fn f(v: f32) -> Value {
    Value::F32(v)
}

/// `base` with `changes`: a key's new value, or `None` to leave the key out.
fn with<'a>(base: &Meta<'a>, changes: &[(&'a str, Option<Value>)]) -> Meta<'a> {
    let mut keys = base.clone();
    for (name, v) in changes {
        keys.retain(|(k, _)| k != name);
        keys.extend(v.clone().map(|v| (*name, v)));
    }
    keys
}

/// What `read` makes of a file of `arch` with these keys and tensors.
fn read<T>(
    arch: &str,
    keys: &Meta,
    tensors: &[&str],
    read: impl Fn(&Keys) -> Result<T, ModelError>,
) -> Result<T, String> {
    let set = metadata_file(arch, keys, tensors);
    read(&Keys::of(&set, &[arch]).unwrap()).map_err(|e| e.to_string())
}

/// The keys every attention model has: 2 layers, width 8, 2 heads.
fn attention() -> Meta<'static> {
    vec![
        ("block_count", u(2)),
        ("embedding_length", u(8)),
        ("attention.head_count", u(2)),
        ("attention.layer_norm_rms_epsilon", f(1e-6)),
    ]
}

fn routed() -> Meta<'static> {
    let mut m = attention();
    m.extend([("expert_count", u(4)), ("expert_used_count", u(2))]);
    m
}

#[test]
fn qwen3moe_derives_what_the_file_leaves_out() {
    use crate::qwen3moe::Qwen3MoeHparams as H;
    let base = with(&routed(), &[("feed_forward_length", Some(u(12)))]);
    let hp = read("qwen3moe", &base, &[], H::read).unwrap();
    // the expert width is the FFN width over the experts used; every other head has its own keys and values
    assert_eq!((hp.n_ff_exp, hp.n_ff), (6, 0));
    assert_eq!((hp.head_dim, hp.n_head_kv, hp.n_vocab), (4, 2, 5));
    assert_eq!(hp.rope_base, 10_000.0);
    let own = with(&base, &[("expert_feed_forward_length", Some(u(7)))]);
    assert_eq!(read("qwen3moe", &own, &[], H::read).unwrap().n_ff_exp, 7);
    // the dense sibling has no experts, whatever the keys say
    let hp = read("qwen3", &base, &[], H::read).unwrap();
    assert_eq!(
        (hp.n_expert, hp.n_expert_used, hp.n_ff_exp, hp.n_ff),
        (0, 0, 0, 12)
    );
    let per_layer = with(&base, &[("expert_feed_forward_length", Some(us(&[7, 7])))]);
    assert_eq!(
        read("qwen3moe", &per_layer, &[], H::read).unwrap_err(),
        "unsupported: qwen3moe.expert_feed_forward_length is per-layer (an array); only one value is implemented"
    );
}

#[test]
fn the_head_widths_must_agree() {
    use crate::qwen3moe::Qwen3MoeHparams as H;
    let base = with(&routed(), &[("feed_forward_length", Some(u(12)))]);
    for (key, says) in [
        (
            "attention.value_length",
            "attention.value_length (6) must equal attention.key_length (4)",
        ),
        (
            "rope.dimension_count",
            "rope.dimension_count (6) must equal attention.key_length (4)",
        ),
    ] {
        let e = read("qwen3moe", &with(&base, &[(key, Some(u(6)))]), &[], H::read).unwrap_err();
        assert!(e.contains(says) && e.ends_with("for qwen3moe"), "{e}");
    }
}

#[test]
fn qwen2moe_takes_both_expert_widths_from_the_ffn_width() {
    use crate::qwen2moe::Qwen2MoeHparams as H;
    let base = with(&routed(), &[("feed_forward_length", Some(u(12)))]);
    let hp = read("qwen2moe", &base, &[], H::read).unwrap();
    assert_eq!((hp.n_ff_exp, hp.n_ff_shexp), (6, 12));
    let own = [
        ("expert_feed_forward_length", Some(u(3))),
        ("expert_shared_feed_forward_length", Some(u(5))),
    ];
    let hp = read("qwen2moe", &with(&base, &own), &[], H::read).unwrap();
    assert_eq!((hp.n_ff_exp, hp.n_ff_shexp), (3, 5));
}

#[test]
fn mixtral_refuses_what_the_reference_ignores() {
    use crate::mixtral::MixtralHparams as H;
    let base = with(&routed(), &[("feed_forward_length", Some(u(12)))]);
    assert_eq!(read("llama", &base, &[], H::read).unwrap().n_ff, 12);
    // values that say what the graph does anyway
    let same = [
        ("expert_weights_scale", Some(f(0.0))),
        ("expert_weights_norm", Some(Value::Bool(true))),
        ("expert_gating_func", Some(u(1))),
    ];
    assert!(read("llama", &with(&base, &same), &[], H::read).is_ok());
    for (key, v, says) in [
        (
            "expert_weights_scale",
            f(2.0),
            "llama.expert_weights_scale is set",
        ),
        (
            "expert_weights_norm",
            Value::Bool(false),
            "llama.expert_weights_norm = false",
        ),
        (
            "expert_gating_func",
            u(2),
            "llama.expert_gating_func is not softmax (1)",
        ),
        ("expert_count", u(0), "dense llama not supported yet"),
    ] {
        let e = read("llama", &with(&base, &[(key, Some(v))]), &[], H::read).unwrap_err();
        assert!(e.contains(says), "{key}: {e}");
    }
}

#[test]
fn gptoss_slides_the_window_on_every_other_layer() {
    use crate::gptoss::GptOssHparams as H;
    let base = with(
        &routed(),
        &[
            ("block_count", Some(u(4))),
            ("expert_feed_forward_length", Some(u(6))),
            ("attention.sliding_window", Some(u(16))),
        ],
    );
    let hp = read("gpt-oss", &base, &[], H::read).unwrap();
    assert_eq!(hp.swa, [true, false, true, false]);
    let same = [
        ("rope.freq_base", Some(f(5e4))),
        ("rope.freq_base_swa", Some(f(5e4))),
    ];
    assert!(read("gpt-oss", &with(&base, &same), &[], H::read).is_ok());
    let other = [("rope.freq_base_swa", Some(f(5e4)))];
    let e = read("gpt-oss", &with(&base, &other), &[], H::read).unwrap_err();
    assert!(e.contains("a second rope base is not implemented"), "{e}");
}

fn mla() -> Meta<'static> {
    with(
        &routed(),
        &[
            ("rope.dimension_count", Some(u(4))),
            ("attention.key_length_mla", Some(u(10))),
            ("attention.value_length_mla", Some(u(6))),
            ("attention.kv_lora_rank", Some(u(8))),
            ("feed_forward_length", Some(u(12))),
            ("expert_feed_forward_length", Some(u(6))),
            ("expert_shared_count", Some(u(1))),
        ],
    )
}

#[test]
fn deepseek2_reads_the_split_and_the_older_layout() {
    use crate::deepseek2::Deepseek2Hparams as H;
    let hp = read("deepseek2", &mla(), &[], H::read).unwrap();
    assert_eq!((hp.nope, hp.rope, hp.v_dim, hp.q_lora), (6, 4, 6, 0));
    // the older files have the widths under the plain names, and one tensor for both projections
    let old = with(
        &mla(),
        &[
            ("attention.key_length_mla", None),
            ("attention.value_length_mla", None),
            ("attention.key_length", Some(u(12))),
            ("attention.value_length", Some(u(7))),
        ],
    );
    let hp = read("deepseek2", &old, &["blk.0.attn_kv_b.weight"], H::read).unwrap();
    assert_eq!((hp.nope, hp.v_dim), (8, 7));
    let e = read("deepseek2", &old, &[], H::read).unwrap_err();
    assert!(
        e.contains("only the MLA (absorbed) layout is implemented"),
        "{e}"
    );
    // the query's low rank is only read when its tensor is there
    let e = read("deepseek2", &mla(), &["blk.0.attn_q_a.weight"], H::read).unwrap_err();
    assert_eq!(
        e,
        "missing or invalid GGUF key deepseek2.attention.q_lora_rank"
    );
}

#[test]
fn deepseek32_ignores_the_group_keys() {
    use crate::deepseek2::Deepseek2Hparams as H;
    let groups = with(
        &mla(),
        &[
            ("expert_group_count", Some(u(2))),
            ("expert_group_used_count", Some(u(1))),
            ("attention.q_lora_rank", Some(u(4))),
            ("attention.indexer.head_count", Some(u(2))),
            ("attention.indexer.key_length", Some(u(8))),
            ("attention.indexer.top_k", Some(u(3))),
        ],
    );
    let v3 = read("deepseek2", &groups, &[], H::read).unwrap();
    assert_eq!(
        (v3.n_expert_groups, v3.n_group_used, v3.indexer.is_some()),
        (2, 1, false)
    );
    let v32 = read("deepseek32", &groups, &[], H::read).unwrap();
    assert_eq!(
        (v32.n_expert_groups, v32.n_group_used, v32.q_lora),
        (0, 0, 4)
    );
    assert_eq!(v32.indexer.unwrap().top_k, 3);
}

fn hybrid(kv: &[u32]) -> Meta<'static> {
    with(
        &attention(),
        &[
            ("block_count", Some(u(kv.len() as u32))),
            ("attention.head_count_kv", Some(us(kv))),
            ("ssm.conv_kernel", Some(u(4))),
            ("ssm.inner_size", Some(u(16))),
            ("ssm.state_size", Some(u(4))),
            ("ssm.time_step_rank", Some(u(4))),
            ("ssm.group_count", Some(u(1))),
            ("feed_forward_length", Some(u(12))),
        ],
    )
}

#[test]
fn granite_marks_its_mamba_layers_with_no_key_value_heads() {
    use crate::granitehybrid::GraniteHparams as H;
    let (hp, n_kv, shape) = read("granitehybrid", &hybrid(&[0, 1, 0]), &[], H::read).unwrap();
    assert_eq!((hp.n_head_kv, n_kv), (1, vec![0, 1, 0]));
    assert_eq!((shape.head_dim(), hp.n_expert_used), (4, 0));
    let one = with(&hybrid(&[0, 1]), &[("attention.head_count_kv", Some(u(1)))]);
    let e = read("granitehybrid", &one, &[], H::read).unwrap_err();
    assert!(
        e.contains("granitehybrid.attention.head_count_kv must be a per-layer array"),
        "{e}"
    );
    let two = hybrid(&[1, 2]);
    let e = read("granitehybrid", &two, &[], H::read).unwrap_err();
    assert!(e.contains("different key/value head counts"), "{e}");
}

#[test]
fn nemotron_falls_back_to_the_other_epsilon() {
    use crate::nemotron_h::NemotronHparams as H;
    let base = with(
        &hybrid(&[1, 0]),
        &[
            ("feed_forward_length", Some(us(&[0, 0]))),
            ("attention.layer_norm_rms_epsilon", None),
            ("attention.layer_norm_epsilon", Some(f(1e-5))),
        ],
    );
    let (hp, n_kv, n_ff, _) = read("nemotron_h_moe", &base, &[], H::read).unwrap();
    assert_eq!((hp.eps, n_kv, n_ff), (1e-5, vec![1, 0], vec![0, 0]));
    let both = with(
        &base,
        &[("attention.layer_norm_rms_epsilon", Some(f(1e-6)))],
    );
    assert_eq!(
        read("nemotron_h_moe", &both, &[], H::read).unwrap().0.eps,
        1e-6
    );
}

#[test]
fn bailing_sizes_the_shared_expert_by_the_number_of_them() {
    use crate::bailingmoe3::BailingHparams as H;
    let base = with(
        &mla(),
        &[
            ("kda.head_dim", Some(u(4))),
            ("kda.gate_lower_bound", Some(f(-2.0))),
            ("ssm.conv_kernel", Some(u(4))),
            ("rope.freq_base", Some(f(1e4))),
            ("expert_gating_func", Some(u(2))),
            ("expert_shared_count", Some(u(3))),
        ],
    );
    let hp = read("bailingmoe3", &base, &[], H::read).unwrap();
    assert_eq!((hp.n_ff_shexp, hp.sigmoid_gating, hp.nope), (18, true, 6));
    let own = [("expert_shared_feed_forward_length", Some(u(5)))];
    assert_eq!(
        read("bailingmoe3", &with(&base, &own), &[], H::read)
            .unwrap()
            .n_ff_shexp,
        5
    );
    let e = read(
        "bailingmoe3",
        &with(&base, &[("kda.gate_lower_bound", Some(f(0.0)))]),
        &[],
        H::read,
    );
    assert!(e.unwrap_err().contains("must be negative"));
    // four experts, two to a token: the one group of two that is kept holds them, and one of three to a token does not
    let groups = |kept, used| {
        with(
            &base,
            &[
                ("expert_group_count", Some(u(2))),
                ("expert_group_used_count", Some(u(kept))),
                ("expert_used_count", Some(u(used))),
            ],
        )
    };
    let read_groups = |kept, used| read("bailingmoe3", &groups(kept, used), &[], H::read);
    assert!(read_groups(1, 2).is_ok() && read_groups(2, 4).is_ok());
    let e = read_groups(1, 3).unwrap_err();
    assert!(e.contains("hold fewer experts"), "{e}");
}

#[test]
fn lfm2_rotates_the_whole_head() {
    use crate::lfm2::Lfm2Hparams as H;
    let base = with(
        &hybrid(&[0, 1]),
        &[
            ("shortconv.l_cache", Some(u(3))),
            ("rope.freq_base", Some(f(1e4))),
            ("leading_dense_block_count", Some(u(2))),
        ],
    );
    let (hp, n_kv) = read("lfm2moe", &base, &[], H::read).unwrap();
    assert_eq!(
        (hp.head_dim, hp.sigmoid_gating, n_kv),
        (4, false, vec![0, 1])
    );
    let part = with(&base, &[("rope.dimension_count", Some(u(2)))]);
    let e = read("lfm2moe", &part, &[], H::read).unwrap_err();
    assert!(
        e.contains("rope.dimension_count 2 must equal attention.key_length 4"),
        "{e}"
    );
}

/// `base` and the gated delta net's sizes, with attention heads of width 4 that share one key/value head.
fn delta_net(base: &Meta<'static>) -> Meta<'static> {
    with(
        base,
        &[
            ("block_count", Some(u(4))),
            ("attention.head_count_kv", Some(u(1))),
            ("attention.key_length", Some(u(4))),
            ("rope.dimension_count", Some(u(4))),
            ("rope.freq_base", Some(f(1e4))),
            ("ssm.conv_kernel", Some(u(4))),
            ("ssm.state_size", Some(u(4))),
            ("ssm.group_count", Some(u(2))),
            ("ssm.time_step_rank", Some(u(2))),
            ("expert_feed_forward_length", Some(u(6))),
            ("expert_shared_feed_forward_length", Some(u(5))),
        ],
    )
}

#[test]
fn qwen35_is_dense_or_routed_by_its_name() {
    use crate::model::Hparams as H;
    let base = with(
        &delta_net(&routed()),
        &[("feed_forward_length", Some(u(12)))],
    );
    let hp = read("qwen35moe", &base, &[], H::read).unwrap();
    assert_eq!(
        (
            hp.n_expert,
            hp.n_expert_used,
            hp.n_ff_exp,
            hp.n_ff_shexp,
            hp.n_ff
        ),
        (4, 2, 6, 5, 0)
    );
    assert_eq!((hp.full_attention_interval, hp.linear.n_v_heads), (4, 2));
    let hp = read("qwen35", &base, &[], H::read).unwrap();
    assert_eq!(
        (
            hp.n_expert,
            hp.n_expert_used,
            hp.n_ff_exp,
            hp.n_ff_shexp,
            hp.n_ff
        ),
        (0, 0, 0, 0, 12)
    );
    // a draft block leaves the trunk when its tensors are in the file
    let draft = with(&base, &[("nextn_predict_layers", Some(u(1)))]);
    let head = "blk.3.nextn.eh_proj.weight";
    assert_eq!(read("qwen35", &draft, &[head], H::read).unwrap().n_layer, 3);
    assert_eq!(read("qwen35", &draft, &[], H::read).unwrap().n_layer, 4);
}

fn qwen4() -> Meta<'static> {
    with(
        &delta_net(&routed()),
        &[
            ("hyper_connection.count", Some(u(2))),
            ("hyper_connection.low_rank", Some(u(2))),
            ("attention.indexer.top_k", Some(u(3))),
        ],
    )
}

#[test]
fn qwen4exp_takes_its_layer_kinds_from_the_file_or_the_interval() {
    use crate::model4::Hp4 as H;
    let kinds = |v: Option<Value>| {
        let keys = with(&qwen4(), &[("attention.recurrent_layers", v)]);
        read("qwen4exp", &keys, &[], H::read).unwrap().recurrent
    };
    assert_eq!(kinds(None), [true, true, true, false]);
    let flags = [false, true, false, true];
    assert_eq!(
        kinds(Some(Value::Array(flags.map(Value::Bool).to_vec()))),
        flags
    );
    assert_eq!(kinds(Some(us(&[0, 1, 0, 1]))), flags);
    // one entry short: not a description of these layers
    assert_eq!(kinds(Some(us(&[0, 1, 0]))), [true, true, true, false]);
    let every_other = with(&qwen4(), &[("full_attention_interval", Some(u(2)))]);
    let hp = read("qwen4exp", &every_other, &[], H::read).unwrap();
    assert_eq!(hp.recurrent, [true, false, true, false]);
}

#[test]
fn qwen4exp_never_counts_its_draft_blocks_as_layers() {
    use crate::model4::Hp4 as H;
    let indexer = [
        ("nextn_predict_layers", Some(u(1))),
        ("attention.compress_ratios", Some(us(&[0, 0, 2, 9]))),
        ("attention.indexer.head_count", Some(u(2))),
        ("attention.indexer.key_length", Some(u(4))),
    ];
    // no tensor of the block is needed for that, and its compress ratio goes with it
    let hp = read("qwen4exp", &with(&qwen4(), &indexer), &[], H::read).unwrap();
    assert_eq!(
        (hp.n_layer, hp.ratios, hp.index),
        (3, vec![0, 0, 2], Some((2, 4, 3)))
    );
    // without the indexer's widths there is no index, and nothing may ask for one
    assert_eq!(
        read("qwen4exp", &qwen4(), &[], H::read).unwrap().index,
        None
    );
    let e = read("qwen4exp", &with(&qwen4(), &indexer[..2]), &[], H::read).unwrap_err();
    assert!(e.contains("head_count/key_length are missing"), "{e}");
    let all = with(&qwen4(), &[("nextn_predict_layers", Some(u(4)))]);
    let e = read("qwen4exp", &all, &[], H::read).unwrap_err();
    assert!(e.contains("leaves no main layer of the 4 blocks"), "{e}");
}

#[test]
fn qwen4exp_reads_embeddings_per_layer_only_on_a_linear_layer() {
    use crate::model4::Hp4 as H;
    let ple = |layers: &[u32]| {
        let keys = with(&qwen4(), &[("ple.layers", Some(us(layers)))]);
        read("qwen4exp", &keys, &[], H::read).unwrap_err()
    };
    // layer 3 is an attention layer, layer 4 does not exist
    for layer in [3, 4] {
        assert!(ple(&[layer]).contains("must name a linear-attention layer"));
    }
    assert!(ple(&[0, 1]).contains("more than one PLE layer"));
    assert_eq!(
        ple(&[0]),
        "missing or invalid GGUF key qwen4exp.ple.ngram_size"
    );
}

#[test]
fn nemochonk_describes_each_block_it_runs() {
    use crate::nemochonk::NemoChonkHparams as H;
    let base = with(
        &routed(),
        &[
            ("block_count", Some(u(3))),
            ("nextn_predict_layers", Some(u(1))),
            ("attention.head_count_kv", Some(us(&[0, 1, 1]))),
            ("feed_forward_length", Some(us(&[12, 0, 0]))),
            ("expert_feed_forward_length", Some(us(&[0, 6, 6]))),
            ("attention.key_length", Some(u(4))),
            ("attention.value_length", Some(u(4))),
            ("attention.layer_norm_epsilon", Some(f(1e-5))),
            ("attention.indexer.head_count", Some(u(2))),
            ("attention.indexer.key_length", Some(u(4))),
            ("attention.indexer.top_k", Some(u(3))),
            ("ssm.group_count", Some(u(2))),
            ("ssm.time_step_rank", Some(u(2))),
            ("ssm.inner_size", Some(u(6))),
            ("ssm.state_size", Some(u(4))),
            ("ssm.conv_kernel", Some(u(4))),
            ("hyper_connection.count", Some(u(2))),
            ("moe_latent_size", Some(u(4))),
            ("router_bias_space", Some(Value::Str("logit".into()))),
            ("expert_gating_func", Some(u(2))),
            ("expert_weights_norm", Some(Value::Bool(true))),
            ("expert_weights_scale", Some(f(1.0))),
        ],
    );
    let (hp, widths) = read("nemochonk", &base, &[], H::read).unwrap();
    // the draft block at the end is not run
    assert_eq!(
        (widths.n_kv, widths.n_ff, widths.n_ff_exp),
        (vec![0, 1], vec![12, 0], vec![0, 6])
    );
    assert_eq!(
        (hp.n_layer, hp.gdp_dv, hp.bias_on_logits, hp.decay_min),
        (2, 3, true, 0.0)
    );
    for (key, v, says) in [
        (
            "nextn_predict_layers",
            u(2),
            "at most one, behind at least one other",
        ),
        (
            "ssm.inner_size",
            u(7),
            "ssm.inner_size is not a multiple of ssm.group_count",
        ),
        ("ssm.time_step_rank", u(1), "differs from ssm.group_count"),
        (
            "attention.value_length",
            u(2),
            "the value width differs from the key width",
        ),
        (
            "attention.head_count_kv",
            us(&[0, 2, 1]),
            "one key/value head",
        ),
        (
            "router_bias_space",
            Value::Str("x".into()),
            "router_bias_space \"x\"",
        ),
        ("expert_gating_func", u(1), "only sigmoid expert gating"),
        ("expert_shared_count", u(2), "exactly one shared expert"),
        // sizes whose products do not fit: a named error, not a panic or a wrapped width (ADR 0040)
        ("ssm.state_size", Value::U64(1 << 62), "overflows"),
        ("ssm.state_size", Value::U64(1 << 61), "overflows"),
        ("ssm.conv_kernel", Value::U64(1 << 60), "overflows"),
        ("hyper_connection.count", Value::U64(1 << 33), "overflows"),
        ("attention.head_count", Value::U64(1 << 62), "overflows"),
        (
            "attention.indexer.head_count",
            Value::U64(1 << 62),
            "overflows",
        ),
    ] {
        let e = read("nemochonk", &with(&base, &[(key, Some(v))]), &[], H::read).unwrap_err();
        assert!(e.contains(says), "{key}: {e}");
    }
}

#[test]
fn gemma4_gives_the_window_layers_the_other_layers_sizes() {
    use crate::gemma4::Gemma4Hparams as H;
    let flags = Value::Array(vec![Value::Bool(true), Value::Bool(false)]);
    let base = with(
        &attention(),
        &[
            ("attention.head_count_kv", Some(us(&[1, 2]))),
            ("attention.sliding_window_pattern", Some(flags)),
            ("attention.sliding_window", Some(u(16))),
            ("attention.key_length", Some(u(4))),
            ("attention.value_length", Some(u(4))),
            ("rope.freq_base", Some(f(1e6))),
            ("feed_forward_length", Some(us(&[12, 12]))),
        ],
    );
    let (hp, n_kv, swa) = read("gemma4", &base, &[], H::read).unwrap();
    assert_eq!((n_kv, swa), (vec![1, 2], vec![true, false]));
    assert_eq!(
        (hp.head_dim_swa, hp.n_rot, hp.n_rot_swa, hp.n_ff),
        (4, 4, 4, 12)
    );
    assert_eq!(hp.rope_base_swa, 1e6);
    let own = [
        ("attention.key_length_swa", Some(u(6))),
        ("rope.freq_base_swa", Some(f(1e4))),
    ];
    let (hp, ..) = read("gemma4", &with(&base, &own), &[], H::read).unwrap();
    assert_eq!((hp.head_dim_swa, hp.n_rot, hp.n_rot_swa), (6, 4, 6));
    assert_eq!((hp.rope_base, hp.rope_base_swa), (1e6, 1e4));
    for (key, v, says) in [
        ("feed_forward_length", us(&[12, 24]), "double-wide MLPs"),
        ("block_count", u(0), "block_count is zero"),
        ("attention.shared_kv_layers", u(1), "shared KV layers"),
        (
            "embedding_length_per_layer_input",
            u(8),
            "per-layer embeddings",
        ),
        (
            "attention.value_length_swa",
            u(2),
            "attention.value_length equal to key_length",
        ),
    ] {
        let e = read("gemma4", &with(&base, &[(key, Some(v))]), &[], H::read).unwrap_err();
        assert!(e.contains(says), "{key}: {e}");
    }
}

/// The keys `deepseek4` and `deepseek41` share.
fn compressed() -> Meta<'static> {
    with(
        &routed(),
        &[
            ("attention.key_length", Some(u(8))),
            ("rope.dimension_count", Some(u(4))),
            ("rope.freq_base", Some(f(1e4))),
            ("attention.compress_rope_freq_base", Some(f(1e4))),
            ("attention.q_lora_rank", Some(u(4))),
            ("attention.output_group_count", Some(u(2))),
            ("attention.output_lora_rank", Some(u(4))),
            ("attention.sliding_window", Some(u(16))),
            ("attention.indexer.head_count", Some(u(2))),
            ("attention.indexer.key_length", Some(u(4))),
            ("attention.indexer.top_k", Some(u(3))),
            ("expert_feed_forward_length", Some(u(6))),
            ("expert_shared_count", Some(u(1))),
            ("expert_gating_func", Some(u(4))),
            ("expert_weights_norm", Some(Value::Bool(true))),
            ("expert_weights_scale", Some(f(1.0))),
            ("hyper_connection.count", Some(u(4))),
            ("hyper_connection.sinkhorn_iterations", Some(u(2))),
            ("hyper_connection.epsilon", Some(f(1e-6))),
            ("swiglu_clamp_exp", Some(f(3.0))),
        ],
    )
}

#[test]
fn deepseek4_cuts_its_per_layer_arrays_to_the_trunk() {
    use crate::deepseek4::Deepseek4Hparams as H;
    let base = with(
        &compressed(),
        &[
            ("block_count", Some(u(3))),
            ("nextn_predict_layers", Some(u(1))),
            ("hash_layer_count", Some(u(1))),
            ("attention.compress_ratios", Some(us(&[0, 4, 128]))),
            (
                "swiglu_clamp_exp",
                Some(Value::Array(vec![f(1.0), f(2.0), f(3.0)])),
            ),
        ],
    );
    let hp = read("deepseek4", &base, &["blk.2.nextn.eh_proj.weight"], H::read).unwrap();
    assert_eq!((hp.n_layer, hp.ratios), (2, vec![0, 4]));
    // the shared expert is clamped as the routed ones unless the file says otherwise
    assert_eq!(
        (hp.swiglu_clamp_exp, hp.swiglu_clamp_shexp),
        (vec![1.0, 2.0], vec![1.0, 2.0])
    );
    let own = with(&base, &[("swiglu_clamp_shexp", Some(f(9.0)))]);
    let hp = read("deepseek4", &own, &[], H::read).unwrap();
    assert_eq!((hp.n_layer, hp.swiglu_clamp_shexp), (3, vec![9.0; 3]));
    // the arrays describe every block, the draft's too
    let short = with(&base, &[("attention.compress_ratios", Some(us(&[0, 4])))]);
    let e = read(
        "deepseek4",
        &short,
        &["blk.2.nextn.eh_proj.weight"],
        H::read,
    )
    .unwrap_err();
    assert!(e.contains("shorter than block_count"), "{e}");
}

#[test]
fn deepseek41_checks_the_n_gram_memory_against_itself() {
    use crate::deepseek41::Deepseek41Hparams as H;
    let base = with(
        &compressed(),
        &[
            ("attention.compress_ratios", Some(us(&[1, 1]))),
            ("attention.kv_source_layers", Some(us(&[0]))),
            ("attention.indexer.source_layers", Some(us(&[0]))),
        ],
    );
    let hp = read("deepseek41", &base, &[], H::read).unwrap();
    assert!(hp.engram.is_none() && hp.cand.is_none());
    assert_eq!((hp.kv_src, hp.topk_src), (vec![0, 0], vec![0, 0]));

    let map = Value::Array([-1, 7].map(Value::I32).to_vec());
    let memory = with(
        &base,
        &[
            ("ple.layers", Some(us(&[1]))),
            ("ple.ngram_size", Some(u(3))),
            ("ple.heads_per_ngram", Some(u(1))),
            ("embedding_length_per_layer_input", Some(u(4))),
            ("ple.layer_multipliers", Some(us(&[3, 5, 7]))),
            ("ple.head_offsets", Some(us(&[0, 11]))),
            ("ple.head_vocab_sizes", Some(us(&[11, 13]))),
            ("engram.pad_token_id", Some(u(1))),
            ("engram.token_map", Some(map)),
        ],
    );
    let g = read("deepseek41", &memory, &[], H::read)
        .unwrap()
        .engram
        .unwrap();
    assert_eq!(
        (g.cols(), g.pad, g.layers, g.token_map),
        (2, 7, vec![1], vec![-1, 7])
    );
    for (key, v, says) in [
        (
            "ple.layer_multipliers",
            us(&[3, 5]),
            "engram metadata is inconsistent",
        ),
        (
            "ple.head_offsets",
            us(&[0]),
            "engram metadata is inconsistent",
        ),
        ("ple.ngram_size", u(1), "engram metadata is inconsistent"),
        (
            "engram.pad_token_id",
            u(2),
            "engram metadata is inconsistent",
        ),
        ("ple.layers", us(&[2]), "out of range or out of order"),
        (
            "ple.head_vocab_sizes",
            us(&[11, 1]),
            "bucket range is out of range",
        ),
    ] {
        let e = read(
            "deepseek41",
            &with(&memory, &[(key, Some(v))]),
            &[],
            H::read,
        )
        .unwrap_err();
        assert!(e.contains(says), "{key}: {e}");
    }
}
