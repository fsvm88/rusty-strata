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
