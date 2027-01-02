//! One contract for every Vulkan engine, driven through [`VkEngine`] on tiny synthetic models (ADR 0062): refusals,
//! KV placement, capabilities, the three ways to feed tokens, and slots, against the CPU model where it has the shared
//! sequence trait. Per-architecture paths (quantised kinds, long prompts, mixer and layer parity) stay with their
//! engines.

use strata_engine::attention::KvFormat;
use strata_engine::bailingmoe3::BailingMoe3;
use strata_engine::deepseek2::Deepseek2;
use strata_engine::deepseek4::Deepseek4;
use strata_engine::deepseek41::Deepseek41;
use strata_engine::gemma4::Gemma4;
use strata_engine::gptoss::GptOss;
use strata_engine::granitehybrid::GraniteHybrid;
use strata_engine::lfm2::Lfm2Moe;
use strata_engine::mixtral::Mixtral;
use strata_engine::model::Qwen35Moe;
use strata_engine::model4::Qwen4Exp;
use strata_engine::nemotron_h::NemotronH;
use strata_engine::qwen2moe::Qwen2Moe;
use strata_engine::qwen3moe::Qwen3Moe;
use strata_engine::seq_lm::SeqLm;
use strata_engine::slotfile::Slot;
use strata_gguf::{GgufSet, Value};
use strata_testkit as testkit;
use strata_testkit::device::qwen4::Kinds4;
use strata_testkit::device::qwen35::{Cfg35, write};
use strata_testkit::moe_trio::argmax;
use strata_testkit::parity::worst_per_value as worst;
use strata_vulkan::{
    BailingVk, Deepseek2Vk, Deepseek4Vk, Deepseek41Vk, Gemma4Vk, GptOssVk, GraniteVk, Lfm2Vk,
    MixtralVk, NemotronVk, Qwen2Vk, Qwen3Vk, Qwen4Vk, Qwen35Vk, VkBonsai, VkEngine, VkError,
};

const SEED: u64 = 11;
const PROMPT: [u32; 3] = [7, 19, 3];
const NEXT: u32 = 42;
/// The S19-R056 bound for f32 weights.
const TOL: f64 = 1e-3;

#[derive(Clone, Copy, PartialEq)]
enum Kv {
    Device,
    Host,
    /// Bonsai reports a host figure of zero beside the device one.
    DeviceAndHost,
}

#[derive(Clone, Copy, Default)]
struct Caps {
    expert_tier: bool,
    host_tier: bool,
    rollback: bool,
    draft_head: bool,
    residual: bool,
    device_top: bool,
}

type Open = for<'a> fn(&'a GgufSet, usize) -> Result<Box<dyn VkEngine + 'a>, VkError>;
type Cpu = for<'a> fn(&'a GgufSet) -> Box<dyn SeqLm + 'a>;

macro_rules! open {
    ($ty:ident :: $new:ident) => {
        |set, ctx| Ok(Box::new($ty::$new(set, ctx)?))
    };
}

macro_rules! cpu {
    ($ty:ident) => {
        Some(|set| Box::new($ty::load(set).unwrap()) as Box<dyn SeqLm + '_>)
    };
}

struct Case {
    bytes: Vec<u8>,
    open: Open,
    cpu: Option<Cpu>,
    kv: Kv,
    caps: Caps,
    /// Whether the model has recurrent state, counted apart from the KV cells.
    recurrent: bool,
    /// Whether the fixture gives logits worth comparing.
    logits: bool,
}

fn layered(bytes: Vec<u8>, open: Open, cpu: Option<Cpu>, kv: Kv) -> Case {
    Case {
        bytes,
        open,
        cpu,
        kv,
        caps: Caps::default(),
        logits: true,
        recurrent: false,
    }
}

fn close(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(argmax(got), argmax(want), "{what}: greedy token");
    let err = worst(got, want);
    assert!(err < TOL, "{what}: {err:e}");
}

fn message(r: Result<impl std::fmt::Debug, VkError>) -> String {
    r.unwrap_err().to_string()
}

fn refusals(case: &Case, set: &GgufSet) {
    let mut e = (case.open)(set, 2).unwrap();
    assert!(message(e.prefill(&[])).contains("no tokens"));
    assert!(message(e.step(9999)).contains("vocabulary"));
    e.step(7).unwrap();
    e.step(19).unwrap();
    // the server reads both wordings as a full context
    for full in [message(e.step(3)), message(e.prefill(&[3]))] {
        assert!(full.contains("context") || full.contains("cache"), "{full}");
    }
}

fn shape(case: &Case, set: &GgufSet) {
    let mut e = (case.open)(set, 16).unwrap();
    assert_eq!(e.vocab(), testkit::N_VOCAB);
    assert!(e.layer_count() > 0 && e.prefill_piece() > 0 && e.window_piece() > 0);
    e.step(PROMPT[0]).unwrap();
    let kv = e.kv_usage();
    let (device, host) = match case.kv {
        Kv::Device => (true, false),
        Kv::Host => (false, true),
        Kv::DeviceAndHost => (true, true),
    };
    assert_eq!((kv.device.is_some(), kv.host.is_some()), (device, host));
    assert!(kv.device.unwrap_or(0) + kv.host.unwrap_or(0) > 0);
    let m = e.take_metrics();
    let state = m.recurrent.device.or(m.recurrent.host);
    assert_eq!(state.is_some_and(|b| b > 0), case.recurrent, "{state:?}");
    // the state is where the KV cells are
    if case.recurrent {
        let on_device = kv.device.is_some_and(|b| b > 0);
        assert_eq!(m.recurrent.device.is_some(), on_device);
        assert_eq!(m.recurrent.host.is_some(), !on_device);
    }
    assert_eq!(m.kv, kv);
    assert_eq!(m.layers_on_device, Some(e.layer_count() as u64));
    assert!(m.expert.is_none() || case.caps.expert_tier);
    assert!(
        m.expert.is_none_or(|s| s.hits + s.misses > 0),
        "no fake zeros"
    );
    assert!(m.cpu_pool.is_none(), "the CPU pool is off unless asked for");
    let c = case.caps;
    assert_eq!(e.expert_tier().is_some(), c.expert_tier);
    assert_eq!(e.expert_tier_mut().is_some(), c.expert_tier);
    assert_eq!(e.rollback_point().is_some(), c.rollback);
    assert_eq!(e.rollback_point_mut().is_some(), c.rollback);
    assert_eq!(e.draft_head().is_some(), c.draft_head);
    assert_eq!(e.draft_head_mut().is_some(), c.draft_head);
    assert_eq!(e.host_tier().is_some(), c.host_tier);
    assert_eq!(e.host_tier_mut().is_some(), c.host_tier);
    assert_eq!(e.residual_stream().is_some(), c.residual);
    assert_eq!(e.residual_stream_mut().is_some(), c.residual);
    assert_eq!(e.device_top().is_some(), c.device_top);
    assert_eq!(e.device_top_mut().is_some(), c.device_top);
}

/// Step, window and prefill give the same rows, step matches the CPU, and a reset starts over.
fn feeding(case: &Case, set: &GgufSet) {
    let mut e = (case.open)(set, 16).unwrap();
    let rows: Vec<Vec<f32>> = PROMPT.iter().map(|&t| e.step(t).unwrap()).collect();
    let next = e.step(NEXT).unwrap();
    if let Some(cpu) = case.cpu {
        let cpu = cpu(set);
        let mut st = cpu.new_state_with(KvFormat::F32);
        for (&t, got) in PROMPT.iter().zip(&rows) {
            close(got, &cpu.forward_batch(&mut st, &[t]).unwrap(), "step");
        }
    }
    e.reset().unwrap();
    assert_eq!(e.step(PROMPT[0]).unwrap(), rows[0], "after a reset");

    e.reset().unwrap();
    let block = e.window(&PROMPT).unwrap();
    assert_eq!(block.len(), PROMPT.len() * e.vocab());
    for (got, want) in block.chunks(e.vocab()).zip(&rows) {
        close(got, want, "window");
    }

    e.reset().unwrap();
    e.prefill(&PROMPT).unwrap();
    assert_eq!(e.finish_prefill().unwrap(), 0, "no profile to restore");
    close(&e.step(NEXT).unwrap(), &next, "step after prefill");
}

/// `qwen4exp` has no `SeqLm`, so its recurrent count is checked against the CPU slot decode here: delta-net state and
/// PLE history.
#[test]
fn qwen4exp_recurrent_state_is_what_the_cpu_holds() {
    let set = GgufSet::from_bytes(testkit::tiny_qwen4_ple_bytes(SEED)).unwrap();
    let model = Qwen4Exp::load(&set).unwrap();
    let mut e: Box<dyn VkEngine + '_> = Box::new(Qwen4Vk::open(&set, 16).unwrap());
    let mut logits = Vec::new();
    for &t in &PROMPT {
        logits = e.step(t).unwrap();
    }
    let bytes = e.slot_bytes(&PROMPT, &logits).unwrap();
    let st = Slot::decode(&bytes, &set.model_id().to_string())
        .unwrap()
        .into_qwen4(&model)
        .unwrap();
    assert!(!st.ple_hist.is_empty(), "the fixture has a PLE history");
    assert_eq!(
        e.take_metrics().recurrent.device,
        Some(st.recurrent_bytes() as u64)
    );
}

/// A slot restores on a second engine and, where the CPU model has the sequence trait, moves both ways.
fn slots(case: &Case, set: &GgufSet) {
    let id = set.model_id().to_string();
    let mut e = (case.open)(set, 16).unwrap();
    let mut logits = Vec::new();
    for &t in &PROMPT {
        logits = e.step(t).unwrap();
    }
    let bytes = e.slot_bytes(&PROMPT, &logits).unwrap();
    // the size estimate (what the server's memory budget for snapshots uses) does not overstate the state
    if case.recurrent {
        let estimate = e.slot_estimate();
        assert!(
            estimate <= bytes.len() + 1024,
            "estimate {estimate}, slot {}",
            bytes.len()
        );
    }
    assert_eq!(e.slot_snapshot(&PROMPT, &logits).unwrap()(), bytes);
    let next = e.step(NEXT).unwrap();

    let mut other = (case.open)(set, 16).unwrap();
    let (ids, restored) = other.load_slot(&bytes).unwrap();
    assert_eq!((ids, &restored), (PROMPT.to_vec(), &logits));
    assert_eq!(other.slot_bytes(&PROMPT, &logits).unwrap(), bytes);
    assert_eq!(other.step(NEXT).unwrap(), next, "step after a restore");

    let Some(cpu) = case.cpu else {
        return;
    };
    let cpu = cpu(set);
    let mut st = cpu.slot_decode(Slot::decode(&bytes, &id).unwrap()).unwrap();
    // the device and the CPU count the same recurrent state
    let device = other.take_metrics().recurrent;
    assert_eq!(
        st.recurrent_bytes() as u64,
        device.device.or(device.host).unwrap_or(0)
    );
    close(
        &cpu.forward_batch(&mut st, &[NEXT]).unwrap(),
        &next,
        "the device slot on the CPU",
    );

    let mut st = cpu.new_state_with(KvFormat::F32);
    let last = cpu.forward_batch(&mut st, &PROMPT).unwrap();
    let cpu_slot = cpu.slot_encode(&id, &PROMPT, &st, &last);
    let mut third = (case.open)(set, 16).unwrap();
    third.load_slot(&cpu_slot).unwrap();
    close(
        &third.step(NEXT).unwrap(),
        &cpu.forward_batch(&mut st, &[NEXT]).unwrap(),
        "the CPU slot on the device",
    );
}

/// The candidates taken on the card are the head of the row [`VkEngine::step`] returns, the row can still be read, and
/// the next token is unaffected.
// covers S05-R014
fn device_top(case: &Case, set: &GgufSet) {
    const K: usize = 5;
    let mut e = (case.open)(set, 16).unwrap();
    let rows: Vec<Vec<f32>> = PROMPT.iter().map(|&t| e.step(t).unwrap()).collect();
    let next = e.step(NEXT).unwrap();
    e.reset().unwrap();
    for (&token, row) in PROMPT.iter().zip(&rows) {
        let top = e.device_top_mut().unwrap().step_top(token, K).unwrap();
        let mut want: Vec<(f32, u32)> = row.iter().copied().zip(0..).collect();
        want.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        want.truncate(K);
        assert_eq!(top.candidates, want, "token {token}");
        assert!(top.first_bad.is_none());
        assert_eq!(&e.device_top().unwrap().last_row().unwrap(), row);
    }
    assert_eq!(e.step(NEXT).unwrap(), next, "a whole row after candidates");
}

fn contract(case: Case) {
    let set = GgufSet::from_bytes(case.bytes.clone()).unwrap();
    refusals(&case, &set);
    shape(&case, &set);
    if case.logits {
        feeding(&case, &set);
        slots(&case, &set);
        if case.caps.device_top && case.cpu.is_some() {
            device_top(&case, &set);
        }
    }
}

/// The chunked and folded `qwen35` kernels need the file shape of the real models, not the smallest one.
fn qwen35_config() -> Cfg35 {
    let kinds = Kinds4 {
        mix: strata_gguf::GgmlType::F32,
        exp_gu: strata_gguf::GgmlType::F32,
        exp_down: strata_gguf::GgmlType::F32,
        sh_gu: strata_gguf::GgmlType::F32,
        sh_down: strata_gguf::GgmlType::F32,
    };
    let mut c = Cfg35::base(0x51a7_0035, kinds, strata_gguf::GgmlType::Bf16);
    c.state = 128;
    c.groups = 2;
    c.nv = 2;
    c
}

/// A dense `qwen35` file declared as Hadamard-folded, which is what the Bonsai engine takes. The weights are not
/// refolded: the CPU and the device apply the same transform to them, which is all a parity check needs.
fn folded_bytes() -> Vec<u8> {
    folded_with_block(32)
}

fn folded_with_block(block: u32) -> Vec<u8> {
    write(&folded_config(block))
}

fn folded_config(block: u32) -> Cfg35 {
    let text = |s: &str| Value::Str(s.into());
    let mut c = qwen35_config();
    c.dense = true;
    let two_bit = strata_gguf::GgmlType::Q2_0;
    c.kinds = Kinds4 {
        mix: two_bit,
        exp_gu: two_bit,
        exp_down: two_bit,
        sh_gu: two_bit,
        sh_down: two_bit,
    };
    c.output = two_bit;
    let mut weights = vec![text("output.weight")];
    for il in 0..c.n_layer {
        for k in [
            "attn_qkv",
            "attn_gate",
            "ssm_out",
            "attn_q",
            "attn_k",
            "attn_v",
            "attn_output",
            "ffn_gate",
            "ffn_up",
            "ffn_down",
        ] {
            weights.push(text(&format!("blk.{il}.{k}.weight")));
        }
    }
    c.extra_meta = [
        ("version", Value::U32(1)),
        ("block_size", Value::U32(block)),
        ("transform", text("normalized-sylvester-walsh-hadamard")),
        ("axis", text("input-last-dimension")),
        ("sign_mode", text("identity")),
        ("weight_names", Value::Array(weights)),
    ]
    .into_iter()
    .map(|(k, v)| (format!("prism.hadamard.{k}"), v))
    .collect();
    c
}

type OpenPooled = for<'a> fn(&'a GgufSet, usize, u64) -> Result<Box<dyn VkEngine + 'a>, VkError>;

/// Longer than one expert each and more rows than one token, so a small pool needs several batches.
const LONG: [u32; 12] = [7, 19, 3, 42, 11, 5, 23, 31, 2, 17, 13, 29];

/// A prompt chunk and two decoded tokens from an empty sequence.
fn rows(e: &mut dyn VkEngine) -> Vec<Vec<f32>> {
    e.reset().unwrap();
    let block = e.window(&LONG).unwrap();
    e.reset().unwrap();
    e.prefill(&LONG).unwrap();
    vec![block, e.step(NEXT).unwrap(), e.step(7).unwrap()]
}

/// The pool's size changes where the experts are, never the bits (S19-R173).
// covers S19-R172, S19-R173
///
/// `two_paths`: the engine routes in the shader while every expert is resident and on the host otherwise. The two
/// kernels differ in the last bits, so rows of different paths are compared within a tolerance.
fn pooled(bytes: Vec<u8>, open: OpenPooled, two_paths: bool) {
    let same = |got: &[Vec<f32>], want: &[Vec<f32>], what: &str| {
        if !two_paths {
            assert_eq!(got, want, "{what}");
            return;
        }
        assert_eq!(got.len(), want.len(), "{what}");
        for (g, w) in got.iter().zip(want) {
            let err = worst(g, w);
            assert!(err < 2e-5, "{what}: {err:e}");
        }
    };
    let set = GgufSet::from_bytes(bytes).unwrap();
    let mut full = open(&set, 32, u64::MAX).unwrap();
    let want = rows(full.as_mut());
    let tier = full.expert_tier().unwrap();
    let total = tier.expert_total_bytes();
    let all = tier.expert_resident_slots();
    assert_eq!(all, tier.expert_slots(), "everything fits");
    assert_eq!(tier.expert_cache_capacity_bytes(), total);
    tier.take_expert_stats();

    let mut one = open(&set, 32, 0).unwrap();
    // at most the one slot per layer a stacked layout cannot go below
    let layers = one.layer_count();
    assert!(one.expert_tier().unwrap().expert_resident_slots() <= layers);
    let single = rows(one.as_mut());
    same(&single, &want, "one expert at a time");
    let tier = one.expert_tier().unwrap();
    assert!((1..=layers).contains(&tier.expert_resident_slots()));
    assert!(tier.take_expert_stats().misses > 1);
    assert!(tier.take_route_counts().iter().any(|&c| c > 0));
    // the host path at another size: the same kernels, so the same bits
    let mut few = open(&set, 32, total / 3).unwrap();
    assert_eq!(rows(few.as_mut()), single, "a third of the experts");

    let tier = full.expert_tier_mut().unwrap();
    let (freed, added) = tier.resize_expert_cache_bytes(total / 3).unwrap();
    assert!(freed > 0 && added == 0);
    assert!(tier.expert_resident_slots() < all);
    same(&rows(full.as_mut()), &want, "after a shrink");
    let tier = full.expert_tier_mut().unwrap();
    let (freed, added) = tier.resize_expert_cache_bytes(total).unwrap();
    assert!(freed == 0 && added > 0);
    tier.preload_hottest(&[], usize::MAX).unwrap();
    assert_eq!(tier.expert_resident_slots(), all);
    same(&rows(full.as_mut()), &want, "after a grow");

    // the governor resizes between the turns of one sequence: no reset in between
    let turns = |e: &mut dyn VkEngine, resize: bool| -> Vec<Vec<f32>> {
        e.reset().unwrap();
        e.prefill(&LONG[..4]).unwrap();
        let mut out = vec![e.step(NEXT).unwrap()];
        if resize {
            let tier = e.expert_tier_mut().unwrap();
            tier.resize_expert_cache_bytes(0).unwrap();
        }
        out.push(e.step(7).unwrap());
        e.prefill(&LONG[4..]).unwrap();
        out.push(e.step(19).unwrap());
        if resize {
            let tier = e.expert_tier_mut().unwrap();
            tier.resize_expert_cache_bytes(total).unwrap();
            tier.preload_hottest(&[], usize::MAX).unwrap();
        }
        out.push(e.step(3).unwrap());
        e.prefill(&LONG[..3]).unwrap();
        out.push(e.step(42).unwrap());
        out
    };
    let steady = turns(full.as_mut(), false);
    same(&turns(full.as_mut(), true), &steady, "resized mid-sequence");

    // covers S19-R179: a shrink takes whole slabs, so even a byte can cost many experts, but never all of several slabs.
    // Here the one-expert slab of the grow from nothing and the slab of all the others are the two.
    tier_shrinks_by_a_slab(full.as_mut(), total, all);
    same(&rows(full.as_mut()), &want, "after a one-slot shrink");

    let tier = full.expert_tier_mut().unwrap();
    tier.resize_expert_cache_bytes(total / 2).unwrap();
    let hot: Vec<u64> = (0..all as u64).collect();
    tier.adapt_from_counts(&hot, 4).unwrap();
    same(&rows(full.as_mut()), &want, "after an adaptive pass");
}

fn tier_shrinks_by_a_slab(e: &mut dyn VkEngine, total: u64, all: usize) {
    let tier = e.expert_tier_mut().unwrap();
    tier.resize_expert_cache_bytes(total).unwrap();
    tier.preload_hottest(&[], usize::MAX).unwrap();
    let (freed, _) = tier.resize_expert_cache_bytes(total - 1).unwrap();
    assert!(freed > 0, "a slab goes back to the card");
    assert!((1..all).contains(&tier.expert_resident_slots()));
}

macro_rules! pooled_tests {
    ($($name:ident => $ty:ident, $bytes:expr $(, $two_paths:ident)?;)+) => {
        $(
            #[test]
            fn $name() {
                let two_paths = false $(|| stringify!($two_paths) == "two_paths")?;
                pooled($bytes, |set, ctx, budget| {
                    Ok(Box::new($ty::open_pooled(set, ctx, budget)?))
                }, two_paths);
            }
        )+
    };
}

pooled_tests! {
    gptoss_pool => GptOssVk, testkit::tiny_gptoss_opts(SEED, &testkit::GptOssOpts::default());
    // MXFP4 stacks: with every expert resident the shader routes, with fewer the host does
    gptoss_mxfp4_pool => GptOssVk, testkit::tiny_gptoss_opts(SEED, &testkit::GptOssOpts {
        mxfp4: true,
        ..testkit::GptOssOpts::default()
    }), two_paths;
    // quantised experts: with everything resident the shader routes, with less the host does
    deepseek2_shader_pool => Deepseek2Vk, testkit::tiny_deepseek2_opts(SEED, &testkit::Deepseek2Opts {
        wide_mla: true,
        mla_f32: true,
        ..testkit::Deepseek2Opts::default()
    }), two_paths;
    deepseek2_v3_shader_pool => Deepseek2Vk, testkit::tiny_deepseek2_opts(SEED, &testkit::Deepseek2Opts {
        wide_mla: true,
        mla_f32: true,
        v3: true,
        ..testkit::Deepseek2Opts::default()
    }), two_paths;
    deepseek32_pool => Deepseek2Vk, testkit::tiny_deepseek2_opts(SEED, &testkit::Deepseek2Opts {
        wide_mla: true,
        mla_f32: true,
        dsa: true,
        ..testkit::Deepseek2Opts::default()
    }), two_paths;
    deepseek2_pool => Deepseek2Vk, testkit::tiny_deepseek2_opts(SEED, &testkit::Deepseek2Opts::default());
    bailingmoe3_pool => BailingVk, testkit::tiny_bailingmoe3_with(SEED, &[]);
    gemma4_pool => Gemma4Vk, testkit::tiny_gemma4_with(SEED, &[]);
    granitehybrid_pool => GraniteVk, testkit::tiny_granitehybrid_with(SEED, &[]);
    lfm2moe_pool => Lfm2Vk, testkit::tiny_lfm2moe_with(SEED, &[]);
    nemotron_h_pool => NemotronVk, testkit::tiny_nemotron_h_with(SEED, &[]);
    qwen35moe_pool => Qwen35Vk, write(&qwen35_config());
    mixtral_pool => MixtralVk, testkit::tiny_mixtral_opts(
        SEED,
        &testkit::MixtralOpts { quantised: false, ..Default::default() },
    );
    qwen2moe_pool => Qwen2Vk, testkit::tiny_qwen2moe_opts(
        SEED,
        &testkit::Qwen2Opts { quantised: false, ..Default::default() },
    );
    qwen3moe_pool => Qwen3Vk, testkit::tiny_qwen3moe_opts(
        SEED,
        &testkit::Qwen3Opts { quantised: false, ..Default::default() },
    );
}

macro_rules! contract_tests {
    ($($name:ident => $case:expr;)+) => {
        $(
            #[test]
            fn $name() {
                contract($case);
            }
        )+
    };
}

contract_tests! {
    bonsai => Case {
        caps: Caps { rollback: true, draft_head: true, ..Caps::default() },
        recurrent: true,
        ..layered(
            folded_bytes(),
            open!(VkBonsai::load),
            cpu!(Qwen35Moe),
            Kv::DeviceAndHost,
        )
    };
    qwen4exp => Case {
        recurrent: true,
        caps: Caps {
            expert_tier: true,
            host_tier: true,
            rollback: true,
            residual: true,
            device_top: true,
            draft_head: false,
        },
        ..layered(testkit::tiny_qwen4_bytes(SEED), open!(Qwen4Vk::open), None, Kv::Device)
    };
    qwen35moe => Case { recurrent: true, caps: Caps { expert_tier: true, device_top: true, ..Caps::default() }, ..layered(
        write(&qwen35_config()),
        open!(Qwen35Vk::open),
        cpu!(Qwen35Moe),
        Kv::Device,
    ) };
    qwen3moe => Case { caps: Caps { expert_tier: true, device_top: true, ..Caps::default() }, ..layered(
        testkit::tiny_qwen3moe_opts(SEED, &testkit::Qwen3Opts { quantised: false, ..Default::default() }),
        open!(Qwen3Vk::open),
        cpu!(Qwen3Moe),
        Kv::Device,
    ) };
    qwen2moe => Case { caps: Caps { expert_tier: true, device_top: true, ..Caps::default() }, ..layered(
        testkit::tiny_qwen2moe_opts(SEED, &testkit::Qwen2Opts { quantised: false, ..Default::default() }),
        open!(Qwen2Vk::open),
        cpu!(Qwen2Moe),
        Kv::Device,
    ) };
    mixtral => Case { caps: Caps { expert_tier: true, device_top: true, ..Caps::default() }, ..layered(
        testkit::tiny_mixtral_opts(SEED, &testkit::MixtralOpts { quantised: false, ..Default::default() }),
        open!(MixtralVk::open),
        cpu!(Mixtral),
        Kv::Device,
    ) };
    gptoss => Case { caps: Caps { expert_tier: true, device_top: true, ..Caps::default() }, ..layered(
        testkit::tiny_gptoss_opts(SEED, &testkit::GptOssOpts::default()),
        open!(GptOssVk::open),
        cpu!(GptOss),
        Kv::Device,
    ) };
    deepseek2 => Case { caps: Caps { expert_tier: true, ..Caps::default() }, ..layered(
        testkit::tiny_deepseek2_opts(SEED, &testkit::Deepseek2Opts::default()),
        open!(Deepseek2Vk::open),
        cpu!(Deepseek2),
        Kv::Host,
    ) };
    deepseek4 => layered(
        testkit::tiny_deepseek4_opts(SEED, &testkit::Deepseek4Opts::default()),
        open!(Deepseek4Vk::open),
        cpu!(Deepseek4),
        Kv::Host,
    );
    deepseek41 => layered(
        testkit::tiny_deepseek41_opts(SEED, &testkit::Deepseek41Opts::default()),
        open!(Deepseek41Vk::open),
        cpu!(Deepseek41),
        Kv::Host,
    );
    gemma4 => Case { caps: Caps { expert_tier: true, device_top: true, ..Caps::default() }, ..layered(
        testkit::tiny_gemma4_with(SEED, &[]),
        open!(Gemma4Vk::open),
        cpu!(Gemma4),
        Kv::Device,
    ) };
    nemotron_h => Case { recurrent: true, caps: Caps { expert_tier: true, device_top: true, ..Caps::default() }, ..layered(
        testkit::tiny_nemotron_h_with(SEED, &[]),
        open!(NemotronVk::open),
        cpu!(NemotronH),
        Kv::Device,
    ) };
    lfm2moe => Case { recurrent: true, caps: Caps { expert_tier: true, device_top: true, ..Caps::default() }, ..layered(
        testkit::tiny_lfm2moe_with(SEED, &[]),
        open!(Lfm2Vk::open),
        cpu!(Lfm2Moe),
        Kv::Device,
    ) };
    granitehybrid => Case { recurrent: true, caps: Caps { expert_tier: true, device_top: true, ..Caps::default() }, ..layered(
        testkit::tiny_granitehybrid_with(SEED, &[]),
        open!(GraniteVk::open),
        cpu!(GraniteHybrid),
        Kv::Device,
    ) };
    bailingmoe3 => Case { recurrent: true, caps: Caps { expert_tier: true, ..Caps::default() }, ..layered(
        testkit::tiny_bailingmoe3_with(SEED, &[]),
        open!(BailingVk::open),
        cpu!(BailingMoe3),
        Kv::Device,
    ) };
}

/// The decode kernels quantise 32-value units inside one block, so a smaller block would give all-zero logits.
// covers S17-R009
#[test]
fn a_hadamard_block_below_a_quantisation_unit_is_refused() {
    let set = GgufSet::from_bytes(folded_with_block(16)).unwrap();
    let e = message(VkBonsai::load(&set, 64).map(|_| ()));
    assert!(e.contains("block size"), "{e}");
}

// covers S20-R009
#[test]
fn a_folded_file_with_rope_scaling_is_refused() {
    let mut c = folded_config(32);
    c.extra_meta.push((
        "qwen35.rope.scaling.type".into(),
        Value::Str("linear".into()),
    ));
    c.extra_meta
        .push(("qwen35.rope.scaling.factor".into(), Value::F32(2.0)));
    let set = GgufSet::from_bytes(write(&c)).unwrap();
    let e = message(VkBonsai::load(&set, 64).map(|_| ()));
    assert!(e.contains("rope scaling"), "{e}");
}
