//! The routed experts a device engine computes on the host during decode (S19-R196), against the CPU engine's MoE.

use strata_engine::cpu_expert::CpuExperts;
use strata_engine::linear::Matrix;
use strata_engine::moe::{ExpertSet, RoutedMoe, moe_forward_routed};
use strata_gguf::{GgmlType, GgufSet};
use strata_testkit::device::fixture::{Cfg, Family, write};
use strata_testkit::parity::set_of;

fn cfg(family: Family, ty: GgmlType) -> Cfg {
    let mut c = Cfg::base(family, 5);
    c.weight = ty;
    c
}

fn names(il: usize) -> [String; 3] {
    ["gate", "up", "down"].map(|n| format!("blk.{il}.ffn_{n}_exps.weight"))
}

fn open<'a>(set: &'a GgufSet, c: &Cfg) -> Result<CpuExperts<'a>, String> {
    CpuExperts::open(
        set,
        &(0..c.n_layer).map(names).collect::<Vec<_>>(),
        (c.e, c.nff),
        c.ne,
    )
}

fn row(e: usize) -> Vec<f32> {
    (0..e)
        .map(|i| ((i * 37 % 101) as f32 - 50.0) / 29.0)
        .collect()
}

/// The unweighted down output of every expert `ids`, from the CPU engine's one-token MoE on a hand-built layer.
fn reference(set: &GgufSet, c: &Cfg, il: usize, x: &[f32]) -> (Vec<usize>, Vec<f32>) {
    let stack = |name: &str, rows, cols| {
        let ty = set.tensor_info(name).unwrap().ty;
        ExpertSet::new(set.tensor_data(name).unwrap(), ty, rows, cols, c.ne).unwrap()
    };
    let [gate, up, down] = names(il);
    let router_name = format!("blk.{il}.ffn_gate_inp.weight");
    let router = Matrix::new(
        set.tensor_data(&router_name).unwrap(),
        set.tensor_info(&router_name).unwrap().ty,
        c.ne,
        c.e,
    )
    .unwrap();
    let r = RoutedMoe {
        router,
        gate: stack(&gate, c.nff, c.e),
        up: stack(&up, c.nff, c.e),
        down: stack(&down, c.e, c.nff),
    };
    let mut downs = Vec::new();
    let mut out = vec![0f32; c.e];
    let (sel, _) = moe_forward_routed(&r, x, c.k, &mut out, &mut |name, v| {
        if name == "ffn_moe_down" {
            downs.extend_from_slice(v);
        }
    });
    (sel, downs)
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

// covers S19-R196
#[test]
fn cpu_experts_give_the_cpu_engines_expert_outputs() {
    for family in [Family::Qwen3Moe, Family::Qwen2Moe, Family::Mixtral] {
        for ty in [
            GgmlType::Q8_0,
            GgmlType::Q4K,
            GgmlType::Q5K,
            GgmlType::Q6K,
            GgmlType::Iq4Xs,
        ] {
            let c = cfg(family, ty);
            let set = set_of(&write(&c));
            let cpu = open(&set, &c).unwrap_or_else(|e| panic!("{family:?} {ty:?}: {e}"));
            let x = row(c.e);
            for il in 0..c.n_layer {
                let (ids, want) = reference(&set, &c, il, &x);
                assert_eq!(
                    bits(&cpu.outputs(il, &ids, &x)),
                    bits(&want),
                    "{family:?} {ty:?} layer {il}"
                );
            }
        }
    }
}

// covers S19-R196: one missing expert, and gate and up that read the row quantised in two ways
#[test]
fn cpu_experts_give_the_same_bits_alone_and_with_mixed_types() {
    let mut c = cfg(Family::Qwen3Moe, GgmlType::Q4K);
    c.overrides = vec![("blk.0.ffn_up_exps.weight".into(), GgmlType::Q8_0)];
    let set = set_of(&write(&c));
    let cpu = open(&set, &c).unwrap();
    let x = row(c.e);
    for il in 0..c.n_layer {
        let (ids, want) = reference(&set, &c, il, &x);
        assert_eq!(bits(&cpu.outputs(il, &ids, &x)), bits(&want), "layer {il}");
        for (&id, want) in ids.iter().zip(want.chunks(c.e)) {
            assert_eq!(bits(&cpu.outputs(il, &[id], &x)), bits(want), "expert {id}");
        }
    }
    assert!(cpu.outputs(0, &[], &x).is_empty());
}

// covers S19-R196
#[test]
fn cpu_experts_read_the_per_expert_layout_as_the_stacked_one() {
    let stacked = cfg(Family::Mixtral, GgmlType::Q5K);
    let mut split = stacked.clone();
    split.per_expert = true;
    let (a, b) = (set_of(&write(&stacked)), set_of(&write(&split)));
    let x = row(stacked.e);
    let ids = [6, 0, 3];
    for il in 0..stacked.n_layer {
        assert_eq!(
            bits(&open(&a, &stacked).unwrap().outputs(il, &ids, &x)),
            bits(&open(&b, &split).unwrap().outputs(il, &ids, &x)),
        );
    }
}

// covers S19-R196
#[test]
fn cpu_experts_refuse_a_file_with_a_type_the_card_does_not_agree_on() {
    for ty in [GgmlType::F32, GgmlType::Iq4Nl] {
        let c = cfg(Family::Qwen3Moe, ty);
        let set = set_of(&write(&c));
        assert!(open(&set, &c).is_err(), "{ty:?}");
    }
    let c = Cfg::mixtral_q2k(3);
    assert!(open(&set_of(&write(&c)), &c).is_err(), "Q2_K");
    // one matrix of the last layer is enough, and the refusal names it
    let mut c = cfg(Family::Qwen3Moe, GgmlType::Q4K);
    let odd = "blk.1.ffn_up_exps.weight";
    c.overrides = vec![(odd.into(), GgmlType::F32)];
    let why = open(&set_of(&write(&c)), &c).err().unwrap();
    assert!(why.contains(odd) && why.contains("F32"), "{why}");
}
