//! S08-R010 (placement invariance of the MoE output). The routed experts of one token are split between two fake
//! "devices" in every placement drawn from exhaustive and random masks; device B computes with a tiny relative
//! perturbation. Each selected expert must be computed exactly once, and the sum must match the unpartitioned
//! `moe_forward` within 1e-4 relative. Single layer, F32 weights, CPU only.
#![allow(missing_docs)]

use strata_engine::linear::Matrix;
use strata_engine::moe::{
    ExpertSet, MoeWeights, expert_ffn_add, moe_forward, route, shared_expert_add,
};
use strata_gguf::GgmlType;

const E: usize = 32; // model width
const FF: usize = 24; // expert FFN width
const N_EXPERT: usize = 8; // experts in the layer
const N_USED: usize = 4; // routed experts per token

/// Small deterministic generator (no RNG dependency).
struct Lcg(u64);

impl Lcg {
    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as u32
    }
    /// Uniform in [-1, 1).
    fn unit(&mut self) -> f32 {
        self.next_u32() as f32 / (1u32 << 31) as f32 - 1.0
    }
    fn mask(&mut self, n: usize) -> Vec<bool> {
        (0..n).map(|_| self.next_u32() & 1 == 1).collect()
    }
}

/// The raw bytes of one layer's weights, owned so [`MoeWeights`] can borrow them.
struct Owned {
    router: Vec<u8>,
    gate: Vec<u8>,
    up: Vec<u8>,
    down: Vec<u8>,
    sh_gate: Vec<u8>,
    sh_up: Vec<u8>,
    sh_down: Vec<u8>,
    sh_gate_inp: Vec<f32>,
}

fn f32_bytes(rng: &mut Lcg, n: usize, scale: f32) -> Vec<u8> {
    (0..n)
        .flat_map(|_| (rng.unit() * scale).to_le_bytes())
        .collect()
}

fn random_layer(rng: &mut Lcg) -> Owned {
    let s = 0.3;
    Owned {
        router: f32_bytes(rng, N_EXPERT * E, s),
        gate: f32_bytes(rng, N_EXPERT * FF * E, s),
        up: f32_bytes(rng, N_EXPERT * FF * E, s),
        down: f32_bytes(rng, N_EXPERT * E * FF, s),
        sh_gate: f32_bytes(rng, FF * E, s),
        sh_up: f32_bytes(rng, FF * E, s),
        sh_down: f32_bytes(rng, E * FF, s),
        sh_gate_inp: (0..E).map(|_| rng.unit() * s).collect(),
    }
}

fn weights(o: &Owned) -> MoeWeights<'_> {
    MoeWeights {
        router: Matrix::new(&o.router, GgmlType::F32, N_EXPERT, E).unwrap(),
        gate: ExpertSet::new(&o.gate, GgmlType::F32, FF, E, N_EXPERT).unwrap(),
        up: ExpertSet::new(&o.up, GgmlType::F32, FF, E, N_EXPERT).unwrap(),
        down: ExpertSet::new(&o.down, GgmlType::F32, E, FF, N_EXPERT).unwrap(),
        sh_gate: Matrix::new(&o.sh_gate, GgmlType::F32, FF, E).unwrap(),
        sh_up: Matrix::new(&o.sh_up, GgmlType::F32, FF, E).unwrap(),
        sh_down: Matrix::new(&o.sh_down, GgmlType::F32, E, FF).unwrap(),
        sh_gate_inp: o.sh_gate_inp.clone(),
    }
}

// covers S08-R010
#[test]
fn any_placement_of_the_routed_experts_gives_the_unpartitioned_output() {
    let mut rng = Lcg(0x5EED_0008);
    let owned = random_layer(&mut rng);
    let w = weights(&owned);
    let mut placements = 0usize;
    for _token in 0..6 {
        let x: Vec<f32> = (0..E).map(|_| rng.unit()).collect();

        // the unpartitioned reference is the real moe_forward (router, routed experts, shared expert)
        let mut reference = vec![0f32; E];
        let (sel, weights_norm) = moe_forward(&w, &x, N_USED, &mut reference, &mut |_, _| {});
        let (route_sel, route_w) = route(&w, &x, N_USED);
        assert_eq!(route_sel, sel, "route() agrees with moe_forward");
        assert_eq!(route_w, weights_norm);
        let scale = reference.iter().fold(0f32, |m, v| m.max(v.abs()));
        assert!(scale > 0.0, "a non-trivial reference");

        // every A/B assignment of the N_USED routed experts, plus random ones
        let mut masks: Vec<Vec<bool>> = (0..1usize << N_USED)
            .map(|bits| (0..N_USED).map(|i| (bits >> i) & 1 == 1).collect())
            .collect();
        masks.extend((0..32).map(|_| rng.mask(N_USED)));

        for mask in masks {
            placements += 1;
            // the shared expert runs once, on the host
            let mut out = vec![0f32; E];
            shared_expert_add(&w, &x, &mut out);

            let mut computed = [0usize; N_EXPERT];
            // device A: experts whose mask bit is false
            for (slot, &e) in sel.iter().enumerate() {
                if !mask[slot] {
                    computed[e] += 1;
                    expert_ffn_add(&w, e, &x, weights_norm[slot], &mut out);
                }
            }
            // device B: the others, with a relative perturbation far below the tolerance
            let mut part_b = vec![0f32; E];
            for (slot, &e) in sel.iter().enumerate() {
                if mask[slot] {
                    computed[e] += 1;
                    expert_ffn_add(&w, e, &x, weights_norm[slot], &mut part_b);
                }
            }
            let plain: Vec<f32> = out.iter().zip(&part_b).map(|(o, p)| o + p).collect();
            for v in &mut part_b {
                *v *= 1.0 + 1e-6;
            }
            for (o, &p) in out.iter_mut().zip(&part_b) {
                *o += p;
            }
            if part_b.iter().any(|&v| v != 0.0) {
                assert_ne!(out, plain, "device B's perturbation is really applied");
            }

            for (e, &count) in computed.iter().enumerate() {
                let expect = usize::from(sel.contains(&e));
                assert_eq!(
                    count, expect,
                    "expert {e} computed {count} times, mask {mask:?}"
                );
            }
            let err = reference
                .iter()
                .zip(&out)
                .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
            assert!(
                err <= 1e-4 * scale,
                "placement {mask:?}: max error {err} vs scale {scale}"
            );
        }
    }
    assert!(placements >= 6 * 16, "exhaustive A/B splits were exercised");
}
