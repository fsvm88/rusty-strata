//! The MoE feed-forward block on the device (spec S19-R092) against the engine's `moe_forward_with` (and
//! `moe_forward_routed_with` without a shared expert). The block has no attention, norm or residual: the engine side is
//! fed the same input, and its output is the whole expected output. Routes must equal the engine's (slot order); the
//! output is compared norm-wise with the quantiser flips of the activations allowed for (5e-3).

mod common;
#[path = "common/shared.rs"]
mod shared;

use common::check::check_route;
use common::{Rng, gpu_or_skip, kquant_rows, rel_err, unit_vec};
use shared::ROUTE_MARGIN;
use strata_engine::linear::Matrix;
use strata_engine::moe::{
    ExpertSet, MoeWeights, RoutedMoe, moe_forward_routed_with, moe_forward_with,
};
use strata_engine::ops::softmax;
use strata_gguf::GgmlType;
use strata_gpu::{
    BlockShared, Gpu, Graph, MoeBlock, MoeBlockKinds, MoeBlockScratch, MoeBlockShape,
    MoeBlockWeights, Ops, WeightKind,
};

/// Model width (a multiple of 256: every kind of the cases divides it).
const E: usize = 512;
/// Experts.
const NE: usize = 8;
/// Experts per token.
const K: usize = 3;
/// Routed expert width (a multiple of 256, so the Q8_K activation blocks of a slot do not straddle slots).
const FFN: usize = 256;
/// Shared expert width (a multiple of 64: Q2_0 and Q8_0 blocks).
const SHARED: usize = 128;
/// Tokens per case.
const TOKENS: usize = 6;
/// End-to-end bound on the output, norm-wise (quantiser flips of the activations, S19-R010).
const OUT_TOL: f64 = 5e-3;
/// The bound the report calls out: any case above this is noted.
const NOTE_TOL: f64 = 1e-3;
/// Routing weights against the engine's, norm-wise.
const WEIGHT_TOL: f64 = 1e-4;

/// One case: the kinds, the shared width (0 for none) and the router's normalisation.
struct Case {
    name: &'static str,
    kinds: MoeBlockKinds,
    shared_ffn: usize,
    norm: bool,
}

/// Raw GGUF bytes of one layer's weights (the router as f32 bytes).
struct Data {
    router: Vec<u8>,
    gate: Vec<u8>,
    up: Vec<u8>,
    down: Vec<u8>,
    shared: Option<SharedData>,
}

struct SharedData {
    gate_inp: Vec<f32>,
    gate: Vec<u8>,
    up: Vec<u8>,
    down: Vec<u8>,
}

/// The scale of the random matrices with `cols` inputs (as `tests/common/moe_ref.rs`).
fn sc(cols: usize) -> f32 {
    1.0 / (64.0 * (cols as f32).sqrt())
}

fn random_data(rng: &mut Rng, case: &Case) -> Data {
    let k = &case.kinds;
    let router: Vec<u8> = (0..NE * E)
        .map(|_| rng.unit() * 2.0 / (E as f32).sqrt())
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let gate = kquant_rows(rng, k.gate, NE * FFN, E, sc(E));
    let up = kquant_rows(rng, k.up, NE * FFN, E, sc(E));
    let down = kquant_rows(rng, k.down, NE * E, FFN, sc(FFN));
    let shared = (case.shared_ffn != 0).then(|| {
        let m = case.shared_ffn;
        SharedData {
            gate_inp: (0..E)
                .map(|_| rng.unit() * 2.0 / (E as f32).sqrt())
                .collect(),
            gate: kquant_rows(rng, k.sh_gate, m, E, sc(E)),
            up: kquant_rows(rng, k.sh_up, m, E, sc(E)),
            down: kquant_rows(rng, k.sh_down, E, m, sc(m)),
        }
    });
    Data {
        router,
        gate,
        up,
        down,
        shared,
    }
}

/// The engine's layer over the same bytes: the routed half alone, or the whole `MoeWeights` with the shared expert.
#[allow(clippy::large_enum_variant)] // a test helper holding either weight set by value
enum Engine<'a> {
    Routed(RoutedMoe<'a>),
    Shared(MoeWeights<'a>),
}

fn engine<'a>(case: &Case, d: &'a Data) -> Engine<'a> {
    let k = &case.kinds;
    let routed = |router: Matrix<'a>| -> RoutedMoe<'a> {
        RoutedMoe {
            router,
            gate: ExpertSet::new(&d.gate, k.gate.ggml(), FFN, E, NE).expect("gate stack"),
            up: ExpertSet::new(&d.up, k.up.ggml(), FFN, E, NE).expect("up stack"),
            down: ExpertSet::new(&d.down, k.down.ggml(), E, FFN, NE).expect("down stack"),
        }
    };
    let router = || Matrix::new(&d.router, GgmlType::F32, NE, E).expect("router");
    match &d.shared {
        None => Engine::Routed(routed(router())),
        Some(sh) => {
            let m = case.shared_ffn;
            let r = routed(router());
            Engine::Shared(MoeWeights {
                router: r.router,
                gate: r.gate,
                up: r.up,
                down: r.down,
                sh_gate: Matrix::new(&sh.gate, k.sh_gate.ggml(), m, E).expect("shared gate"),
                sh_up: Matrix::new(&sh.up, k.sh_up.ggml(), m, E).expect("shared up"),
                sh_down: Matrix::new(&sh.down, k.sh_down.ggml(), E, m).expect("shared down"),
                sh_gate_inp: sh.gate_inp.clone(),
            })
        }
    }
}

/// The engine's output and selection (slot order) and weights for one token.
fn engine_forward(eng: &Engine, x: &[f32], norm: bool) -> (Vec<f32>, Vec<usize>, Vec<f32>) {
    let mut out = vec![0f32; E];
    let mut nop = |_: &str, _: &[f32]| {};
    let (ids, wts) = match eng {
        Engine::Routed(r) => moe_forward_routed_with(r, x, K, norm, &mut out, &mut nop),
        Engine::Shared(w) => moe_forward_with(w, x, K, norm, &mut out, &mut nop),
    };
    (out, ids, wts)
}

/// Runs one case: `TOKENS` tokens through the device block and the engine. Returns the worst output error.
fn run_case(gpu: &Gpu, ops: &Ops, seed: u64, case: &Case) -> f64 {
    let mut rng = Rng::new(seed);
    let data = random_data(&mut rng, case);
    let shape = MoeBlockShape {
        n_embd: E,
        n_expert: NE,
        n_used: K,
        ffn: FFN,
        shared_ffn: case.shared_ffn,
        norm: case.norm,
    };
    let weights = MoeBlockWeights {
        router: &data.router,
        gate: &data.gate,
        up: &data.up,
        down: &data.down,
        shared: data.shared.as_ref().map(|sh| BlockShared {
            gate_inp: &sh.gate_inp,
            gate: &sh.gate,
            up: &sh.up,
            down: &sh.down,
        }),
    };
    let block = MoeBlock::new(ops, shape, case.kinds, &weights).expect("device block");
    let scratch = MoeBlockScratch::new(ops, &shape).expect("arena");
    let eng = engine(case, &data);
    let mut worst = 0f64;
    for tok in 0..TOKENS {
        let x = unit_vec(&mut rng, E);
        let (want, cpu_ids, cpu_wts) = engine_forward(&eng, &x, case.norm);
        // the engine's probabilities at this token, for the tie diagnostic of a route mismatch
        let mut probs = vec![0f32; NE];
        Matrix::new(&data.router, GgmlType::F32, NE, E)
            .expect("router")
            .matvec(&x, &mut probs);
        softmax(&mut probs);

        let input = ops.buf_f32(&x).expect("buffer");
        let output = ops.buf_zero((E * 4) as u64).expect("buffer");
        let mut g = Graph::new();
        block.push(ops, &mut g, &scratch, &input, &output);
        g.execute(gpu, None).expect("block graph");
        let got = gpu.download_f32(&output, E).expect("output readback");
        let (dev_ids, dev_wts) = block.selection(gpu).expect("selection readback");

        let ids: Vec<usize> = dev_ids.iter().map(|&v| v as usize).collect();
        let rc = check_route(&probs, &ids, K, ROUTE_MARGIN);
        assert_eq!(
            ids, cpu_ids,
            "{}: token {tok}: device selection differs from the engine's (gap at the k boundary {:.2e}, \
             probs {probs:?})",
            case.name, rc.gap
        );
        let werr = rel_err(&dev_wts, &cpu_wts);
        assert!(
            werr < WEIGHT_TOL,
            "{}: token {tok}: routing weights rel err {werr:.2e}",
            case.name
        );
        let err = rel_err(&got, &want);
        worst = worst.max(err);
        assert!(
            err < OUT_TOL,
            "{}: token {tok}: output rel err {err:.2e} (bound {OUT_TOL:e})",
            case.name
        );
    }
    eprintln!(
        "{}: worst output rel err over {TOKENS} tokens {worst:.2e}{}",
        case.name,
        if worst > NOTE_TOL {
            " (above 1e-3)"
        } else {
            ""
        }
    );
    worst
}

fn check(name: &str, seed: u64, case: Case) {
    let Some(gpu) = gpu_or_skip(name) else {
        return;
    };
    let ops = Ops::new(&gpu);
    run_case(&gpu, &ops, seed, &case);
}

// covers S19-R092
#[test]
fn block_iq2s_q2_0_with_shared_iq4xs_iq4nl() {
    check(
        "block_iq2s_q2_0_with_shared_iq4xs_iq4nl",
        920,
        Case {
            name: "a: IQ2_S gate/up, Q2_0 down, shared IQ4_XS/IQ4_XS/IQ4_NL",
            kinds: MoeBlockKinds {
                gate: WeightKind::Iq2S,
                up: WeightKind::Iq2S,
                down: WeightKind::Q2_0,
                sh_gate: WeightKind::Iq4Xs,
                sh_up: WeightKind::Iq4Xs,
                sh_down: WeightKind::Iq4Nl,
            },
            shared_ffn: SHARED,
            norm: true,
        },
    );
}

// covers S19-R092
#[test]
fn block_iq2xxs_q2_0_with_shared_q6k_q8_0() {
    check(
        "block_iq2xxs_q2_0_with_shared_q6k_q8_0",
        921,
        Case {
            name: "b: IQ2_XXS gate/up, Q2_0 down, shared Q6_K/Q6_K/Q8_0",
            kinds: MoeBlockKinds {
                gate: WeightKind::Iq2Xxs,
                up: WeightKind::Iq2Xxs,
                down: WeightKind::Q2_0,
                sh_gate: WeightKind::Q6K,
                sh_up: WeightKind::Q6K,
                sh_down: WeightKind::Q8_0,
            },
            shared_ffn: SHARED,
            norm: true,
        },
    );
}

// covers S19-R092
#[test]
fn block_iq1m_q2_0_with_shared_iq3s_iq3s_q2_0() {
    check(
        "block_iq1m_q2_0_with_shared_iq3s_iq3s_q2_0",
        922,
        Case {
            name: "c: IQ1_M gate/up, Q2_0 down, shared IQ3_S/IQ3_S/Q2_0",
            kinds: MoeBlockKinds {
                gate: WeightKind::Iq1M,
                up: WeightKind::Iq1M,
                down: WeightKind::Q2_0,
                sh_gate: WeightKind::Iq3S,
                sh_up: WeightKind::Iq3S,
                sh_down: WeightKind::Q2_0,
            },
            shared_ffn: SHARED,
            norm: true,
        },
    );
}

// covers S19-R092
#[test]
fn block_without_shared_expert() {
    check(
        "block_without_shared_expert",
        923,
        Case {
            name: "d: IQ2_S gate/up, Q2_0 down, no shared expert",
            kinds: MoeBlockKinds {
                gate: WeightKind::Iq2S,
                up: WeightKind::Iq2S,
                down: WeightKind::Q2_0,
                // unused without a shared expert
                sh_gate: WeightKind::Q8_0,
                sh_up: WeightKind::Q8_0,
                sh_down: WeightKind::Q8_0,
            },
            shared_ffn: 0,
            norm: true,
        },
    );
}

// covers S19-R092
#[test]
fn block_shared_gate_and_up_kinds_differ_without_norm() {
    // Extra case: the shared gate and up have different kinds (both Q8_K), and the router does not renormalise.
    check(
        "block_shared_gate_and_up_kinds_differ_without_norm",
        924,
        Case {
            name: "e: Q6_K gate, IQ3_S up, Q2_0 down, shared IQ2_S/Q6_K/Q8_0, no norm",
            kinds: MoeBlockKinds {
                gate: WeightKind::Q6K,
                up: WeightKind::Iq3S,
                down: WeightKind::Q2_0,
                sh_gate: WeightKind::Iq2S,
                sh_up: WeightKind::Q6K,
                sh_down: WeightKind::Q8_0,
            },
            shared_ffn: SHARED,
            norm: false,
        },
    );
}

// covers S19-R092
#[test]
fn block_q8k_swiglu_down_kind() {
    // Extra case: the down kind is a Q8_K kind, so the SwiGLU is quantised by swiglu_quant_k (the activation of each
    // slot is one 256-block).
    check(
        "block_q8k_swiglu_down_kind",
        925,
        Case {
            name: "f: IQ2_S gate/up, IQ4_XS down, shared IQ4_NL/IQ4_NL/Q2_0",
            kinds: MoeBlockKinds {
                gate: WeightKind::Iq2S,
                up: WeightKind::Iq2S,
                down: WeightKind::Iq4Xs,
                sh_gate: WeightKind::Iq4Nl,
                sh_up: WeightKind::Iq4Nl,
                sh_down: WeightKind::Q2_0,
            },
            shared_ffn: SHARED,
            norm: true,
        },
    );
}
