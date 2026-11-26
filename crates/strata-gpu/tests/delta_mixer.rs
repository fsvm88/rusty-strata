//! The gated delta-net mixer on the device (spec S19-R090, G6c) against the engine's own functions.
//!
//! Per-kernel tests run each new kernel over 8 tokens (the conv history and the recurrent state carried on the device)
//! and compare every token with the engine function on the same inputs. The whole mixer is compared with an
//! engine-side composition of the same functions over 8 tokens, for both out-gates and two shapes. The CPU side uses
//! `deltanet::{conv_step, delta_step}`, `linear::Matrix` and the scalar functions of `ops`. `blocks::delta_gates` and
//! `blocks::gated_head_norm` are `pub(crate)` in strata-engine, so their composition is mirrored below line for line
//! (`blocks.rs`, the two functions).

mod common;
#[path = "common/shared.rs"]
mod shared;

use common::{Rng, gpu_or_skip, q8_0_rows, rel_err, unit_vec};
use shared::{EPS, q8_matrix};
use strata_engine::deltanet::{LinearShape, LinearState, conv_step, delta_step};
use strata_engine::linear::Matrix;
use strata_engine::ops::{rms_norm_weighted, sigmoid, silu, softplus};
use strata_gguf::{GgmlType, dequantize_row, f32_to_bf16};
use strata_gpu::{DeltaMixer, DeltaOps, Gpu, Graph, MixerWeights, Ops, OutGate};

/// Norm-wise relative bound of every per-kernel check (the task's S19-R090 bound).
const KERNEL_BOUND: f64 = 1e-5;
/// Norm-wise relative bound of the whole mixer over 8 tokens.
const MIXER_BOUND: f64 = 1e-5;
/// Model width of the mixer tests (a multiple of 32 for Q8_0 and of 8 for the dense F16/BF16 matvec).
const EMBD: usize = 256;
const TOKENS: usize = 8;

/// The real head layout (16 key heads, 48 value heads) at head dimension 32, so the device buffers stay small.
const SHAPE_A: LinearShape = LinearShape {
    conv_kernel: 4,
    head_dim: 32,
    n_k_heads: 16,
    n_v_heads: 48,
};

/// Head dimension 128 (the real one) with few heads.
const SHAPE_B: LinearShape = LinearShape {
    conv_kernel: 4,
    head_dim: 128,
    n_k_heads: 2,
    n_v_heads: 6,
};

const GATES: [OutGate; 2] = [OutGate::Silu, OutGate::Sigmoid];

fn exec(gpu: &Gpu, g: &Graph) {
    g.execute(gpu, None).expect("graph");
}

/// The gates as `blocks::delta_gates` computes them (blocks.rs 145-160): returns `[g | beta]`.
fn ref_gb(beta_raw: &[f32], alpha_raw: &[f32], dt: &[f32], a: &[f32]) -> Vec<f32> {
    let beta: Vec<f32> = beta_raw.iter().map(|&b| sigmoid(b)).collect();
    let g: Vec<f32> = alpha_raw
        .iter()
        .zip(dt)
        .zip(a)
        .map(|((&al, &d), &aa)| softplus(al + d) * aa)
        .collect();
    g.into_iter().chain(beta).collect()
}

/// The gated head norm as `blocks::gated_head_norm` computes it (blocks.rs 164-179).
fn ref_head_gate(
    o: &[f32],
    z: &[f32],
    norm: &[f32],
    eps: f32,
    hd: usize,
    act: OutGate,
) -> Vec<f32> {
    let mut out = vec![0f32; o.len()];
    for (oh, nh) in o.chunks_exact(hd).zip(out.chunks_exact_mut(hd)) {
        rms_norm_weighted(oh, norm, eps, nh);
    }
    for (n, &zv) in out.iter_mut().zip(z) {
        let a = match act {
            OutGate::Silu => silu(zv),
            OutGate::Sigmoid => sigmoid(zv),
        };
        *n *= a;
    }
    out
}

/// `n` values in `[-amp, amp)`.
fn scaled(rng: &mut Rng, n: usize, amp: f32) -> Vec<f32> {
    unit_vec(rng, n).into_iter().map(|v| v * amp).collect()
}

// covers S19-R090
#[test]
fn delta_conv_matches_engine_conv_step_over_tokens() {
    let Some(gpu) = gpu_or_skip("delta_conv_matches_engine_conv_step_over_tokens") else {
        return;
    };
    let ops = Ops::new(&gpu);
    for shape in [SHAPE_A, SHAPE_B] {
        let dk = DeltaOps::new(&gpu, shape.head_dim).expect("ops");
        let mut rng = Rng::new(9001 + shape.head_dim as u64);
        let (cd, kern) = (shape.conv_dim(), shape.conv_kernel);
        let w = scaled(&mut rng, cd * kern, 0.5);
        let w_b = ops.buf_f32(&w).expect("buffer");
        let hist_b = ops.buf_zero(((kern - 1) * cd * 4) as u64).expect("buffer");
        let out_b = ops.buf_zero((cd * 4) as u64).expect("buffer");
        let mut ls = shape.new_state();
        let mut worst = 0f64;
        for _ in 0..TOKENS {
            let x = unit_vec(&mut rng, cd);
            let x_b = ops.buf_f32(&x).expect("buffer");
            let mut g = Graph::new();
            g.push(dk.conv(&gpu, &shape, &hist_b, &x_b, &w_b, &out_b));
            exec(&gpu, &g);
            let got = gpu.download_f32(&out_b, cd).expect("read");
            let mut want = vec![0f32; cd];
            conv_step(&shape, &mut ls, &x, &w, &mut want);
            worst = worst.max(rel_err(&got, &want));
        }
        let hist = gpu
            .download_f32(&hist_b, (kern - 1) * cd)
            .expect("read history");
        let hist_err = rel_err(&hist, &ls.conv);
        eprintln!(
            "conv hd {} (cd {cd}): worst output rel err {worst:.2e} over {TOKENS} tokens, history rel err {hist_err:.2e}",
            shape.head_dim
        );
        assert!(
            worst < KERNEL_BOUND,
            "conv output {worst:.2e} over the bound"
        );
        assert!(
            hist_err < KERNEL_BOUND,
            "conv history {hist_err:.2e} over the bound"
        );
    }
}

// covers S19-R090
#[test]
fn delta_gates_match_engine_delta_gates_over_tokens() {
    let Some(gpu) = gpu_or_skip("delta_gates_match_engine_delta_gates_over_tokens") else {
        return;
    };
    let ops = Ops::new(&gpu);
    for shape in [SHAPE_A, SHAPE_B] {
        let dk = DeltaOps::new(&gpu, shape.head_dim).expect("ops");
        let mut rng = Rng::new(9100 + shape.head_dim as u64);
        let nv = shape.n_v_heads;
        // alpha reaches above 20 after the bias, where softplus is the identity
        let dt = scaled(&mut rng, nv, 2.0);
        let a = scaled(&mut rng, nv, 1.0);
        let (dt_b, a_b) = (
            ops.buf_f32(&dt).expect("buffer"),
            ops.buf_f32(&a).expect("buffer"),
        );
        let gb_b = ops.buf_zero((2 * nv * 4) as u64).expect("buffer");
        let mut worst = 0f64;
        for _ in 0..TOKENS {
            let beta_raw = scaled(&mut rng, nv, 4.0);
            let alpha_raw = scaled(&mut rng, nv, 30.0);
            let (beta_b, alpha_b) = (
                ops.buf_f32(&beta_raw).expect("buffer"),
                ops.buf_f32(&alpha_raw).expect("buffer"),
            );
            let mut g = Graph::new();
            g.push(dk.gates(&gpu, nv as u32, &beta_b, &alpha_b, &dt_b, &a_b, &gb_b));
            exec(&gpu, &g);
            let got = gpu.download_f32(&gb_b, 2 * nv).expect("read");
            let want = ref_gb(&beta_raw, &alpha_raw, &dt, &a);
            worst = worst.max(rel_err(&got, &want));
        }
        eprintln!("gates nv {nv}: worst rel err {worst:.2e} over {TOKENS} tokens (g and beta)");
        assert!(worst < KERNEL_BOUND, "gates {worst:.2e} over the bound");
    }
}

// covers S19-R090
#[test]
fn delta_recurrence_matches_engine_delta_step_over_tokens() {
    let Some(gpu) = gpu_or_skip("delta_recurrence_matches_engine_delta_step_over_tokens") else {
        return;
    };
    let ops = Ops::new(&gpu);
    for shape in [SHAPE_A, SHAPE_B] {
        let dk = DeltaOps::new(&gpu, shape.head_dim).expect("ops");
        let mut rng = Rng::new(9200 + shape.head_dim as u64);
        let (cd, vd, nv, hd) = (
            shape.conv_dim(),
            shape.value_dim(),
            shape.n_v_heads,
            shape.head_dim,
        );
        // a non-zero starting state, so the first step already depends on it
        let mut ls: LinearState = shape.new_state();
        ls.s = scaled(&mut rng, nv * hd * hd, 0.05);
        let s_b = ops.buf_f32(&ls.s).expect("buffer");
        let o_b = ops.buf_zero((vd * 4) as u64).expect("buffer");
        let mut worst = 0f64;
        for _ in 0..TOKENS {
            let conv_out = scaled(&mut rng, cd, 1.0);
            // decay in (0, 1) and beta in (0, 1), as the gates produce them
            let g: Vec<f32> = unit_vec(&mut rng, nv)
                .into_iter()
                .map(|v| -0.75 * (v + 1.0))
                .collect();
            let beta: Vec<f32> = unit_vec(&mut rng, nv)
                .into_iter()
                .map(|v| 0.5 * (v + 1.0))
                .collect();
            let gb: Vec<f32> = g.iter().chain(&beta).copied().collect();
            let (conv_b, gb_b) = (
                ops.buf_f32(&conv_out).expect("buffer"),
                ops.buf_f32(&gb).expect("buffer"),
            );
            let mut graph = Graph::new();
            graph.push(dk.recurrence(&gpu, &shape, EPS, &s_b, &conv_b, &gb_b, &o_b));
            exec(&gpu, &graph);
            let got = gpu.download_f32(&o_b, vd).expect("read");
            let mut want = vec![0f32; vd];
            delta_step(&shape, &mut ls, &conv_out, &g, &beta, EPS, &mut want);
            worst = worst.max(rel_err(&got, &want));
        }
        let s = gpu.download_f32(&s_b, nv * hd * hd).expect("read state");
        let s_err = rel_err(&s, &ls.s);
        eprintln!(
            "recurrence hd {hd} nv {nv}: worst output rel err {worst:.2e} over {TOKENS} tokens, state rel err {s_err:.2e}"
        );
        assert!(
            worst < KERNEL_BOUND,
            "recurrence output {worst:.2e} over the bound"
        );
        assert!(
            s_err < KERNEL_BOUND,
            "recurrence state {s_err:.2e} over the bound"
        );
    }
}

// covers S19-R090
#[test]
fn delta_head_gate_matches_engine_gated_head_norm() {
    let Some(gpu) = gpu_or_skip("delta_head_gate_matches_engine_gated_head_norm") else {
        return;
    };
    let ops = Ops::new(&gpu);
    for shape in [SHAPE_A, SHAPE_B] {
        let dk = DeltaOps::new(&gpu, shape.head_dim).expect("ops");
        let mut rng = Rng::new(9300 + shape.head_dim as u64);
        let (vd, nv, hd) = (shape.value_dim(), shape.n_v_heads, shape.head_dim);
        let norm = scaled(&mut rng, hd, 0.1)
            .into_iter()
            .map(|v| 1.0 + v)
            .collect::<Vec<f32>>();
        let norm_b = ops.buf_f32(&norm).expect("buffer");
        for act in GATES {
            let out_b = ops.buf_zero((vd * 4) as u64).expect("buffer");
            let mut worst = 0f64;
            for _ in 0..TOKENS {
                let o = scaled(&mut rng, vd, 3.0);
                let z = scaled(&mut rng, vd, 3.0);
                let (o_b, z_b) = (
                    ops.buf_f32(&o).expect("buffer"),
                    ops.buf_f32(&z).expect("buffer"),
                );
                let mut g = Graph::new();
                g.push(dk.head_gate(&gpu, &shape, &o_b, &z_b, &norm_b, &out_b, EPS, act));
                exec(&gpu, &g);
                let got = gpu.download_f32(&out_b, vd).expect("read");
                let want = ref_head_gate(&o, &z, &norm, EPS, hd, act);
                worst = worst.max(rel_err(&got, &want));
            }
            eprintln!(
                "head gate hd {hd} nv {nv} {act:?}: worst rel err {worst:.2e} over {TOKENS} tokens"
            );
            assert!(
                worst < KERNEL_BOUND,
                "head gate {act:?} {worst:.2e} over the bound"
            );
        }
    }
}

/// The weights of one mixer as the layer loader holds them: projections as Q8_0 bytes, alpha and beta as BF16 bytes
/// with their exact f32 values, and the f32 vectors.
struct Fixture {
    qkv: Vec<u8>,
    gate: Vec<u8>,
    out: Vec<u8>,
    alpha_bytes: Vec<u8>,
    beta_bytes: Vec<u8>,
    alpha: Vec<f32>,
    beta: Vec<f32>,
    conv_w: Vec<f32>,
    dt: Vec<f32>,
    a: Vec<f32>,
    norm: Vec<f32>,
}

fn bf16_rows(vals: &[f32]) -> (Vec<u8>, Vec<f32>) {
    let bytes: Vec<u8> = vals
        .iter()
        .flat_map(|&v| f32_to_bf16(v).to_le_bytes())
        .collect();
    let mut exact = vec![0f32; vals.len()];
    dequantize_row(GgmlType::Bf16, &bytes, &mut exact).expect("exact BF16 dequantisation");
    (bytes, exact)
}

fn fixture(rng: &mut Rng, shape: &LinearShape) -> Fixture {
    let (cd, vd, nv, hd, kern) = (
        shape.conv_dim(),
        shape.value_dim(),
        shape.n_v_heads,
        shape.head_dim,
        shape.conv_kernel,
    );
    let (alpha_bytes, alpha) = bf16_rows(&scaled(rng, nv * EMBD, 0.1));
    let (beta_bytes, beta) = bf16_rows(&scaled(rng, nv * EMBD, 0.1));
    Fixture {
        // scale 0.004: a projection output of about unit size for unit inputs
        qkv: q8_0_rows(rng, cd, EMBD, 0.004),
        gate: q8_0_rows(rng, vd, EMBD, 0.004),
        out: q8_0_rows(rng, EMBD, vd, 0.004),
        alpha_bytes,
        beta_bytes,
        alpha,
        beta,
        conv_w: scaled(rng, cd * kern, 0.5),
        dt: scaled(rng, nv, 1.0),
        // negative decays, as the GGUF `ssm_a` holds them
        a: scaled(rng, nv, 0.2).into_iter().map(|v| v - 0.3).collect(),
        norm: scaled(rng, hd, 0.1).into_iter().map(|v| 1.0 + v).collect(),
    }
}

impl Fixture {
    fn weights(&self) -> MixerWeights<'_> {
        MixerWeights {
            qkv: q8_matrix(&self.qkv),
            gate: q8_matrix(&self.gate),
            out: q8_matrix(&self.out),
            alpha: &self.alpha,
            beta: &self.beta,
            half_bf16: true,
            alpha_f32: false,
            alpha_beta_q: None,
            conv_w: &self.conv_w,
            dt_bias: &self.dt,
            a: &self.a,
            norm: &self.norm,
        }
    }

    /// One token of the CPU reference: the engine's `Matrix` projections, `delta_step`, `conv_step` and the composed
    /// gates and head norm, in the order of `Qwen4Exp::forward`'s `Mixer::Linear` branch.
    fn cpu_token(
        &self,
        shape: &LinearShape,
        ls: &mut LinearState,
        x: &[f32],
        gate: OutGate,
    ) -> Vec<f32> {
        let (cd, vd, nv, hd) = (
            shape.conv_dim(),
            shape.value_dim(),
            shape.n_v_heads,
            shape.head_dim,
        );
        let mut qkv = vec![0f32; cd];
        Matrix::new(&self.qkv, GgmlType::Q8_0, cd, EMBD)
            .expect("qkv")
            .matvec(x, &mut qkv);
        let mut z = vec![0f32; vd];
        Matrix::new(&self.gate, GgmlType::Q8_0, vd, EMBD)
            .expect("gate")
            .matvec(x, &mut z);
        let mut beta_raw = vec![0f32; nv];
        Matrix::new(&self.beta_bytes, GgmlType::Bf16, nv, EMBD)
            .expect("beta")
            .matvec(x, &mut beta_raw);
        let mut alpha_raw = vec![0f32; nv];
        Matrix::new(&self.alpha_bytes, GgmlType::Bf16, nv, EMBD)
            .expect("alpha")
            .matvec(x, &mut alpha_raw);
        let gb = ref_gb(&beta_raw, &alpha_raw, &self.dt, &self.a);
        let (g, beta) = gb.split_at(nv);
        let mut conv_out = vec![0f32; cd];
        conv_step(shape, ls, &qkv, &self.conv_w, &mut conv_out);
        let mut o = vec![0f32; vd];
        delta_step(shape, ls, &conv_out, g, beta, EPS, &mut o);
        let normed = ref_head_gate(&o, &z, &self.norm, EPS, hd, gate);
        let mut mixed = vec![0f32; EMBD];
        Matrix::new(&self.out, GgmlType::Q8_0, EMBD, vd)
            .expect("out")
            .matvec(&normed, &mut mixed);
        mixed
    }
}

/// Runs the device mixer and the CPU composition over `TOKENS` tokens and returns the worst output rel err; checks the
/// final state too.
fn mixer_case(gpu: &Gpu, label: &str, shape: LinearShape, gate: OutGate, seed: u64) -> f64 {
    let ops = Ops::new(gpu);
    let mut rng = Rng::new(seed);
    let fx = fixture(&mut rng, &shape);
    let mixer = DeltaMixer::new(&ops, shape, EMBD, EPS, gate, &fx.weights()).expect("mixer");
    let mut ls = shape.new_state();
    let mut worst = 0f64;
    for _ in 0..TOKENS {
        let x = unit_vec(&mut rng, EMBD);
        let x_b = ops.buf_f32(&x).expect("buffer");
        let y_b = ops.buf_zero((EMBD * 4) as u64).expect("buffer");
        let mut g = Graph::new();
        mixer.push(&ops, &mut g, &x_b, &y_b);
        exec(gpu, &g);
        let got = gpu.download_f32(&y_b, EMBD).expect("read");
        let want = fx.cpu_token(&shape, &mut ls, &x, gate);
        worst = worst.max(rel_err(&got, &want));
    }
    let (hist, s) = mixer.read_state(&ops).expect("read state");
    let hist_err = rel_err(&hist, &ls.conv);
    let s_err = rel_err(&s, &ls.s);
    eprintln!(
        "mixer {label} {gate:?}: worst output rel err {worst:.2e} over {TOKENS} tokens (conv state {hist_err:.2e}, recurrent state {s_err:.2e})"
    );
    assert!(
        hist_err < MIXER_BOUND && s_err < MIXER_BOUND,
        "{label} {gate:?}: state rel err conv {hist_err:.2e}, S {s_err:.2e}"
    );
    worst
}

// covers S19-R090
#[test]
fn delta_mixer_matches_engine_composition_real_head_counts() {
    let Some(gpu) = gpu_or_skip("delta_mixer_matches_engine_composition_real_head_counts") else {
        return;
    };
    for gate in GATES {
        let worst = mixer_case(&gpu, "16/48 heads, head_dim 32", SHAPE_A, gate, 9400);
        assert!(
            worst < MIXER_BOUND,
            "{gate:?}: output {worst:.2e} over the bound"
        );
    }
}

// covers S19-R090
#[test]
fn delta_mixer_matches_engine_composition_head_dim_128() {
    let Some(gpu) = gpu_or_skip("delta_mixer_matches_engine_composition_head_dim_128") else {
        return;
    };
    for gate in GATES {
        let worst = mixer_case(&gpu, "2/6 heads, head_dim 128", SHAPE_B, gate, 9500);
        assert!(
            worst < MIXER_BOUND,
            "{gate:?}: output {worst:.2e} over the bound"
        );
    }
}

// covers S19-R090
#[test]
fn delta_mixer_reset_restores_the_first_token() {
    let Some(gpu) = gpu_or_skip("delta_mixer_reset_restores_the_first_token") else {
        return;
    };
    let ops = Ops::new(&gpu);
    let shape = SHAPE_B;
    let mut rng = Rng::new(9600);
    let fx = fixture(&mut rng, &shape);
    let mixer =
        DeltaMixer::new(&ops, shape, EMBD, EPS, OutGate::Sigmoid, &fx.weights()).expect("mixer");
    let x = unit_vec(&mut rng, EMBD);
    let run = |x: &[f32]| -> Vec<f32> {
        let x_b = ops.buf_f32(x).expect("buffer");
        let y_b = ops.buf_zero((EMBD * 4) as u64).expect("buffer");
        let mut g = Graph::new();
        mixer.push(&ops, &mut g, &x_b, &y_b);
        exec(&gpu, &g);
        gpu.download_f32(&y_b, EMBD).expect("read")
    };
    let first = run(&x);
    for _ in 0..3 {
        run(&unit_vec(&mut rng, EMBD));
    }
    mixer.reset(&ops);
    let (hist, s) = mixer.read_state(&ops).expect("read state");
    assert!(
        hist.iter().chain(&s).all(|&v| v == 0.0),
        "reset did not zero the state"
    );
    let again = run(&x);
    let diff = rel_err(&again, &first);
    eprintln!("reset: first token after reset vs from a fresh mixer, rel err {diff:.2e}");
    assert!(
        again == first,
        "first token after reset differs from the fresh mixer"
    );
}
