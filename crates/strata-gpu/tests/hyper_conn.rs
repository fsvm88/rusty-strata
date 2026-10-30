//! The qwen4exp hyper-connection read and write on the device (spec S19-R091, G6e) against the engine.
//!
//! `Qwen4Exp::hc_mix` and `Qwen4Exp::hc_combine` are `pub(crate)` in `strata_engine::model4`, so the CPU side here
//! mirrors them line by line (same order, same helpers: `rms_norm_weighted`, `silu`, `sigmoid` from
//! `strata_engine::ops`, and the engine's own `Matrix::matvec` for the BF16 projections). The mirror is the engine's
//! code as of this commit, not a call into it; a change in `model4.rs` needs the mirror updated by hand.
//!
//! The device gets the same BF16 weights, dequantised exactly on the host, and the same block outputs. The rounds run
//! read then combine three times on one stream; the CPU and the device each carry their own stream, so the errors add
//! up over the rounds and each round is checked.

mod common;

use common::{Rng, gpu_or_skip, rel_err, unit_vec};
use strata_engine::linear::Matrix;
use strata_engine::ops::{rms_norm_weighted, sigmoid, silu};
use strata_gguf::{GgmlType, dequantize_row, f32_to_bf16};
use strata_gpu::{Graph, HcRead, HcShape, HcWeights, HcWrite, Ops};

/// Relative error bound (max abs difference over max abs value) for the three-round runs. Each round's read and write
/// is a float-rounding computation against the CPU, except that a one-ulp difference at a BF16 input can flip one
/// rounding (`hyper_connection_read_stage_accounting_pack_round0` counts them). A flip moves the output by about 1e-5
/// relative and the rounds carry it on: the worst run is 1.2e-4 (pack dims, round 2). The bound is 1e-3. A semantic
/// error is far larger (the mutation check in the report: dropping the factor 2 of the write moves `mixed` by 36% to
/// 42%), and the per-stage bound below is the tight check.
const BOUND: f64 = 1e-3;

/// Relative error bound of one stage against the CPU, with the stage's inputs taken from the device (so no flip enters).
/// The residual difference is the ulp of the device's `exp` and its scale, which is about 1e-7 measured.
const STAGE_BOUND: f64 = 1e-6;

/// The CPU weights as the engine holds them: the norm gain as f32, the BF16 matrices as their stored bytes.
struct CpuHc {
    h: usize,
    e: usize,
    rank: usize,
    eps: f32,
    norm: Vec<f32>,
    down: Vec<u8>,
    up: Vec<u8>,
    inject: Option<Vec<u8>>,
}

/// The stages of `Qwen4Exp::hc_mix` (model4.rs), line by line.
/// Normed streams `[H*E]`.
fn cpu_norm(w: &CpuHc, res: &[f32]) -> Vec<f32> {
    let (e, h) = (w.e, w.h);
    let mut xn = vec![0f32; h * e];
    for c in 0..h {
        rms_norm_weighted(
            &res[c * e..(c + 1) * e],
            &w.norm[c * e..(c + 1) * e],
            w.eps,
            &mut xn[c * e..(c + 1) * e],
        );
    }
    xn
}

/// The bottleneck after the silu, `silu(down(xn) / H)` `[rank]`.
fn cpu_bottleneck(w: &CpuHc, xn: &[f32]) -> Vec<f32> {
    let inv = 1.0 / w.h as f32;
    let mut lo = vec![0f32; w.rank];
    Matrix::new(&w.down, GgmlType::Bf16, w.rank, w.h * w.e)
        .expect("down layout")
        .matvec(xn, &mut lo);
    lo.iter_mut().for_each(|v| *v = silu(*v * inv));
    lo
}

/// `mixed` `[E]` from the normed streams and the bottleneck: the up projection, the gated sum over streams, `1/H`.
fn cpu_gate_mix(w: &CpuHc, xn: &[f32], lo: &[f32]) -> Vec<f32> {
    let (e, h) = (w.e, w.h);
    let inv = 1.0 / h as f32;
    let mut gate = vec![0f32; h * e];
    Matrix::new(&w.up, GgmlType::Bf16, h * e, w.rank)
        .expect("up layout")
        .matvec(lo, &mut gate);
    let mut mixed = vec![0f32; e];
    for c in 0..h {
        for i in 0..e {
            let g = xn[c * e + i] * sigmoid(gate[c * e + i]);
            if c == 0 {
                mixed[i] = g;
            } else {
                mixed[i] += g;
            }
        }
    }
    mixed.iter_mut().for_each(|v| *v *= inv);
    mixed
}

/// `inject` `[H]` from the normed streams (zeros when the block has no inject projection).
fn cpu_inject(w: &CpuHc, xn: &[f32]) -> Vec<f32> {
    let mut inject = vec![0f32; w.h];
    if let Some(bytes) = &w.inject {
        Matrix::new(bytes, GgmlType::Bf16, w.h, w.h * w.e)
            .expect("inject layout")
            .matvec(xn, &mut inject);
    }
    inject
}

/// `Qwen4Exp::hc_mix`: returns `(mixed [E], inject [H])`.
fn cpu_mix(w: &CpuHc, res: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let xn = cpu_norm(w, res);
    let lo = cpu_bottleneck(w, &xn);
    (cpu_gate_mix(w, &xn, &lo), cpu_inject(w, &xn))
}

/// `Qwen4Exp::hc_combine`, line by line. Without an inject projection the engine passes zeros.
fn cpu_combine(h: usize, e: usize, res: &mut [f32], block_out: &[f32], inject: &[f32]) {
    let inv = 1.0 / h as f32;
    for c in 0..h {
        let w = sigmoid(inject[c] * inv) * 2.0;
        for i in 0..e {
            res[c * e + i] += block_out[i] * w;
        }
    }
}

/// Random BF16 bytes of `vals`, and the exact f32 values of those bytes (what the device is given).
fn bf16_matrix(vals: &[f32]) -> (Vec<u8>, Vec<f32>) {
    let bytes: Vec<u8> = vals
        .iter()
        .flat_map(|&v| f32_to_bf16(v).to_le_bytes())
        .collect();
    let mut exact = vec![0f32; vals.len()];
    dequantize_row(GgmlType::Bf16, &bytes, &mut exact).expect("exact bf16 dequantisation");
    (bytes, exact)
}

struct Case {
    label: &'static str,
    h: usize,
    e: usize,
    rank: usize,
    inject: bool,
}

/// One test instance: the CPU weights, the device's exact f32 weights, and the initial stream.
struct Setup {
    cpu: CpuHc,
    norm: Vec<f32>,
    down_f: Vec<f32>,
    up_f: Vec<f32>,
    inj_f: Option<Vec<f32>>,
    res: Vec<f32>,
    rng: Rng,
}

fn setup(seed: u64, c: &Case) -> Setup {
    let (h, e, rank) = (c.h, c.e, c.rank);
    let he = h * e;
    let eps = 1e-6f32;
    let mut rng = Rng::new(seed);
    // weights: a norm gain near one, BF16 matrices of small values
    let norm: Vec<f32> = (0..he).map(|_| 1.0 + 0.1 * rng.unit()).collect();
    let (down_b, down_f) = bf16_matrix(
        &(0..rank * he)
            .map(|_| 0.05 * rng.unit())
            .collect::<Vec<_>>(),
    );
    let (up_b, up_f) = bf16_matrix(
        &(0..he * rank)
            .map(|_| 0.05 * rng.unit())
            .collect::<Vec<_>>(),
    );
    let (inj_b, inj_f) = if c.inject {
        let (b, f) = bf16_matrix(&(0..h * he).map(|_| 0.05 * rng.unit()).collect::<Vec<_>>());
        (Some(b), Some(f))
    } else {
        (None, None)
    };
    let res = unit_vec(&mut rng, he);
    Setup {
        cpu: CpuHc {
            h,
            e,
            rank,
            eps,
            norm: norm.clone(),
            down: down_b,
            up: up_b,
            inject: inj_b,
        },
        norm,
        down_f,
        up_f,
        inj_f,
        res,
        rng,
    }
}

/// Runs three read-then-combine rounds on one stream; returns the worst relative errors `(mixed, inject, res)`.
fn run_case(ops: &Ops, seed: u64, c: &Case) -> (f64, f64, f64) {
    let gpu = ops.gpu();
    let (h, e) = (c.h, c.e);
    let he = h * e;
    let mut s = setup(seed, c);
    let shape = HcShape {
        h,
        e,
        rank: c.rank,
        eps: s.cpu.eps,
    };
    let weights = HcWeights {
        norm: &s.norm,
        down: &s.down_f,
        up: &s.up_f,
        inject: s.inj_f.as_deref(),
        bf16: true,
    };
    let read = HcRead::new(ops, shape, &weights).expect("read shape");
    let write = HcWrite::new(ops, h, e).expect("write shape");
    assert_eq!(read.has_inject(), c.inject);

    let res_buf = ops.buf_f32(&s.res);
    let mixed_buf = ops.buf_zero((e * 4) as u64);
    let inj_buf = ops.buf_zero((h * 4) as u64);

    let (mut worst_m, mut worst_i, mut worst_r) = (0f64, 0f64, 0f64);
    for round in 0..3 {
        // read on the device
        let mut g = Graph::new();
        read.push(
            ops,
            &mut g,
            &res_buf,
            &mixed_buf,
            c.inject.then_some(&inj_buf),
        );
        g.execute(gpu, None).expect("read graph");
        let dev_mixed = gpu.download_f32(&mixed_buf, e).expect("mixed readback");
        let dev_inj = if c.inject {
            gpu.download_f32(&inj_buf, h).expect("inject readback")
        } else {
            vec![0f32; h]
        };
        // read on the CPU, from the CPU's own stream
        let (cpu_mixed, cpu_inj) = cpu_mix(&s.cpu, &s.res);
        let m = rel_err(&dev_mixed, &cpu_mixed);
        worst_m = worst_m.max(m);
        if c.inject {
            worst_i = worst_i.max(rel_err(&dev_inj, &cpu_inj));
        }
        // the block output: the same random values on both sides
        let block = unit_vec(&mut s.rng, e);
        let block_buf = ops.buf_f32(&block);
        // combine on the device, in place on the stream
        let mut g = Graph::new();
        write.push(
            ops,
            &mut g,
            &res_buf,
            &block_buf,
            c.inject.then_some(&inj_buf),
        );
        g.execute(gpu, None).expect("write graph");
        cpu_combine(h, e, &mut s.res, &block, &cpu_inj);
        let dev_res = gpu.download_f32(&res_buf, he).expect("res readback");
        let r = rel_err(&dev_res, &s.res);
        worst_r = worst_r.max(r);
        eprintln!(
            "{}: round {round}: mixed {m:.2e}, res after combine {r:.2e}",
            c.label
        );
    }
    eprintln!(
        "{}: worst over 3 rounds: mixed {worst_m:.2e}, inject {worst_i:.2e}, res {worst_r:.2e}",
        c.label
    );
    (worst_m, worst_i, worst_r)
}

/// Number of values whose bit patterns differ.
fn bits_differ(a: &[f32], b: &[f32]) -> usize {
    a.iter()
        .zip(b)
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count()
}

/// Number of values whose BF16 roundings differ: the flips a BF16 projection's input can see.
fn bf16_flips(a: &[f32], b: &[f32]) -> usize {
    a.iter()
        .zip(b)
        .filter(|(x, y)| f32_to_bf16(**x) != f32_to_bf16(**y))
        .count()
}

// covers S19-R091
#[test]
fn hyper_connection_read_write_matches_engine_pack_dims() {
    let Some(gpu) = gpu_or_skip("hyper_connection_read_write_matches_engine_pack_dims") else {
        return;
    };
    let ops = Ops::new(&gpu);
    // the qwen4exp pack: H = 4 streams of E = 2560, hc_rank = 320; with and without the inject projection
    let cases = [
        Case {
            label: "pack H4 E2560 r320 inject",
            h: 4,
            e: 2560,
            rank: 320,
            inject: true,
        },
        Case {
            label: "pack H4 E2560 r320 no inject (head)",
            h: 4,
            e: 2560,
            rank: 320,
            inject: false,
        },
    ];
    for (k, c) in cases.iter().enumerate() {
        let (m, i, r) = run_case(&ops, 91 + k as u64, c);
        for (what, err) in [("mixed", m), ("inject", i), ("res", r)] {
            assert!(
                err < BOUND,
                "{}: {what} rel err {err:.2e} over the bound {BOUND:.0e}",
                c.label
            );
        }
    }
}

// covers S19-R091
#[test]
fn hyper_connection_read_write_matches_engine_small_shape() {
    let Some(gpu) = gpu_or_skip("hyper_connection_read_write_matches_engine_small_shape") else {
        return;
    };
    let ops = Ops::new(&gpu);
    let cases = [
        Case {
            label: "small H4 E16 r8 inject",
            h: 4,
            e: 16,
            rank: 8,
            inject: true,
        },
        Case {
            label: "small H4 E16 r8 no inject",
            h: 4,
            e: 16,
            rank: 8,
            inject: false,
        },
        Case {
            label: "small H2 E24 r16 inject",
            h: 2,
            e: 24,
            rank: 16,
            inject: true,
        },
    ];
    for (k, c) in cases.iter().enumerate() {
        let (m, i, r) = run_case(&ops, 500 + k as u64, c);
        for (what, err) in [("mixed", m), ("inject", i), ("res", r)] {
            assert!(
                err < BOUND,
                "{}: {what} rel err {err:.2e} over the bound {BOUND:.0e}",
                c.label
            );
        }
    }
}

/// Stage accounting of round 0 at the pack dims, the case whose chained run shows the largest error. Four checks, each
/// against the device's own inputs to the stage, so that each is a float-rounding check rather than a flip count:
///
/// - the normed streams against the CPU's (the per-stream scale is within a couple of ulp of the CPU's);
/// - the gate and mix stage: the CPU's up projection, silu-free gated sum and `1/H` applied to the device's `xn` and
///   `lo`, against the device's `mixed`;
/// - the inject stage: the CPU's inject projection of the device's `xn`, against the device's `inject`;
/// - the write stage: the CPU's combine applied to the device's pre-write stream, block and `inject`, against the
///   device's stream after the write.
///
/// The BF16 flips that the ulp-level differences cause at the two projection inputs are counted and printed. They are
/// the reason the chained test is bounded at 1e-3: with the flips, one read differs from the CPU by up to about 1e-5.
// covers S19-R091
#[test]
fn hyper_connection_read_stage_accounting_pack_round0() {
    let Some(gpu) = gpu_or_skip("hyper_connection_read_stage_accounting_pack_round0") else {
        return;
    };
    let ops = Ops::new(&gpu);
    let c = Case {
        label: "pack H4 E2560 r320 inject",
        h: 4,
        e: 2560,
        rank: 320,
        inject: true,
    };
    let (h, e, he) = (c.h, c.e, c.h * c.e);
    let mut s = setup(91, &c);
    let shape = HcShape {
        h,
        e,
        rank: c.rank,
        eps: s.cpu.eps,
    };
    let weights = HcWeights {
        norm: &s.norm,
        down: &s.down_f,
        up: &s.up_f,
        inject: s.inj_f.as_deref(),
        bf16: true,
    };
    let read = HcRead::new(&ops, shape, &weights).expect("read shape");
    let write = HcWrite::new(&ops, h, e).expect("write shape");
    let res_buf = ops.buf_f32(&s.res);
    let mixed_buf = ops.buf_zero((e * 4) as u64);
    let inj_buf = ops.buf_zero((h * 4) as u64);
    let mut g = Graph::new();
    read.push(&ops, &mut g, &res_buf, &mixed_buf, Some(&inj_buf));
    g.execute(&gpu, None).expect("read graph");
    let dev_mixed = gpu.download_f32(&mixed_buf, e).expect("mixed");
    let dev_inj = gpu.download_f32(&inj_buf, h).expect("inject");
    let (dev_xn, dev_lo) = read.read_stages(&ops).expect("stages");

    let xn = cpu_norm(&s.cpu, &s.res);
    let lo = cpu_bottleneck(&s.cpu, &xn);
    eprintln!(
        "ACCT xn: {} of {} differ bit-wise, {} differ after BF16 rounding (flips at the down input)",
        bits_differ(&dev_xn, &xn),
        xn.len(),
        bf16_flips(&dev_xn, &xn)
    );
    eprintln!(
        "ACCT lo: {} of {} differ bit-wise, {} differ after BF16 rounding (flips at the up input)",
        bits_differ(&dev_lo, &lo),
        lo.len(),
        bf16_flips(&dev_lo, &lo)
    );
    let e_xn = rel_err(&dev_xn, &xn);
    let e_gate = rel_err(&dev_mixed, &cpu_gate_mix(&s.cpu, &dev_xn, &dev_lo));
    let e_inj = rel_err(&dev_inj, &cpu_inject(&s.cpu, &dev_xn));
    // the write: the device's stream before and after the combine, with the device's block and inject
    let block = unit_vec(&mut s.rng, e);
    let block_buf = ops.buf_f32(&block);
    let pre = gpu.download_f32(&res_buf, he).expect("pre-write stream");
    let mut g = Graph::new();
    write.push(&ops, &mut g, &res_buf, &block_buf, Some(&inj_buf));
    g.execute(&gpu, None).expect("write graph");
    let post = gpu.download_f32(&res_buf, he).expect("post-write stream");
    let mut want = pre.clone();
    cpu_combine(h, e, &mut want, &block, &dev_inj);
    let e_write = rel_err(&post, &want);
    eprintln!("ACCT normed streams vs CPU: {e_xn:.2e}");
    eprintln!("ACCT gate and mix replayed on the device's xn and lo: {e_gate:.2e}");
    eprintln!("ACCT inject replayed on the device's xn: {e_inj:.2e}");
    eprintln!(
        "ACCT write replayed on the device's pre-write stream, block and inject: {e_write:.2e}"
    );
    eprintln!(
        "ACCT mixed vs CPU: {:.2e}",
        rel_err(&dev_mixed, &cpu_gate_mix(&s.cpu, &xn, &lo))
    );
    // float-rounding bounds, per stage (the stage inputs are the device's own, so no flip enters these)
    assert!(
        e_xn < STAGE_BOUND,
        "normed streams: rel err {e_xn:.2e} over {STAGE_BOUND:.0e}"
    );
    assert!(
        e_gate < STAGE_BOUND,
        "gate and mix: rel err {e_gate:.2e} over {STAGE_BOUND:.0e}"
    );
    assert!(
        e_inj < STAGE_BOUND,
        "inject: rel err {e_inj:.2e} over {STAGE_BOUND:.0e}"
    );
    assert!(
        e_write < STAGE_BOUND,
        "write: rel err {e_write:.2e} over {STAGE_BOUND:.0e}"
    );
}
