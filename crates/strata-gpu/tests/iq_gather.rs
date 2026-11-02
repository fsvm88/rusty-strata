//! Embedding gathers (spec S19-R100 and the Q2_K/Q3_K extension of S19-R075): the op-level gather of every integer kind
//! with a per-kind item (the remaining IQ kinds and Q2_0) plus the two K-quants added last (Q2_K, Q3_K) bit for bit
//! against `dequantize_row`, and model-level parity of a synthetic qwen3moe file whose token table (and, in the tied
//! runs, head) is one of them, in the shape and procedure of the G3d model tests (S19-R078). Every test prints SKIP and
//! passes with no adapter or with `STRATA_TEST_GPU=0`.
mod common;

use common::fixture::{self, Cfg, Family};
use common::{Rng, gpu_or_skip, kquant_rows, rel_err};
use strata_engine::linear::Matrix;
use strata_engine::qwen3moe::Qwen3Moe;
use strata_gguf::{GgmlType, GgufSet};
use strata_gpu::{EmbedKind, EngineOptions, Gpu, Graph, Ops, load_on};

/// The token table kinds of S19-R100 and the Q2_K/Q3_K extension of it, in the spec's order: Q2_0, IQ4_NL, IQ2_S,
/// IQ2_XXS, IQ3_XXS, IQ3_S, IQ1_M, IQ4_XS, Q2_K, Q3_K.
const KINDS: [(EmbedKind, GgmlType); 10] = [
    (EmbedKind::Q2_0, GgmlType::Q2_0),
    (EmbedKind::Iq4Nl, GgmlType::Iq4Nl),
    (EmbedKind::Iq2S, GgmlType::Iq2S),
    (EmbedKind::Iq2Xxs, GgmlType::Iq2Xxs),
    (EmbedKind::Iq3Xxs, GgmlType::Iq3Xxs),
    (EmbedKind::Iq3S, GgmlType::Iq3S),
    (EmbedKind::Iq1M, GgmlType::Iq1M),
    (EmbedKind::Iq4Xs, GgmlType::Iq4Xs),
    (EmbedKind::Q2K, GgmlType::Q2K),
    (EmbedKind::Q3K, GgmlType::Q3K),
];

/// Reads `n` f32 values the graph's `out` buffer holds after one execution.
fn read(gpu: &Gpu, graph: &Graph, out: &wgpu::Buffer, n: usize) -> Vec<f32> {
    let staging = gpu.staging((n * 4) as u64);
    graph
        .execute(gpu, Some((out, &staging, (n * 4) as u64)))
        .expect("graph");
    gpu.map_read_f32(&staging, n).expect("readback")
}

// covers S19-R100
#[test]
fn iq_gathers_are_bit_exact_against_the_dequantiser_row() {
    let Some(gpu) = gpu_or_skip("iq_gathers_are_bit_exact_against_the_dequantiser_row") else {
        return;
    };
    let ops = Ops::new(&gpu);
    let mut rng = Rng::new(0x3E_0001);
    // three 256-value blocks per row, so the block index inside a row is exercised; block-aligned for every kind
    let (vocab, e) = (64usize, 768usize);
    let usage =
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
    for (kind, ty) in KINDS {
        let w = kind.head_kind().expect("an S19-R100 kind has a head kind");
        let table = kquant_rows(&mut rng, w, vocab, e, 0.05);
        let dev_table = gpu.upload(&table);
        let m = Matrix::new(&table, ty, vocab, e).expect("matrix");
        for row in [0usize, 1, 23, 40, 63] {
            let tok = gpu.upload(&(row as u32).to_le_bytes());
            let out = gpu.buffer((e * 4) as u64, usage).expect("out");
            let mut g = Graph::new();
            g.push(ops.gather(&dev_table, kind, &tok, &out, e as u32));
            let got = read(&gpu, &g, &out, e);
            let mut want = vec![0f32; e];
            m.row_into(row, &mut want);
            let bad = got
                .iter()
                .zip(&want)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(
                bad, 0,
                "{kind:?} row {row}: {bad} of {e} values differ from dequantize_row"
            );
        }
    }
}

/// The greedy token (lowest index on ties, as `strata_engine::sampler`) and the top-two logits.
fn argmax2(x: &[f32]) -> (u32, f32, f32) {
    let (mut best, mut bv, mut second) = (0usize, f32::NEG_INFINITY, f32::NEG_INFINITY);
    for (i, &v) in x.iter().enumerate() {
        if v > bv {
            second = bv;
            bv = v;
            best = i;
        } else if v > second {
            second = v;
        }
    }
    (best as u32, bv, second)
}

#[derive(Debug, Default)]
struct Stats {
    tokens: usize,
    agree: usize,
    flips: usize,
    soft: usize,
    worst: f64,
}

/// One teacher-forced parity run (24 tokens, the shape and procedure of S19-R078): a synthetic qwen3moe file of the
/// G3b shape (width 256, two layers, 8 experts, vocabulary 96) whose token table is `ty`; with `tied` the file has no
/// `output.weight`, so the table is also the head (S19-R077) through the kind's own matvec. The projections are F32, so
/// the gather and the head are the only quantised pieces. The CPU engine is the reference on the same bytes; its greedy
/// token is the next input of both sides. `cap` bounds the norm-wise logit relative error of every token (S19-R056),
/// at most `max_soft` tokens may exceed `soft`, and an argmax disagreement is allowed only inside the flip bound
/// `2 * rel * max|logit|`.
fn model_parity(
    gpu: &Gpu,
    ty: GgmlType,
    tied: bool,
    seed: u64,
    cap: f64,
    soft: f64,
    max_soft: usize,
) -> Stats {
    let cfg = Cfg {
        embed: ty,
        tied,
        ..Cfg::base(Family::Qwen3Moe, seed)
    };
    let set = GgufSet::from_bytes(fixture::write(&cfg)).expect("fixture gguf");
    let cpu = Qwen3Moe::load(&set).expect("cpu load");
    let loaded = load_on(
        gpu,
        &set,
        EngineOptions {
            budget: u64::MAX,
            kv_capacity: 26,
        },
    )
    .expect("device load");
    let mut stack = loaded.stack;
    let mut st = cpu.new_state();
    let mut stats = Stats::default();
    let mut tok = 1u32;
    for t in 0..24 {
        let want = cpu.forward(&mut st, tok).expect("cpu forward");
        let out = stack.forward_token(gpu, tok).expect("device token");
        let got = stack.logits_host(gpu).expect("device logits");
        assert!(
            got.iter().all(|v| v.is_finite()),
            "{ty:?} tied {tied}: non-finite device logits at token {t}"
        );
        let rel = rel_err(&got, &want);
        stats.worst = stats.worst.max(rel);
        if rel > soft {
            stats.soft += 1;
        }
        assert!(
            rel <= cap,
            "{ty:?} tied {tied}: token {t} logit relative error {rel:.3e} over the cap {cap:.1e}"
        );
        let (cpu_tok, top, second) = argmax2(&want);
        if out.token == cpu_tok {
            stats.agree += 1;
        } else {
            let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
            let bound = 2.0 * rel as f32 * scale;
            assert!(
                top - second <= bound,
                "{ty:?} tied {tied}: token {t} device argmax {} vs CPU {cpu_tok}, CPU margin {:.3e} outside the flip bound {bound:.3e}",
                out.token,
                top - second
            );
            stats.flips += 1;
        }
        stats.tokens += 1;
        tok = cpu_tok;
    }
    assert!(
        stats.soft <= max_soft,
        "{ty:?} tied {tied}: {} tokens over the soft bound {soft:.1e} (at most {max_soft})",
        stats.soft
    );
    println!(
        "{ty:?} tied {tied} seed {seed:#x}: {} tokens, {} agree, {} flips, {} above {soft:.0e}, worst logit rel err {:.3e}",
        stats.tokens, stats.agree, stats.flips, stats.soft, stats.worst
    );
    stats
}

/// Both paths of two kinds (S19-R100): an untied file (the gather; F32 bounds because the layers are F32) and a tied
/// one (the gather and the kind's head matvec; the quantised bounds of S19-R056).
fn run_pair(gpu: &Gpu, a: GgmlType, seed_a: u64, b: GgmlType, seed_b: u64) {
    for (ty, seed) in [(a, seed_a), (b, seed_b)] {
        let s = model_parity(gpu, ty, false, seed, 1e-3, 1e-3, 0);
        assert_eq!(s.agree + s.flips, 24, "{ty:?} untied");
        let s = model_parity(gpu, ty, true, seed, 5e-2, 2e-2, 2);
        assert_eq!(s.agree + s.flips, 24, "{ty:?} tied");
    }
}

// covers S19-R100
#[test]
fn q2_0_and_iq4_nl_embedding_models_match_the_cpu_engine() {
    let Some(gpu) = gpu_or_skip("q2_0_and_iq4_nl_embedding_models_match_the_cpu_engine") else {
        return;
    };
    run_pair(&gpu, GgmlType::Q2_0, 0x3E_0101, GgmlType::Iq4Nl, 0x3E_0102);
}

// covers S19-R100
#[test]
fn iq2_s_and_iq2_xxs_embedding_models_match_the_cpu_engine() {
    let Some(gpu) = gpu_or_skip("iq2_s_and_iq2_xxs_embedding_models_match_the_cpu_engine") else {
        return;
    };
    run_pair(&gpu, GgmlType::Iq2S, 0x3E_0103, GgmlType::Iq2Xxs, 0x3E_0104);
}

// covers S19-R100
#[test]
fn iq3_xxs_and_iq3_s_embedding_models_match_the_cpu_engine() {
    let Some(gpu) = gpu_or_skip("iq3_xxs_and_iq3_s_embedding_models_match_the_cpu_engine") else {
        return;
    };
    run_pair(&gpu, GgmlType::Iq3Xxs, 0x3E_0105, GgmlType::Iq3S, 0x3E_0106);
}

// covers S19-R100
#[test]
fn iq1_m_and_iq4_xs_embedding_models_match_the_cpu_engine() {
    let Some(gpu) = gpu_or_skip("iq1_m_and_iq4_xs_embedding_models_match_the_cpu_engine") else {
        return;
    };
    run_pair(&gpu, GgmlType::Iq1M, 0x3E_0107, GgmlType::Iq4Xs, 0x3E_0108);
}

/// The two K-quants added last (Q2_K, Q3_K): the op-level gather above, and the model paths (the token table gathered
/// on the device and, tied, the kind's own matvec as the head) against the CPU engine.
// covers S19-R050
// covers S19-R075
// covers S19-R100
#[test]
fn q2_k_and_q3_k_embedding_models_match_the_cpu_engine() {
    let Some(gpu) = gpu_or_skip("q2_k_and_q3_k_embedding_models_match_the_cpu_engine") else {
        return;
    };
    run_pair(&gpu, GgmlType::Q2K, 0x3E_0109, GgmlType::Q3K, 0x3E_010A);
}
