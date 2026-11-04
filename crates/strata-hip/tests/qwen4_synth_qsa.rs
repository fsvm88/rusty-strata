//! A synthetic `qwen4exp` with a PLE layer and a tiny QSA dense budget, so the full device graph — hyper-connections,
//! the sigmoid-gated delta net, gated attention, PLE, the indexer-selected masked attention and the device head — runs
//! against the CPU reference (spec S11-R013, ADR 0019).
#![allow(missing_docs)]

pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    pub fn byte(&mut self) -> u8 {
        (self.next_u64() >> 56) as u8
    }
    pub fn unit(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

pub fn kquant_rows(
    rng: &mut Rng,
    kind: strata_gpu::WeightKind,
    rows: usize,
    cols: usize,
    scale: f32,
) -> Vec<u8> {
    use strata_gpu::WeightKind;
    let bb = kind.block_bytes();
    let scale_at: &[usize] = match kind {
        WeightKind::F32 => &[],
        WeightKind::Q8_0
        | WeightKind::Q2_0
        | WeightKind::Iq4Nl
        | WeightKind::Iq2S
        | WeightKind::Iq2Xxs
        | WeightKind::Iq3Xxs
        | WeightKind::Iq3S
        | WeightKind::Iq4Xs => &[0],
        WeightKind::Iq1M => &[],
        WeightKind::Q4K | WeightKind::Q5K => &[0, 2],
        WeightKind::Q6K => &[208],
        WeightKind::Q2K => &[80, 82],
        WeightKind::Q3K => &[108],
    };
    let blocks = rows * cols / kind.block();
    let mut out = Vec::with_capacity(blocks * bb);
    for _ in 0..blocks {
        let start = out.len();
        out.resize(start + bb, 0);
        for b in &mut out[start..] {
            *b = rng.byte();
        }
        for &at in scale_at {
            let mag = scale * (0.5 + 0.5 * rng.unit().abs());
            let d = if rng.byte() & 1 == 0 { mag } else { -mag };
            out[start + at..start + at + 2]
                .copy_from_slice(&strata_gguf::f32_to_f16(d).to_le_bytes());
        }
        if kind == WeightKind::Iq1M {
            let mag = scale * (0.5 + 0.5 * rng.unit().abs());
            let d = if rng.byte() & 1 == 0 { mag } else { -mag };
            let bits = u32::from(strata_gguf::f32_to_f16(d));
            for k in 0..4 {
                let at = start + 49 + 2 * k;
                let nib = ((bits >> (4 * k)) & 0xF) as u8;
                out[at] = (out[at] & 0x0F) | (nib << 4);
            }
        }
    }
    out
}

#[path = "../../strata-gpu/tests/common/qwen4.rs"]
mod qwen4;

use qwen4::{Cfg4, Kinds4};
use strata_engine::model4::Qwen4Exp;
use strata_engine::qsa::selection;
use strata_gguf::{GgmlType, GgufSet};
use strata_hip::Hip;
use strata_hip::model4::{HipQwen4, plan_layers};

fn argmax(v: &[f32]) -> usize {
    let mut b = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[b] {
            b = i;
        }
    }
    b
}

// covers S11-R013
#[test]
fn qwen4exp_ple_and_qsa_run_on_the_device() {
    let Some(hip) =
        (if std::env::var("STRATA_TEST_HIP").is_ok_and(|v| v == "0") || !Hip::is_available() {
            eprintln!("SKIP: no HIP device");
            None
        } else {
            Some(Hip::open().expect("hip"))
        })
    else {
        return;
    };
    // `top_k = 4`, `ratio = 4`: the dense-equivalent width is 7 cells, so position 7 selects.
    let cfg = Cfg4 {
        ple_layer: Some(2),
        ple_type: GgmlType::F32,
        index_ratio: 4,
        index_heads: 2,
        index_dim: 32,
        index_top_k: 4,
        index_tensors: true,
        ..Cfg4::base(81, Kinds4::a(), GgmlType::Bf16)
    };
    let p = std::env::temp_dir().join(format!("strata-qwen4-qsa-{}.gguf", std::process::id()));
    std::fs::write(&p, qwen4::write(&cfg)).unwrap();
    let set = GgufSet::open(&p).unwrap();
    let cpu = Qwen4Exp::load(&set).expect("cpu qwen4");
    assert!(cpu.hp.ple.is_some() && cpu.hp.index.is_some());
    let mask = plan_layers(&set, 8, u64::MAX / 2).expect("plan");
    assert!(
        mask.iter().all(|&b| b),
        "all four layers fit a half-space budget"
    );
    let mut model = HipQwen4::load_split(hip, &set, 8, &mask).expect("hip qwen4");
    model.debug_record_selections(true);
    let mut st = cpu.new_state();
    let prompt = [5u32, 17, 3, 90, 41, 41, 8, 63];
    let mut worst = 0f32;
    let mut cell_checks = 0usize;
    let mut cell_mismatches = 0usize;
    let mut score_worst = 0f32;
    let mut score_checks = 0usize;
    for (pos, &tok) in prompt.iter().enumerate() {
        let mut traces: std::collections::HashMap<String, Vec<f32>> =
            std::collections::HashMap::new();
        let want = {
            let mut tr = |name: &str, data: &[f32]| {
                if name.starts_with("indexer_cells") || name.starts_with("indexer_score") {
                    traces.insert(name.to_owned(), data.to_vec());
                }
            };
            cpu.forward(&mut st, tok, Some(&mut tr))
                .expect("cpu forward")
        };
        let got = model.forward(tok).expect("hip forward");
        assert_eq!(got.len(), want.len());
        let scale = want.iter().fold(0f32, |a, &b| a.max(b.abs())).max(1e-30);
        let err = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs() / scale)
            .fold(0f32, f32::max);
        worst = worst.max(err);
        assert_eq!(argmax(&got), argmax(&want), "position {pos}");
        for sel in model.debug_last_selections() {
            if sel.pos != pos {
                continue;
            }
            let (il, cells, scores) = (sel.layer, &sel.cells, &sel.scores);
            let cpu_cells = traces
                .get(&format!("indexer_cells-{il}"))
                .expect("the CPU traced its indexer cells");
            let cpu_cells: Vec<usize> = cpu_cells.iter().map(|&v| v as usize).collect();
            cell_checks += 1;
            if &cpu_cells != cells {
                cell_mismatches += 1;
                eprintln!(
                    "position {pos} layer {il}: {} vs {} cells",
                    cpu_cells.len(),
                    cells.len()
                );
            }
            if let Some(cpu_scores) = traces.get(&format!("indexer_score-{il}"))
                && cpu_scores.len() == scores.len()
            {
                let scale = cpu_scores
                    .iter()
                    .fold(0f32, |a, &b| a.max(b.abs()))
                    .max(1e-30);
                let mut worst = 0f32;
                for (&d, &c) in scores.iter().zip(cpu_scores) {
                    worst = worst.max((d - c).abs() / scale);
                }
                score_worst = score_worst.max(worst);
                score_checks += 1;
            }
        }
    }
    eprintln!(
        "synthetic indexer cells: {cell_checks} checked, {cell_mismatches} mismatched; \
         {score_checks} score sets, worst {score_worst:e}"
    );
    eprintln!(
        "HIP qwen4 full synthetic (PLE + QSA): worst relative {worst:e}, {} QSA selections",
        model.debug_qsa_calls()
    );
    assert_eq!(model.device_layers(), 4);
    assert!(
        model.debug_qsa_calls() >= 1,
        "the QSA selection path never ran past the dense width"
    );
    assert!(cell_checks >= 2, "the indexer cell sets were not compared");
    assert_eq!(cell_mismatches, 0, "device and CPU cells must agree");
    assert!(worst < 2e-1, "worst {worst:e}");
    drop(set);
    let _ = std::fs::remove_file(&p);
}

fn hip_or_skip() -> bool {
    if std::env::var("STRATA_TEST_HIP").is_ok_and(|v| v == "0") || !Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return false;
    }
    true
}

/// Runs `tokens` through one model and returns the logits of every position and the recorded QSA selections.
fn run(
    set: &GgufSet,
    context: usize,
    host: bool,
    tokens: &[u32],
) -> (Vec<Vec<f32>>, Vec<strata_hip::model4::Selection4>, usize) {
    let hip = Hip::open().expect("hip");
    let mask = plan_layers(set, context, u64::MAX / 2).expect("plan");
    let mut model = HipQwen4::load_split(hip, set, context, &mask).expect("hip qwen4");
    model.debug_host_selection(host);
    model.debug_record_selections(true);
    let mut logits = Vec::with_capacity(tokens.len());
    let mut selections = Vec::new();
    for &tok in tokens {
        logits.push(model.forward(tok).expect("hip forward"));
        // keep the recorded selections of the sparse positions only (the dense ones record nothing)
        selections.extend(model.debug_last_selections().iter().cloned());
    }
    (logits, selections, model.debug_qsa_calls())
}

fn compare(
    label: &str,
    (ratio, width): (usize, usize),
    dev: (&[Vec<f32>], &[strata_hip::model4::Selection4], usize),
    host: (&[Vec<f32>], &[strata_hip::model4::Selection4], usize),
) {
    let (dl, ds, dcalls) = dev;
    let (hl, hs, hcalls) = host;
    assert_eq!(dl.len(), hl.len());
    let mut logit_diff = 0usize;
    for (a, b) in dl.iter().zip(hl) {
        assert_eq!(a.len(), b.len());
        logit_diff += a
            .iter()
            .zip(b)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count();
    }
    assert_eq!(dcalls, hcalls, "{label}: the same number of selections");
    assert_eq!(ds.len(), hs.len(), "{label}: recorded selections");
    let mut cell_diff = 0usize;
    let mut score_diff = 0usize;
    let mut cpu_diff = 0usize;
    for (d, h) in ds.iter().zip(hs) {
        assert_eq!((d.layer, d.pos), (h.layer, h.pos));
        if d.cells != h.cells {
            cell_diff += 1;
        }
        if d.scores
            .iter()
            .zip(&h.scores)
            .any(|(x, y)| x.to_bits() != y.to_bits())
            || d.scores.len() != h.scores.len()
        {
            score_diff += 1;
        }
        // the device cells are the CPU's selection over the same scores (the reference function, not a re-run)
        if d.cells != selection(&d.scores, d.pos + 1, ratio, width) {
            cpu_diff += 1;
        }
    }
    eprintln!(
        "{label}: {} positions, {} selections; logits differing elements {logit_diff}, cell sets differing {cell_diff}, \
         score sets differing {score_diff}, device cells differing from the CPU function {cpu_diff}",
        dl.len(),
        ds.len()
    );
    assert_eq!(
        logit_diff, 0,
        "{label}: device and host selection must give bit-identical logits"
    );
    assert_eq!(cell_diff, 0, "{label}: the cell sets must be identical");
    assert_eq!(score_diff, 0, "{label}: the block scores must be identical");
    assert_eq!(
        cpu_diff, 0,
        "{label}: the device cells must be the CPU's selection"
    );
}

// Both tests use `ratio = 4`; the width is `top_k + ratio - 1`.
const RATIO: usize = 4;

fn cfg(top_k: usize) -> Cfg4 {
    Cfg4 {
        ple_layer: Some(2),
        ple_type: GgmlType::F32,
        index_ratio: RATIO,
        index_heads: 2,
        index_dim: 32,
        index_top_k: top_k,
        index_tensors: true,
        ..Cfg4::base(81, Kinds4::a(), GgmlType::Bf16)
    }
}

fn write_model(c: &Cfg4, tag: &str) -> std::path::PathBuf {
    let p = std::env::temp_dir().join(format!(
        "strata-qwen4-device-select-{tag}-{}.gguf",
        std::process::id()
    ));
    std::fs::write(&p, qwen4::write(c)).unwrap();
    p
}

// covers S19-R111
#[test]
fn the_device_selection_gives_the_host_selection_logits_in_the_dense_and_sparse_range() {
    if !hip_or_skip() {
        return;
    }
    // `top_k = 4`, `ratio = 4`: width 7; from position 7 on the layers select
    let c = cfg(4);
    let p = write_model(&c, "small");
    let set = GgufSet::open(&p).unwrap();
    let tokens: Vec<u32> = (0..40u32).map(|i| (i * 37 + 11) % 90).collect();
    let (dl, ds, dc) = run(&set, 64, false, &tokens);
    let (hl, hs, hc) = run(&set, 64, true, &tokens);
    assert!(
        dc >= 8,
        "the selection path must run past the width: {dc} selections"
    );
    assert!(
        ds.iter().all(|s| s.cells.len() == 7),
        "every selection is the width"
    );
    compare("top_k 4", (RATIO, 7), (&dl, &ds, dc), (&hl, &hs, hc));
    drop(set);
    let _ = std::fs::remove_file(&p);
}

// covers S19-R111
#[test]
fn the_device_selection_gives_the_host_selection_logits_past_the_2051_cell_budget() {
    if !hip_or_skip() {
        return;
    }
    // `top_k = 2048`, `ratio = 4`: width 2051. Positions 0..2050 are dense; 2051 is the first position with 2052 cells.
    let c = cfg(2048);
    let p = write_model(&c, "budget");
    let set = GgufSet::open(&p).unwrap();
    let tokens: Vec<u32> = (0..2060u32).map(|i| (i * 37 + 11) % 90).collect();
    let (dl, ds, dc) = run(&set, 2064, false, &tokens);
    let (hl, hs, hc) = run(&set, 2064, true, &tokens);
    assert!(
        dc >= 9,
        "the sparse layers select at the positions past the budget: {dc}"
    );
    assert!(
        ds.iter().all(|s| s.cells.len() == 2051),
        "every selection is the 2051-cell width"
    );
    assert!(
        ds.iter().any(|s| s.pos >= 2051),
        "a selection past the budget ran"
    );
    compare(
        "top_k 2048 (2060 tokens)",
        (RATIO, 2051),
        (&dl, &ds, dc),
        (&hl, &hs, hc),
    );
    drop(set);
    let _ = std::fs::remove_file(&p);
}
