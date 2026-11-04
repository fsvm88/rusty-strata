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

/// One run of the synthetic model: the logits of every position, the recorded QSA selections (when `record` is on) and
/// the number of QSA selections. `split` puts layer 0 on the CPU, the layer split the real pack runs under the 6 GB cap:
/// then the per-token path serves every position (the token-batched path needs every layer on the device), including
/// the positions at the width.
struct Run {
    logits: Vec<Vec<f32>>,
    selections: Vec<strata_hip::model4::Selection4>,
    calls: usize,
}

fn run(
    set: &GgufSet,
    context: usize,
    host: bool,
    record: bool,
    split: bool,
    tokens: &[u32],
) -> Run {
    let hip = Hip::open().expect("hip");
    let mut mask = plan_layers(set, context, u64::MAX / 2).expect("plan");
    if split {
        mask[0] = false;
    }
    let mut model = HipQwen4::load_split(hip, set, context, &mask).expect("hip qwen4");
    assert_eq!(
        model.device_layers(),
        mask.iter().filter(|&&m| m).count(),
        "the device runs the layers the mask names"
    );
    model.debug_host_selection(host);
    model.debug_record_selections(record);
    let mut logits = Vec::with_capacity(tokens.len());
    let mut selections = Vec::new();
    for &tok in tokens {
        logits.push(model.forward(tok).expect("hip forward"));
        if record {
            selections.extend(model.debug_last_selections().iter().cloned());
        }
    }
    Run {
        logits,
        selections,
        calls: model.debug_qsa_calls(),
    }
}

/// The logits of two runs are the same bits at every position and element; returns the count of differing elements.
fn logit_diffs(dev: &Run, host: &Run) -> usize {
    assert_eq!(dev.logits.len(), host.logits.len());
    let mut diff = 0usize;
    for (a, b) in dev.logits.iter().zip(&host.logits) {
        assert_eq!(a.len(), b.len());
        diff += a
            .iter()
            .zip(b)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count();
    }
    diff
}

/// The device and host selections agree: the same cells and scores, and the device cells are the CPU's selection over
/// the same scores (`strata_engine::qsa::selection`, the reference function). Returns the mismatch counts.
fn selection_diffs(ratio: usize, width: usize, dev: &Run, host: &Run) -> (usize, usize, usize) {
    assert_eq!(dev.calls, host.calls, "the same number of selections");
    assert_eq!(dev.selections.len(), host.selections.len());
    let (mut cells, mut scores, mut cpu) = (0usize, 0usize, 0usize);
    for (d, h) in dev.selections.iter().zip(&host.selections) {
        assert_eq!((d.layer, d.pos), (h.layer, h.pos));
        if d.cells != h.cells {
            cells += 1;
        }
        if d.scores.len() != h.scores.len()
            || d.scores
                .iter()
                .zip(&h.scores)
                .any(|(x, y)| x.to_bits() != y.to_bits())
        {
            scores += 1;
        }
        if d.cells != selection(&d.scores, d.pos + 1, ratio, width) {
            cpu += 1;
        }
    }
    (cells, scores, cpu)
}

// covers S19-R111
#[test]
fn the_device_selection_gives_the_host_selection_logits_in_the_dense_and_sparse_range() {
    if !hip_or_skip() {
        return;
    }
    // `top_k = 4`, `ratio = 4`: width 7; from position 7 on the sparse layers select
    let c = cfg(4);
    let p = write_model(&c, "small");
    let set = GgufSet::open(&p).unwrap();
    let tokens: Vec<u32> = (0..40u32).map(|i| (i * 37 + 11) % 90).collect();
    for split in [false, true] {
        // the shipped default (recording off) must give the host's logits
        let dev = run(&set, 64, false, false, split, &tokens);
        let host = run(&set, 64, true, false, split, &tokens);
        let diff = logit_diffs(&dev, &host);
        // and the recorded pass checks the cells and scores
        let dev_r = run(&set, 64, false, true, split, &tokens);
        let host_r = run(&set, 64, true, true, split, &tokens);
        let diff_r = logit_diffs(&dev_r, &host_r);
        let (cells, scores, cpu) = selection_diffs(RATIO, 7, &dev_r, &host_r);
        eprintln!(
            "top_k 4 split {split}: {} positions; logits differing elements {diff} (recording off), {diff_r} (recording on); \
             selections {} (calls {}), differing cell sets {cells}, score sets {scores}, device cells differing from the CPU {cpu}",
            tokens.len(),
            dev_r.selections.len(),
            dev_r.calls
        );
        assert!(
            dev_r.calls >= 8,
            "the selection path must run past the width: {}",
            dev_r.calls
        );
        assert!(
            dev_r.selections.iter().all(|s| s.cells.len() == 7),
            "every selection is the width"
        );
        assert_eq!(
            diff, 0,
            "split {split}: device and host selection give bit-identical logits"
        );
        assert_eq!(diff_r, 0, "split {split}: and with recording on");
        assert_eq!(
            (cells, scores, cpu),
            (0, 0, 0),
            "split {split}: cells and scores agree with the host and the CPU"
        );
    }
    drop(set);
    let _ = std::fs::remove_file(&p);
}

// covers S19-R111
#[test]
fn the_device_selection_gives_the_host_selection_logits_past_the_2051_cell_budget() {
    if !hip_or_skip() {
        return;
    }
    // `top_k = 2048`, `ratio = 4`: width 2051. Position 2050 has 2051 cells (dense, not selected); 2051 is the first
    // position with 2052 cells, and the split run reaches position 2050 on the per-token path too.
    let c = cfg(2048);
    let p = write_model(&c, "budget");
    let set = GgufSet::open(&p).unwrap();
    let tokens: Vec<u32> = (0..2060u32).map(|i| (i * 37 + 11) % 90).collect();
    for split in [true, false] {
        let dev = run(&set, 2064, false, false, split, &tokens);
        let host = run(&set, 2064, true, false, split, &tokens);
        let diff = logit_diffs(&dev, &host);
        let dev_r = run(&set, 2064, false, true, split, &tokens);
        let host_r = run(&set, 2064, true, true, split, &tokens);
        let diff_r = logit_diffs(&dev_r, &host_r);
        let (cells, scores, cpu) = selection_diffs(RATIO, 2051, &dev_r, &host_r);
        eprintln!(
            "top_k 2048 split {split}: {} tokens; logits differing elements {diff} (recording off), {diff_r} (recording on); \
             selections {} (calls {}), differing cell sets {cells}, score sets {scores}, device cells differing from the CPU {cpu}",
            tokens.len(),
            dev_r.selections.len(),
            dev_r.calls
        );
        assert!(
            dev_r.calls >= 9,
            "the sparse layers select past the budget: {}",
            dev_r.calls
        );
        assert!(
            dev_r.selections.iter().all(|s| s.cells.len() == 2051),
            "every selection is the 2051-cell width"
        );
        assert!(
            dev_r.selections.iter().any(|s| s.pos >= 2051),
            "a selection past the budget ran"
        );
        assert_eq!(
            diff, 0,
            "split {split}: device and host selection give bit-identical logits"
        );
        assert_eq!(diff_r, 0, "split {split}: and with recording on");
        assert_eq!(
            (cells, scores, cpu),
            (0, 0, 0),
            "split {split}: cells and scores agree with the host and the CPU"
        );
    }
    drop(set);
    let _ = std::fs::remove_file(&p);
}
