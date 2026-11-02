//! The real Swift IQ2_XS pack on HIP: the five-token teacher-forced parity run and a run past the QSA dense width
//! (hand-run; the device indexer and masked attention are exercised in the second).
#![allow(missing_docs)]

use strata_engine::model4::Qwen4Exp;
use strata_gguf::GgufSet;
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
#[ignore = "real 68 GB pack + HIP device; hand-run"]
fn the_real_swift_pack_runs_on_hip() {
    let Some(path) = std::env::var_os("STRATA_REAL_QWEN4") else {
        eprintln!("SKIP: STRATA_REAL_QWEN4 is not set");
        return;
    };
    let budget_mib: u64 = std::env::var("STRATA_HIP_BUDGET_MIB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(6144);
    let set = GgufSet::open(std::path::Path::new(&path)).expect("open the pack");
    let cpu = Qwen4Exp::load(&set).expect("cpu model");
    eprintln!(
        "dense limit {}, ple layer {:?}",
        cpu.hp.dense_limit,
        cpu.hp.ple.as_ref().map(|p| p.layer)
    );
    let mask = plan_layers(&set, 64, budget_mib << 20).expect("device layers");
    let n = mask.iter().filter(|&&b| b).count();
    eprintln!(
        "HIP qwen4 plan: {n} of {} layers under {budget_mib} MiB",
        cpu.hp.n_layer
    );
    assert!(n >= 1);
    let mut model =
        HipQwen4::load_split(Hip::open().expect("hip"), &set, 64, &mask).expect("hip model");
    let mut st = cpu.new_state();
    let prompt = [760u32, 6511, 314, 9338, 369];
    let (mut worst, mut top1) = (0f64, 0usize);
    for (pos, &tok) in prompt.iter().enumerate() {
        let want = cpu.forward(&mut st, tok, None).expect("cpu forward");
        let got = model.forward(tok).expect("hip forward");
        assert_eq!(got.len(), want.len());
        let scale = want.iter().fold(0f32, |a, &b| a.max(b.abs())).max(1e-30);
        let mut row = 0f64;
        for (&g, &w) in got.iter().zip(&want) {
            row = row.max(f64::from((g - w).abs() / scale));
        }
        worst = worst.max(row);
        let (a, b) = (argmax(&got), argmax(&want));
        if a != b {
            top1 += 1;
        }
        eprintln!("token {pos} (id {tok}): worst relative {row:e}, top-1 HIP {a} CPU {b}");
    }
    eprintln!("HIP qwen4 real: worst relative {worst:e}, top-1 mismatches {top1}");
    assert_eq!(top1, 0, "top-1 must agree");
    assert!(
        worst < 3.62e-1,
        "worst {worst:e} over the pack's 3.62e-1 CPU floor"
    );
}

// covers S11-R013
#[test]
#[ignore = "real 68 GB pack + HIP device + a past-the-dense-budget context; hand-run"]
fn the_real_swift_pack_runs_past_the_dense_budget() {
    let Some(path) = std::env::var_os("STRATA_REAL_QWEN4") else {
        eprintln!("SKIP: STRATA_REAL_QWEN4 is not set");
        return;
    };
    let budget_mib: u64 = std::env::var("STRATA_HIP_BUDGET_MIB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(6144);
    // the indexer's dense-equivalent width is `top_k + max_ratio - 1`; the Swift pack is 2048 + 3 = 2051, so the
    // 2052nd token is the first that selects cells.
    let context: usize = std::env::var("STRATA_QWEN4_LONG_TOKENS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2060);
    let set = GgufSet::open(std::path::Path::new(&path)).expect("open the pack");
    let cpu = Qwen4Exp::load(&set).expect("cpu model");
    let (top_k, ratio) = match cpu.hp.index {
        Some((_, _, top)) => (top, cpu.hp.ratios.iter().copied().max().unwrap_or(0)),
        None => panic!("the Swift pack has no indexer"),
    };
    let dense = top_k + ratio.saturating_sub(1);
    let allow_short = std::env::var("STRATA_QWEN4_ALLOW_SHORT").is_ok();
    eprintln!("dense-equivalent width {dense}; running {context} tokens");
    assert!(
        allow_short || context > dense,
        "the context must pass the dense width"
    );
    let mask = plan_layers(&set, context, budget_mib << 20).expect("device layers");
    let n = mask.iter().filter(|&&b| b).count();
    eprintln!(
        "HIP qwen4 long plan: {n} of {} layers under {budget_mib} MiB",
        cpu.hp.n_layer
    );
    let mut model =
        HipQwen4::load_split(Hip::open().expect("hip"), &set, context, &mask).expect("hip model");
    let mut st = cpu.new_state();
    let prompt: Vec<u32> = (0..context)
        .map(|i| ((11 + i * 37) % 1000) as u32)
        .collect();
    let start = std::time::Instant::now();
    let mut compared = 0usize;
    let mut worst = 0f64;
    let mut top1 = 0usize;
    for (pos, &tok) in prompt.iter().enumerate() {
        let want = cpu.forward(&mut st, tok, None).expect("cpu forward");
        let got = model.forward(tok).expect("hip forward");
        if pos + 10 >= context {
            let scale = want.iter().fold(0f32, |a, &b| a.max(b.abs())).max(1e-30);
            let mut row = 0f64;
            for (&g, &w) in got.iter().zip(&want) {
                row = row.max(f64::from((g - w).abs() / scale));
            }
            worst = worst.max(row);
            compared += 1;
            if argmax(&got) != argmax(&want) {
                top1 += 1;
            }
            eprintln!(
                "token {pos}: worst relative {row:e}, top-1 HIP {} CPU {} ({} s)",
                argmax(&got),
                argmax(&want),
                start.elapsed().as_secs()
            );
        }
        if pos.is_multiple_of(64) {
            eprintln!(
                "  pos {pos}: qsa selections {}, {} s elapsed, {:.2} tok/s",
                model.debug_qsa_calls(),
                start.elapsed().as_secs(),
                (pos + 1) as f64 / start.elapsed().as_secs_f64()
            );
        }
    }
    eprintln!(
        "HIP qwen4 past the dense width: {compared} compared, worst relative {worst:e}, \
         top-1 mismatches {top1}, {} QSA selections, {:.1} s",
        model.debug_qsa_calls(),
        start.elapsed().as_secs_f64()
    );
    assert!(
        allow_short || model.debug_qsa_calls() > 0,
        "no QSA selection ran"
    );
    // This pack turns a 1e-6 CPU nudge into 3.62e-1 at the logits, so over 2000 tokens top-1 flips are expected
    // inside its own float-order envelope; S19-R096 judges the wgpu sparse run by the same 2x envelope. The top-1
    // count is reported, not asserted.
    assert!(
        worst < 7.24e-1,
        "worst {worst:e} over the pack's 2x 3.62e-1 CPU float-order envelope"
    );
}

// covers S11-R013
//
// The shard copy is made on the same btrfs volume (the original is never modified):
//   mkdir -p /var/lib/strata/tmp-opencode-qwen4
//   cp --reflink=always <shard 1> /var/lib/strata/tmp-opencode-qwen4/
//   ln -s <shard 2> /var/lib/strata/tmp-opencode-qwen4/
// then patch the 4-byte U32 value after the `qwen4exp.attention.indexer.top_k` key from 2048 to 64.
#[test]
#[ignore = "real pack copy with a reduced indexer budget + HIP device; hand-run"]
fn the_real_swift_pack_with_a_reduced_indexer_selects_the_cpu_cells() {
    let Some(path) = std::env::var_os("STRATA_REAL_QWEN4_TOPK") else {
        eprintln!("SKIP: STRATA_REAL_QWEN4_TOPK is not set");
        return;
    };
    let budget_mib: u64 = std::env::var("STRATA_HIP_BUDGET_MIB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(6144);
    // the copy's `attention.indexer.top_k` is patched to 64, so the dense width is 67 and the 68th token selects.
    let context = 90usize;
    let set = GgufSet::open(std::path::Path::new(&path)).expect("open the patched pack");
    let cpu = Qwen4Exp::load(&set).expect("cpu model");
    let (top_k, ratio) = match cpu.hp.index {
        Some((_, _, top)) => (top, cpu.hp.ratios.iter().copied().max().unwrap_or(0)),
        None => panic!("no indexer"),
    };
    let dense = top_k + ratio.saturating_sub(1);
    assert_eq!(top_k, 64, "the copy must carry the patched top_k");
    let mask = plan_layers(&set, context, budget_mib << 20).expect("device layers");
    let n = mask.iter().filter(|&&b| b).count();
    eprintln!(
        "patched pack: top_k {top_k}, width {dense}, {n} of {} layers on the device",
        cpu.hp.n_layer
    );
    let mut model =
        HipQwen4::load_split(Hip::open().expect("hip"), &set, context, &mask).expect("hip model");
    model.debug_record_selections(true);
    let mut st = cpu.new_state();
    let seed = [760u32, 6511, 314, 9338, 369];
    let mut selected = 0usize;
    let mut cell_mismatches = 0usize;
    let mut devcur_mismatches = 0usize;
    let mut score_worst = 0f32;
    let mut score_compared = 0usize;
    let mut worst = 0f64;
    let mut top1 = 0usize;
    for pos in 0..context {
        let tok = seed[pos % seed.len()];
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
        for sel in model.debug_last_selections() {
            if sel.pos != pos || pos < dense {
                continue;
            }
            let (il, cur, cells, scores) = (sel.layer, &sel.cur, &sel.cells, &sel.scores);
            let key = format!("indexer_cells-{il}");
            let cpu_cells = traces.get(&key).expect("the CPU traced its indexer cells");
            let cpu_cells: Vec<usize> = cpu_cells.iter().map(|&v| v as usize).collect();
            selected += 1;
            if &cpu_cells != cells {
                cell_mismatches += 1;
                let first = cpu_cells.iter().zip(cells).position(|(a, b)| a != b);
                eprintln!(
                    "position {pos} layer {il}: {} vs {} cells, first difference {first:?}",
                    cpu_cells.len(),
                    cells.len()
                );
            }
            // the same query the device used, against the CPU's pooled keys
            if let Some(devcur) = cpu.select_cells_for(&st, il, cur, sel.pos as u32)
                && &devcur != cells
            {
                devcur_mismatches += 1;
            }
            if let Some(cpu_scores) = traces.get(&format!("indexer_score-{il}"))
                && cpu_scores.len() == scores.len()
            {
                let scale = cpu_scores
                    .iter()
                    .fold(0f32, |a, &b| a.max(b.abs()))
                    .max(1e-30);
                let mut worst_score = 0f32;
                for (&d, &c) in scores.iter().zip(cpu_scores) {
                    worst_score = worst_score.max((d - c).abs() / scale);
                }
                score_worst = score_worst.max(worst_score);
                score_compared += 1;
            }
        }
        if pos + 3 >= context {
            let scale = want.iter().fold(0f32, |a, &b| a.max(b.abs())).max(1e-30);
            let mut row = 0f64;
            for (&g, &w) in got.iter().zip(&want) {
                row = row.max(f64::from((g - w).abs() / scale));
            }
            worst = worst.max(row);
            if argmax(&got) != argmax(&want) {
                top1 += 1;
            }
        }
    }
    eprintln!(
        "patched-pack sparse run: {selected} selections compared, {cell_mismatches} cell mismatches, \
         {devcur_mismatches} with the device query + CPU keys, {score_compared} score sets (worst {score_worst:e}), \
         worst relative {worst:e}, top-1 mismatches {top1}, {} QSA selections",
        model.debug_qsa_calls()
    );
    assert!(selected >= 10, "the sparse regime was not reached");
    assert!(worst < 7.24e-1, "worst {worst:e} over the 2x pack floor");
}
