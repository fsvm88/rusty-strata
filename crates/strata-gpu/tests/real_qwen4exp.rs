//! Real-file run of the qwen4exp hybrid engine (spec S19-R096, G6g): the first shard named by `STRATA_REAL_QWEN4EXP`
//! (the Swift IQ2_XS pack, mmap'd) under a 12800 MiB budget with `Split::Auto` and a 700 MiB reserve. Two tests, both
//! `#[ignore]`d and skipped with a note when the variable is unset. Run them by hand, in release, one at a time:
//!
//! ```text
//! STRATA_REAL_QWEN4EXP=/var/lib/strata/Strata-data/models/swift-IQ2_XS/Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf \
//!   cargo test --release -p strata-gpu --test real_qwen4exp -- --ignored --nocapture --test-threads=1 --exact real_qwen4exp_parity
//! ```
//!
//! `real_qwen4exp_parity` is teacher forced: the CPU engine (`Qwen4Exp`) picks the greedy tokens of three raw prompts of
//! token ids (no tokenizer), and the hybrid engine is fed the same tokens and compared feed by feed. The CPU reference
//! runs first and is dropped before the hybrid loads, so only one model is resident at a time. **Asserted** (S19-R083
//! as revised): argmax disagreements only inside the flip bound and the VRAM budget; the logit distance,
//! the 5e-2 cap and the CPU noise-floor envelope are printed, not asserted.
mod common;

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use common::{gpu_or_skip, rel_err};
use strata_engine::model::LayerState;
use strata_engine::model4::{Qwen4Exp, SeqState4};
use strata_engine::slotfile::Slot;
use strata_gguf::GgufSet;
use strata_gpu::{EngineOptions, Hybrid4Engine, Split};

/// The device budget of every load in this file (S19-R096): 12800 MiB, the same as the qwen3moe run (S19-R082).
const BUDGET: u64 = 12800 << 20;

/// The device budget of a run: `STRATA_REAL_BUDGET_MIB` when set, else [`BUDGET`]. The test cap is
/// 6 GB, so a hand run can lower this without changing the test; the default keeps the historical 12800 MiB.
fn budget() -> u64 {
    std::env::var("STRATA_REAL_BUDGET_MIB")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .map_or(BUDGET, |mib| mib << 20)
}
/// The reserve `Split::Auto` keeps free on the card (the engine's default, S19-R063, D11).
const RESERVE: u64 = 700 << 20;
const MIB: u64 = 1 << 20;
/// KV capacity in cells, the dense limit of the engine at most (S19-R094): the parity run and the bench stay well inside.
const KV_WANT: usize = 64;
/// Raw prompts of the parity run: consecutive small token ids (the point is the numerics, not the text).
const PROMPT_STARTS: [u32; 3] = [1000, 1003, 1007];
/// Tokens per parity prompt.
const PROMPT_LEN: usize = 10;
/// Teacher-forced greedy feeds after each parity prompt (the CPU's own choices).
const PARITY_GEN: usize = 6;
/// The bench prompt (the first parity prompt) and its greedy tokens.
const BENCH_PROMPT: usize = 10;
const BENCH_GEN: usize = 12;
/// The S19-R056 quantised cap: printed as informational only (S19-R083).
const CAP: f64 = 5e-2;
/// The soft bound above which a feed is counted (printed, not asserted).
const SOFT: f64 = 2e-2;
/// S19-R083 (c): the factor the reported envelope uses, device error over the CPU's own noise-floor sample.
/// **Reported, not asserted** criterion revision (the user chose (a)+(b), S19-R083).
const NOISE_FACTOR: f64 = 2.0;
/// S19-R083 (c): the relative perturbation of every CPU layer input that gives the noise floor.
const NOISE_EPS: f32 = 1e-6;

fn real_path(test: &str) -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("STRATA_REAL_QWEN4EXP") {
        Some(PathBuf::from(p))
    } else {
        eprintln!("SKIP {test}: STRATA_REAL_QWEN4EXP is not set");
        None
    }
}

fn open(path: &Path) -> GgufSet {
    let set = GgufSet::open(path).expect("open the real file");
    set.check_complete().expect("the file is complete");
    set
}

/// The card's used device memory (sysfs, card-wide: other clients count), `None` when unreadable.
fn vram_used(bus: &str) -> Option<u64> {
    if bus.is_empty() || bus.contains('/') {
        return None;
    }
    std::fs::read_to_string(
        Path::new("/sys/bus/pci/devices")
            .join(bus)
            .join("mem_info_vram_used"),
    )
    .ok()?
    .trim()
    .parse()
    .ok()
}

/// Waits (bounded) until the card's used memory is back near `base`, so the next load does not overlap a dropped stack.
fn wait_released(bus: &str, base: u64) {
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        let used = vram_used(bus).expect("vram_used readable");
        if used <= base + 256 * MIB {
            println!(
                "released: card used {} MiB, baseline {} MiB",
                used / MIB,
                base / MIB
            );
            return;
        }
        assert!(
            Instant::now() < deadline,
            "device memory did not return to the baseline: used {} MiB, baseline {} MiB",
            used / MIB,
            base / MIB
        );
        std::thread::sleep(Duration::from_millis(200));
    }
}

/// The two largest logits with their ids (the lower id wins a tie, as `strata_engine::sampler`).
fn top2(x: &[f32]) -> ((u32, f32), (u32, f32)) {
    let (mut b, mut bv) = (0usize, f32::NEG_INFINITY);
    let (mut s, mut sv) = (0usize, f32::NEG_INFINITY);
    for (i, &v) in x.iter().enumerate() {
        if v > bv {
            s = b;
            sv = bv;
            b = i;
            bv = v;
        } else if v > sv {
            s = i;
            sv = v;
        }
    }
    ((b as u32, bv), (s as u32, sv))
}

fn greedy(x: &[f32]) -> u32 {
    top2(x).0.0
}

fn max_abs(x: &[f32]) -> f64 {
    x.iter().fold(0f64, |m, &v| m.max(f64::from(v.abs())))
}

/// Deterministic uniform noise in [-1, 1) (a seeded LCG; no crate needed).
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 40) as f32 / (1u64 << 23) as f32) - 1.0
    }
}

/// One CPU step through the split API (`embed`, `forward_layers` one layer at a time, `head`, `advance`). With `noise`,
/// every layer input is multiplied by `1 + eps * u` first (S19-R083 (c)); without it, the result is `forward`.
fn cpu_chain(
    model: &Qwen4Exp<'_>,
    st: &mut SeqState4,
    token: u32,
    mut noise: Option<(&mut Lcg, f32)>,
) -> Vec<f32> {
    let mut x = model.embed(st, token, None).expect("cpu embed");
    for l in 0..model.hp.n_layer {
        if let Some((rng, eps)) = noise.as_mut() {
            for v in x.iter_mut() {
                *v *= 1.0 + *eps * rng.next();
            }
        }
        model
            .forward_layers(st, &mut x, l..l + 1, token, None)
            .expect("cpu layer");
    }
    let logits = model.head(&x, None).expect("cpu head");
    model.advance(st, token);
    logits
}

/// The CPU reference of one prompt: the tokens fed (the prompt, then the CPU's greedy choices), the logits after each
/// feed, and the noise-floor sample of each feed (S19-R083 (c)).
struct CpuRun {
    feeds: Vec<u32>,
    logits: Vec<Vec<f32>>,
    /// The CPU's own relative logit error under the `NOISE_EPS` perturbation, per feed.
    noise: Vec<f64>,
    /// The split-API chain against `forward` on the same feeds (sanity of the reference).
    chain_vs_forward: f64,
}

/// Runs `prompt` then `n_gen` greedy tokens on the CPU engine, from a fresh state (the reset of the hybrid engine is
/// separate). The clean chain and the perturbed chain are both fed the same tokens.
fn cpu_reference(model: &Qwen4Exp<'_>, prompt: &[u32], n_gen: usize, rng: &mut Lcg) -> CpuRun {
    let mut st = model.new_state();
    let mut clean = model.new_state();
    let mut noisy = model.new_state();
    let total = prompt.len() + n_gen;
    let mut run = CpuRun {
        feeds: Vec::with_capacity(total),
        logits: Vec::with_capacity(total),
        noise: Vec::with_capacity(total),
        chain_vs_forward: 0.0,
    };
    for i in 0..total {
        let feed = if i < prompt.len() {
            prompt[i]
        } else {
            greedy(&run.logits[i - 1])
        };
        let want = model.forward(&mut st, feed, None).expect("cpu forward");
        let c = cpu_chain(model, &mut clean, feed, None);
        let n = cpu_chain(model, &mut noisy, feed, Some((&mut *rng, NOISE_EPS)));
        run.chain_vs_forward = run.chain_vs_forward.max(rel_err(&c, &want));
        run.noise.push(rel_err(&n, &c));
        run.feeds.push(feed);
        run.logits.push(want);
    }
    run
}

/// The hybrid engine's card-usage sampling: the peak of the sysfs reading over the run, in bytes.
struct Peak {
    bus: String,
    peak: u64,
}

impl Peak {
    fn sample(&mut self) {
        if let Some(v) = vram_used(&self.bus) {
            self.peak = self.peak.max(v);
        }
    }
}

// covers S19-R096
#[test]
#[ignore = "real file: set STRATA_REAL_QWEN4EXP; run by hand, release, one at a time"]
fn real_qwen4exp_parity() {
    let test = "real_qwen4exp_parity";
    let Some(path) = real_path(test) else { return };
    let Some(gpu) = gpu_or_skip(test) else { return };
    let set = open(&path);
    let bus = gpu.info().device_pci_bus_id.clone();
    println!("adapter: {} ({:?})", gpu.info().name, gpu.info().backend);

    // The CPU reference first, then drop it: only one of the two models is resident at a time.
    let cpu = Qwen4Exp::load(&set).expect("cpu engine");
    let vocab = cpu.hp.n_vocab;
    let dense_limit = cpu.hp.dense_limit;
    let n_layer = cpu.hp.n_layer;
    assert!(
        vocab > (PROMPT_STARTS[2] as usize) + PROMPT_LEN,
        "vocabulary {vocab} is too small for the parity prompts"
    );
    let kv = KV_WANT.min(dense_limit);
    println!(
        "model: qwen4exp, {n_layer} layers, vocab {vocab}, dense limit {dense_limit}; KV capacity {kv} cells"
    );
    let mut rng = Lcg(0x5EED_0096);
    let mut runs = Vec::new();
    for &start in &PROMPT_STARTS {
        let prompt: Vec<u32> = (start..start + PROMPT_LEN as u32).collect();
        runs.push(cpu_reference(&cpu, &prompt, PARITY_GEN, &mut rng));
    }
    drop(cpu);
    let cpu_noise_worst = runs
        .iter()
        .flat_map(|r| r.noise.iter().copied())
        .fold(0f64, f64::max);
    let chain_vs_forward = runs.iter().fold(0f64, |m, r| m.max(r.chain_vs_forward));
    println!(
        "CPU reference: {} prompts of {PROMPT_LEN} + {PARITY_GEN} teacher-forced feeds; noise floor (eps {NOISE_EPS:.0e}) worst {cpu_noise_worst:.3e}; split-API chain vs forward worst {chain_vs_forward:.3e}",
        runs.len()
    );

    // The hybrid engine under Auto, with the card baseline read before the load.
    let base = vram_used(&bus).expect("vram_used readable before the load");
    let t0 = Instant::now();
    let mut hy = Hybrid4Engine::load_with(
        &gpu,
        &set,
        EngineOptions {
            budget: budget(),
            kv_capacity: kv,
        },
        Split::Auto,
        &gpu,
        RESERVE,
    )
    .expect("hybrid load under the 12800 MiB budget");
    let load_ms = t0.elapsed().as_secs_f64() * 1e3;
    let k = hy.split_k();
    let plan_mib = hy.device_plan().total() / MIB;
    let p = hy.placement();
    let loaded_used = vram_used(&bus).expect("vram_used readable after the load");
    let delta = loaded_used.saturating_sub(base);
    println!(
        "placement: K={k} of {n_layer} layers on the device (free {} MiB, limit {} MiB, reserve {} MiB, OOM retries {}); device plan {plan_mib} MiB; load {load_ms:.0} ms; card used after load {} MiB (delta {} MiB)",
        p.free.map_or(0, |f| f / MIB),
        p.limit / MIB,
        p.reserve / MIB,
        p.retries,
        loaded_used / MIB,
        delta / MIB
    );
    assert!(
        k > 0,
        "the parity run needs a device prefix: K is 0 under the budget"
    );
    assert!(
        delta <= budget(),
        "card memory after the load rose {} MiB, over the budget of {} MiB",
        delta / MIB,
        budget() / MIB
    );
    let mut peak = Peak {
        bus: bus.clone(),
        peak: loaded_used,
    };

    let mut worst = (0f64, String::new());
    let mut agree = 0usize;
    let mut disagreements: Vec<String> = Vec::new();
    let mut violations: Vec<String> = Vec::new();
    let mut over_cap = 0usize;
    let mut above_soft = 0usize;
    let mut feeds = 0usize;
    for (pi, run) in runs.iter().enumerate() {
        hy.reset();
        for (i, (&feed, want)) in run.feeds.iter().zip(&run.logits).enumerate() {
            let (dev_tok, got) = hy.step_logits(feed).expect("hybrid step");
            peak.sample();
            assert!(
                got.iter().all(|v| v.is_finite()),
                "prompt {pi} feed {i}: non-finite device logits"
            );
            feeds += 1;
            let rel = rel_err(&got, want);
            let phase = if i < PROMPT_LEN { "prompt" } else { "gen" };
            let at = format!("prompt {pi} feed {i} ({phase})");
            if rel > worst.0 {
                worst = (rel, at.clone());
            }
            if rel > CAP {
                over_cap += 1;
            }
            if rel > SOFT {
                above_soft += 1;
            }
            let ((cpu_tok, top), (second, second_v)) = top2(want);
            if dev_tok == cpu_tok {
                agree += 1;
                continue;
            }
            // The flip bound of real_file.rs (S19-R083 (a)): a disagreement must sit inside 2 * rel * max|logit|.
            let gap = f64::from(top - second_v);
            let bound = 2.0 * rel * max_abs(want);
            let line = format!(
                "{at}: device {dev_tok} vs CPU {cpu_tok}; CPU top-2 {cpu_tok} ({top:.4}) and {second} ({second_v:.4}), gap {gap:.4e}, flip bound {bound:.4e}; device logits of the two: {:.4} and {:.4}; rel {rel:.3e}",
                got[cpu_tok as usize], got[second as usize],
            );
            if gap > bound {
                violations.push(line.clone());
            }
            disagreements.push(line);
        }
    }
    let delta_peak = peak.peak.saturating_sub(base);
    println!(
        "parity: {feeds} feeds; argmax agree {agree}, disagree {}; worst rel err (norm-wise, device vs CPU) {:.3e} at {}; over the {CAP:.0e} cap: {over_cap}; over the soft {SOFT:.0e}: {above_soft}; CPU noise floor worst {cpu_noise_worst:.3e}",
        disagreements.len(),
        worst.0,
        worst.1
    );
    for line in &disagreements {
        println!("DISAGREE {line}");
    }
    println!(
        "VRAM: K={k}, plan {plan_mib} MiB, measured delta after load {} MiB, peak delta over the run {} MiB (budget {} MiB)",
        delta / MIB,
        delta_peak / MIB,
        budget() / MIB
    );

    drop(hy);
    drop(gpu);
    wait_released(&bus, base);

    assert!(
        violations.is_empty(),
        "argmax disagreements outside the flip bound:\n{}",
        violations.join("\n")
    );
    assert!(
        delta_peak <= budget(),
        "peak card memory over the run rose {} MiB, over the budget of {} MiB",
        delta_peak / MIB,
        budget() / MIB
    );
    // S19-R083 (c): reported, not asserted (the criterion was revised: (a) and (b) are asserted; the
    // end-to-end logit distance and the 5e-2 cap are printed as evidence).
    println!(
        "S19-R083 (c) reported (not asserted): device {:.3e} (at {}) against the CPU noise floor {cpu_noise_worst:.3e} ({:.2}x, factor bound {NOISE_FACTOR}x)",
        worst.0,
        worst.1,
        worst.0 / cpu_noise_worst
    );
}

/// Bit patterns of a logit row (the device's own save/reload path must be bit-for-bit, S19-R104).
fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

/// Tests of the sparse (QSA) and slot paths on the real pack (S19-R104/R110/R112), past the dense budget.
///
/// The Swift pack's `indexer.top_k` is 2048 and its widest compress ratio 4, so the dense-equivalent length is 2051
/// cells: the run feeds 2052 prefix tokens (one cell past it), then two suffix tokens, on the CPU engine and on the
/// hybrid engine. The device slot (its conv, recurrent, KV, PLE and indexer state) is saved after the prefix, restored
/// into the same engine, and the suffix is bit-for-bit the live suffix. The slot after the whole run is bound to the
/// CPU model and its indexer keys are compared with the CPU state's (the real-file check of the BF16 indexer
/// projections). Parity with the CPU engine is reported, not asserted at the device's usual tight bound: this pack
/// amplifies a 1e-6 nudge to 3.6e-1 at 10 tokens, and this run is 2054 tokens long; the honest reference is the CPU's
/// local noise floor at the same context, sampled here for the first suffix token.
// covers S19-R104
// covers S19-R110
// covers S19-R112
#[test]
#[ignore = "real file: set STRATA_REAL_QWEN4EXP; run by hand, release, one at a time (about 30 min)"]
fn real_qwen4exp_sparse() {
    let test = "real_qwen4exp_sparse";
    let Some(path) = real_path(test) else { return };
    let Some(gpu) = gpu_or_skip(test) else { return };
    let set = open(&path);
    let bus = gpu.info().device_pci_bus_id.clone();
    println!("adapter: {} ({:?})", gpu.info().name, gpu.info().backend);

    let cpu = Qwen4Exp::load(&set).expect("cpu engine");
    let (_, dim, top_k) = cpu.hp.index.expect("the pack's indexer");
    let n_layer = cpu.hp.n_layer;
    let ratios = cpu.hp.ratios.clone();
    let max_ratio = ratios.iter().copied().max().unwrap_or(0);
    assert!(max_ratio > 0, "no sparse layer in the pack");
    assert_eq!(
        cpu.hp.dense_limit,
        usize::MAX,
        "the CPU must run past the dense budget"
    );
    let width = top_k + max_ratio - 1;
    let n_prefix = width + 1;
    let suffix = [7777u32, 8888];
    let tokens: Vec<u32> = (0..n_prefix).map(|i| 1000 + (i % 13) as u32).collect();
    println!(
        "model: qwen4exp, {} layers, indexer dim {dim} top_k {top_k}, widest ratio {max_ratio}, dense budget {width} cells; run {} + {} tokens",
        n_layer,
        n_prefix,
        suffix.len()
    );

    // The CPU reference: the prefix, the two suffix feeds, and the local noise floor at the sparse context.
    let t0 = Instant::now();
    let mut st = cpu.new_state();
    for &t in &tokens {
        cpu.forward(&mut st, t, None).expect("cpu prefix");
    }
    let prefix_state = st.clone();
    let mut want = Vec::with_capacity(suffix.len());
    for &t in &suffix {
        want.push(cpu.forward(&mut st, t, None).expect("cpu suffix"));
    }
    let cpu_secs = t0.elapsed().as_secs_f64();
    let mut rng = Lcg(0x5EED_1130);
    let mut nudged = prefix_state.clone();
    let n = cpu_chain(&cpu, &mut nudged, suffix[0], Some((&mut rng, NOISE_EPS)));
    let noise = rel_err(&n, &want[0]);
    let mut clean = prefix_state.clone();
    let c = cpu_chain(&cpu, &mut clean, suffix[0], None);
    let chain_err = rel_err(&c, &want[0]);
    println!(
        "CPU: {n_prefix} prefix tokens in {cpu_secs:.0} s ({:.2} tok/s); local noise floor (eps {NOISE_EPS:.0e}) {noise:.3e}; chain vs forward {chain_err:.3e}",
        n_prefix as f64 / cpu_secs
    );
    drop(cpu);

    // The hybrid engine, its prefix and suffix, and the slot round trip.
    let base = vram_used(&bus).expect("vram_used readable before the load");
    let kv = n_prefix + suffix.len() + 8;
    let t0 = Instant::now();
    let mut hy = Hybrid4Engine::load_with(
        &gpu,
        &set,
        EngineOptions {
            budget: budget(),
            kv_capacity: kv,
        },
        Split::Auto,
        &gpu,
        RESERVE,
    )
    .expect("hybrid load");
    let load_ms = t0.elapsed().as_secs_f64() * 1e3;
    let k = hy.split_k();
    let plan_mib = hy.device_plan().total() / MIB;
    let loaded_used = vram_used(&bus).expect("vram_used readable after the load");
    println!(
        "device: K={k} of {} layers, plan {plan_mib} MiB, load {load_ms:.0} ms, card delta {} MiB (budget {} MiB)",
        n_layer,
        loaded_used.saturating_sub(base) / MIB,
        budget() / MIB
    );
    assert!(k > 0, "no layer on the device: nothing to test");
    let sparse_on_device = ratios[..k].iter().any(|&r| r > 0);
    assert!(
        sparse_on_device,
        "no sparse layer is on the device: K={k} is too small"
    );

    let t0 = Instant::now();
    let mut last_prefix = Vec::new();
    for (i, &t) in tokens.iter().enumerate() {
        let (_, logits) = hy.step_logits(t).expect("device prefix");
        if i + 1 == tokens.len() {
            last_prefix = logits;
        }
    }
    let dev_prefix_secs = t0.elapsed().as_secs_f64();
    println!(
        "device: {n_prefix} prefix tokens ({} of them sparse) in {dev_prefix_secs:.0} s ({:.2} tok/s)",
        n_prefix.saturating_sub(width),
        n_prefix as f64 / dev_prefix_secs
    );
    let slot_prefix = hy.slot_bytes(&last_prefix).expect("prefix slot");
    assert!(
        last_prefix.iter().all(|v| v.is_finite()),
        "non-finite device logits"
    );

    let mut live_suffix = Vec::new();
    for &t in &suffix {
        live_suffix.push(hy.step_logits(t).expect("device suffix").1);
    }
    let slot_end = hy
        .slot_bytes(live_suffix.last().expect("a suffix"))
        .expect("end slot");

    hy.reset();
    let (ids_back, stored) = hy.load_slot(&slot_prefix).expect("load the prefix slot");
    assert_eq!(ids_back, tokens, "restored ids");
    assert_eq!(bits(&stored), bits(&last_prefix), "restored logits");
    assert_eq!(hy.positions(), n_prefix, "restored position");
    let mut restored = Vec::new();
    for &t in &suffix {
        restored.push(hy.step_logits(t).expect("restored suffix").1);
    }
    for (i, (got, want)) in restored.iter().zip(&live_suffix).enumerate() {
        assert_eq!(
            bits(got),
            bits(want),
            "restored suffix {i} differs from the live one"
        );
    }
    assert_eq!(
        hy.slot_bytes(restored.last().expect("a suffix"))
            .expect("resave"),
        slot_end,
        "the resave after a restore differs"
    );
    println!(
        "slot: {n_prefix} tokens (past the {width}-cell budget) restored and {} suffix tokens bit-equal; {n_prefix}-token slot {} KiB",
        suffix.len(),
        slot_prefix.len() / 1024
    );

    // The CPU comparison (reported; see the test's comment on the pack's chaos).
    let agree = live_suffix
        .iter()
        .zip(&want)
        .filter(|(got, want)| greedy(got) == greedy(want))
        .count();
    let mut worst = (0f64, 0usize);
    for (i, (got, want)) in live_suffix.iter().zip(&want).enumerate() {
        let rel = rel_err(got, want);
        if rel > worst.0 {
            worst = (rel, i);
        }
    }
    println!(
        "sparse parity: {} suffix tokens, argmax agree {agree}; worst rel err {:.3e} at suffix {}; CPU local noise floor {noise:.3e}",
        suffix.len(),
        worst.0,
        worst.1
    );

    let peak = vram_used(&bus).expect("vram_used readable at the end");
    println!(
        "VRAM: K={k}, plan {plan_mib} MiB, peak delta over the run {} MiB (budget {} MiB)",
        peak.saturating_sub(base) / MIB,
        budget() / MIB
    );
    assert!(
        peak.saturating_sub(base) <= budget(),
        "card memory rose {} MiB over the budget of {} MiB",
        peak.saturating_sub(base) / MIB,
        budget() / MIB
    );
    drop(hy);
    wait_released(&bus, base);

    // The saved session, bound to the CPU model: its indexer keys against the CPU's own, first cells and whole run.
    let cpu = Qwen4Exp::load(&set).expect("cpu engine again");
    let back = Slot::decode(&slot_end, &set.model_id().to_string())
        .expect("decode the slot")
        .into_qwen4(&cpu)
        .expect("bind the slot to the CPU model");
    assert_eq!(
        back.pos as usize,
        n_prefix + suffix.len(),
        "the slot's position"
    );
    let first_cells = 16usize;
    let first_blocks = 2usize;
    let (mut raw_first, mut raw_all, mut pooled_first, mut pooled_all) = (0f64, 0f64, 0f64, 0f64);
    let mut sparse_layers = 0usize;
    for il in 0..cpu.hp.n_layer {
        let (LayerState::Attn(a), LayerState::Attn(b)) = (&st.layers[il], &back.layers[il]) else {
            continue;
        };
        if a.index.dim == 0 {
            continue;
        }
        sparse_layers += 1;
        let raw_n = (first_cells * dim).min(a.index.raw.len());
        raw_first = raw_first.max(rel_err(&b.index.raw[..raw_n], &a.index.raw[..raw_n]));
        raw_all = raw_all.max(rel_err(&b.index.raw, &a.index.raw));
        let pooled_n = (first_blocks * dim).min(a.index.pooled.len());
        pooled_first = pooled_first.max(rel_err(
            &b.index.pooled[..pooled_n],
            &a.index.pooled[..pooled_n],
        ));
        pooled_all = pooled_all.max(rel_err(&b.index.pooled, &a.index.pooled));
    }
    println!(
        "indexer caches against the CPU state: {sparse_layers} sparse layers; raw keys first {first_cells} cells {raw_first:.2e}, all cells {raw_all:.2e}; pooled keys first {first_blocks} blocks {pooled_first:.2e}, all blocks {pooled_all:.2e}"
    );
}

/// The Decode timing protocol (S19-R096): one row per configuration.
struct Row {
    label: String,
    k: String,
    load_ms: f64,
    plan_mib: u64,
    peak_delta_mib: Option<u64>,
    decode_ms: f64,
    prompt_ms: f64,
    out: Vec<u32>,
}

/// One greedy stepper of the bench: the hybrid engine (with its card sampling) or the CPU engine.
trait Stepper {
    fn reset(&mut self);
    /// One token in, the engine's greedy token out.
    fn step(&mut self, token: u32) -> u32;
}

struct HybStepper<'h, 'a> {
    hy: &'h mut Hybrid4Engine<'a>,
    peak: Peak,
}

impl Stepper for HybStepper<'_, '_> {
    fn reset(&mut self) {
        self.hy.reset();
    }
    fn step(&mut self, token: u32) -> u32 {
        let (next, _) = self.hy.step_logits(token).expect("hybrid step");
        self.peak.sample();
        next
    }
}

struct CpuStepper<'m, 'a> {
    model: &'m Qwen4Exp<'a>,
    st: SeqState4,
}

impl Stepper for CpuStepper<'_, '_> {
    fn reset(&mut self) {
        self.st = self.model.new_state();
    }
    fn step(&mut self, token: u32) -> u32 {
        greedy(
            &self
                .model
                .forward(&mut self.st, token, None)
                .expect("cpu forward"),
        )
    }
}

/// One timed run: the prompt fed token by token, then `n_gen` greedy tokens (the engine's own greedy token).
struct Run {
    prompt_ns: u128,
    decode_ns: u128,
    out: Vec<u32>,
}

fn timed(s: &mut dyn Stepper, prompt: &[u32], n_gen: usize) -> Run {
    s.reset();
    let t0 = Instant::now();
    let mut next = 0u32;
    for &t in prompt {
        next = s.step(t);
    }
    let prompt_ns = t0.elapsed().as_nanos();
    let mut out = Vec::with_capacity(n_gen);
    let t1 = Instant::now();
    for _ in 0..n_gen {
        out.push(next);
        next = s.step(next);
    }
    Run {
        prompt_ns,
        decode_ns: t1.elapsed().as_nanos(),
        out,
    }
}

/// One hybrid configuration, with its own `Gpu`, dropped and waited for before the next (S19-R096).
fn hybrid_row(label: &str, set: &GgufSet, prompt: &[u32], kv: usize, split: Split) -> Option<Row> {
    let gpu = gpu_or_skip(label)?;
    let bus = gpu.info().device_pci_bus_id.clone();
    let base = vram_used(&bus).expect("vram_used readable");
    let t0 = Instant::now();
    let mut hy = Hybrid4Engine::load_with(
        &gpu,
        set,
        EngineOptions {
            budget: budget(),
            kv_capacity: kv,
        },
        split,
        &gpu,
        RESERVE,
    )
    .expect("hybrid load");
    let load_ms = t0.elapsed().as_secs_f64() * 1e3;
    let k = hy.split_k();
    let plan_mib = hy.device_plan().total() / MIB;
    let loaded_used = vram_used(&bus).expect("vram_used readable");
    assert!(
        loaded_used.saturating_sub(base) <= budget(),
        "{label}: card memory after the load rose {} MiB, over the budget",
        loaded_used.saturating_sub(base) / MIB
    );
    let mut s = HybStepper {
        hy: &mut hy,
        peak: Peak {
            bus: bus.clone(),
            peak: loaded_used,
        },
    };
    let _warm = timed(&mut s, prompt, 4);
    let r1 = timed(&mut s, prompt, BENCH_GEN);
    let r2 = timed(&mut s, prompt, BENCH_GEN);
    let peak_delta_mib = s.peak.peak.saturating_sub(base) / MIB;
    drop(s);
    drop(hy);
    drop(gpu);
    wait_released(&bus, base);
    let mean = |a: u128, b: u128| (a + b) as f64 / 2.0;
    Some(Row {
        label: label.to_owned(),
        k: k.to_string(),
        load_ms,
        plan_mib,
        peak_delta_mib: Some(peak_delta_mib),
        decode_ms: mean(r1.decode_ns, r2.decode_ns) / 1e6 / BENCH_GEN as f64,
        prompt_ms: mean(r1.prompt_ns, r2.prompt_ns) / 1e6 / prompt.len() as f64,
        out: r1.out,
    })
}

// covers S19-R096
#[test]
#[ignore = "real file: set STRATA_REAL_QWEN4EXP; run by hand, release, one at a time"]
fn bench_qwen4exp_decode() {
    let test = "bench_qwen4exp_decode";
    let Some(path) = real_path(test) else { return };
    let set = open(&path);
    let prompt: Vec<u32> = (PROMPT_STARTS[0]..PROMPT_STARTS[0] + BENCH_PROMPT as u32).collect();
    let dense_limit = Qwen4Exp::load(&set)
        .expect("cpu engine (dense limit)")
        .hp
        .dense_limit;
    let kv = KV_WANT.min(dense_limit);
    println!(
        "bench prompt: {BENCH_PROMPT} token ids from {}, {BENCH_GEN} greedy tokens after it, 1 warm-up (4 tokens) and 2 timed runs; KV capacity {kv}",
        PROMPT_STARTS[0]
    );

    // Auto first: its K sets the other device rows (K/2 and 0).
    let Some(auto) = hybrid_row("auto", &set, &prompt, kv, Split::Auto) else {
        return;
    };
    let k_auto: usize = auto.k.parse().expect("K is a number");
    let mut rows = vec![auto];
    let half = k_auto / 2;
    rows.push(
        hybrid_row(
            &format!("layers {half}"),
            &set,
            &prompt,
            kv,
            Split::Layers(half),
        )
        .expect("device"),
    );
    rows.push(hybrid_row("layers 0", &set, &prompt, kv, Split::Layers(0)).expect("device"));

    // The CPU reference (the engine's own forward), after the device rows are dropped.
    let cpu = Qwen4Exp::load(&set).expect("cpu engine");
    let mut cs = CpuStepper {
        model: &cpu,
        st: cpu.new_state(),
    };
    let _warm = timed(&mut cs, &prompt, 4);
    let c1 = timed(&mut cs, &prompt, BENCH_GEN);
    let c2 = timed(&mut cs, &prompt, BENCH_GEN);
    let mean = |a: u128, b: u128| (a + b) as f64 / 2.0;
    rows.push(Row {
        label: "cpu".into(),
        k: "-".into(),
        load_ms: 0.0,
        plan_mib: 0,
        peak_delta_mib: None,
        decode_ms: mean(c1.decode_ns, c2.decode_ns) / 1e6 / BENCH_GEN as f64,
        prompt_ms: mean(c1.prompt_ns, c2.prompt_ns) / 1e6 / BENCH_PROMPT as f64,
        out: c1.out.clone(),
    });

    // Greedy tokens are compared against the CPU row for information only: a mismatch inside the flip bound is
    // expected to be a near-tie, and the bound is checked by `real_qwen4exp_parity` on the logits.
    let reference = rows.last().expect("cpu row").out.clone();
    println!(
        "BENCH config          K   load_ms  plan_MiB  peak_dMiB  prompt_ms/tok  decode_ms/tok  tok/s  same_as_cpu"
    );
    for r in &rows {
        let same = if r.out == reference {
            "yes".to_owned()
        } else {
            let at = r
                .out
                .iter()
                .zip(&reference)
                .position(|(a, b)| a != b)
                .map_or_else(|| "len".to_owned(), |i| format!("first diff at {i}"));
            format!("no ({at})")
        };
        println!(
            "BENCH {:<16} {:>3} {:>9.0} {:>9} {:>10} {:>14.1} {:>14.1} {:>6.2}  {same}",
            r.label,
            r.k,
            r.load_ms,
            r.plan_mib,
            r.peak_delta_mib
                .map_or_else(|| "-".to_owned(), |v| v.to_string()),
            r.prompt_ms,
            r.decode_ms,
            1e3 / r.decode_ms,
        );
    }
}
