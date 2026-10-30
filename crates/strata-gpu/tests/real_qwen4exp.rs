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
//! runs first and is dropped before the hybrid loads, so only one model is resident at a time.
mod common;

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use common::{gpu_or_skip, rel_err};
use strata_engine::model4::{Qwen4Exp, SeqState4};
use strata_gguf::GgufSet;
use strata_gpu::{EngineOptions, Hybrid4Engine, Split};

/// The device budget of every load in this file (S19-R096): 12800 MiB, the same as the qwen3moe run (S19-R082).
const BUDGET: u64 = 12800 << 20;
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
/// S19-R083 (c): the device error may be this many times the CPU's own noise-floor sample.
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
            budget: BUDGET,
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
        delta <= BUDGET,
        "card memory after the load rose {} MiB, over the budget of {} MiB",
        delta / MIB,
        BUDGET / MIB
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
        BUDGET / MIB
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
        delta_peak <= BUDGET,
        "peak card memory over the run rose {} MiB, over the budget of {} MiB",
        delta_peak / MIB,
        BUDGET / MIB
    );
    // S19-R083 (c) in the form of the qwen3moe run: the device's worst error against the CPU's own noise floor.
    assert!(
        worst.0 <= NOISE_FACTOR * cpu_noise_worst,
        "device worst rel err {:.3e} (at {}) exceeds {NOISE_FACTOR}x the CPU noise floor {cpu_noise_worst:.3e}",
        worst.0,
        worst.1
    );
}

/// The decode timing protocol (S19-R096): one row per configuration.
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
            budget: BUDGET,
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
        loaded_used.saturating_sub(base) <= BUDGET,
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
