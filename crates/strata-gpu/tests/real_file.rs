//! Real-file run (spec S19-R079..R082): the qwen3moe Q4_K_M file named by `STRATA_REAL_QWEN3MOE` on the device, under a
//! 13312 MiB budget with `Split::Auto`, teacher forced against the CPU engine (`real_qwen3moe_corpus`), and decode timing
//! (`bench_qwen3moe_decode`). Both are `#[ignore]`d and skip with a note when the variable is unset. Run them by hand, in
//! release, one at a time:
//!
//! ```text
//! STRATA_REAL_QWEN3MOE=/data/rusty-strata-models/Qwen3-30B-A3B-Q4_K_M.gguf \
//!   cargo test --release -p strata-gpu --test real_file -- --ignored --nocapture --test-threads=1 --exact real_qwen3moe_corpus
//! ```
mod common;

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use common::{gpu_or_skip, rel_err};
use serde_json::json;
use strata_engine::model::SeqState;
use strata_engine::qwen3moe::Qwen3Moe;
use strata_gguf::GgufSet;
use strata_gpu::{EngineOptions, Gpu, HybridEngine, Spec, Split};
use strata_template::ChatTemplate;
use strata_tok::Tokenizer;

/// The device budget of every load in this file (S19-R082).
const BUDGET: u64 = 13312 << 20;
const MIB: u64 = 1 << 20;
/// KV capacity in cells: the longest sequence is the templated prompt plus its 32 steps, well inside this.
const KV: usize = 128;
/// Generated tokens after each raw prompt (S19-R079).
const GEN: usize = 24;
/// Generated tokens after the templated prompt (the server run's length, S19-R079).
const GEN_TEMPLATED: usize = 32;
/// The S19-R056 quantised cap, and the soft bound above which a step is counted (not asserted).
const CAP: f64 = 5e-2;
const SOFT: f64 = 2e-2;

const RAW: [&str; 6] = [
    "The capital of France is",
    "List three prime numbers greater than 50.",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.",
    "Water boils at a temperature of",
    "In the year 1969, the first",
    "Translate to German: The cat sleeps on the sofa.",
];
const CHAT_USER: &str = "List three prime numbers greater than 50.";
const BENCH_TEXT: &str =
    "The history of the Roman Empire spans many centuries, from its founding as a small city-state";
const BENCH_PROMPT: usize = 16;
const BENCH_GEN: usize = 32;

fn real_path(test: &str) -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("STRATA_REAL_QWEN3MOE") {
        Some(PathBuf::from(p))
    } else {
        eprintln!("SKIP {test}: STRATA_REAL_QWEN3MOE is not set");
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

/// Parity bookkeeping over one run.
#[derive(Default)]
struct Tally {
    feeds: usize,
    agree: usize,
    /// Every disagreement, with its gap and bound (printed; the flip rule is checked on each).
    disagreements: Vec<String>,
    flip_violations: Vec<String>,
    cap_violations: Vec<String>,
    above_soft: Vec<String>,
    max_rel: f64,
    max_rel_at: String,
    /// The largest device card usage seen (sysfs), in bytes.
    peak_used: u64,
}

/// Teacher-forced run of one prompt on both engines (S19-R079). Feeds the prompt, then `gen` tokens, each the CPU
/// engine's greedy token; compares the logits of every step.
// covers S19-R079
// The index is the feed position (prompt tokens first, then the CPU's greedy tokens), so the range loop is intended.
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn run_prompt(
    label: &str,
    gpu: &Gpu,
    hy: &mut HybridEngine<'_>,
    cpu: &Qwen3Moe<'_>,
    tok: &Tokenizer,
    bus: &str,
    ids: &[u32],
    n_gen: usize,
    t: &mut Tally,
) {
    hy.reset();
    let mut st: SeqState = cpu.new_state();
    let l = ids.len();
    let text = |id: u32| tok.token_text(id).unwrap_or("?").to_owned();
    let mut feed = ids[0];
    let mut cpu_next = 0u32;
    for i in 0..l + n_gen {
        if i > 0 {
            feed = if i < l { ids[i] } else { cpu_next };
        }
        let phase = if i < l { "prompt" } else { "gen" };
        let want = cpu.forward(&mut st, feed).expect("cpu forward");
        let (dev_tok, got) = hy.step_logits(gpu, feed).expect("hybrid step");
        if let Some(v) = vram_used(bus) {
            t.peak_used = t.peak_used.max(v);
        }
        assert!(
            got.iter().all(|v| v.is_finite()),
            "{label} feed {i}: non-finite device logits"
        );
        let rel = rel_err(&got, &want);
        let at = format!("{label} feed {i} ({phase})");
        if rel > t.max_rel {
            t.max_rel = rel;
            t.max_rel_at = at.clone();
        }
        if rel > CAP {
            t.cap_violations
                .push(format!("{at}: rel {rel:.3e} over the cap {CAP:.0e}"));
        }
        if rel > SOFT {
            t.above_soft.push(format!("{at}: rel {rel:.3e}"));
        }
        let ((cpu_tok, top), (second, second_v)) = top2(&want);
        cpu_next = cpu_tok;
        t.feeds += 1;
        if dev_tok == cpu_tok {
            t.agree += 1;
            continue;
        }
        let gap = f64::from(top - second_v);
        let bound = 2.0 * rel * max_abs(&want);
        let line = format!(
            "{at}: device {dev_tok} {:?} vs CPU {cpu_tok} {:?}; CPU top-2 {cpu_tok} ({top:.4}) and {second} {:?} ({second_v:.4}), gap {gap:.4e}, flip bound 2*rel*max|logit| {bound:.4e}; device logits of the two: {:.4} and {:.4}; rel {rel:.3e}",
            text(dev_tok),
            text(cpu_tok),
            text(second),
            got[cpu_tok as usize],
            got[second as usize],
        );
        if gap > bound {
            t.flip_violations.push(line.clone());
        }
        t.disagreements.push(line);
    }
}

// covers S19-R079, S19-R082
#[test]
#[ignore = "real file: set STRATA_REAL_QWEN3MOE; run by hand, release, one at a time"]
fn real_qwen3moe_corpus() {
    let test = "real_qwen3moe_corpus";
    let Some(path) = real_path(test) else { return };
    let Some(gpu) = gpu_or_skip(test) else { return };
    let set = open(&path);
    let tok = Tokenizer::from_gguf(&set).expect("tokenizer");
    let template = ChatTemplate::from_gguf(&set).expect("chat template");
    let cpu = Qwen3Moe::load(&set).expect("cpu engine");
    let bus = gpu.info().device_pci_bus_id.clone();
    println!("adapter: {} ({:?})", gpu.info().name, gpu.info().backend);

    let spec = Spec::from_set(&set).expect("spec");
    let n = spec.layers.len();
    println!("model: qwen3moe, {n} layers, vocab {}", spec.n_vocab);
    let plans: Vec<String> = (0..=n)
        .map(|k| format!("K={k}:{}", spec.plan_prefix(KV, k).total() / MIB))
        .collect();
    println!("plan_prefix(K) in MiB (S19-R063): {}", plans.join(" "));

    let base = vram_used(&bus).expect("vram_used readable before the load");
    println!("baseline card used: {} MiB", base / MIB);
    let mut hy = HybridEngine::load(
        &gpu,
        &set,
        EngineOptions {
            budget: BUDGET,
            kv_capacity: KV,
        },
        Split::Auto,
    )
    .expect("hybrid load under the 13312 MiB budget");
    let p = hy.placement();
    let loaded_used = vram_used(&bus).expect("vram_used readable after the load");
    let plan = hy.device_plan().total();
    println!(
        "placement: K={} of {n} layers on the device (free {} MiB, limit {} MiB, reserve {} MiB, OOM retries {}); device plan {} MiB; card used after load {} MiB (delta {} MiB)",
        p.k,
        p.free.map_or(0, |f| f / MIB),
        p.limit / MIB,
        p.reserve / MIB,
        p.retries,
        plan / MIB,
        loaded_used / MIB,
        loaded_used.saturating_sub(base) / MIB
    );
    assert!(
        loaded_used.saturating_sub(base) <= BUDGET,
        "card memory after the load rose {} MiB, over the budget of {} MiB",
        loaded_used.saturating_sub(base) / MIB,
        BUDGET / MIB
    );

    let mut t = Tally {
        peak_used: loaded_used,
        ..Tally::default()
    };
    for (i, text) in RAW.iter().enumerate() {
        let ids = tok.encode(text, true).expect("encode");
        let label = format!("raw {i}");
        let before = t.disagreements.len();
        run_prompt(&label, &gpu, &mut hy, &cpu, &tok, &bus, &ids, GEN, &mut t);
        println!(
            "{label}: {:?}, {} tokens, {} disagreements so far (this prompt: {})",
            text,
            ids.len(),
            t.disagreements.len(),
            t.disagreements.len() - before
        );
    }

    let ctx = json!({
        "messages": [{"role": "user", "content": CHAT_USER}],
        "tools": null,
        "add_generation_prompt": true,
        "bos_token": tok.bos_id().and_then(|i| tok.token_text(i)).unwrap_or(""),
        "eos_token": tok.eos_id().and_then(|i| tok.token_text(i)).unwrap_or(""),
    });
    let rendered = template.render(&ctx).expect("render the chat template");
    println!("templated prompt text: {rendered:?}");
    let ids = tok
        .encode(&rendered, true)
        .expect("encode the templated prompt");
    let before = t.disagreements.len();
    run_prompt(
        "templated",
        &gpu,
        &mut hy,
        &cpu,
        &tok,
        &bus,
        &ids,
        GEN_TEMPLATED,
        &mut t,
    );
    println!(
        "templated: {} prompt tokens, {} disagreements (this prompt: {})",
        ids.len(),
        t.disagreements.len(),
        t.disagreements.len() - before
    );

    println!(
        "--- S19-R079 report: K={}, {} feeds, {} agree, {} disagree",
        p.k,
        t.feeds,
        t.agree,
        t.disagreements.len()
    );
    for line in &t.disagreements {
        println!("DISAGREE {line}");
    }
    println!(
        "worst logit rel err {:.3e} at {} (cap {CAP:.0e}); steps above {SOFT:.0e}: {}",
        t.max_rel,
        t.max_rel_at,
        t.above_soft.len()
    );
    for line in &t.above_soft {
        println!("ABOVE SOFT {line}");
    }
    println!(
        "peak card used {} MiB, delta from baseline {} MiB (budget {} MiB)",
        t.peak_used / MIB,
        t.peak_used.saturating_sub(base) / MIB,
        BUDGET / MIB
    );
    assert!(
        t.peak_used.saturating_sub(base) <= BUDGET,
        "card memory peak rose {} MiB over the baseline, over the budget of {} MiB",
        t.peak_used.saturating_sub(base) / MIB,
        BUDGET / MIB
    );
    assert!(
        t.flip_violations.is_empty(),
        "argmax disagreements outside the flip bound:\n{}",
        t.flip_violations.join("\n")
    );
    assert!(
        t.cap_violations.is_empty(),
        "logit relative error over the cap:\n{}",
        t.cap_violations.join("\n")
    );
}

/// The decode timing protocol (S19-R080): one row per configuration.
struct Row {
    label: String,
    k: String,
    load_ms: f64,
    plan_mib: u64,
    peak_delta_mib: Option<u64>,
    prompt_ms: f64,
    decode_ms: f64,
    out: Vec<u32>,
}

/// One timed run: the prompt fed token by token, then `gen` greedy tokens.
struct Run {
    prompt_ns: u128,
    decode_ns: u128,
    out: Vec<u32>,
}

trait Stepper {
    fn reset(&mut self);
    fn step(&mut self, token: u32) -> Vec<f32>;
    fn sample(&mut self) {}
}

struct DevStepper<'g, 'a> {
    gpu: &'g Gpu,
    hy: HybridEngine<'a>,
    bus: String,
    peak: u64,
}

impl Stepper for DevStepper<'_, '_> {
    fn reset(&mut self) {
        self.hy.reset();
    }
    fn step(&mut self, token: u32) -> Vec<f32> {
        self.hy.step_logits(self.gpu, token).expect("hybrid step").1
    }
    fn sample(&mut self) {
        if let Some(v) = vram_used(&self.bus) {
            self.peak = self.peak.max(v);
        }
    }
}

struct CpuStepper<'m, 'a> {
    model: &'m Qwen3Moe<'a>,
    st: SeqState,
}

impl Stepper for CpuStepper<'_, '_> {
    fn reset(&mut self) {
        self.st = self.model.new_state();
    }
    fn step(&mut self, token: u32) -> Vec<f32> {
        self.model
            .forward(&mut self.st, token)
            .expect("cpu forward")
    }
}

fn timed(s: &mut dyn Stepper, prompt: &[u32], n_gen: usize) -> Run {
    s.reset();
    let t0 = Instant::now();
    let mut last = Vec::new();
    for &t in prompt {
        last = s.step(t);
        s.sample();
    }
    let prompt_ns = t0.elapsed().as_nanos();
    let mut next = greedy(&last);
    let mut out = Vec::with_capacity(n_gen);
    let t1 = Instant::now();
    for _ in 0..n_gen {
        out.push(next);
        let l = s.step(next);
        s.sample();
        next = greedy(&l);
    }
    Run {
        prompt_ns,
        decode_ns: t1.elapsed().as_nanos(),
        out,
    }
}

/// One device configuration, with its own `Gpu`, dropped and waited for before the next (S19-R080, S19-R082).
fn device_row(label: &str, set: &GgufSet, prompt: &[u32], split: Split) -> Option<Row> {
    let gpu = gpu_or_skip(label)?;
    let bus = gpu.info().device_pci_bus_id.clone();
    let base = vram_used(&bus).expect("vram_used readable");
    let t0 = Instant::now();
    let hy = HybridEngine::load(
        &gpu,
        set,
        EngineOptions {
            budget: BUDGET,
            kv_capacity: KV,
        },
        split,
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
    let mut s = DevStepper {
        gpu: &gpu,
        hy,
        bus: bus.clone(),
        peak: loaded_used,
    };
    let _warm = timed(&mut s, prompt, 4);
    let r1 = timed(&mut s, prompt, BENCH_GEN);
    let r2 = timed(&mut s, prompt, BENCH_GEN);
    let peak = s.peak;
    drop(s);
    drop(gpu);
    wait_released(&bus, base);
    let mean = |a: u128, b: u128| (a + b) as f64 / 2.0;
    Some(Row {
        label: label.to_owned(),
        k: k.to_string(),
        load_ms,
        plan_mib,
        peak_delta_mib: Some(peak.saturating_sub(base) / MIB),
        prompt_ms: mean(r1.prompt_ns, r2.prompt_ns) / 1e6 / prompt.len() as f64,
        decode_ms: mean(r1.decode_ns, r2.decode_ns) / 1e6 / BENCH_GEN as f64,
        out: r1.out,
    })
}

// covers S19-R080, S19-R082
#[test]
#[ignore = "real file: set STRATA_REAL_QWEN3MOE; run by hand, release, one at a time"]
fn bench_qwen3moe_decode() {
    let test = "bench_qwen3moe_decode";
    let Some(path) = real_path(test) else { return };
    let set = open(&path);
    let tok = Tokenizer::from_gguf(&set).expect("tokenizer");
    let ids = tok.encode(BENCH_TEXT, true).expect("encode");
    assert!(
        ids.len() >= BENCH_PROMPT,
        "the bench sentence has {} tokens",
        ids.len()
    );
    let prompt = &ids[..BENCH_PROMPT];
    println!(
        "bench prompt: {BENCH_PROMPT} tokens, {BENCH_GEN} greedy tokens after it, 2 timed runs after 1 warm-up"
    );

    let mut rows = Vec::new();
    rows.push(device_row("auto", &set, prompt, Split::Auto).expect("device"));
    for k in [24usize, 12, 0] {
        rows.push(
            device_row(&format!("layers {k}"), &set, prompt, Split::Layers(k)).expect("device"),
        );
    }

    let cpu = Qwen3Moe::load(&set).expect("cpu engine");
    let mut cs = CpuStepper {
        model: &cpu,
        st: cpu.new_state(),
    };
    let r1 = timed(&mut cs, prompt, BENCH_GEN);
    let r2 = timed(&mut cs, prompt, BENCH_GEN);
    let mean = |a: u128, b: u128| (a + b) as f64 / 2.0;
    rows.push(Row {
        label: "cpu".into(),
        k: "-".into(),
        load_ms: 0.0,
        plan_mib: 0,
        peak_delta_mib: None,
        prompt_ms: mean(r1.prompt_ns, r2.prompt_ns) / 1e6 / BENCH_PROMPT as f64,
        decode_ms: mean(r1.decode_ns, r2.decode_ns) / 1e6 / BENCH_GEN as f64,
        out: r1.out.clone(),
    });

    let reference = rows.last().expect("cpu row").out.clone();
    println!(
        "BENCH config        K   load_ms  plan_MiB  peak_dMiB  prompt_ms/tok  decode_ms/tok  tok/s  same_as_cpu"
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
            "BENCH {:<14} {:>3} {:>9.0} {:>9} {:>10} {:>14.1} {:>14.1} {:>6.2}  {same}",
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
