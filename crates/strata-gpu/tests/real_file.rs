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

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use common::real_layer::{self, Dims, RefCache, RefLayer};
use common::{gpu_or_skip, rel_err};
use serde_json::json;
use strata_engine::mixtral::Mixtral;
use strata_engine::model::SeqState;
use strata_engine::qwen2moe::Qwen2Moe;
use strata_engine::qwen3moe::Qwen3Moe;
use strata_gguf::GgufSet;
use strata_gpu::StackLayerTrace;
use strata_gpu::{EngineOptions, Gpu, HybridEngine, Spec, Split, StackTrace};
use strata_template::ChatTemplate;
use strata_tok::Tokenizer;

/// The device budget of every load in this file (S19-R082). 12800 MiB, lowered from 13312 MiB so that the peak delta
/// stays under the session's 13000 MiB ceiling; at this budget `Split::Auto` picks a smaller K than 36.
const BUDGET: u64 = 12800 << 20;
const MIB: u64 = 1 << 20;

/// The device budget of a run: `STRATA_REAL_BUDGET_MIB` when set, else [`BUDGET`]. The test cap is
/// 6 GB, so a hand run can lower this without changing the test; the default keeps the historical 12800 MiB.
fn budget() -> u64 {
    std::env::var("STRATA_REAL_BUDGET_MIB")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .map_or(BUDGET, |mib| mib << 20)
}
/// KV capacity in cells: the longest sequence is the templated prompt plus its 32 steps, well inside this.
const KV: usize = 128;
/// Generated tokens after each raw prompt (S19-R079).
const GEN: usize = 24;
/// Generated tokens after the templated prompt (the server run's length, S19-R079).
const GEN_TEMPLATED: usize = 32;
/// The S19-R056 quantised cap: printed as informational only, not applicable to this file (S19-R083).
const CAP: f64 = 5e-2;
/// The soft bound above which a step is counted (not asserted).
const SOFT: f64 = 2e-2;
/// S19-R083 (a): the first feeds of the run, checked layer by layer on the device's own inputs.
const OP_FEEDS: usize = 10;
/// S19-R083 (a): the output bound of a layer with no quant flip on its inputs (relative to the residual's max).
const OP_EXACT: f64 = 2e-6;
/// S19-R083 (a): the output bound of a layer with 1 or 2 quant flips (the most a layer may carry under this bound).
const OP_FLIP: f64 = 1e-3;
/// S19-R083 (a): the injected replay (the device's quants at every quantised point) against the device's layer output.
const REPLAY_EXACT: f64 = 5e-7;
/// S19-R083 (a) bisect: a stage whose relative error is over this is named as the first failing stage.
const STAGE_TOL: f64 = 1e-6;
/// The route margin of S19-R013 and ADR 0010 (absolute, on the router probabilities).
const ROUTE_MARGIN: f64 = 1e-5;
/// S19-R083 (c): the factor the reported envelope uses, device error over the CPU's own noise-floor sample (same
/// order; the noise floor is one stochastic sample, 1.6e-1 to 1.9e-1 across perturbation sizes, so equality is not a
/// fair bound). **Reported, not asserted** criterion revision (the user chose (a)+(b)).
const NOISE_FACTOR: f64 = 2.0;

/// S19-R083 (c): the relative perturbation of every CPU layer input that gives the model's noise floor.
const NOISE_EPS: f32 = 1e-6;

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

/// The qwen2moe file of the Q2_K/Q3_K run (`STRATA_REAL_QWEN2MOE`), with the usual skip note.
fn real_path_qwen2moe(test: &str) -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("STRATA_REAL_QWEN2MOE") {
        Some(PathBuf::from(p))
    } else {
        eprintln!("SKIP {test}: STRATA_REAL_QWEN2MOE is not set");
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
#[derive(Default)]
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

fn same_set(a: &[usize], b: &[usize]) -> bool {
    let (mut a, mut b) = (a.to_vec(), b.to_vec());
    a.sort_unstable();
    b.sort_unstable();
    a == b
}

/// The gap between the `k`-th and the `(k+1)`-th largest probability (the route margin at the boundary).
fn margin(probs: &[f32], k: usize) -> f64 {
    let mut v: Vec<f32> = probs.to_vec();
    v.sort_by(|a, b| b.partial_cmp(a).expect("finite"));
    f64::from(v[k - 1] - v[k])
}

/// The CPU engine's logits for `token` through [`Qwen3Moe::layer_probe`] layer by layer (the same layer code as the
/// own-input checks). With `noise`, every layer input is multiplied by `1 + eps * u` first (S19-R083 (c)).
fn cpu_chain(
    cpu: &Qwen3Moe<'_>,
    st: &mut SeqState,
    token: u32,
    n_layer: usize,
    mut noise: Option<(&mut Lcg, f32)>,
) -> Vec<f32> {
    let pos = st.pos;
    let mut x = cpu.embed(token).expect("cpu embed");
    for l in 0..n_layer {
        if let Some((rng, eps)) = noise.as_mut() {
            for v in x.iter_mut() {
                *v *= 1.0 + *eps * rng.next();
            }
        }
        x = cpu.layer_probe(st, &x, l, pos).expect("cpu layer").out;
    }
    st.pos += 1;
    cpu.head(&x).expect("cpu head")
}

/// S19-R083 (a): the device layers of the first [`OP_FEEDS`] feeds, each on the device's own input, against the CPU
/// layer on the same input (the CPU cache is filled from the device's own inputs, so the history is the device's).
/// Each layer step over [`OP_EXACT`] is classified by the CPU-side flips: a step with no flip is unexplained; a step
/// with flips is explained by its root, the first quantised point in dataflow order that carries a flip. Later flips in
/// the same step are counted as cascades (the CPU's changed floats re-quantise differently downstream). Every explained
/// step must also be reproduced by the injected replay (the device's quants at every point) to [`REPLAY_EXACT`].
struct OpCheck<'a> {
    st: SeqState,
    d: Dims,
    refs: Vec<RefLayer<'a>>,
    caches: Vec<RefCache>,
    /// Feeds checked; the feed position is this count (the first prompt starts the sequence).
    feeds: usize,
    layer_steps: usize,
    /// CPU-side flips per quantised point (`POINT_SHORT` order), over all checked layer steps.
    point_flips: [usize; 6],
    /// Device-side flips per point: the device's quant against `quantize_q8_k` of the device's own float. Reported.
    point_flips_dev: [usize; 6],
    /// Blocks (CPU side) whose scale differs from the CPU's by more than 1e-6 relative.
    scale_mismatch: usize,
    /// Layer steps with at least one CPU-side flip, and with more than two (cascades).
    steps_with_flips: usize,
    cascade_steps: usize,
    worst_exact: f64,
    worst_exact_at: String,
    worst_flip: f64,
    worst_flip_at: String,
    route_diffs: usize,
    /// Layer steps over [`OP_EXACT`] by their root point (`h1`, `att`, `h2`, `act`).
    explained: BTreeMap<String, usize>,
    /// The worst output error among explained steps, and where.
    worst_explained: (f64, String),
    /// Layer steps over [`OP_EXACT`] with no flip at any point.
    unexplained: usize,
    /// The worst injected-replay error over all layer steps, and where.
    worst_replay: f64,
    worst_replay_at: String,
    /// The worst unexplained step's output error and its stage table.
    worst_unexplained: (f64, String),
    /// Stage tables printed for the first steps over [`OP_EXACT`] (explained or not).
    stage_prints: usize,
    /// Every violated bound, printed and asserted.
    violations: Vec<String>,
}

/// The quantised points of a layer, in the order of `StackLayerTrace::quants` (which is also dataflow order for the
/// four routed points), and their short names.
const POINT_SHORT: [&str; 6] = ["h1", "att", "h2", "act", "h2sh", "shact"];

/// How many stage tables are printed (S19-R083 (a) bisect).
const STAGE_PRINTS: usize = 4;

/// The stage table of one layer step (S19-R083 (a) bisect), with the first stage over [`STAGE_TOL`].
fn stage_table(at: &str, out_err: f64, rows: &[(&'static str, f64, String)]) -> String {
    let mut s = format!(
        "STAGES {at}: output rel err {out_err:.3e}; each stage on identical inputs (rel err):\n"
    );
    for (name, err, note) in rows {
        let flag = if *err > STAGE_TOL {
            "  <-- over 1e-6"
        } else {
            ""
        };
        let note = if note.is_empty() {
            String::new()
        } else {
            format!("  [{note}]")
        };
        s += &format!("  {name:<52} {err:.3e}{flag}{note}\n");
    }
    match rows.iter().find(|r| r.1 > STAGE_TOL) {
        Some(r) => s += &format!("  first stage over 1e-6: {}\n", r.0),
        None => s += "  no stage over 1e-6\n",
    }
    s
}

/// The device's route of a layer as expert indices.
fn dev_ids_of(dl: &StackLayerTrace) -> Vec<usize> {
    dl.ids.iter().map(|&e| e as usize).collect()
}

impl<'a> OpCheck<'a> {
    fn new(st: SeqState, d: Dims, refs: Vec<RefLayer<'a>>, caches: Vec<RefCache>) -> Self {
        Self {
            st,
            d,
            refs,
            caches,
            feeds: 0,
            layer_steps: 0,
            point_flips: [0; 6],
            point_flips_dev: [0; 6],
            scale_mismatch: 0,
            steps_with_flips: 0,
            cascade_steps: 0,
            worst_exact: 0.0,
            worst_exact_at: String::new(),
            worst_flip: 0.0,
            worst_flip_at: String::new(),
            route_diffs: 0,
            explained: BTreeMap::new(),
            worst_explained: (0.0, String::new()),
            unexplained: 0,
            worst_replay: 0.0,
            worst_replay_at: String::new(),
            worst_unexplained: (0.0, String::new()),
            stage_prints: 0,
            violations: Vec::new(),
        }
    }

    /// Checks the device layers of one feed against the CPU layers on the same inputs (`tr` is the device's trace of
    /// the feed's last token).
    fn check_feed(&mut self, cpu: &Qwen3Moe<'_>, tr: &StackTrace) {
        let pos = self.feeds as u32;
        for (l, dl) in tr.layers.iter().enumerate() {
            let dev_in = if l == 0 {
                &tr.x_in
            } else {
                &tr.layers[l - 1].x_out
            };
            let p = cpu
                .layer_probe(&mut self.st, dev_in, l, pos)
                .expect("cpu layer probe on the device input");
            let at = format!("feed {} layer {l}", self.feeds);
            let out_err = rel_err(&dl.x_out, &p.out);
            let dev_ids = dev_ids_of(dl);
            // The floats the CPU engine quantises at the four points: its attention output and FFN input from its own
            // layer probe; its attention input is the RMS norm of the same layer input; its SwiGLU activation is its gate
            // and up on its FFN input, for the device's experts in the device's slot order. A CPU-side flip is a device
            // quant that differs from `quantize_q8_k` of one of these. A device-side flip is one that differs from
            // `quantize_q8_k` of the device's own float.
            let cpu_h1 = self.refs[l].attn_input(&self.d, dev_in);
            let cpu_act = self.refs[l].act_of(&p.h2, &dev_ids);
            let cpu_floats: [&[f32]; 4] = [&cpu_h1, &p.att, &p.h2, &cpu_act];
            let dev_floats: [&[f32]; 6] = [&dl.h1, &dl.att, &dl.h2, &dl.act, &dl.h2, &dl.sh_act];
            let mut step_flips = [0usize; 6];
            for (slot, q) in dl.quants.iter().enumerate() {
                let Some(q) = q else { continue };
                if slot >= 4 {
                    self.violations.push(format!(
                        "{at}: shared-expert point {} is read back, the replay does not cover it",
                        POINT_SHORT[slot]
                    ));
                    continue;
                }
                let (Some((fd, _)), Some((fc, sc))) = (
                    real_layer::point_flips(dev_floats[slot], q),
                    real_layer::point_flips(cpu_floats[slot], q),
                ) else {
                    self.violations.push(format!(
                        "{at}: point {} has {} quants, not the Q8_K size of its input",
                        POINT_SHORT[slot],
                        q.q.len()
                    ));
                    continue;
                };
                self.point_flips_dev[slot] += fd;
                self.point_flips[slot] += fc;
                self.scale_mismatch += sc;
                step_flips[slot] = fc;
            }
            let flips: usize = step_flips.iter().sum();
            let root = (0..4).find(|&s| step_flips[s] > 0).map(|s| POINT_SHORT[s]);
            // Routes: identical, or a difference only at the route margin (S19-R013).
            if !same_set(&dev_ids, &p.ids) {
                self.route_diffs += 1;
                let m = margin(&p.probs, 8);
                if m > ROUTE_MARGIN {
                    self.violations.push(format!(
                        "{at}: routes differ with CPU margin {m:.3e} over the route margin {ROUTE_MARGIN:.0e}"
                    ));
                }
            }
            // The stage bisect runs before the replay advances the history.
            let stage_text = if out_err > OP_EXACT {
                let rows = self.refs[l].stages(&self.d, dl, dev_in, &self.caches[l]);
                stage_table(&at, out_err, &rows)
            } else {
                String::new()
            };
            let rr = self.refs[l].replay(
                &self.d,
                dev_in,
                &mut self.caches[l],
                real_layer::inj_of(dl),
                Some(&dev_ids),
            );
            let replay_err = rel_err(&dl.x_out, &rr.x_out);
            if replay_err > self.worst_replay {
                self.worst_replay = replay_err;
                self.worst_replay_at = at.clone();
            }
            self.layer_steps += 1;
            if flips > 0 {
                self.steps_with_flips += 1;
            }
            if flips > 2 {
                self.cascade_steps += 1;
            }
            if out_err > OP_EXACT && self.stage_prints < STAGE_PRINTS {
                print!("{stage_text}");
                self.stage_prints += 1;
            }
            if flips == 0 {
                if out_err > self.worst_exact {
                    self.worst_exact = out_err;
                    self.worst_exact_at = at.clone();
                }
                if out_err > OP_EXACT {
                    self.unexplained += 1;
                    self.violations.push(format!(
                        "{at}: no CPU-side quant flip at any point, output rel err {out_err:.3e} over {OP_EXACT:.0e} (unexplained)"
                    ));
                    if out_err > self.worst_unexplained.0 {
                        self.worst_unexplained = (out_err, stage_text);
                    }
                }
            } else {
                if out_err > self.worst_flip {
                    self.worst_flip = out_err;
                    self.worst_flip_at = format!("{at} (root {})", root.unwrap_or("?"));
                }
                if out_err > OP_EXACT {
                    let root = root.unwrap_or("?");
                    *self.explained.entry(root.to_string()).or_default() += 1;
                    if out_err > self.worst_explained.0 {
                        self.worst_explained =
                            (out_err, format!("{at} (root {root}, {flips} flips)"));
                    }
                    if out_err > OP_FLIP {
                        self.violations.push(format!(
                            "{at}: explained by flips (root {root}, {flips} flips), output rel err {out_err:.3e} over {OP_FLIP:.0e}"
                        ));
                    }
                    if replay_err > REPLAY_EXACT {
                        self.violations.push(format!(
                            "{at}: explained by flips (root {root}), but the injected replay is off by {replay_err:.3e} (over {REPLAY_EXACT:.0e})"
                        ));
                    }
                }
            }
        }
        self.st.pos += 1;
        self.feeds += 1;
    }
}

/// Parity bookkeeping over one run.
#[derive(Default)]
struct Tally {
    feeds: usize,
    agree: usize,
    /// Every disagreement, with its gap and bound (printed; the flip rule is checked on each).
    disagreements: Vec<String>,
    flip_violations: Vec<String>,
    /// Feeds over the S19-R056 cap: printed, not asserted (S19-R083).
    over_cap: usize,
    above_soft: Vec<String>,
    max_rel: f64,
    max_rel_at: String,
    /// S19-R083 (c): the CPU engine's own worst logit error under the NOISE_EPS perturbation, on the same feeds.
    noise_worst: f64,
    noise_worst_at: String,
    /// The CPU chain against `cpu.forward` on the same feeds (sanity of the reference; printed).
    chain_vs_forward: f64,
    rng: Lcg,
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
    n_layer: usize,
    mut op: Option<&mut OpCheck>,
    t: &mut Tally,
) {
    hy.reset();
    let mut st: SeqState = cpu.new_state();
    // The two CPU chains of S19-R083 (c): the clean one and the one under NOISE_EPS, both fed the same tokens.
    let mut st_clean: SeqState = cpu.new_state();
    let mut st_noisy: SeqState = cpu.new_state();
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
        if let Some(op) = op.as_deref_mut().filter(|o| o.feeds < OP_FEEDS) {
            let tr = hy
                .device_trace(gpu)
                .expect("device trace")
                .expect("a device prefix (K > 0)");
            op.check_feed(cpu, &tr);
        }
        let rel = rel_err(&got, &want);
        let at = format!("{label} feed {i} ({phase})");
        if rel > t.max_rel {
            t.max_rel = rel;
            t.max_rel_at = at.clone();
        }
        if rel > CAP {
            t.over_cap += 1;
        }
        if rel > SOFT {
            t.above_soft.push(format!("{at}: rel {rel:.3e}"));
        }
        // S19-R083 (c): the noise floor on the same feed. The clean chain is the CPU's own unperturbed path.
        let clean = cpu_chain(cpu, &mut st_clean, feed, n_layer, None);
        let noisy = cpu_chain(
            cpu,
            &mut st_noisy,
            feed,
            n_layer,
            Some((&mut t.rng, NOISE_EPS)),
        );
        t.chain_vs_forward = t.chain_vs_forward.max(rel_err(&clean, &want));
        let noise_rel = rel_err(&noisy, &clean);
        if noise_rel > t.noise_worst {
            t.noise_worst = noise_rel;
            t.noise_worst_at = at.clone();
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

// covers S19-R079, S19-R082, S19-R083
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
    let mut hy = HybridEngine::load_traced(
        &gpu,
        &set,
        EngineOptions {
            budget: budget(),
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
        loaded_used.saturating_sub(base) <= budget(),
        "card memory after the load rose {} MiB, over the budget of {} MiB",
        loaded_used.saturating_sub(base) / MIB,
        budget() / MIB
    );

    let mut t = Tally {
        peak_used: loaded_used,
        rng: Lcg(0x5EED_0083),
        ..Tally::default()
    };
    let dims = Dims::from_set(&set);
    println!(
        "layer dims {dims:?}; router type {:?}",
        real_layer::router_type(&set)
    );
    let refs: Vec<RefLayer<'_>> = real_layer::load_layers(&set, n);
    let caches: Vec<RefCache> = (0..n).map(|_| RefCache::default()).collect();
    let mut op = OpCheck::new(cpu.new_state(), dims, refs, caches);
    for (i, text) in RAW.iter().enumerate() {
        let ids = tok.encode(text, true).expect("encode");
        let label = format!("raw {i}");
        let before = t.disagreements.len();
        // The first prompt starts the sequence, so its first feeds are the feeds S19-R083 (a) checks.
        let op_check = if i == 0 { Some(&mut op) } else { None };
        run_prompt(
            &label, &gpu, &mut hy, &cpu, &tok, &bus, &ids, GEN, n, op_check, &mut t,
        );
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
        n,
        None,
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
        "worst logit rel err {:.3e} at {}; steps above {SOFT:.0e}: {}; steps above the S19-R056 cap {CAP:.0e} (informational, S19-R083): {}",
        t.max_rel,
        t.max_rel_at,
        t.above_soft.len(),
        t.over_cap
    );
    println!(
        "S19-R083 (a) classes over {OP_EXACT:.0e} (of {} layer steps): {} steps over it; unexplained (no CPU-side flip at any point): {}; explained by a CPU-side flip, by root point (first point in dataflow order with a flip): {:?}; explained steps with more than 2 flips (cascades): {} of {}; worst explained output err {:.3e} at {}; injected-replay within {REPLAY_EXACT:.0e} on every explained step; worst injected-replay error over all steps {:.3e} at {}",
        op.layer_steps,
        op.explained.values().sum::<usize>() + op.unexplained,
        op.unexplained,
        op.explained,
        op.cascade_steps,
        op.steps_with_flips,
        op.worst_explained.0,
        op.worst_explained.1,
        op.worst_replay,
        op.worst_replay_at
    );
    println!(
        "S19-R083 (a) CPU-side flips per point h1 {} att {} h2 {} act {} (shared not read back); device-side flips per point h1 {} att {} h2 {} act {}; blocks whose scale differs from the CPU's by over 1e-6 relative: {}; worst flip-step output err {:.3e} at {}; worst no-flip output err {:.3e} at {}",
        op.point_flips[0],
        op.point_flips[1],
        op.point_flips[2],
        op.point_flips[3],
        op.point_flips_dev[0],
        op.point_flips_dev[1],
        op.point_flips_dev[2],
        op.point_flips_dev[3],
        op.scale_mismatch,
        op.worst_flip,
        op.worst_flip_at,
        op.worst_exact,
        op.worst_exact_at
    );
    if !op.worst_unexplained.1.is_empty() {
        println!(
            "S19-R083 (a) worst unexplained step (output rel err {:.3e}):",
            op.worst_unexplained.0
        );
        print!("{}", op.worst_unexplained.1);
    }
    println!(
        "S19-R083 (c) envelope: device worst logit rel err {:.3e} (at {}) against the CPU engine's own worst error under a {NOISE_EPS:.0e} relative perturbation of its layer inputs: {:.3e} (at {}); CPU chain vs cpu.forward worst {:.3e}",
        t.max_rel, t.max_rel_at, t.noise_worst, t.noise_worst_at, t.chain_vs_forward
    );
    for line in &t.above_soft {
        println!("ABOVE SOFT {line}");
    }
    println!(
        "peak card used {} MiB, delta from baseline {} MiB (budget {} MiB)",
        t.peak_used / MIB,
        t.peak_used.saturating_sub(base) / MIB,
        budget() / MIB
    );
    assert!(
        t.peak_used.saturating_sub(base) <= budget(),
        "card memory peak rose {} MiB over the baseline, over the budget of {} MiB",
        t.peak_used.saturating_sub(base) / MIB,
        budget() / MIB
    );
    assert!(
        t.flip_violations.is_empty(),
        "argmax disagreements outside the flip bound:\n{}",
        t.flip_violations.join("\n")
    );
    assert!(
        op.feeds == OP_FEEDS,
        "S19-R083 (a): {} feeds checked, expected {OP_FEEDS}",
        op.feeds
    );
    assert!(
        op.violations.is_empty(),
        "S19-R083 (a) per-op bounds violated:\n{}",
        op.violations.join("\n")
    );
    // S19-R083 (c): reported, not asserted (the criterion was revised: (a) and (b) are asserted; the
    // end-to-end logit distance and the 5e-2 cap are printed as evidence).
    println!(
        "S19-R083 (c) reported (not asserted): device {:.3e} against the CPU noise floor {:.3e} ({:.2}x, factor bound {NOISE_FACTOR}x)",
        t.max_rel,
        t.noise_worst,
        t.max_rel / t.noise_worst
    );
}

/// The qwen2moe CPU chain of one token with an optional perturbation of the embedding, for the sensitivity figure of the
/// Q2_K run: [`Qwen2Moe::forward`] is `embed`, `forward_layers(0..n)` and `head`, and qwen2moe has no per-layer probe, so
/// the nudge (S19-R083 (c)'s `NOISE_EPS`, which the qwen3moe run applies at every layer input) is applied once here.
fn cpu_chain2(
    cpu: &Qwen2Moe<'_>,
    st: &mut SeqState,
    token: u32,
    n_layer: usize,
    mut noise: Option<(&mut Lcg, f32)>,
) -> Vec<f32> {
    let pos = st.pos;
    let mut x = cpu.embed(token).expect("cpu embed");
    if let Some((rng, eps)) = noise.as_mut() {
        for v in x.iter_mut() {
            *v *= 1.0 + *eps * rng.next();
        }
    }
    let x = cpu
        .forward_layers(st, x, 0..n_layer, pos)
        .expect("cpu layers");
    st.pos += 1;
    cpu.head(&x).expect("cpu head")
}

/// [`cpu_chain2`] for the Mixtral engine (same shape; the two engines expose the same per-layer API).
fn cpu_chain_mixtral(
    cpu: &Mixtral<'_>,
    st: &mut SeqState,
    token: u32,
    n_layer: usize,
    mut noise: Option<(&mut Lcg, f32)>,
) -> Vec<f32> {
    let pos = st.pos;
    let mut x = cpu.embed(token).expect("cpu embed");
    if let Some((rng, eps)) = noise.as_mut() {
        for v in x.iter_mut() {
            *v *= 1.0 + *eps * rng.next();
        }
    }
    let x = cpu
        .forward_layers(st, x, 0..n_layer, pos)
        .expect("cpu layers");
    st.pos += 1;
    cpu.head(&x).expect("cpu head")
}

/// The qwen2moe real file named by `STRATA_REAL_QWEN2MOE` (spec S19-R047, S19-R048): the Qwen1.5-MoE-A2.7B-Chat Q2_K
/// file, the first real file whose projections are Q2_K and Q3_K (its token table is Q2_K, its head Q6_K, its experts
/// Q3_K; S01-R026, S01-R027 are the CPU dequantisers). Loaded with `Split::Auto` under the [`budget`] (the 6 GB test cap
/// is `STRATA_REAL_BUDGET_MIB=5500`), teacher forced against the CPU engine (`Qwen2Moe`): every feed compares the logits
/// and the greedy token. **Asserted** as S19-R083 was revised: argmax disagreements only inside the flip
/// bound, and the card peak inside the budget; the logit distance and the 5e-2 cap are printed, not asserted.
// covers S19-R047, S19-R048
#[test]
#[ignore = "real file: set STRATA_REAL_QWEN2MOE; run by hand, release, one at a time"]
fn real_qwen2moe_q2_k_corpus() {
    let test = "real_qwen2moe_q2_k_corpus";
    let Some(path) = real_path_qwen2moe(test) else {
        return;
    };
    let Some(gpu) = gpu_or_skip(test) else { return };
    let set = open(&path);
    let tok = Tokenizer::from_gguf(&set).expect("tokenizer");
    let bus = gpu.info().device_pci_bus_id.clone();
    println!("adapter: {} ({:?})", gpu.info().name, gpu.info().backend);

    // The tensor census: the Q2_K/Q3_K kinds this file needs, by count.
    let mut census: BTreeMap<String, usize> = BTreeMap::new();
    for name in set.tensor_names() {
        let ty = set.tensor_info(name).expect("info").ty;
        *census.entry(format!("{ty:?}")).or_default() += 1;
    }
    println!("tensor types: {census:?}");
    let spec = Spec::from_set(&set).expect("spec");
    let n = spec.layers.len();
    println!(
        "model: {:?}, {n} layers, vocab {}, embed {:?}, head {:?}",
        spec.arch, spec.n_vocab, spec.embed.kind, spec.head_kind
    );
    println!(
        "plan(K) in MiB (S19-R063): K=0 {} K={n} {}",
        spec.plan_prefix(KV, 0).total() / MIB,
        spec.plan_prefix(KV, n).total() / MIB
    );

    let cpu = Qwen2Moe::load(&set).expect("cpu engine");
    let base = vram_used(&bus).expect("vram_used readable before the load");
    println!("baseline card used: {} MiB", base / MIB);
    let t0 = Instant::now();
    let mut hy = HybridEngine::load(
        &gpu,
        &set,
        EngineOptions {
            budget: budget(),
            kv_capacity: KV,
        },
        Split::Auto,
    )
    .expect("hybrid load");
    let load_ms = t0.elapsed().as_secs_f64() * 1e3;
    let p = hy.placement();
    let k = hy.split_k();
    let loaded_used = vram_used(&bus).expect("vram_used readable after the load");
    println!(
        "placement: K={k} of {n} layers on the device (free {} MiB, limit {} MiB, reserve {} MiB, OOM retries {}); device plan {} MiB; load {load_ms:.0} ms; card used after load {} MiB (delta {} MiB, budget {} MiB)",
        p.free.map_or(0, |f| f / MIB),
        p.limit / MIB,
        p.reserve / MIB,
        p.retries,
        hy.device_plan().total() / MIB,
        loaded_used / MIB,
        loaded_used.saturating_sub(base) / MIB,
        budget() / MIB
    );
    assert!(
        k > 0,
        "no layer on the device: the Q2_K/Q3_K kernels were not exercised"
    );
    assert!(
        loaded_used.saturating_sub(base) <= budget(),
        "card memory after the load rose {} MiB, over the budget of {} MiB",
        loaded_used.saturating_sub(base) / MIB,
        budget() / MIB
    );

    let mut peak = loaded_used;
    let (mut feeds, mut agree, mut disagreements) = (0usize, 0usize, Vec::new());
    let mut flip_violations = Vec::new();
    let mut worst_rel = 0f64;
    let mut worst_rel_at = String::new();
    let mut over_cap = 0usize;
    let mut above_soft = 0usize;
    // The CPU engine's own sensitivity, for the same feeds: `cpu.forward` against a chain of the same layers with the
    // embedding multiplied once by `1 + NOISE_EPS * u` (qwen2moe has no per-layer probe, so this is one nudge at the
    // input; the qwen3moe floor of S19-R083 (c) perturbs every layer input).
    let mut rng = Lcg(0x5EED_2A17);
    let mut noise_worst = 0f64;
    let mut noise_worst_at = String::new();
    let mut chain_vs_forward = 0f64;
    for (pi, text) in RAW.iter().take(2).enumerate() {
        let ids = tok.encode(text, true).expect("encode");
        hy.reset();
        let mut st = cpu.new_state();
        let mut st_clean = cpu.new_state();
        let mut st_noisy = cpu.new_state();
        let mut feed = ids[0];
        let mut cpu_next = 0u32;
        for i in 0..ids.len() + GEN {
            if i > 0 {
                feed = if i < ids.len() { ids[i] } else { cpu_next };
            }
            let want = cpu.forward(&mut st, feed).expect("cpu forward");
            let (dev_tok, got) = hy.step_logits(&gpu, feed).expect("hybrid step");
            if let Some(v) = vram_used(&bus) {
                peak = peak.max(v);
            }
            assert!(
                got.iter().all(|v| v.is_finite()),
                "raw {pi} feed {i}: non-finite device logits"
            );
            let rel = rel_err(&got, &want);
            let at = format!("raw {pi} feed {i}");
            if rel > worst_rel {
                worst_rel = rel;
                worst_rel_at = at.clone();
            }
            if rel > CAP {
                over_cap += 1;
            }
            if rel > SOFT {
                above_soft += 1;
            }
            let clean = cpu_chain2(&cpu, &mut st_clean, feed, n, None);
            let noisy = cpu_chain2(&cpu, &mut st_noisy, feed, n, Some((&mut rng, NOISE_EPS)));
            chain_vs_forward = chain_vs_forward.max(rel_err(&clean, &want));
            let noise_rel = rel_err(&noisy, &clean);
            if noise_rel > noise_worst {
                noise_worst = noise_rel;
                noise_worst_at = at.clone();
            }
            let ((cpu_tok, top), (second, second_v)) = top2(&want);
            feeds += 1;
            if dev_tok == cpu_tok {
                agree += 1;
            } else {
                let gap = f64::from(top - second_v);
                let bound = 2.0 * rel * max_abs(&want);
                let line = format!(
                    "{at}: device {dev_tok} vs CPU {cpu_tok}; CPU top-2 {cpu_tok} ({top:.4}) and {second} ({second_v:.4}), gap {gap:.4e}, flip bound {bound:.4e}; rel {rel:.3e}"
                );
                if gap > bound {
                    flip_violations.push(line.clone());
                }
                disagreements.push(line);
            }
            cpu_next = cpu_tok;
        }
    }
    println!(
        "--- report: K={k}, {feeds} feeds, {agree} agree, {} disagree; worst logit rel err {worst_rel:.3e} at {worst_rel_at}; feeds above {SOFT:.0e}: {above_soft}; above the S19-R056 cap {CAP:.0e} (informational): {over_cap}",
        disagreements.len()
    );
    println!(
        "CPU sensitivity: worst {noise_worst:.3e} at {noise_worst_at} under one {NOISE_EPS:.0e} embedding nudge (the device is {:.2}x that); the clean CPU chain against cpu.forward {chain_vs_forward:.3e}",
        worst_rel / noise_worst
    );
    for line in &disagreements {
        println!("DISAGREE {line}");
    }
    println!(
        "peak card used {} MiB, delta from baseline {} MiB (budget {} MiB)",
        peak / MIB,
        peak.saturating_sub(base) / MIB,
        budget() / MIB
    );
    assert!(
        peak.saturating_sub(base) <= budget(),
        "card memory peak rose {} MiB over the baseline, over the budget of {} MiB",
        peak.saturating_sub(base) / MIB,
        budget() / MIB
    );
    assert!(
        flip_violations.is_empty(),
        "argmax disagreements outside the flip bound:\n{}",
        flip_violations.join("\n")
    );
    drop(hy);
    drop(cpu);
    wait_released(&bus, base);
}

/// Bit patterns of a logit row (the device paths of S19-R103/R106/R114 are bit-for-bit each other's).
fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

/// Asserts that two logit rows are bit-identical, printing the norm-wise relative error when they are not.
fn same_bits(label: &str, got: &[f32], want: &[f32]) {
    assert_eq!(
        bits(got),
        bits(want),
        "{label}: logits differ (norm-wise rel err {:.3e})",
        rel_err(got, want)
    );
}

// covers S19-R101
// covers S19-R103
// covers S19-R106
// covers S19-R114
/// The Mixtral file for the real device corpus (`STRATA_REAL_MIXTRAL`), or a skip.
fn real_path_mixtral(test: &str) -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("STRATA_REAL_MIXTRAL") {
        Some(PathBuf::from(p))
    } else {
        eprintln!("SKIP {test}: STRATA_REAL_MIXTRAL is not set");
        None
    }
}

#[test]
#[ignore = "real file: set STRATA_REAL_MIXTRAL; run by hand, release, one at a time"]
fn real_mixtral_q2_k_corpus() {
    let test = "real_mixtral_q2_k_corpus";
    let Some(path) = real_path_mixtral(test) else {
        return;
    };
    let Some(gpu) = gpu_or_skip(test) else { return };
    let set = open(&path);
    let tok = Tokenizer::from_gguf(&set).expect("tokenizer");
    let bus = gpu.info().device_pci_bus_id.clone();
    println!("adapter: {} ({:?})", gpu.info().name, gpu.info().backend);

    // The tensor census: the Q2_K/Q3_K kinds this file needs, by count.
    let mut census: BTreeMap<String, usize> = BTreeMap::new();
    for name in set.tensor_names() {
        let ty = set.tensor_info(name).expect("info").ty;
        *census.entry(format!("{ty:?}")).or_default() += 1;
    }
    println!("tensor types: {census:?}");
    let spec = Spec::from_set(&set).expect("spec");
    let n = spec.layers.len();
    println!(
        "model: {:?}, {n} layers, vocab {}, embed {:?}, head {:?}",
        spec.arch, spec.n_vocab, spec.embed.kind, spec.head_kind
    );
    println!(
        "plan(K) in MiB (S19-R063): K=0 {} K={n} {}",
        spec.plan_prefix(KV, 0).total() / MIB,
        spec.plan_prefix(KV, n).total() / MIB
    );

    let cpu = Mixtral::load(&set).expect("cpu engine");
    let base = vram_used(&bus).expect("vram_used readable before the load");
    println!("baseline card used: {} MiB", base / MIB);
    let t0 = Instant::now();
    let mut hy = HybridEngine::load(
        &gpu,
        &set,
        EngineOptions {
            budget: budget(),
            kv_capacity: KV,
        },
        Split::Auto,
    )
    .expect("hybrid load");
    let load_ms = t0.elapsed().as_secs_f64() * 1e3;
    let p = hy.placement();
    let k = hy.split_k();
    let loaded_used = vram_used(&bus).expect("vram_used readable after the load");
    println!(
        "placement: K={k} of {n} layers on the device (free {} MiB, limit {} MiB, reserve {} MiB, OOM retries {}); device plan {} MiB; load {load_ms:.0} ms; card used after load {} MiB (delta {} MiB, budget {} MiB)",
        p.free.map_or(0, |f| f / MIB),
        p.limit / MIB,
        p.reserve / MIB,
        p.retries,
        hy.device_plan().total() / MIB,
        loaded_used / MIB,
        loaded_used.saturating_sub(base) / MIB,
        budget() / MIB
    );
    assert!(
        k > 0,
        "no layer on the device: the Q2_K/Q3_K kernels were not exercised"
    );
    assert!(
        loaded_used.saturating_sub(base) <= budget(),
        "card memory after the load rose {} MiB, over the budget of {} MiB",
        loaded_used.saturating_sub(base) / MIB,
        budget() / MIB
    );

    let mut peak = loaded_used;
    let (mut feeds, mut agree, mut disagreements) = (0usize, 0usize, Vec::new());
    let mut flip_violations = Vec::new();
    let mut worst_rel = 0f64;
    let mut worst_rel_at = String::new();
    let mut over_cap = 0usize;
    let mut above_soft = 0usize;
    // The CPU engine's own sensitivity, for the same feeds: `cpu.forward` against a chain of the same layers with the
    // embedding multiplied once by `1 + NOISE_EPS * u` (mixtral has no per-layer probe, so this is one nudge at the
    // input; the qwen3moe floor of S19-R083 (c) perturbs every layer input).
    let mut rng = Lcg(0x5EED_2A17);
    let mut noise_worst = 0f64;
    let mut noise_worst_at = String::new();
    let mut chain_vs_forward = 0f64;
    for (pi, text) in RAW.iter().take(2).enumerate() {
        let ids = tok.encode(text, true).expect("encode");
        hy.reset();
        let mut st = cpu.new_state();
        let mut st_clean = cpu.new_state();
        let mut st_noisy = cpu.new_state();
        let mut feed = ids[0];
        let mut cpu_next = 0u32;
        for i in 0..ids.len() + GEN {
            if i > 0 {
                feed = if i < ids.len() { ids[i] } else { cpu_next };
            }
            let want = cpu.forward(&mut st, feed).expect("cpu forward");
            let (dev_tok, got) = hy.step_logits(&gpu, feed).expect("hybrid step");
            if let Some(v) = vram_used(&bus) {
                peak = peak.max(v);
            }
            assert!(
                got.iter().all(|v| v.is_finite()),
                "raw {pi} feed {i}: non-finite device logits"
            );
            let rel = rel_err(&got, &want);
            let at = format!("raw {pi} feed {i}");
            if rel > worst_rel {
                worst_rel = rel;
                worst_rel_at = at.clone();
            }
            if rel > CAP {
                over_cap += 1;
            }
            if rel > SOFT {
                above_soft += 1;
            }
            let clean = cpu_chain_mixtral(&cpu, &mut st_clean, feed, n, None);
            let noisy =
                cpu_chain_mixtral(&cpu, &mut st_noisy, feed, n, Some((&mut rng, NOISE_EPS)));
            chain_vs_forward = chain_vs_forward.max(rel_err(&clean, &want));
            let noise_rel = rel_err(&noisy, &clean);
            if noise_rel > noise_worst {
                noise_worst = noise_rel;
                noise_worst_at = at.clone();
            }
            let ((cpu_tok, top), (second, second_v)) = top2(&want);
            feeds += 1;
            if dev_tok == cpu_tok {
                agree += 1;
            } else {
                let gap = f64::from(top - second_v);
                let bound = 2.0 * rel * max_abs(&want);
                let line = format!(
                    "{at}: device {dev_tok} vs CPU {cpu_tok}; CPU top-2 {cpu_tok} ({top:.4}) and {second} ({second_v:.4}), gap {gap:.4e}, flip bound {bound:.4e}; rel {rel:.3e}"
                );
                if gap > bound {
                    flip_violations.push(line.clone());
                }
                disagreements.push(line);
            }
            cpu_next = cpu_tok;
        }
    }
    println!(
        "--- report: K={k}, {feeds} feeds, {agree} agree, {} disagree; worst logit rel err {worst_rel:.3e} at {worst_rel_at}; feeds above {SOFT:.0e}: {above_soft}; above the S19-R056 cap {CAP:.0e} (informational): {over_cap}",
        disagreements.len()
    );
    println!(
        "CPU sensitivity: worst {noise_worst:.3e} at {noise_worst_at} under one {NOISE_EPS:.0e} embedding nudge (the device is {:.2}x that); the clean CPU chain against cpu.forward {chain_vs_forward:.3e}",
        worst_rel / noise_worst
    );
    for line in &disagreements {
        println!("DISAGREE {line}");
    }
    // The slot round trip (S19-R103) on the real file: save the live session, drop it, restore into a fresh engine of
    // the same split, and continue one token - bit for bit the live engine's logits and greedy token.
    {
        let ids = tok.encode(RAW[0], true).expect("encode");
        hy.reset();
        let mut logits = Vec::new();
        let mut last = 0u32;
        for &t in &ids {
            let (tok_dev, l) = hy.step_logits(&gpu, t).expect("feed");
            last = tok_dev;
            logits = l;
        }
        let bytes = hy.slot_bytes(&gpu, &logits).expect("slot bytes");
        println!(
            "slot: {} tokens, {} KiB for the real mixtral session",
            ids.len(),
            bytes.len() / 1024
        );
        drop(hy);
        hy = HybridEngine::load(
            &gpu,
            &set,
            EngineOptions {
                budget: budget(),
                kv_capacity: KV,
            },
            Split::Auto,
        )
        .expect("reload");
        let (back_ids, stored) = hy.load_slot(&gpu, &bytes).expect("load slot");
        assert_eq!(back_ids, ids, "the restored session's ids");
        assert_eq!(bits(&stored), bits(&logits), "the stored logits");
        let (live_tok, live_row) = {
            let mut fresh = HybridEngine::load(
                &gpu,
                &set,
                EngineOptions {
                    budget: budget(),
                    kv_capacity: KV,
                },
                Split::Auto,
            )
            .expect("fresh engine");
            fresh.reset();
            for &t in &ids {
                let (d, _) = fresh.step_logits(&gpu, t).expect("feed");
                last = d;
            }
            let (d, l) = fresh.step_logits(&gpu, last).expect("continuation");
            (d, l)
        };
        let (back_tok, back_row) = hy.step_logits(&gpu, last).expect("restored continuation");
        assert_eq!(back_tok, live_tok, "the continuation token");
        assert_eq!(bits(&back_row), bits(&live_row), "the continuation logits");
        println!(
            "slot: continuation token {live_tok} and its logits are bit-equal after the reload"
        );
    }

    println!(
        "peak card used {} MiB, delta from baseline {} MiB (budget {} MiB)",
        peak / MIB,
        peak.saturating_sub(base) / MIB,
        budget() / MIB
    );
    assert!(
        peak.saturating_sub(base) <= budget(),
        "card memory peak rose {} MiB over the baseline, over the budget of {} MiB",
        peak.saturating_sub(base) / MIB,
        budget() / MIB
    );
    assert!(
        flip_violations.is_empty(),
        "argmax disagreements outside the flip bound:\n{}",
        flip_violations.join("\n")
    );
    drop(hy);
    drop(cpu);
    wait_released(&bus, base);
}

#[test]
#[ignore = "real file: set STRATA_REAL_QWEN3MOE; run by hand, release, one at a time"]
fn real_qwen3moe_device_paths() {
    let test = "real_qwen3moe_device_paths";
    let Some(path) = real_path(test) else { return };
    let Some(gpu) = gpu_or_skip(test) else { return };
    let set = open(&path);
    let tok = Tokenizer::from_gguf(&set).expect("tokenizer");
    let bus = gpu.info().device_pci_bus_id.clone();
    println!("adapter: {} ({:?})", gpu.info().name, gpu.info().backend);
    let base = vram_used(&bus).expect("vram_used readable before the load");
    println!("baseline card used: {} MiB", base / MIB);
    let t0 = Instant::now();
    let mut hy = HybridEngine::load(
        &gpu,
        &set,
        EngineOptions {
            budget: budget(),
            kv_capacity: KV,
        },
        Split::Auto,
    )
    .expect("hybrid load");
    let load_ms = t0.elapsed().as_secs_f64() * 1e3;
    let k = hy.split_k();
    let n = hy.layers();
    let loaded_used = vram_used(&bus).expect("vram_used readable after the load");
    println!(
        "device paths: K={k} of {n} layers, plan {} MiB, load {load_ms:.0} ms, card delta {} MiB (budget {} MiB)",
        hy.device_plan().total() / MIB,
        loaded_used.saturating_sub(base) / MIB,
        budget() / MIB
    );
    assert!(k > 0, "no layer on the device: nothing to test");
    assert!(
        k < n,
        "the whole model is on the device: the window head is not built (S19-R114)"
    );

    let ids = tok.encode(RAW[2], true).expect("encode");
    assert!(ids.len() >= 10, "the prompt is only {} tokens", ids.len());
    let prompt = &ids[..ids.len().min(12)];
    // Token ids outside the prompt's text: the suffix only has to be inside the vocabulary.
    let extra = [100u32, 200];

    // 1. the token-by-token reference, its slot file, then two suffix tokens
    hy.reset();
    let mut rows = Vec::with_capacity(prompt.len());
    let mut stream_prefix_ms = 0f64;
    let t0 = Instant::now();
    for (i, &t) in prompt.iter().enumerate() {
        rows.push(hy.step_logits(&gpu, t).expect("stream").1);
        if i + 2 == prompt.len() {
            stream_prefix_ms = t0.elapsed().as_secs_f64() * 1e3;
        }
    }
    let stream_ms = t0.elapsed().as_secs_f64() * 1e3;
    let last = rows.last().expect("a prompt").clone();
    let saved = hy.slot_bytes(&gpu, &last).expect("slot bytes");
    let mut suffix = Vec::new();
    for &t in &extra {
        suffix.push(hy.step_logits(&gpu, t).expect("suffix").1);
    }
    println!(
        "stream: {} tokens one by one in {stream_ms:.0} ms ({:.2} tok/s); slot {} KiB",
        prompt.len(),
        prompt.len() as f64 / (stream_ms / 1e3),
        saved.len() / 1024
    );

    // 2. the slot file: a reset engine restores it and the suffix is bit-for-bit the live engine's
    hy.reset();
    let (ids_back, stored) = hy.load_slot(&gpu, &saved).expect("load slot");
    assert_eq!(ids_back, prompt, "restored ids");
    same_bits("slot stored logits", &stored, &last);
    assert_eq!(hy.positions(), prompt.len(), "restored position");
    assert_eq!(hy.history(), prompt, "restored history");
    let mut back_suffix = Vec::new();
    for &t in &extra {
        back_suffix.push(hy.step_logits(&gpu, t).expect("reloaded suffix").1);
    }
    for (i, (got, want)) in back_suffix.iter().zip(&suffix).enumerate() {
        same_bits(&format!("reloaded suffix {i}"), got, want);
    }
    println!(
        "slot: {} tokens restored, {} suffix tokens bit-equal",
        prompt.len(),
        extra.len()
    );

    // 3. tiled prefill: chunks of 5 over the prompt minus its last token (5 + 5 + 1: one staged remainder), then
    // the last token for the logits. The state must equal the streamed one bit for bit, slot file included.
    hy.reset();
    hy.build_chunk(&gpu, 5).expect("chunk graph");
    assert_eq!(hy.chunk_capacity(), Some(5), "chunk capacity");
    let t0 = Instant::now();
    hy.prefill_prefix(&gpu, &prompt[..prompt.len() - 1])
        .expect("tiled prefill");
    let chunked_ms = t0.elapsed().as_secs_f64() * 1e3;
    assert_eq!(hy.positions(), prompt.len() - 1, "the chunk advanced");
    assert_eq!(
        hy.history(),
        &prompt[..prompt.len() - 1],
        "the chunk is in the history"
    );
    let chunk_last = hy
        .step_logits(&gpu, prompt[prompt.len() - 1])
        .expect("last token")
        .1;
    same_bits("tiled prefill", &chunk_last, &last);
    let chunk_slot = hy.slot_bytes(&gpu, &chunk_last).expect("chunked slot");
    assert_eq!(chunk_slot, saved, "the tiled and streamed sessions differ");
    println!(
        "tiled prefill: {} tokens in {chunked_ms:.0} ms ({:.2} tok/s) against {} streamed tokens in {stream_prefix_ms:.0} ms ({:.2} tok/s), t=5; logits and slot bit-equal",
        prompt.len() - 1,
        (prompt.len() - 1) as f64 / (chunked_ms / 1e3),
        prompt.len() - 1,
        (prompt.len() - 1) as f64 / (stream_prefix_ms / 1e3)
    );

    // 4. the verify window: every row bit-for-bit the per-token path's, the same state and slot file
    hy.reset();
    let t0 = Instant::now();
    let got = hy.window_logits(&gpu, prompt).expect("window");
    let window_ms = t0.elapsed().as_secs_f64() * 1e3;
    let v = rows[0].len();
    assert_eq!(got.len(), prompt.len() * v, "one row per token");
    for (i, want) in rows.iter().enumerate() {
        same_bits(&format!("window row {i}"), &got[i * v..(i + 1) * v], want);
    }
    assert_eq!(hy.positions(), prompt.len(), "window position");
    assert_eq!(hy.history(), prompt, "window history");
    let window_slot = hy
        .slot_bytes(&gpu, &got[got.len() - v..])
        .expect("window slot");
    assert_eq!(
        window_slot, saved,
        "the window and streamed sessions differ"
    );
    println!(
        "window: {} rows bit-equal in {window_ms:.0} ms ({:.2} tok/s)",
        prompt.len(),
        prompt.len() as f64 / (window_ms / 1e3)
    );

    // 5. prefix reuse: a full feed, a rollback into the middle of the prompt, then the rest again
    hy.reset();
    for &t in prompt {
        hy.step_logits(&gpu, t).expect("full feed");
    }
    let keep = 5;
    hy.truncate_to(keep).expect("truncate");
    assert_eq!(hy.positions(), keep, "truncated position");
    assert_eq!(hy.history(), &prompt[..keep], "truncated history");
    let t0 = Instant::now();
    let mut reused = Vec::new();
    for &t in &prompt[keep..] {
        reused.push(hy.step_logits(&gpu, t).expect("reused").1);
    }
    let reuse_ms = t0.elapsed().as_secs_f64() * 1e3;
    for (i, (got, want)) in reused.iter().zip(&rows[keep..]).enumerate() {
        same_bits(&format!("reused row {i}"), got, want);
    }
    let reuse_slot = hy
        .slot_bytes(&gpu, reused.last().expect("a suffix"))
        .expect("reuse slot");
    assert_eq!(reuse_slot, saved, "the reused and streamed sessions differ");
    println!(
        "prefix reuse: rolled back to {keep} cells, {} tokens refed bit-equal in {reuse_ms:.0} ms",
        prompt.len() - keep
    );

    let peak = vram_used(&bus).expect("vram_used readable at the end");
    println!(
        "device paths done: K={k}, peak card delta {} MiB (budget {} MiB)",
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
            budget: budget(),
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
        loaded_used.saturating_sub(base) <= budget(),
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
    let spec = Spec::from_set(&set).expect("spec");
    let budget_bytes = budget();
    for k in [24usize, 12, 0] {
        if k > 0 && spec.plan_prefix(KV, k).total() > budget_bytes {
            println!(
                "skip K={k}: plan {} MiB is over the {} MiB budget",
                spec.plan_prefix(KV, k).total() / MIB,
                budget_bytes / MIB
            );
            continue;
        }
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
