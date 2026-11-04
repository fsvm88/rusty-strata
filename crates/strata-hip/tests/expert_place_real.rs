//! ADR 0021 stage 2, the real-file evidence run: the real Qwen3-30B-A3B Q4_K_M file on the HIP backend (hand-run; ignored).
//!
//! Phase A learns a profile: the per-tensor offload at the expert budget, route counting on, a fixed set of learning
//! prompts decoded greedily; the counts are folded into a `Profile` and written with `expert_plan::write_atomic`, then
//! read back with `Profile::from_bytes`.
//!
//! Phase B compares three placements at the same expert budget on one held-out prompt (never used for learning):
//! (1) the per-tensor placement (no profile), (2) the per-expert placement with the layer-major ranking (a profile that
//! ranks every (layer, expert) in layer order, which is the planner's default), (3) the per-expert placement with the
//! learned profile. Each configuration: one warm-up run, then `REPS` timed runs of a 48-token prompt through `prefill`
//! and 16 greedy tokens. Hit rates come from the routed-use accounting (`take_expert_stats`). The first timed run's
//! logits are compared bit for bit across the three placements. Then the CPU engine's greedy tokens are fed to each
//! placement (teacher-forced), and the per-step top-1 agreement and worst relative logit difference against the CPU's
//! rows are reported against the neighbouring test's float-order floor. The first free-running divergence from the CPU
//! engine is printed with the top-2 logits of both.
//!
//! The configurations run one after another, each in its own model load, and the card-wide used memory is checked
//! against the cap at every checkpoint (`STRATA_REAL_VRAM_CAP_BYTES`, default 12.3 GB; the other processes count too).
//!
//! ```text
//! STRATA_REAL_QWEN3MOE=/data/rusty-strata-models/Qwen3-30B-A3B-Q4_K_M.gguf STRATA_REAL_EXPERT_MIB=7168 \
//!     cargo test --release -p strata-hip --test expert_place_real -- --ignored --nocapture
//! ```
//! `STRATA_REAL_PROFILE` sets where the learned profile is written (default: the test target's temp dir).
#![allow(missing_docs)]

use std::time::Instant;

use strata_engine::expert_plan::{self, Profile};
use strata_engine::qwen3moe::Qwen3Moe;
use strata_gguf::GgufSet;
use strata_hip::qwen3moe::HipQwen3Moe;
use strata_hip::{ExpertStats, Hip};

const CONTEXT: usize = 256;
const PROMPT: usize = 48;
const DECODE: usize = 16;
const REPS: usize = 5;
const LEARN_GEN: usize = 48;

/// The learning prompts: four genres (prose, code, chat, structured data). Never the held-out prompt.
const LEARN: [&str; 4] = [
    "Photosynthesis converts light energy into chemical energy. Chlorophyll absorbs mostly blue and red light, which is \
     why the reflected green makes leaves look green. The light reactions split water and release oxygen, and the \
     Calvin cycle fixes carbon dioxide into sugars that the plant can store and move.",
    "def merge_sorted(a, b):\n    out, i, j = [], 0, 0\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n            \
     out.append(a[i]); i += 1\n        else:\n            out.append(b[j]); j += 1\n    return out + a[i:] + b[j:]\n\n\
     # check the merge on two small lists\nprint(merge_sorted([1, 4, 9], [2, 3, 10]))",
    "User: My sourdough came out dense. What should I check first?\nAssistant: Start with the starter. It should double within \
     four to six hours of feeding. Then check the hydration, the bulk fermentation time, and whether the loaf was shaped \
     tightly enough to hold the gas it made.",
    "{\"name\": \"inventory\", \"items\": [{\"sku\": \"A-102\", \"qty\": 14}, {\"sku\": \"B-377\", \"qty\": 0}], \
     \"updated\": \"2026-11-04\"}\nThe warehouse report lists two items. Item B-377 is out of stock and must be reordered \
     before the Friday shipment.",
];

/// The held-out prompt: fiction in a different register, used only for the timing and the comparison.
const HELD_OUT: &str = "The night train left the station just after nine, and by midnight the fields outside the window \
    had turned to dark water under a low moon. Anna counted the stops on the printed timetable, folded it twice, and tried \
    to sleep, though the carriage smelled of coffee and wet wool. In the morning the sea would be waiting at the end of \
    the line, grey and loud, and she intended to be the first off the platform.";

fn argmax(v: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best as u32
}

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// Median with the range of repeated measurements.
fn stats(mut v: Vec<f64>) -> String {
    v.sort_by(|a, b| a.total_cmp(b));
    format!(
        "median {:.1} (min {:.1}, max {:.1}, n {})",
        v[v.len() / 2],
        v[0],
        v[v.len() - 1],
        v.len()
    )
}

/// Card-wide used video memory in bytes: total minus free. Other processes on the card count too.
fn used_bytes(hip: &Hip) -> u64 {
    let total = hip.info().total_bytes as u64;
    let free = hip.free_bytes_now().expect("free bytes") as u64;
    total.saturating_sub(free)
}

/// Fails the run when the card-wide used memory is at or above the cap, and returns the value.
fn checked(label: &str, used: u64, cap: u64) -> u64 {
    eprintln!(
        "VRAM used (card-wide) at {label}: {used} bytes ({:.3} GB)",
        used as f64 / 1e9
    );
    assert!(
        used < cap,
        "card-wide used memory {used} bytes at {label} reached the cap {cap}"
    );
    used
}

/// The per-configuration measurements of phase B.
struct Config {
    label: &'static str,
    /// Stored bytes of the expert tensors resident in video memory (total minus offloaded).
    resident_bytes: u64,
    offloaded_bytes: u64,
    /// Experts in video memory: a per-expert plan's resident set, or for the per-tensor placement the experts of the
    /// device layers whose three tensors are all resident (`expert_slots`).
    resident_experts: u64,
    prompt_ms: Vec<f64>,
    decode_ms: Vec<f64>,
    /// Per timed run: hits, misses and hit rate (`hits / (hits + misses)`).
    hits: Vec<u64>,
    misses: Vec<u64>,
    /// Logits of the first timed run: the prompt's last row, then one row per decoded token.
    logits: Vec<Vec<f32>>,
    tokens: Vec<u32>,
    /// Teacher-forced logits: the CPU engine's greedy tokens fed to this placement; row `i` is the prediction for
    /// generated token `i` given the prompt and the CPU tokens before it (row 0 is the prompt's last row).
    teacher_rows: Vec<Vec<f32>>,
    /// Whether the later timed runs reproduced the first run's logits bit for bit.
    repeats_equal: bool,
    peak_used: u64,
}

/// Loads one configuration and runs the warm-up and the timed repetitions. `profile` is `None` for the per-tensor
/// placement; `budget` is the expert budget in bytes; `expert_bytes_total` is the stored size of all routed experts.
// the eight inputs are the test's fixed setup; a struct would only rename them
#[allow(clippy::too_many_arguments)]
fn run_config(
    label: &'static str,
    set: &GgufSet,
    prompt: &[u32],
    budget: u64,
    cap: u64,
    expert_bytes_total: u64,
    profile: Option<Profile>,
    cpu_tokens: &[u32],
) -> Config {
    let hip = Hip::open().expect("HIP device");
    let mut peak = checked(&format!("{label}: before the load"), used_bytes(&hip), cap);
    // route counting on for every configuration, so the three pay the same counting cost (ADR 0019 seventh addendum)
    hip.set_route_counting(true);
    hip.set_expert_profile(profile);
    let t = Instant::now();
    let mut m = HipQwen3Moe::load_offload(hip, set, CONTEXT, budget).expect("load_offload");
    eprintln!(
        "{label}: loaded in {:.1}s; placed per expert: {}",
        t.elapsed().as_secs_f64(),
        m.hip().expert_placed()
    );
    peak = peak.max(checked(
        &format!("{label}: after the load"),
        used_bytes(m.hip()),
        cap,
    ));
    let offloaded_bytes = m.offloaded_bytes();
    let resident_bytes = expert_bytes_total.saturating_sub(offloaded_bytes);
    let resident_experts = m.expert_slots();

    // warm-up, excluded: its routed uses are dropped from the stats
    let run = |m: &mut HipQwen3Moe| -> (f64, f64, Vec<Vec<f32>>, Vec<u32>) {
        m.reset();
        let t = Instant::now();
        m.prefill(&prompt[..prompt.len() - 1]).expect("prefill");
        let mut last = m
            .forward(prompt[prompt.len() - 1])
            .expect("last prompt token");
        let prompt_ms = t.elapsed().as_secs_f64() * 1000.0 / prompt.len() as f64;
        let mut rows = vec![last.clone()];
        let mut tokens = Vec::with_capacity(DECODE);
        let t = Instant::now();
        for _ in 0..DECODE {
            let next = argmax(&last);
            tokens.push(next);
            last = m.forward(next).expect("decode");
            rows.push(last.clone());
        }
        let decode_ms = t.elapsed().as_secs_f64() * 1000.0 / DECODE as f64;
        (prompt_ms, decode_ms, rows, tokens)
    };
    let _ = run(&mut m);
    let _ = m.take_expert_stats();
    peak = peak.max(checked(
        &format!("{label}: after the warm-up"),
        used_bytes(m.hip()),
        cap,
    ));

    let mut out = Config {
        label,
        resident_bytes,
        offloaded_bytes,
        resident_experts,
        prompt_ms: Vec::new(),
        decode_ms: Vec::new(),
        hits: Vec::new(),
        misses: Vec::new(),
        logits: Vec::new(),
        tokens: Vec::new(),
        teacher_rows: Vec::new(),
        repeats_equal: true,
        peak_used: 0,
    };
    for rep in 0..REPS {
        let (pms, dms, rows, tokens) = run(&mut m);
        let s: ExpertStats = m.take_expert_stats().expect("routed-use accounting is on");
        out.prompt_ms.push(pms);
        out.decode_ms.push(dms);
        out.hits.push(s.hits);
        out.misses.push(s.misses);
        peak = peak.max(checked(
            &format!("{label}: timed run {rep}"),
            used_bytes(m.hip()),
            cap,
        ));
        if rep == 0 {
            out.logits = rows;
            out.tokens = tokens;
        } else {
            out.repeats_equal &= rows == out.logits;
        }
    }
    // teacher-forced: the CPU engine's greedy tokens are fed to this placement (ADR 0021 real-file run, follow-up)
    m.reset();
    m.prefill(&prompt[..prompt.len() - 1])
        .expect("teacher prefill");
    let mut last = m
        .forward(prompt[prompt.len() - 1])
        .expect("teacher last prompt token");
    out.teacher_rows.push(last.clone());
    for &t in cpu_tokens {
        last = m.forward(t).expect("teacher decode");
        out.teacher_rows.push(last.clone());
    }
    peak = peak.max(checked(
        &format!("{label}: after the teacher-forced pass"),
        used_bytes(m.hip()),
        cap,
    ));
    out.peak_used = peak;
    out
}

/// The index of the largest value, and the top two values with their indices (second is `(index, value)`).
fn top2(v: &[f32]) -> ((usize, f32), (usize, f32)) {
    let mut a = (0usize, f32::NEG_INFINITY);
    let mut b = (0usize, f32::NEG_INFINITY);
    for (i, &x) in v.iter().enumerate() {
        if x > a.1 {
            b = a;
            a = (i, x);
        } else if x > b.1 {
            b = (i, x);
        }
    }
    (a, b)
}

/// The largest magnitude of a logit row (the scale of the relative measures).
fn row_scale(v: &[f32]) -> f32 {
    v.iter().fold(0f32, |a, &b| a.max(b.abs())).max(1e-30)
}

/// The worst relative logit difference of one row against the reference, scaled by the reference's largest magnitude
/// (the neighbouring `qwen3moe_real_hip` test's measure).
fn worst_relative(got: &[f32], want: &[f32]) -> f64 {
    let scale = want.iter().fold(0f32, |a, &b| a.max(b.abs())).max(1e-30);
    got.iter()
        .zip(want)
        .fold(0f64, |a, (&g, &w)| a.max(f64::from((g - w).abs() / scale)))
}

/// The file's own float-order sensitivity: 8.309e-2 under a 1e-5 nudge of every layer input (S17b, the real oracle), as
/// `qwen3moe_real_hip` uses it. Cited, not re-measured in this test.
const FLOOR: f64 = 8.309e-2;

/// The share of all routed uses covered by the top `k` (layer, expert) pairs, hottest first.
fn top_share(sorted_desc: &[u64], total: u64, k: usize) -> f64 {
    let covered: u64 = sorted_desc.iter().take(k).sum();
    covered as f64 / total as f64
}

// covers S08-R011 (per-expert placement from a learned profile, real file; ADR 0021 stage 2)
#[test]
#[ignore = "real 17 GB file + HIP device; hand-run, GPU tests one at a time"]
fn the_learned_profile_placement_on_the_real_qwen3_file() {
    let Some(path) = std::env::var_os("STRATA_REAL_QWEN3MOE") else {
        eprintln!("SKIP: STRATA_REAL_QWEN3MOE is not set");
        return;
    };
    let budget_mib = env_u64("STRATA_REAL_EXPERT_MIB", 7168);
    let budget = budget_mib << 20;
    let cap = env_u64("STRATA_REAL_VRAM_CAP_BYTES", 12_300_000_000);
    let profile_path = std::env::var_os("STRATA_REAL_PROFILE").map_or_else(
        || std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("expert_place_real.strp"),
        std::path::PathBuf::from,
    );
    let set = GgufSet::open(std::path::Path::new(&path)).expect("open the real file");
    let cpu = Qwen3Moe::load(&set).expect("cpu model");
    let (n_layer, n_expert, n_used) = (cpu.hp.n_layer, cpu.hp.n_expert, cpu.hp.n_expert_used);
    let tok = strata_tok::Tokenizer::from_gguf(&set).expect("tokenizer");
    eprintln!(
        "file {}; {n_layer} layers x {n_expert} experts, {n_used} used per token; budget {budget_mib} MiB of experts; cap {} bytes",
        path.to_string_lossy(),
        cap
    );
    // the stored bytes of all routed expert tensors (the three fused matrices of every layer)
    let expert_bytes_total: u64 = (0..n_layer)
        .flat_map(|l| {
            ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"]
                .map(move |t| format!("blk.{l}.{t}.weight"))
        })
        .map(|name| set.tensor_data(&name).expect("expert tensor").len() as u64)
        .sum();
    eprintln!(
        "routed expert bytes in the file: {} MiB",
        expert_bytes_total >> 20
    );

    // ---- Phase A: learn a profile from the per-tensor offload at the same budget ----
    let t = Instant::now();
    let hip = Hip::open().expect("HIP device");
    let used0 = checked("before the learning load", used_bytes(&hip), cap);
    hip.set_route_counting(true);
    let mut m = HipQwen3Moe::load_offload(hip, &set, CONTEXT, budget).expect("learning load");
    eprintln!(
        "learning load {:.1}s (per-tensor, counting on); baseline used {used0} bytes",
        t.elapsed().as_secs_f64()
    );
    let mut learn_tokens = 0usize;
    let mut learn_peak = checked("after the learning load", used_bytes(m.hip()), cap);
    for (i, text) in LEARN.iter().enumerate() {
        let ids = tok.encode(text, false).expect("encode");
        m.reset();
        m.prefill(&ids[..ids.len() - 1]).expect("learning prefill");
        let mut last = m.forward(ids[ids.len() - 1]).expect("learning forward");
        for _ in 0..LEARN_GEN {
            last = m.forward(argmax(&last)).expect("learning decode");
        }
        learn_tokens += ids.len() + LEARN_GEN;
        learn_peak = learn_peak.max(checked(
            &format!("learning prompt {i}"),
            used_bytes(m.hip()),
            cap,
        ));
        eprintln!("learning prompt {i}: {} prompt tokens", ids.len());
    }
    let counts = m
        .take_route_counts()
        .expect("route counts")
        .expect("route counting is on");
    let learn_slots = m.expert_slots() as u32;
    drop(m);
    let profile = Profile::from_counts(n_layer as u32, n_expert as u32, learn_slots, &counts);
    expert_plan::write_atomic(&profile_path, &profile.to_bytes()).expect("write the profile");
    let saved = std::fs::read(&profile_path).expect("read the profile back");
    let profile = Profile::from_bytes(&saved).expect("the saved profile parses");
    eprintln!(
        "learned profile: {} learning tokens, {} routed uses ({} per token-layer of the file), {} of {} (layer, expert) pairs \
         used; written to {} ({} bytes)",
        learn_tokens,
        counts.iter().sum::<u64>(),
        n_used,
        profile.ranked.len(),
        n_layer * n_expert,
        profile_path.display(),
        saved.len()
    );
    // the concentration of the learned counts
    let total: u64 = counts.iter().sum();
    let mut sorted = counts.clone();
    sorted.sort_unstable_by(|a, b| b.cmp(a));
    let pairs = n_layer * n_expert;
    for pct in [10usize, 25, 50] {
        let k = pairs * pct / 100;
        eprintln!(
            "concentration: top {pct}% of (layer, expert) pairs ({k} pairs) cover {:.1}% of the routed uses",
            100.0 * top_share(&sorted, total, k)
        );
    }
    eprintln!(
        "learning-run peak used memory: {:.3} GB",
        learn_peak as f64 / 1e9
    );

    // ---- Phase B: the held-out prompt under the three placements ----
    let held: Vec<u32> = tok.encode(HELD_OUT, false).expect("encode");
    assert!(
        held.len() >= PROMPT,
        "the held-out prompt has {} tokens, need {PROMPT}",
        held.len()
    );
    let prompt: Vec<u32> = held[..PROMPT].to_vec();
    eprintln!(
        "held-out prompt: {} tokens (the first {PROMPT} are timed)",
        held.len()
    );

    // the CPU reference's greedy tokens for the same prompt and continuation
    let t = Instant::now();
    let mut st = cpu.new_state();
    let mut last = Vec::new();
    for &t_id in &prompt {
        last = cpu.forward(&mut st, t_id).expect("cpu forward");
    }
    // cpu_rows[i] predicts generated token i given the prompt and cpu_tokens[..i] (the same layout as the HIP rows)
    let mut cpu_tokens = Vec::with_capacity(DECODE);
    let mut cpu_rows = vec![last.clone()];
    for _ in 0..DECODE {
        let next = argmax(&last);
        cpu_tokens.push(next);
        last = cpu.forward(&mut st, next).expect("cpu forward");
        cpu_rows.push(last.clone());
    }
    eprintln!(
        "CPU reference: {DECODE} greedy tokens in {:.1}s",
        t.elapsed().as_secs_f64()
    );
    drop(cpu);

    // the layer-major ranking: every (layer, expert) in order, which the planner fills layer by layer
    let layer_major = Profile {
        n_layers: n_layer as u32,
        n_expert: n_expert as u32,
        slots: 0,
        ranked: (0..n_layer)
            .flat_map(|l| (0..n_expert).map(move |e| (l as u16, e as u16)))
            .collect(),
    };
    let configs = [
        run_config(
            "(1) per-tensor",
            &set,
            &prompt,
            budget,
            cap,
            expert_bytes_total,
            None,
            &cpu_tokens,
        ),
        run_config(
            "(2) per-expert, layer-major",
            &set,
            &prompt,
            budget,
            cap,
            expert_bytes_total,
            Some(layer_major),
            &cpu_tokens,
        ),
        run_config(
            "(3) per-expert, learned",
            &set,
            &prompt,
            budget,
            cap,
            expert_bytes_total,
            Some(profile),
            &cpu_tokens,
        ),
    ];

    // ---- report ----
    let uses_per_run = (PROMPT + DECODE) as u64 * n_used as u64 * n_layer as u64;
    eprintln!("routed uses per timed run (prompt + decode rows x used x layers): {uses_per_run}");
    for c in &configs {
        let rates: Vec<f64> = c
            .hits
            .iter()
            .zip(&c.misses)
            .map(|(&h, &mi)| 100.0 * h as f64 / (h + mi) as f64)
            .collect();
        eprintln!(
            "{}: resident {} MiB of {} MiB expert bytes ({} MiB offloaded); resident experts {} of {}; peak used {:.3} GB",
            c.label,
            c.resident_bytes >> 20,
            expert_bytes_total >> 20,
            c.offloaded_bytes >> 20,
            c.resident_experts,
            n_layer * n_expert,
            c.peak_used as f64 / 1e9
        );
        eprintln!(
            "  prompt ms/token {}; decode ms/token {}",
            stats(c.prompt_ms.clone()),
            stats(c.decode_ms.clone())
        );
        eprintln!(
            "  hit rate % {}; hits {:?} misses {:?}; repeated runs bit-equal {}",
            stats(rates),
            c.hits,
            c.misses,
            c.repeats_equal
        );
    }
    let bits_equal = |a: &[Vec<f32>], b: &[Vec<f32>]| {
        a.len() == b.len()
            && a.iter().zip(b).all(|(x, y)| {
                x.len() == y.len() && x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits())
            })
    };
    let base = &configs[0].logits;
    let base_teacher = &configs[0].teacher_rows;
    for c in &configs {
        eprintln!(
            "{}: free-running logits bit-equal to (1) over {} rows: {}; teacher-forced logits bit-equal to (1): {}; \
             free-running greedy tokens equal the CPU engine's: {} (HIP {:?})",
            c.label,
            c.logits.len(),
            bits_equal(&c.logits, base),
            bits_equal(&c.teacher_rows, base_teacher),
            c.tokens == cpu_tokens,
            c.tokens
        );
    }
    eprintln!("CPU greedy tokens (free-running, the reference): {cpu_tokens:?}");

    // the first divergence of the free-running greedy tokens (placement (1); the other placements have the same tokens)
    match (0..DECODE).find(|&i| configs[0].tokens[i] != cpu_tokens[i]) {
        None => eprintln!("free-running greedy tokens: no divergence from the CPU engine"),
        Some(d) => {
            let hip_row = &configs[0].logits[d];
            let cpu_row = &cpu_rows[d];
            let ((ca, cv), (cb, cw)) = top2(cpu_row);
            let ((ha, hv), (hb, hw)) = top2(hip_row);
            eprintln!(
                "first free-running divergence at generated token {d} (both prefixes equal up to it):\n  \
                 CPU top-2: {ca} ({cv:.4}), {cb} ({cw:.4}); margin {:.4} = {:.3e} of the row's max |logit|\n  \
                 HIP top-2: {ha} ({hv:.4}), {hb} ({hw:.4}); margin {:.4} = {:.3e} of the row's max |logit|\n  \
                 HIP's logit of the CPU token {ca}: {:.4}; CPU's logit of the HIP token {ha}: {:.4}",
                cv - cw,
                f64::from(cv - cw) / f64::from(row_scale(cpu_row)),
                hv - hw,
                f64::from(hv - hw) / f64::from(row_scale(hip_row)),
                hip_row[ca],
                cpu_row[ha]
            );
        }
    }

    // the teacher-forced comparison: the CPU engine's tokens fed to each placement, per step against the CPU's rows
    let mut teacher_summary = Vec::new();
    for c in &configs {
        eprintln!("{} teacher-forced vs the CPU engine:", c.label);
        let (mut mismatch, mut worst) = (0usize, 0f64);
        // a top-1 flip is accepted only when the CPU's own margin is inside the floor, scaled by the row's max |logit|
        let mut flips_near_tie = true;
        for (i, want) in cpu_rows.iter().enumerate().take(DECODE) {
            let got = &c.teacher_rows[i];
            let ((ga, _), _) = top2(got);
            let ((wa, wv), (_, ww)) = top2(want);
            let rel = worst_relative(got, want);
            let margin_rel = f64::from(wv - ww) / f64::from(row_scale(want));
            if ga != wa {
                mismatch += 1;
                flips_near_tie &= margin_rel < FLOOR;
            }
            worst = worst.max(rel);
            eprintln!(
                "  step {i:2}: CPU top-1 {wa:6}, HIP top-1 {ga:6} ({}); CPU margin {margin_rel:.3e} of max |logit|; worst relative logit diff {rel:.3e}",
                if ga == wa { "agree" } else { "DIFFER" }
            );
        }
        eprintln!(
            "  summary: top-1 agreement {}/{DECODE}; every disagreeing step is a near tie inside the floor: {flips_near_tie}; worst relative logit diff {worst:.3e} = {:.2}x the CPU float-order floor {FLOOR:.3e} (S17b, cited)",
            DECODE - mismatch,
            worst / FLOOR
        );
        teacher_summary.push((c.label, mismatch, worst, flips_near_tie));
    }

    // what is asserted: the placements agree with each other bit for bit (free-running and teacher-forced), and each
    // placement's teacher-forced top-1 agreement and worst relative diff sit inside the neighbour's envelope. The
    // free-running greedy tokens against the CPU engine are reported, not asserted (a near tie can flip them).
    for c in &configs[1..] {
        assert!(
            bits_equal(&c.logits, base),
            "{} free-running logits differ from the per-tensor placement",
            c.label
        );
        assert!(
            bits_equal(&c.teacher_rows, base_teacher),
            "{} teacher-forced logits differ from the per-tensor placement",
            c.label
        );
    }
    for (label, _mismatch, worst, near_tie) in teacher_summary {
        assert!(
            near_tie,
            "{label}: a teacher-forced top-1 disagreement is not a near tie inside the float-order floor"
        );
        assert!(
            worst < FLOOR,
            "{label}: worst relative logit diff {worst:e} over the CPU float-order floor {FLOOR:e}"
        );
    }
}
