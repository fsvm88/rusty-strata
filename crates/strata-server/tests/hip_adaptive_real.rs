//! ADR 0021 stage 4, the real-file cold-start run (hand-run; ignored): the shipped adaptive tier of `HipEngine` on the real
//! Qwen3-30B-A3B Q4_K_M file, started with no profile.
//!
//! The engine is opened the way `strata serve` opens it with `device.expert_adapt_every` set and no `device.expert_profile`
//! (the expert-by-expert cold-start profile, the swap pass at request starts). The learning prompts of
//! `strata-hip/tests/expert_place_real.rs` are fed as separate requests, `ROUNDS` times round, so passes fire. After each
//! request the in-sample hit rate, the decode speed and the swap count are printed (the convergence curve). Then the held-out
//! prompt (never a learning prompt) is timed: one warm-up and `REPS` runs of a 48-token prompt prefix and 16 greedy tokens,
//! the same shape as the stage 2 run, which measured 48.3 ms/token (learned profile) and 51.2 (per-tensor) at the same
//! budget. A per-tensor engine at the same budget is measured the same way in this process, and the held-out tokens of both
//! engines are compared (swaps must not change a token: the logits are bit-equal across placements, ADR 0021 stage 2).
//!
//! Caveat in the numbers: the held-out requests also feed the counters, and a pass can fire at the start of a timed
//! request; the swap count of each timed run is printed so such a run is visible.
//!
//! ```text
//! STRATA_REAL_QWEN3MOE=/data/rusty-strata-models/Qwen3-30B-A3B-Q4_K_M.gguf STRATA_REAL_EXPERT_MIB=7168 \
//!     STRATA_REAL_ADAPT_EVERY=128 STRATA_REAL_MAX_SWAPS=8 \
//!     cargo test --release -p strata-server --features hip --test hip_adaptive_real -- --ignored --nocapture
//! ```
#![cfg(feature = "hip")]
#![allow(missing_docs)]

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use strata_engine::attention::KvFormat;
use strata_engine::sampler::SamplerParams;
use strata_server::engine::{Engine, GenRequest, GenStats};
use strata_server::hip::{HipEngine, HipTier};

const CONTEXT: usize = 320;
const PROMPT: usize = 48;
const DECODE: usize = 16;
const REPS: usize = 5;
const LEARN_GEN: usize = 48;
const ROUNDS: usize = 3;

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

const HELD_OUT: &str = "The night train left the station just after nine, and by midnight the fields outside the window \
    had turned to dark water under a low moon. Anna counted the stops on the printed timetable, folded it twice, and tried \
    to sleep, though the carriage smelled of coffee and wet wool. In the morning the sea would be waiting at the end of \
    the line, grey and loud, and she intended to be the first off the platform.";

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn request(ids: Vec<u32>, max_new: usize) -> GenRequest {
    GenRequest {
        ids,
        max_new,
        sampling: SamplerParams::default(),
        progress: Arc::new(AtomicU64::new(0)),
        prefill: Arc::default(),
        pin: None,
        checkpoint: true,
    }
}

/// Card-wide used video memory from sysfs (the biggest card). Other processes on the card count too.
fn card_used() -> u64 {
    let mut best = (0u64, 0u64);
    if let Ok(dir) = std::fs::read_dir("/sys/class/drm") {
        for e in dir.flatten() {
            let d = e.path().join("device");
            let rd = |n: &str| -> u64 {
                std::fs::read_to_string(d.join(n))
                    .ok()
                    .and_then(|s| s.trim().parse().ok())
                    .unwrap_or(0)
            };
            let total = rd("mem_info_vram_total");
            if total > best.0 {
                best = (total, rd("mem_info_vram_used"));
            }
        }
    }
    best.1
}

/// Samples the card-wide used memory every 100 ms until dropped; `peak` is the maximum seen.
struct Sampler {
    stop: Arc<AtomicBool>,
    peak: Arc<AtomicU64>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl Sampler {
    fn start() -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let peak = Arc::new(AtomicU64::new(0));
        let (s, p) = (stop.clone(), peak.clone());
        let handle = std::thread::spawn(move || {
            while !s.load(Ordering::Relaxed) {
                p.fetch_max(card_used(), Ordering::Relaxed);
                std::thread::sleep(Duration::from_millis(100));
            }
        });
        Self {
            stop,
            peak,
            handle: Some(handle),
        }
    }
    fn peak(&self) -> u64 {
        self.peak.load(Ordering::Relaxed)
    }
}

impl Drop for Sampler {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

struct Run {
    tokens: Vec<u32>,
    stats: GenStats,
    /// Seconds from the request to the first token (the prefill and any pass at the request start).
    first_s: f64,
    /// Milliseconds per decoded token after the first.
    decode_ms: f64,
    swaps: u64,
}

fn run(engine: &HipEngine, ids: Vec<u32>, max_new: usize) -> Run {
    let cancel = AtomicBool::new(false);
    let swaps0 = engine.expert_swaps_total();
    let t0 = Instant::now();
    let mut first = None;
    let mut out = Vec::new();
    let stats = engine
        .generate(&request(ids, max_new), &cancel, &mut |t| {
            if first.is_none() {
                first = Some(t0.elapsed().as_secs_f64());
            }
            out.push(t);
        })
        .expect("generate");
    let total = t0.elapsed().as_secs_f64();
    let first_s = first.unwrap_or(total);
    let decode_ms = if out.len() > 1 {
        (total - first_s) * 1e3 / (out.len() - 1) as f64
    } else {
        0.0
    };
    Run {
        tokens: out,
        stats,
        first_s,
        decode_ms,
        swaps: engine.expert_swaps_total() - swaps0,
    }
}

fn hit_rate(s: &GenStats) -> f64 {
    let h = s.steps.expert_cache_hits.unwrap_or(0) as f64;
    let m = s.steps.expert_cache_misses.unwrap_or(0) as f64;
    if h + m > 0.0 { h / (h + m) } else { f64::NAN }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn open(path: &Path, budget: u64, tier: HipTier) -> HipEngine {
    HipEngine::open_tiered(
        path,
        "real-adapt",
        CONTEXT,
        0,
        None,
        Some(budget),
        None,
        KvFormat::F32,
        None,
        tier,
    )
    .expect("open the real file")
}

/// The held-out measurement: a warm-up, then `REPS` timed runs. Returns (median decode ms, median prompt-to-first s,
/// median hit rate, swaps during the timed runs, tokens of the first timed run).
fn held_out(engine: &HipEngine, ids: &[u32], label: &str) -> (f64, f64, f64, u64, Vec<u32>) {
    let _warm = run(engine, ids.to_vec(), DECODE);
    let mut dec = Vec::new();
    let mut first = Vec::new();
    let mut hit = Vec::new();
    let mut swaps = 0;
    let mut tokens = Vec::new();
    for i in 0..REPS {
        let r = run(engine, ids.to_vec(), DECODE);
        eprintln!(
            "  [{label}] held-out run {i}: first token {:.2}s, decode {:.1} ms/token, hit rate {:.1}%, swaps in run {}",
            r.first_s,
            r.decode_ms,
            hit_rate(&r.stats) * 100.0,
            r.swaps
        );
        dec.push(r.decode_ms);
        first.push(r.first_s);
        hit.push(hit_rate(&r.stats));
        swaps += r.swaps;
        if i == 0 {
            tokens = r.tokens.clone();
        }
    }
    (median(dec), median(first), median(hit), swaps, tokens)
}

#[test]
#[ignore = "real 17 GB file + HIP device; hand-run, GPU tests one at a time"]
fn the_adaptive_tier_from_a_cold_start_on_the_real_qwen3_file() {
    let Some(path) = std::env::var_os("STRATA_REAL_QWEN3MOE") else {
        eprintln!("SKIP: STRATA_REAL_QWEN3MOE is not set");
        return;
    };
    let path = PathBuf::from(path);
    let budget_mib = env_u64("STRATA_REAL_EXPERT_MIB", 7168);
    let budget = budget_mib << 20;
    let every = env_u64("STRATA_REAL_ADAPT_EVERY", 128);
    let max_swaps = env_u64("STRATA_REAL_MAX_SWAPS", 8) as usize;
    let cap = env_u64("STRATA_REAL_VRAM_CAP_BYTES", 12_300_000_000);
    let sampler = Sampler::start();
    let base = card_used();
    eprintln!(
        "budget {budget_mib} MiB of experts; adapt every {every} device tokens, at most {max_swaps} swaps per layer and pass; \
         cap {cap}; baseline used {base} bytes ({:.3} GB)",
        base as f64 / 1e9
    );
    assert!(
        base < 3_500_000_000,
        "the card is not idle: {base} bytes used"
    );

    // ---- A: the per-tensor placement at the same budget (counting on, no placement) ----
    let tmp = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("hip_adaptive_real.strp");
    let t = Instant::now();
    let flat = open(
        &path,
        budget,
        HipTier {
            profile_save: Some(tmp.clone()),
            ..HipTier::default()
        },
    );
    eprintln!("per-tensor load {:.1}s", t.elapsed().as_secs_f64());
    let tok = flat.tokenizer();
    let held: Vec<u32> = tok.encode(HELD_OUT, false).expect("encode");
    let held = held[..PROMPT.min(held.len())].to_vec();
    let learn: Vec<Vec<u32>> = LEARN
        .iter()
        .map(|s| tok.encode(s, false).expect("encode"))
        .collect();
    let (flat_dec, flat_first, flat_hit, _, flat_tokens) = held_out(&flat, &held, "per-tensor");
    eprintln!(
        "per-tensor: decode median {flat_dec:.1} ms/token, prompt-to-first {flat_first:.2}s, hit rate {:.1}%; peak card use so far {:.3} GB",
        flat_hit * 100.0,
        sampler.peak() as f64 / 1e9
    );
    drop(flat);

    // ---- B: the adaptive tier, no profile ----
    let t = Instant::now();
    let eng = open(
        &path,
        budget,
        HipTier {
            adapt_every: Some(every),
            adapt_max_swaps: Some(max_swaps),
            ..HipTier::default()
        },
    );
    eprintln!(
        "adaptive load {:.1}s (cold start: expert-by-expert placement)",
        t.elapsed().as_secs_f64()
    );
    eprintln!("convergence curve (in-sample: the learning prompts themselves):");
    let mut n = 0usize;
    for round in 0..ROUNDS {
        for (i, ids) in learn.iter().enumerate() {
            let r = run(&eng, ids.clone(), LEARN_GEN);
            n += 1;
            eprintln!(
                "  request {n:2} (round {round}, prompt {i}): {} prompt tokens, hit rate {:.1}%, decode {:.1} ms/token, swaps at start {}, total swaps {}, card {:.3} GB",
                ids.len(),
                hit_rate(&r.stats) * 100.0,
                r.decode_ms,
                r.swaps,
                eng.expert_swaps_total(),
                card_used() as f64 / 1e9
            );
            assert!(card_used() < cap, "card-wide used memory reached the cap");
        }
    }
    // one tiny request so a pass pending from the last learning request runs before the held-out measurement
    let _ = run(&eng, held[..2].to_vec(), 1);
    let (ad_dec, ad_first, ad_hit, ad_swaps, ad_tokens) = held_out(&eng, &held, "adaptive");
    eprintln!(
        "adaptive (after {n} learning requests, {} swaps in total): decode median {ad_dec:.1} ms/token, prompt-to-first {ad_first:.2}s, \
         hit rate {:.1}%, swaps during the timed runs {ad_swaps}",
        eng.expert_swaps_total(),
        ad_hit * 100.0
    );
    eprintln!(
        "reference (stage 2, same budget, same machine state class): per-tensor 51.2 ms/token, hit 41.7%; learned profile 48.3 ms/token, hit 54.7%"
    );
    eprintln!(
        "peak card-wide use over the whole run (100 ms sampling): {} bytes ({:.3} GB), cap {cap}",
        sampler.peak(),
        sampler.peak() as f64 / 1e9
    );
    assert_eq!(
        ad_tokens, flat_tokens,
        "swaps must not change a token: the adaptive tier's held-out tokens equal the per-tensor placement's"
    );
    assert!(sampler.peak() < cap, "peak card-wide use reached the cap");
}

/// ADR 0021 stage 5 on the real file: `POST /v1/vram` on a placed model resizes in place. The model is opened as in the cold
/// start (7168 MiB of experts, expert-by-expert placement), warmed with the learning prompts so the counts rank something,
/// then the card is asked to leave 2 GiB more free than it has (a shrink), then the original amount (a grow). Printed: the
/// time of each resize, the card-wide memory before and after, what moved, and the held-out tokens (they must not change,
/// and the prefix cache must still serve the prompt). For scale, the unload-and-reload route's time is measured last.
#[test]
#[ignore = "real 17 GB file + HIP device; hand-run, GPU tests one at a time"]
fn an_in_place_resize_on_the_real_qwen3_file() {
    // any architecture: STRATA_REAL_RESIZE_FILE, else the Qwen3 file
    let Some(path) = std::env::var_os("STRATA_REAL_RESIZE_FILE")
        .or_else(|| std::env::var_os("STRATA_REAL_QWEN3MOE"))
    else {
        eprintln!("SKIP: STRATA_REAL_RESIZE_FILE / STRATA_REAL_QWEN3MOE is not set");
        return;
    };
    let path = PathBuf::from(path);
    let budget = env_u64("STRATA_REAL_EXPERT_MIB", 7168) << 20;
    let cap = env_u64("STRATA_REAL_VRAM_CAP_BYTES", 12_300_000_000);
    let sampler = Sampler::start();
    let eng = open(
        &path,
        budget,
        HipTier {
            adapt_every: Some(128),
            adapt_max_swaps: Some(8),
            ..HipTier::default()
        },
    );
    let tok = eng.tokenizer();
    let held: Vec<u32> = tok.encode(HELD_OUT, false).expect("encode");
    let held = held[..PROMPT.min(held.len())].to_vec();
    let learn: Vec<Vec<u32>> = LEARN
        .iter()
        .map(|s| tok.encode(s, false).expect("encode"))
        .collect();
    for ids in learn.iter().chain(learn.iter()) {
        let _ = run(&eng, ids.clone(), LEARN_GEN);
    }
    let base = run(&eng, held.clone(), DECODE);
    let used0 = card_used();
    assert!(
        used0 < cap,
        "the card is at {used0} bytes before the resize: lower STRATA_REAL_EXPERT_MIB"
    );
    eprintln!(
        "before: card {:.3} GB, decode {:.1} ms/token, hit {:.1}%",
        used0 as f64 / 1e9,
        base.decode_ms,
        hit_rate(&base.stats) * 100.0
    );
    let free_mib = |c: u64| (17_095_983_104u64.saturating_sub(c)) >> 20;
    for (label, reserve_mib) in [
        ("shrink (reserve = free + 2048 MiB)", free_mib(used0) + 2048),
        ("grow back (reserve = original free)", free_mib(used0)),
    ] {
        let t = Instant::now();
        let ans = eng.resize_expert_cache(reserve_mib).expect("resize");
        let secs = t.elapsed().as_secs_f64();
        let used = card_used();
        std::thread::sleep(Duration::from_secs(3));
        eprintln!(
            "  card-wide use right after: {:.3} GB, 3 s later: {:.3} GB",
            used as f64 / 1e9,
            card_used() as f64 / 1e9
        );
        let r = run(&eng, held.clone(), DECODE);
        eprintln!(
            "{label}: {secs:.3}s, card {:.3} GB (delta {:+.0} MiB); answer {ans}; next request: decode {:.1} ms/token, hit {:.1}%, cached {} tokens, tokens equal: {}",
            used as f64 / 1e9,
            (used as f64 - used0 as f64) / 1048576.0,
            r.decode_ms,
            hit_rate(&r.stats) * 100.0,
            r.stats.cached_tokens,
            r.tokens == base.tokens
        );
        assert_eq!(r.tokens, base.tokens, "the text does not change");
        assert!(
            r.stats.cached_tokens > 0,
            "the loaded model and its prefix cache survive"
        );
        assert!(card_used() < cap && sampler.peak() < cap);
    }
    // the unload-and-reload route, for scale: a model that is not placed per expert takes it, so time the load itself
    drop(eng);
    let t = Instant::now();
    let again = open(&path, budget, HipTier::default());
    eprintln!(
        "for scale: a fresh load of the same file takes {:.1}s (an unload and reload resize pays this and drops the sequence and the prefix cache)",
        t.elapsed().as_secs_f64()
    );
    drop(again);
    eprintln!("peak card-wide use: {:.3} GB", sampler.peak() as f64 / 1e9);
}

/// Topic B: prompts far from the English prose, code, chat and data of `LEARN` (Italian, Chinese, SQL, a shell session).
const TOPIC_B: [&str; 4] = [
    "La mattina presto il mercato di Porta Palazzo si riempie di voci: i venditori di frutta gridano i prezzi, le massaie \
     contrattano sui pomodori e un vecchio ambulante offre castagne calde a chiunque passi. Più in là, all'ombra del \
     portico, due ragazzi suonano la fisarmonica per qualche moneta.",
    "清晨的菜市场格外热闹，摊贩们大声吆喝着新鲜的蔬菜和水果。一位老奶奶仔细挑选着番茄，一边和卖菜的年轻人聊起今年的天气。\
     远处传来自行车的铃声，空气里混合着豆浆和油条的香味。",
    "SELECT c.name, COUNT(o.id) AS orders, SUM(o.total) AS revenue FROM customers c LEFT JOIN orders o ON o.customer_id = c.id \
     WHERE o.created_at >= DATE '2026-01-01' GROUP BY c.name HAVING SUM(o.total) > 1000 ORDER BY revenue DESC LIMIT 20;",
    "$ ls -la /var/log | head -5\ntotal 4120\ndrwxr-xr-x 12 root root 4096 Nov  5 06:25 .\n$ grep -c error /var/log/syslog\n17\n$ \
     journalctl -u nginx --since yesterday | tail -3\nNov 05 06:21:14 web1 nginx[812]: worker process 4417 exited",
];

/// Topic-B held-out prompt (Italian again, but a text of its own).
const HELD_OUT_B: &str = "Il treno per Torino partì con dieci minuti di ritardo, e Marta si sistemò vicino al finestrino con un libro \
    che non avrebbe letto. Fuori scorrevano le risaie allagate, grigie sotto un cielo basso, e ogni tanto una garzetta \
    si alzava in volo lungo il canale.";

/// ADR 0021 stage 4 after a topic change, and the duration of a pass, on the real file: the adaptive tier from a cold start
/// learns topic A (the `LEARN` prompts, three rounds), then the traffic switches to topic B (four prompts in other
/// languages and formats, four rounds). Printed per request: the in-sample hit rate, the swaps made at the request's start and
/// the seconds that pass took (`expert_pass_seconds_total`); then the held-out prompts of both topics.
#[test]
#[ignore = "real 17 GB file + HIP device; hand-run, GPU tests one at a time"]
fn the_adaptive_tier_after_a_topic_change_and_the_cost_of_a_pass() {
    let Some(path) = std::env::var_os("STRATA_REAL_QWEN3MOE") else {
        eprintln!("SKIP: STRATA_REAL_QWEN3MOE is not set");
        return;
    };
    let path = PathBuf::from(path);
    let budget = env_u64("STRATA_REAL_EXPERT_MIB", 7168) << 20;
    let max_swaps = env_u64("STRATA_REAL_MAX_SWAPS", 8) as usize;
    let cap = env_u64("STRATA_REAL_VRAM_CAP_BYTES", 12_300_000_000);
    let sampler = Sampler::start();
    let eng = open(
        &path,
        budget,
        HipTier {
            adapt_every: Some(128),
            adapt_max_swaps: Some(max_swaps),
            ..HipTier::default()
        },
    );
    assert!(card_used() < cap, "the card is over the cap after the load");
    let tok = eng.tokenizer();
    let enc = |s: &str| tok.encode(s, false).expect("encode");
    let a: Vec<Vec<u32>> = LEARN.iter().map(|s| enc(s)).collect();
    let b: Vec<Vec<u32>> = TOPIC_B.iter().map(|s| enc(s)).collect();
    let held_a = enc(HELD_OUT)[..PROMPT].to_vec();
    let held_b = enc(HELD_OUT_B);
    let held_b = held_b[..PROMPT.min(held_b.len())].to_vec();
    let mut n = 0;
    let mut phase = |label: &str, prompts: &[Vec<u32>], rounds: usize| {
        for round in 0..rounds {
            for (i, ids) in prompts.iter().enumerate() {
                let (swaps0, secs0) = (eng.expert_swaps_total(), eng.expert_pass_seconds_total());
                let r = run(&eng, ids.clone(), LEARN_GEN);
                n += 1;
                eprintln!(
                    "  {label} request {n:2} (round {round}, prompt {i}): {} prompt tokens, hit {:.1}%, decode {:.1} ms/token, swaps at start {}, pass {:.0} ms",
                    ids.len(),
                    hit_rate(&r.stats) * 100.0,
                    r.decode_ms,
                    eng.expert_swaps_total() - swaps0,
                    (eng.expert_pass_seconds_total() - secs0) * 1e3
                );
                assert!(card_used() < cap, "the card reached the cap");
            }
        }
    };
    eprintln!("topic A, cold start:");
    phase("A", &a, env_u64("STRATA_REAL_TOPIC_A_ROUNDS", 3) as usize);
    let _ = run(&eng, held_a[..2].to_vec(), 1);
    let (da, _, ha, _, _) = held_out(&eng, &held_a, "held-out A after A");
    let (db0, _, hb0, _, _) = held_out(&eng, &held_b, "held-out B after A");
    eprintln!(
        "after topic A: held-out A {da:.1} ms/token hit {:.1}%; held-out B {db0:.1} ms/token hit {:.1}%",
        ha * 100.0,
        hb0 * 100.0
    );
    eprintln!("traffic switches to topic B:");
    phase("B", &b, 4);
    let _ = run(&eng, held_b[..2].to_vec(), 1);
    let (db1, _, hb1, _, _) = held_out(&eng, &held_b, "held-out B after B");
    let (da1, _, ha1, _, _) = held_out(&eng, &held_a, "held-out A after B");
    eprintln!(
        "after topic B: held-out B {db1:.1} ms/token hit {:.1}%; held-out A {da1:.1} ms/token hit {:.1}%",
        hb1 * 100.0,
        ha1 * 100.0
    );
    let passes = eng.expert_swaps_total();
    eprintln!(
        "all passes: {} swaps in {:.3} s in total (max {max_swaps} per layer and pass); peak card {:.3} GB",
        passes,
        eng.expert_pass_seconds_total(),
        sampler.peak() as f64 / 1e9
    );
    assert!(sampler.peak() < cap);
}
