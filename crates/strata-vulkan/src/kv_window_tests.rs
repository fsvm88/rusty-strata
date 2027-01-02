//! S19-R195 (ADR 0068): a resident KV window changes no bit. Each engine with a window is run beside the same engine
//! with the whole cache on the card, over synthetic models, windows shorter than a chunk and longer than one, prompts
//! over several chunks and decode past the window. Run serially: one test injects a fault.

use strata_testkit::parity::set_of;
use strata_testkit::{self as testkit, faults};

use crate::{MixtralVk, Qwen2Vk, Qwen3Vk, VkEngine, VkError};
use strata_gguf::GgufSet;

/// The engine's context, above the synthetic files' own `context_length`, which the Vulkan engines do not read.
const CTX: usize = 640;
/// Several chunks of 64 rows, so the rings wrap, and past the kernel's first tile of 256 cells.
const PROMPT: usize = 330;

trait Engine<'a>: VkEngine + Sized {
    fn open_with(set: &'a GgufSet, window: Option<usize>) -> Result<Self, VkError>;
    fn feed(&mut self, tokens: &[u32]) -> Vec<f32>;
}

macro_rules! engine {
    ($($ty:ident),+) => {$(
        impl<'a> Engine<'a> for $ty<'a> {
            fn open_with(set: &'a GgufSet, window: Option<usize>) -> Result<Self, VkError> {
                $ty::open_windowed(set, CTX, u64::MAX, window)
            }
            fn feed(&mut self, tokens: &[u32]) -> Vec<f32> {
                $ty::prefill(self, tokens).unwrap()
            }
        }
    )+};
}
engine!(Qwen3Vk, Qwen2Vk, MixtralVk);

fn tokens(from: usize, n: usize) -> Vec<u32> {
    (from..from + n)
        .map(|i| ((i * 7 + 3) % 96) as u32)
        .collect()
}

fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

/// The prompt's logits and those of some decode steps.
fn run<'a>(e: &mut impl Engine<'a>) -> Vec<Vec<u32>> {
    let mut out = vec![bits(&e.feed(&tokens(0, PROMPT)))];
    for t in tokens(PROMPT, 6) {
        out.push(bits(&e.step(t).unwrap()));
    }
    // a short chunk after single tokens
    out.push(bits(&e.feed(&tokens(PROMPT + 6, 11))));
    out
}

/// Both routes of a routed token: every expert resident (on the card), and a pool one byte short (on the host).
fn for_budgets<'a, E: Engine<'a>>(set: &'a GgufSet, windows: &[usize], what: &str) {
    for short in [false, true] {
        let mut full = E::open_with(set, None).unwrap();
        if short && !shrink(&mut full) {
            continue;
        }
        let want = run(&mut full);
        for &n in windows {
            let mut e = E::open_with(set, Some(n)).unwrap();
            if short {
                assert!(shrink(&mut e));
            }
            assert_eq!(run(&mut e), want, "{what}, window {n}, short pool {short}");
        }
    }
}

/// Makes the expert pool one byte short; false for a dense model.
fn shrink<'a>(e: &mut impl Engine<'a>) -> bool {
    let Some(tier) = e.expert_tier_mut() else {
        return false;
    };
    let total = tier.expert_total_bytes();
    tier.resize_expert_cache_bytes(total - 1).unwrap();
    true
}

/// With the prompt of [`PROMPT`] cells, 70 and 155 put the boundary between staging and ring in the second tile, 300
/// in the first.
const WINDOWS: [usize; 6] = [1, 3, 17, 70, 155, 300];

fn models(quantised: bool) -> [Vec<u8>; 4] {
    let o = testkit::MoeOpts {
        quantised,
        ..testkit::MoeOpts::default()
    };
    [
        testkit::tiny_qwen3_dense_opts(11, &o),
        testkit::tiny_qwen3moe_opts(11, &o),
        testkit::tiny_qwen2moe_opts(11, &o),
        testkit::tiny_mixtral_opts(11, &o),
    ]
}

// covers S07-R005, S19-R195
#[test]
fn synthetic_kv_window_logits_are_the_full_caches() {
    for quantised in [false, true] {
        let [dense, qwen3, qwen2, mixtral] = models(quantised);
        let what = |a: &str| format!("{a} quantised={quantised}");
        for_budgets::<Qwen3Vk>(&set_of(&dense), &WINDOWS, &what("qwen3"));
        for_budgets::<Qwen3Vk>(&set_of(&qwen3), &WINDOWS, &what("qwen3moe"));
        for_budgets::<Qwen2Vk>(&set_of(&qwen2), &WINDOWS, &what("qwen2moe"));
        for_budgets::<MixtralVk>(&set_of(&mixtral), &WINDOWS, &what("mixtral"));
    }
}

/// Reset, slot files in both directions, and a return to a shorter state followed by other tokens.
fn state_moves<'a, E: Engine<'a>>(set: &'a GgufSet, what: &str) {
    let mut full = E::open_with(set, None).unwrap();
    let mut win = E::open_with(set, Some(9)).unwrap();
    let head = tokens(0, 100);
    let a = full.feed(&head);
    assert_eq!(bits(&win.feed(&head)), bits(&a), "{what}");
    let short = full.slot_bytes(&head, &a).unwrap();
    assert_eq!(win.slot_bytes(&head, &a).unwrap(), short, "{what}: slot");
    // further, then back to the shorter state: the ring holds cells of the abandoned branch
    let further = tokens(100, 30);
    let b = full.feed(&further);
    assert_eq!(bits(&win.feed(&further)), bits(&b), "{what}");
    let all: Vec<u32> = head.iter().chain(&further).copied().collect();
    let long = win.slot_bytes(&all, &b).unwrap();
    assert_eq!(long, full.slot_bytes(&all, &b).unwrap(), "{what}: slot");
    let other = tokens(40, 5);
    full.load_slot(&short).unwrap();
    win.load_slot(&short).unwrap();
    for &t in &other {
        assert_eq!(
            bits(&win.step(t).unwrap()),
            bits(&full.step(t).unwrap()),
            "{what}: after a return to a shorter state"
        );
    }
    // forward again, into engines that never saw these cells
    let mut fresh = E::open_with(set, Some(9)).unwrap();
    fresh.load_slot(&long).unwrap();
    full.load_slot(&long).unwrap();
    let after = fresh.step(5).unwrap();
    assert_eq!(
        bits(&after),
        bits(&full.step(5).unwrap()),
        "{what}: a restored session"
    );
    // a windowed engine's slot into a full one
    let mut longer = all.clone();
    longer.push(5);
    let mine = fresh.slot_bytes(&longer, &after).unwrap();
    full.load_slot(&mine).unwrap();
    win.load_slot(&mine).unwrap();
    assert_eq!(
        bits(&win.step(8).unwrap()),
        bits(&full.step(8).unwrap()),
        "{what}"
    );
    win.reset().unwrap();
    full.reset().unwrap();
    assert_eq!(bits(&win.feed(&head)), bits(&a), "{what}: after a reset");
    assert_eq!(bits(&full.feed(&head)), bits(&a), "{what}");
}

// covers S07-R005, S19-R195
#[test]
fn synthetic_kv_window_state_moves_like_the_full_caches() {
    let [dense, qwen3, qwen2, mixtral] = models(false);
    state_moves::<Qwen3Vk>(&set_of(&dense), "qwen3");
    state_moves::<Qwen3Vk>(&set_of(&qwen3), "qwen3moe");
    state_moves::<Qwen2Vk>(&set_of(&qwen2), "qwen2moe");
    state_moves::<MixtralVk>(&set_of(&mixtral), "mixtral");
}

// covers S07-R005, S19-R195: after a failed chunk the rows it may have overwritten are read from the host copy
#[test]
fn synthetic_kv_window_survives_a_failed_submission() {
    // dense: the one recording fails, nothing ran. Routed: the prefix of layer 0 is submitted, which overwrites its
    // whole ring while the position stays, and the next recording fails.
    for (bytes, skip) in models(false)[..2].iter().zip([0, 1]) {
        let set = set_of(bytes);
        let mut full = Qwen3Vk::open_with(&set, None).unwrap();
        let mut win = Qwen3Vk::open_with(&set, Some(9)).unwrap();
        full.feed(&tokens(0, 40));
        win.feed(&tokens(0, 40));
        let guard = faults::lock();
        faults::arm(faults::Fault::Record, skip, 1);
        let failed = Qwen3Vk::prefill(&mut win, &tokens(60, 30));
        faults::disarm();
        drop(guard);
        assert!(failed.is_err(), "the injected failure must surface");
        assert_eq!(win.positions(), 40);
        for t in tokens(40, 4) {
            assert_eq!(bits(&win.step(t).unwrap()), bits(&full.step(t).unwrap()));
        }
    }
}

// covers S07-R005, S19-R195
#[test]
fn synthetic_kv_window_bytes_and_limits() {
    let [dense, ..] = models(false);
    let set = set_of(&dense);
    assert!(Qwen3Vk::open_with(&set, Some(0)).is_err());
    // 3 layers, 2 KV heads of 16: a cell is 256 bytes a layer
    let cell = 3 * 256u64;
    let mut win = Qwen3Vk::open_with(&set, Some(9)).unwrap();
    win.feed(&tokens(0, 20));
    let usage = VkEngine::kv_usage(&win);
    assert_eq!(
        (usage.device, usage.host),
        (Some(9 * cell), Some(20 * cell))
    );
    // a window of the context or more is no window
    let mut all = Qwen3Vk::open_with(&set, Some(CTX)).unwrap();
    all.feed(&tokens(0, 20));
    let usage = VkEngine::kv_usage(&all);
    assert_eq!((usage.device, usage.host), (Some(20 * cell), None));
}
