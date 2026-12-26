//! S27-R025: the card's reserve is kept while a matvec offload serves. First with a mock offload: when the server looks at the
//! reserve, and what `/health` and `/metrics` say about the store. Then on both backends with memory that another process takes.
#![allow(missing_docs)]

mod common;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use common::arch::{tokenizer_meta, write_fixture};
use common::generation::{PROMPT, request_greedy};
use common::http::send;
use serde_json::{Value, json};
use strata_engine::offload::{MatvecOffload, StoreMemory, StoreState};
use strata_gguf::GgmlType;
use strata_server::cpu::CpuEngine;
use strata_server::engine::{Engine, GenRequest};
use strata_server::offload_device::Offload;
use strata_server::vram_governor::{Policy, StoreGuard};
use strata_server::{ServerConfig, router};

const MIB: u64 = 1 << 20;
const RESERVE: u64 = 1024 * MIB;
const PLENTY: u64 = 9000 * MIB;

/// Held by every test that loads a model: the registry of offloads is the process's, so another test's products would reach this
/// one's mock, and its memory this one's card.
static ALONE: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// Holds no matrix; its store changes state as it is told to, and it notes in which order that and the products came.
struct Mock {
    card: Arc<Mutex<Option<u64>>>,
    state: Mutex<StoreState>,
    log: Mutex<Vec<&'static str>>,
    /// Another request is in an expert call: the store cannot be dropped now.
    busy: AtomicBool,
    /// How often the free memory was asked for, and how often the store was to be dropped.
    looks: AtomicUsize,
    tries: AtomicUsize,
    memory: Mutex<Option<StoreMemory>>,
    failures: AtomicU32,
}

impl Mock {
    fn note(&self, what: &'static str) {
        let mut log = self.log.lock().unwrap();
        if log.last() != Some(&what) {
            log.push(what);
        }
    }

    fn turn(&self, from: StoreState, to: StoreState, what: &'static str) -> bool {
        let mut state = self.state.lock().unwrap();
        let turned = *state == from;
        if turned {
            *state = to;
            self.note(what);
        }
        turned
    }

    fn looks(&self) -> usize {
        self.looks.load(Ordering::Relaxed)
    }

    fn tries(&self) -> usize {
        self.tries.load(Ordering::Relaxed)
    }

    fn take_log(&self) -> Vec<&'static str> {
        std::mem::take(&mut self.log.lock().unwrap())
    }
}

impl MatvecOffload for Mock {
    fn store_state(&self) -> StoreState {
        *self.state.lock().unwrap()
    }

    fn store_memory(&self) -> Option<StoreMemory> {
        *self.memory.lock().unwrap()
    }

    fn store_failures(&self) -> u32 {
        self.failures.load(Ordering::Relaxed)
    }

    fn card_free(&self) -> Option<u64> {
        self.looks.fetch_add(1, Ordering::Relaxed);
        *self.card.lock().unwrap()
    }

    fn drop_store(&self) -> bool {
        self.tries.fetch_add(1, Ordering::Relaxed);
        !self.busy.load(Ordering::Relaxed) && self.turn(StoreState::On, StoreState::Dropped, "drop")
    }

    fn rebuild_store(&self) -> bool {
        self.turn(StoreState::Dropped, StoreState::On, "rebuild")
    }

    fn matvec(
        &self,
        _data: &[u8],
        _ty: GgmlType,
        _rows: usize,
        _cols: usize,
        _x: &[f32],
        _out: &mut [f32],
    ) -> bool {
        self.note("product");
        false
    }
}

/// The policy as it is, but for the time that room has to last.
fn at_once() -> Policy {
    Policy {
        dwell_secs: 0.0,
        ..Policy::default()
    }
}

/// A model file that goes with the test, also with one that fails.
struct Fixture(PathBuf);

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn fixture(tag: &str) -> Fixture {
    fixture_of(tag, &|extra| {
        strata_testkit::tiny_nemochonk_mxfp4_with(5, extra)
    })
}

/// Makes the bytes of a model file from its metadata.
type MakeFile<'a> = dyn Fn(&[(&str, strata_gguf::Value)]) -> Vec<u8> + 'a;

fn fixture_of(tag: &str, bytes: &MakeFile<'_>) -> Fixture {
    let meta = tokenizer_meta();
    let extra: Vec<(&str, strata_gguf::Value)> =
        meta.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    Fixture(write_fixture(
        &format!("strata-guard-{tag}"),
        &bytes(&extra),
    ))
}

/// The free memory of the mock card.
type Card = Arc<Mutex<Option<u64>>>;
type BesideLoad = Box<dyn FnOnce() + Send>;

/// An unloaded engine on a mock card, with or without the guard.
struct Rig {
    engine: Arc<CpuEngine>,
    /// The card's free memory.
    card: Card,
    /// The offload of the latest load.
    latest: Arc<Mutex<Weak<Mock>>>,
    /// Run once by the next load, when its offload is there.
    beside_load: Arc<Mutex<Option<BesideLoad>>>,
    file: Fixture,
}

impl Rig {
    fn new(tag: &str, guard: bool) -> Self {
        let guard = guard.then(|| StoreGuard::new(at_once(), RESERVE, 6000 * MIB));
        Self::with(tag, guard, |e, _| e)
    }

    /// With the engine as `tune` makes it.
    fn with(
        tag: &str,
        guard: Option<StoreGuard>,
        tune: impl FnOnce(CpuEngine, &Card) -> CpuEngine,
    ) -> Self {
        let file = fixture(tag);
        let card = Arc::new(Mutex::new(Some(PLENTY)));
        let latest = Arc::new(Mutex::new(Weak::new()));
        let (free, seen) = (card.clone(), latest.clone());
        let beside_load = Arc::new(Mutex::new(None::<BesideLoad>));
        let beside = beside_load.clone();
        let engine = CpuEngine::open_lazy(&file.0, "m", 256)
            .unwrap()
            .with_offload(Offload {
                device: "hip",
                factory: Arc::new(move |_| {
                    let mock = Arc::new(Mock {
                        card: free.clone(),
                        state: Mutex::new(StoreState::On),
                        log: Mutex::default(),
                        busy: AtomicBool::new(false),
                        looks: AtomicUsize::new(0),
                        tries: AtomicUsize::new(0),
                        memory: Mutex::default(),
                        failures: AtomicU32::new(0),
                    });
                    *seen.lock().unwrap() = Arc::downgrade(&mock);
                    let beside = beside.lock().unwrap().take();
                    if let Some(f) = beside {
                        f();
                    }
                    Ok((mock as Arc<dyn MatvecOffload>, "a mock".into()))
                }),
                guard,
            });
        Self {
            engine: Arc::new(tune(engine, &card)),
            card,
            latest,
            beside_load,
            file,
        }
    }

    fn mock(&self) -> Arc<Mock> {
        self.latest.lock().unwrap().upgrade().expect("not loaded")
    }

    fn free(&self, bytes: Option<u64>) {
        *self.card.lock().unwrap() = bytes;
    }
}

/// Six greedy tokens that no snapshot of an earlier request helps with.
fn request() -> GenRequest {
    GenRequest {
        checkpoint: false,
        ..request_greedy(PROMPT.to_vec(), 6)
    }
}

fn reply(e: &CpuEngine, on_token: &mut dyn FnMut()) -> Vec<u32> {
    let mut out = Vec::new();
    e.generate(&request(), &AtomicBool::new(false), &mut |t| {
        out.push(t);
        on_token();
    })
    .unwrap();
    assert_eq!(out.len(), 6);
    out
}

async fn get(a: &Router, path: &str) -> String {
    let (st, b) = send(a, Request::get(path).body(Body::empty()).unwrap()).await;
    assert_eq!(st, StatusCode::OK, "{b}");
    b
}

async fn health(a: &Router) -> Value {
    serde_json::from_str(&get(a, "/health").await).unwrap()
}

// covers S27-R025: the server's own sampler, with no request at all
#[tokio::test(flavor = "multi_thread")]
async fn an_idle_server_drops_the_store_and_builds_it_again() {
    let _alone = ALONE.lock().await;
    let rig = Rig::new("idle", true);
    let a = router(rig.engine.clone(), ServerConfig::default());
    // ticks on an unloaded model load nothing
    rig.engine.governor_tick();
    assert!(!rig.engine.is_loaded());
    rig.engine.load().unwrap();
    for (free, want) in [(RESERVE - MIB, "dropped"), (PLENTY, "on")] {
        rig.free(Some(free));
        let start = Instant::now();
        loop {
            let h = health(&a).await;
            if h["expert_store"] == want {
                break;
            }
            assert!(start.elapsed().as_secs() < 10, "{want} expected: {h}");
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }
    assert_eq!(rig.mock().take_log(), ["drop", "rebuild"]);
}

// covers S27-R025: requests one after the other leave the sampler no gap, so each looks for itself before it starts
#[test]
fn a_request_looks_at_the_reserve_before_its_first_product() {
    let _alone = ALONE.blocking_lock();
    let rig = Rig::new("request", true);
    let e = &rig.engine;
    let want = reply(e, &mut || {});
    rig.mock().take_log();
    for (free, log) in [
        (0, &["drop", "product"][..]),
        (0, &["product"]),
        (PLENTY, &["rebuild", "product"]),
        (PLENTY, &["product"]),
    ] {
        rig.free(Some(free));
        assert!(reply(e, &mut || {}) == want);
        assert_eq!(rig.mock().take_log(), log, "{} MiB free", free / MIB);
    }
}

// covers S27-R025: a tick that comes while a request runs (the server's check for one is only a snapshot) does nothing
#[test]
fn a_tick_does_nothing_to_the_store_inside_a_request() {
    let _alone = ALONE.blocking_lock();
    let rig = Rig::new("inside", true);
    let e = &rig.engine;
    e.load().unwrap();
    for (free, before, after) in [
        (0, StoreState::On, StoreState::Dropped),
        (PLENTY, StoreState::Dropped, StoreState::On),
    ] {
        let mut ticks = 0;
        reply(e, &mut || {
            rig.free(Some(free));
            e.governor_tick();
            // and from the sampler's thread
            std::thread::scope(|s| s.spawn(|| e.governor_tick()).join().unwrap());
            assert_eq!(rig.mock().store_state(), before, "token {ticks}");
            ticks += 1;
        });
        assert_eq!(ticks, 6);
        e.governor_tick();
        assert_eq!(rig.mock().store_state(), after, "after the request");
    }
}

/// Longer than a request goes without looking at the card's memory.
fn past_the_clock() {
    std::thread::sleep(Duration::from_millis(2_100));
}

fn guard() -> Option<StoreGuard> {
    Some(StoreGuard::new(at_once(), RESERVE, 6000 * MIB))
}

// covers S27-R025: another program takes memory while a reply runs. The store goes before the next token's first product, also when
// drafts are verified in one pass, and the text is the same. Room that comes back is not used before the request ends
#[test]
fn a_reply_gives_the_store_back_between_two_tokens_and_only_that() {
    let _alone = ALONE.blocking_lock();
    for drafts in [0, 4] {
        let rig = Rig::with(&format!("reply-{drafts}"), guard(), |e, _| {
            e.with_speculation(drafts)
        });
        let e = &rig.engine;
        let want = reply(e, &mut || {});
        rig.mock().take_log();
        let mut n = 0;
        let got = reply(e, &mut || {
            n += 1;
            match n {
                1 => {
                    rig.mock().take_log();
                    rig.free(Some(RESERVE - MIB));
                    past_the_clock();
                }
                // a pass has run since then, with drafts perhaps only one
                4 => {
                    assert_eq!(
                        rig.mock().take_log(),
                        ["drop", "product"],
                        "{drafts} drafts"
                    );
                    rig.free(Some(PLENTY));
                    past_the_clock();
                }
                _ => {}
            }
        });
        assert!(got == want, "{drafts} drafts: other text");
        assert_eq!(rig.mock().store_state(), StoreState::Dropped);
        assert!(
            !rig.mock().take_log().contains(&"rebuild"),
            "{drafts} drafts"
        );
        e.governor_tick();
        assert_eq!(rig.mock().take_log(), ["rebuild"], "after the reply");
    }
}

// covers S27-R025: the same while the prompt is read
#[test]
fn a_prompt_gives_the_store_back_between_two_passes() {
    let _alone = ALONE.blocking_lock();
    let passes = Arc::new(AtomicUsize::new(0));
    let seen = passes.clone();
    let rig = Rig::with("prompt", guard(), |e, card| {
        let card = card.clone();
        e.with_prefill(2).with_prefill_probe(Arc::new(move |_, _| {
            if seen.fetch_add(1, Ordering::Relaxed) == 1 {
                *card.lock().unwrap() = Some(0);
                past_the_clock();
            }
            Ok(())
        }))
    });
    let mut first = None;
    reply(&rig.engine, &mut || {
        first.get_or_insert_with(|| rig.mock().take_log());
    });
    assert_eq!(passes.load(Ordering::Relaxed), 3);
    assert_eq!(first.unwrap(), ["product", "drop", "product"]);
}

// covers S27-R025: the store is in use by another request when this one finds the card short. It asks again before each token, not
// after the clock's two seconds and without another look at the card, until the store is dropped, by whom ever
#[test]
fn a_busy_store_is_asked_for_again_before_the_next_token() {
    let _alone = ALONE.blocking_lock();
    let rig = Rig::new("busy", true);
    let e = &rig.engine;
    for other_drops in [false, true] {
        rig.free(Some(PLENTY));
        e.load().unwrap();
        let (mut n, mut at) = (0, Vec::new());
        let mut since = Instant::now();
        reply(e, &mut || {
            n += 1;
            let mock = rig.mock();
            if n == 1 {
                mock.busy.store(true, Ordering::Relaxed);
                rig.free(Some(0));
                past_the_clock();
                since = Instant::now();
            }
            if n == 3 {
                assert_eq!(mock.store_state(), StoreState::On);
                if other_drops {
                    *mock.state.lock().unwrap() = StoreState::Dropped;
                } else {
                    mock.busy.store(false, Ordering::Relaxed);
                }
            }
            at.push((mock.tries(), mock.looks()));
        });
        assert!(since.elapsed().as_millis() < 1_900, "too slow a machine");
        let tries: Vec<_> = at.iter().map(|t| t.0 - at[0].0).collect();
        // before tokens 2 and 3 in vain; the third try works, or there is nothing left to drop
        let last = if other_drops { 2 } else { 3 };
        assert_eq!(tries, [0, 1, 2, last, last, last]);
        assert!(at.iter().all(|t| t.1 <= at[0].1 + 1), "looks: {at:?}");
        assert_eq!(rig.mock().store_state(), StoreState::Dropped);
        assert!(e.unload());
    }
}

// covers S27-R025: asking the driver costs time, so a reply does it every two seconds, however many tokens it makes
#[test]
fn a_reply_does_not_ask_for_the_free_memory_at_every_token() {
    let _alone = ALONE.blocking_lock();
    let rig = Rig::new("clock", true);
    let e = &rig.engine;
    e.load().unwrap();
    let request = GenRequest {
        checkpoint: false,
        ..request_greedy(PROMPT.to_vec(), 60)
    };
    let (mut n, mut looks, mut since) = (0, Vec::new(), Instant::now());
    e.generate(&request, &AtomicBool::new(false), &mut |_| {
        n += 1;
        looks.push(rig.mock().looks());
        if n == 30 {
            assert!(since.elapsed().as_millis() < 1_900, "too slow a machine");
            // the driver does not tell any more: no reason to drop
            rig.free(None);
            past_the_clock();
            since = Instant::now();
        }
    })
    .unwrap();
    assert!(since.elapsed().as_millis() < 1_900, "too slow a machine");
    assert_eq!(n, 60);
    // the request's first tick, and perhaps its first pass
    assert!(looks[29] <= 2, "{looks:?}");
    assert_eq!(looks[59], looks[29] + 1, "{looks:?}");
    assert_eq!(
        (rig.mock().tries(), rig.mock().store_state()),
        (0, StoreState::On)
    );
}

// covers S27-R025: the model is unloaded and loaded again beside a reply. The reply looks after the store it uses, not after the new
// one, and does not keep it once it has ended
#[test]
fn a_reply_beside_a_reload_gives_its_own_store_back() {
    let _alone = ALONE.blocking_lock();
    let rig = Rig::new("reloaded", true);
    let e = &rig.engine;
    e.load().unwrap();
    let old = Arc::downgrade(&rig.mock());
    let mut n = 0;
    reply(e, &mut || {
        n += 1;
        match n {
            1 => {
                assert!(e.unload());
                e.load().unwrap();
                rig.free(Some(0));
                past_the_clock();
            }
            3 => {
                let old = old.upgrade().expect("the reply's own store is gone");
                assert_eq!(old.store_state(), StoreState::Dropped, "the reply's store");
                assert_eq!(rig.mock().store_state(), StoreState::On, "the new store");
            }
            _ => {}
        }
    });
    assert!(old.upgrade().is_none(), "the old store is kept alive");
}

// covers S27-R025
#[test]
fn a_reply_cancelled_after_the_drop_leaves_the_server_as_it_was() {
    let _alone = ALONE.blocking_lock();
    let rig = Rig::new("cancelled", true);
    let e = &rig.engine;
    let want = reply(e, &mut || {});
    let cancel = AtomicBool::new(false);
    let mut n = 0;
    e.generate(&request(), &cancel, &mut |_| {
        n += 1;
        if n == 1 {
            rig.free(Some(0));
            past_the_clock();
        }
        cancel.store(n == 2, Ordering::Relaxed);
    })
    .unwrap();
    assert_eq!(n, 2);
    assert_eq!(rig.mock().store_state(), StoreState::Dropped);
    assert!(reply(e, &mut || {}) == want);
    assert_eq!(rig.mock().store_state(), StoreState::Dropped);
    rig.free(Some(PLENTY));
    assert!(reply(e, &mut || {}) == want);
    assert_eq!(rig.mock().store_state(), StoreState::On);
}

// covers S27-R025: a pass over a long chunk would keep a request from looking at the card for seconds, so with the guard no pass
// reads more than 64 tokens
#[test]
fn the_guard_keeps_the_prompt_passes_short() {
    let _alone = ALONE.blocking_lock();
    let prompt: Vec<u32> = PROMPT.iter().copied().cycle().take(200).collect();
    for (guarded, chunk, longest) in [(true, 256, 64), (true, 16, 16), (false, 256, 200)] {
        let sizes = Arc::new(Mutex::new(Vec::new()));
        let seen = sizes.clone();
        let guard = guard().filter(|_| guarded);
        let rig = Rig::with(&format!("cap-{guarded}-{chunk}"), guard, |e, _| {
            e.with_prefill(chunk)
                .with_prefill_probe(Arc::new(move |_, ids| {
                    seen.lock().unwrap().push(ids.len());
                    Ok(())
                }))
        });
        let request = GenRequest {
            checkpoint: false,
            ..request_greedy(prompt.clone(), 1)
        };
        rig.engine
            .generate(&request, &AtomicBool::new(false), &mut |_| {})
            .unwrap();
        let sizes = sizes.lock().unwrap();
        assert_eq!(sizes.iter().sum::<usize>(), 200, "{sizes:?}");
        assert_eq!(
            sizes.iter().max(),
            Some(&longest),
            "guard: {guarded}, {sizes:?}"
        );
    }
}

// covers S27-R025: the server tells its guard how many allocations have failed, and waits longer for the next
#[test]
fn a_store_that_found_no_memory_waits_longer_for_the_next_try() {
    let _alone = ALONE.blocking_lock();
    let policy = Policy {
        dwell_secs: 0.2,
        ..Policy::default()
    };
    let guard = StoreGuard::new(policy, RESERVE, 6000 * MIB);
    let rig = Rig::with("failures", Some(guard), |e, _| e);
    let e = &rig.engine;
    e.load().unwrap();
    let mock = rig.mock();
    let back_after = |failures: u32| {
        *mock.state.lock().unwrap() = StoreState::Dropped;
        mock.failures.store(failures, Ordering::Relaxed);
        let start = Instant::now();
        while mock.store_state() == StoreState::Dropped {
            assert!(start.elapsed().as_secs() < 10, "never tried again");
            e.governor_tick();
            std::thread::sleep(Duration::from_millis(20));
        }
        // the store is used, and the server sees it
        e.governor_tick();
        start.elapsed().as_secs_f64()
    };
    assert!(back_after(0) < 1.0);
    let waited = back_after(3);
    assert!(
        (1.6..4.0).contains(&waited),
        "{waited} s after three failures"
    );
    assert!(
        back_after(0) < 1.0,
        "one that worked did not end the longer wait"
    );
}

// covers S27-R025: `device.vram_governor = false`, and any model without a store
#[test]
fn without_the_guard_nothing_watches_the_reserve() {
    let _alone = ALONE.blocking_lock();
    let rig = Rig::new("unguarded", false);
    let e = &rig.engine;
    assert!(!e.governs_vram(), "the sampler would start");
    e.load().unwrap();
    rig.free(Some(0));
    e.governor_tick();
    let mut n = 0;
    reply(e, &mut || {
        n += 1;
        if n == 1 {
            past_the_clock();
        }
    });
    assert_eq!((rig.mock().looks(), rig.mock().tries()), (0, 0));
    assert_eq!(rig.mock().take_log(), ["product"]);
    assert_eq!(rig.mock().store_state(), StoreState::On);
    // with it the router starts the sampler, also when the model loads later
    let rig = Rig::new("guarded", true);
    assert!(rig.engine.governs_vram() && !rig.engine.is_loaded());
}

// covers S27-R025: a model loaded again has a new store, and a tick does not keep the old one alive
#[test]
fn a_reload_starts_with_a_store() {
    let _alone = ALONE.blocking_lock();
    let rig = Rig::new("reload", true);
    let e = &rig.engine;
    e.load().unwrap();
    rig.free(Some(0));
    e.governor_tick();
    assert_eq!(e.store_state(), Some(StoreState::Dropped));
    assert!(e.unload());
    assert_eq!(e.store_state(), None);
    e.governor_tick();
    assert!(!e.is_loaded(), "a tick loaded the model");
    assert!(rig.latest.lock().unwrap().upgrade().is_none(), "kept alive");
    rig.free(Some(PLENTY));
    e.load().unwrap();
    e.governor_tick();
    assert_eq!(e.store_state(), Some(StoreState::On));
    assert_eq!(rig.mock().take_log(), [""; 0]);
    // the driver stopped telling: the store stays as it is
    rig.free(None);
    e.governor_tick();
    assert_eq!(e.store_state(), Some(StoreState::On));
}

// covers S27-R025: the sampler's tick comes while the model loads, for the first time and again. It returns at once, not when the
// load ends, and leaves the new store alone; the first tick after the load sees the pressure
#[test]
fn a_tick_beside_a_load_does_nothing() {
    let _alone = ALONE.blocking_lock();
    let rig = Rig::new("load", true);
    rig.free(Some(0));
    for load in ["first", "second"] {
        let (engine, returned) = (rig.engine.clone(), Arc::new(AtomicBool::new(false)));
        let seen = returned.clone();
        *rig.beside_load.lock().unwrap() = Some(Box::new(move || {
            let (tell, told) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                engine.governor_tick();
                let _ = tell.send(());
            });
            let told = told.recv_timeout(Duration::from_secs(5));
            seen.store(told.is_ok(), Ordering::Relaxed);
        }));
        rig.engine.load().unwrap();
        assert!(
            returned.load(Ordering::Relaxed),
            "{load} load: the tick waited"
        );
        assert_eq!(rig.mock().take_log(), [""; 0], "{load} load");
        rig.engine.governor_tick();
        assert_eq!(rig.mock().take_log(), ["drop"], "after the {load} load");
        assert!(rig.engine.unload());
    }
}

// covers S27-R025
#[tokio::test(flavor = "multi_thread")]
async fn health_and_metrics_tell_the_state_of_the_store() {
    let _alone = ALONE.lock().await;
    let rig = Rig::new("state", false);
    let a = router(rig.engine.clone(), ServerConfig::default());
    let has_null = |h: &Value| h.get("expert_store") == Some(&Value::Null);
    let h = health(&a).await;
    assert!(has_null(&h), "unloaded: {h}");
    let no_size = |h: &Value| h.get("expert_store_size") == Some(&Value::Null);
    assert!(no_size(&h), "unloaded: {h}");
    let series = "strata:offload_expert_store{";
    let prom = || get(&a, "/metrics?format=prometheus");
    assert!(!prom().await.contains(series), "unloaded");
    rig.engine.load().unwrap();
    let states = [
        (StoreState::Off, "off"),
        (StoreState::On, "on"),
        (StoreState::Dropped, "dropped"),
        (StoreState::Failed, "failed"),
    ];
    for (state, name) in states {
        *rig.mock().state.lock().unwrap() = state;
        let h = health(&a).await;
        assert_eq!(h["expert_store"], json!(name), "{h}");
        assert!(no_size(&h), "it holds nothing: {h}");
        // one series a state, the present one 1
        let text = prom().await;
        let mut got: Vec<&str> = text.lines().filter(|l| l.starts_with(series)).collect();
        got.sort_unstable();
        let mut want = states.map(|(_, n)| {
            format!(
                "{series}model_name=\"m\",state=\"{n}\"}} {}",
                u8::from(n == name)
            )
        });
        want.sort_unstable();
        assert_eq!(got, want, "{text}");
        assert!(
            text.lines()
                .any(|l| l == "# TYPE strata:offload_expert_store gauge")
        );
    }
    for auto in [true, false] {
        *rig.mock().memory.lock().unwrap() = Some(StoreMemory {
            experts: 1_234,
            bytes: 4_000 * MIB + 5,
            auto,
        });
        let h = health(&a).await;
        let size = json!({"experts": 1_234, "mib": 4_000, "automatic": auto});
        assert_eq!(h["expert_store_size"], size, "{h}");
    }
    assert!(rig.engine.unload());
    let h = health(&a).await;
    assert!(has_null(&h), "after the unload: {h}");
    assert!(no_size(&h), "after the unload: {h}");
    assert!(!prom().await.contains(series), "after the unload");
    // the plain CPU engine
    let e = CpuEngine::load(&rig.file.0, "m", 256).unwrap();
    let a = router(Arc::new(e), ServerConfig::default());
    let h = health(&a).await;
    assert!(has_null(&h), "no offload: {h}");
    assert!(no_size(&h), "no offload: {h}");
    assert!(!get(&a, "/metrics?format=prometheus").await.contains(series));
}

#[cfg(any(feature = "hip", feature = "vulkan"))]
mod device {
    use std::path::Path;
    use std::sync::OnceLock;

    use super::*;
    use common::logs::Sink;
    use strata_engine::attention::KvFormat;
    use strata_engine::offload::OffloadStats;
    use strata_server::device::{DeviceKind, DeviceRequest};
    use strata_server::offload_device::for_request;
    use strata_server::vram_governor::StoreAction;
    use strata_testkit::require;
    use strata_testkit::vram::{
        Holder, hold_when_asked, own_drm, own_hip, sysfs_free, wait_for_free,
    };

    /// What the counters of this process may be off by: the driver's own allocations.
    const SMALL: u64 = 16 * MIB;
    /// What the other process takes, and the reserve: this much less than what is free at first. The desktop's own memory moves by
    /// 100 to 250 MiB in seconds (a browser). So the store has 430 MiB more than it needs to be allocated or to come back, and
    /// the other process takes 450 MiB more than it needs to have it dropped.
    const OTHER_MIB: u64 = 1400;
    const BELOW_MIB: u64 = 1200;

    const BUILT: [(DeviceKind, bool); 2] = [
        (DeviceKind::Hip, cfg!(feature = "hip")),
        (DeviceKind::Vulkan, cfg!(feature = "vulkan")),
    ];

    fn asks(
        kind: DeviceKind,
        path: &Path,
        reserve_mib: u64,
        cache_mib: Option<u64>,
        governor: Option<bool>,
    ) -> DeviceRequest<'_> {
        DeviceRequest {
            kind,
            path,
            name: "m",
            context: 256,
            vram_reserve_mib: reserve_mib,
            vram_budget_mib: None,
            lookup_draft: 0,
            mtp_path: None,
            kv: KvFormat::F32,
            rope_scaling: false,
            rope_args: Default::default(),
            gumbel: false,
            expert_cache_mib: cache_mib,
            kv_resident: None,
            mtp_draft_vocab: None,
            spec_adaptive: false,
            expert_adapt_every: None,
            expert_adapt_max_swaps: None,
            expert_profile_save: None,
            expert_profile_save_every: None,
            expert_profile: None,
            expert_segment_mib: None,
            vram_governor: governor,
            mtp_tuning: Default::default(),
            before_load: &[],
            lazy: true,
        }
    }

    // covers S27-R025, S27-R009
    #[test]
    fn the_guard_goes_with_a_store_unless_it_is_switched_off() {
        let file = fixture("switch");
        let path = &file.0;
        for (kind, _) in BUILT.into_iter().filter(|(_, built)| *built) {
            let guard = |cache, governor| {
                for_request(&asks(kind, path, 700, cache, governor)).map(|o| o.unwrap().guard)
            };
            // a store whose size nobody gave is there too
            let on = [None, Some(true)].map(|g| [(None, g), (Some(6000), g)]);
            for (cache, governor) in on.into_iter().flatten() {
                let g = guard(cache, governor).unwrap();
                let mut g = g.unwrap_or_else(|| panic!("no guard: {cache:?}, {governor:?}"));
                // of the reserve that was asked for
                let on = StoreState::On;
                assert_eq!(g.observe(0.0, Some(700 * MIB), on), StoreAction::Hold);
                assert_eq!(g.observe(1.0, Some(699 * MIB), on), StoreAction::Drop);
            }
            assert!(guard(Some(6000), Some(false)).unwrap().is_none());
            // no store: nothing to guard, and `true` cannot be done
            assert!(guard(Some(0), None).unwrap().is_none());
            assert!(guard(Some(0), Some(false)).unwrap().is_none());
            // without the guard nothing would take a store back that nobody asked for: there is none
            assert!(guard(None, Some(false)).unwrap().is_none());
            let Err(e) = guard(Some(0), Some(true)) else {
                panic!("a guard of nothing");
            };
            let e = e.to_string();
            assert!(
                e.contains("device.vram_governor") && e.contains("device.expert_cache_mib"),
                "{e}"
            );
        }
    }

    #[cfg(feature = "hip")]
    #[test]
    fn hold_hip_memory_for_another_process() {
        hold_when_asked(|bytes| {
            let hip = strata_hip::Hip::open().unwrap();
            (hip.alloc(usize::try_from(bytes).unwrap()).unwrap(), hip)
        });
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn hold_vulkan_memory_for_another_process() {
        hold_when_asked(|bytes| {
            let vk = strata_vulkan::Vulkan::new().unwrap();
            (vk.buffer(bytes).unwrap(), vk)
        });
    }

    // covers S27-R026
    #[test]
    fn a_hidden_card_fails_these_tests_when_it_is_required() {
        let built = [
            ("hip", cfg!(feature = "hip")),
            ("vulkan", cfg!(feature = "vulkan")),
        ];
        let built: Vec<_> = built.iter().filter(|b| b.1).map(|b| b.0).collect();
        require::check_hidden_card("device::", &built);
    }

    /// A model whose experts take at least `mib` MiB, for a store does not get larger than that.
    fn large(tag: &str, mib: u64) -> Fixture {
        let experts = (mib * MIB).div_ceil(3 * strata_testkit::LARGE_EXPERT);
        fixture_of(tag, &|extra| {
            strata_testkit::tiny_nemochonk_many_experts(5, extra, experts)
        })
    }

    /// Another process that takes `mib` MiB of the card through HIP or Vulkan.
    fn other_process(kind: DeviceKind, mib: u64) -> Holder {
        // a process with an open HIP device holds 199 MiB besides its buffers
        let (test, own) = match kind {
            DeviceKind::Hip => ("hold_hip_memory_for_another_process", 199),
            _ => ("hold_vulkan_memory_for_another_process", 0),
        };
        Holder::start(&format!("device::{test}"), (mib - own) * MIB)
    }

    /// The process's device lines since the last call: the engine calls the offload from its pool threads too.
    fn lines() -> Vec<String> {
        static LOG: OnceLock<Sink> = OnceLock::new();
        let sink = LOG.get_or_init(|| {
            let sink = Sink::default();
            tracing_subscriber::fmt()
                .with_writer(sink.clone())
                .with_ansi(false)
                .init();
            sink
        });
        let text = String::from_utf8(std::mem::take(&mut *sink.0.lock().unwrap())).unwrap();
        text.lines()
            .filter(|l| l.contains("strata::device"))
            .map(str::to_owned)
            .collect()
    }

    /// The engine of a request, with its guard but for the dwell.
    fn engine(kind: DeviceKind, path: &Path, reserve: u64, cache_mib: u64) -> CpuEngine {
        let mut offload = for_request(&asks(kind, path, reserve / MIB, Some(cache_mib), None))
            .unwrap()
            .unwrap();
        offload.guard = Some(StoreGuard::new(at_once(), reserve, cache_mib * MIB));
        CpuEngine::open_lazy(path, "m", 256)
            .unwrap()
            .with_offload(offload)
    }

    fn stats(e: &CpuEngine) -> OffloadStats {
        e.offload_stats().expect("not loaded")
    }

    /// Ticks until the store is in `state`.
    fn tick_until(e: &CpuEngine, state: StoreState) {
        let start = Instant::now();
        loop {
            e.governor_tick();
            if e.store_state() == Some(state) {
                return;
            }
            let now = e.store_state();
            assert!(
                start.elapsed().as_secs() < 10,
                "{state:?} expected, {now:?}"
            );
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    /// The card has the memory for a test that takes 1.7 GiB of it, beside 1.3 GiB for the desktop: what is free, once that stands
    /// still, because an earlier test's memory comes back a little after its end.
    fn enough(free: &dyn Fn() -> u64) -> Option<u64> {
        let start = Instant::now();
        let (mut before, mut since) = (free(), start);
        while since.elapsed().as_millis() < 300 && start.elapsed().as_secs() < 10 {
            std::thread::sleep(Duration::from_millis(20));
            let now = free();
            if now.abs_diff(before) > SMALL {
                (before, since) = (now, Instant::now());
            }
        }
        if before < 3072 * MIB || sysfs_free().is_none() {
            eprintln!(
                "SKIP: only {} MiB free, or no amdgpu counters",
                before / MIB
            );
            return None;
        }
        Some(before)
    }

    /// What this process holds of the card by the kernel's counters, whatever the desktop does meanwhile.
    fn own(kind: DeviceKind) -> u64 {
        match kind {
            DeviceKind::Hip => own_hip(),
            _ => own_drm(),
        }
        .expect("no counters of this process")
    }

    /// Waits until this process holds `want` bytes of the card.
    fn wait_for_own(kind: DeviceKind, want: u64, at: &str) {
        let start = Instant::now();
        while own(kind).abs_diff(want) > SMALL {
            assert!(
                start.elapsed().as_secs() < 10,
                "{at}: this process holds {} MiB, {} expected",
                own(kind) / MIB,
                want / MIB
            );
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    /// Another process takes memory while the server idles, and gives it back: the store goes, its memory really returns to
    /// the card (the kernel's counters), and it comes back; the text is the CPU engine's all along. Then the same with a
    /// program that comes before the first token.
    fn check_pressure(kind: DeviceKind, free: &dyn Fn() -> u64) {
        const STORE: u64 = 256 * MIB;
        if enough(free).is_none() {
            return;
        }
        let file = large(&format!("pressure-{kind:?}"), STORE / MIB + 32);
        let path = &file.0;
        let want = reply(&CpuEngine::load(path, "m", 256).unwrap(), &mut || {});
        let sysfs = || sysfs_free().unwrap();
        let run = |e: &CpuEngine, at: &str| {
            assert!(reply(e, &mut || {}) == want, "{at}: other text");
            let st = stats(e);
            assert_eq!(st.failed_calls, 0, "{at}");
            assert!(st.products > 0, "{at}: the device did nothing");
            st
        };
        for (by, _) in BUILT.into_iter().filter(|(_, built)| *built) {
            let Some(before) = enough(free) else { break };
            let reserve = (before / MIB - BELOW_MIB) * MIB;
            let e = engine(kind, path, reserve, STORE / MIB);
            e.load().unwrap();
            let bare = own(kind);
            let st = run(&e, "at first");
            assert!(st.expert_hits > 0, "{st:?}");
            wait_for_own(kind, bare + STORE, "a store");
            // room for all: ticks leave it alone
            lines();
            (0..5).for_each(|_| e.governor_tick());
            assert_eq!(e.store_state(), Some(StoreState::On));
            assert_eq!(lines(), [""; 0]);

            let other = other_process(by, OTHER_MIB);
            let held = sysfs();
            assert!(held < reserve, "no pressure: {} MiB free", held / MIB);
            tick_until(&e, StoreState::Dropped);
            wait_for_own(kind, bare, "dropped");
            // and the whole card has it, less what the desktop took in this moment
            wait_for_free(sysfs, held + STORE / 2);
            let said = lines();
            assert_eq!(said.len(), 1, "one line for the drop: {said:?}");
            assert!(said[0].contains("reserve"), "{said:?}");
            assert_eq!(stats(&e).experts_resident, 0);
            let hits = stats(&e).expert_hits;
            for _ in 0..2 {
                let st = run(&e, "while dropped");
                assert_eq!((st.expert_hits, st.experts_resident), (hits, 0));
                (0..5).for_each(|_| e.governor_tick());
                assert_eq!(e.store_state(), Some(StoreState::Dropped), "a flap");
            }
            wait_for_own(kind, bare, "still dropped");
            assert_eq!(lines(), [""; 0], "said once");

            drop(other);
            tick_until(&e, StoreState::On);
            let st = run(&e, "built again");
            assert!(st.expert_hits > hits, "{st:?}");
            wait_for_own(kind, bare + STORE, "a store again");
            assert!(!lines().is_empty(), "nothing said");
            (0..5).for_each(|_| e.governor_tick());
            assert_eq!(e.store_state(), Some(StoreState::On), "dropped itself");
            assert!(e.unload());

            // between the load and the first token
            e.load().unwrap();
            let other = other_process(by, OTHER_MIB);
            let st = run(&e, "never room");
            assert_eq!((st.expert_hits, st.admissions), (0, 0), "{st:?}");
            assert_eq!(e.store_state(), Some(StoreState::Dropped));
            drop(other);
            tick_until(&e, StoreState::On);
            assert!(run(&e, "room at last").expert_hits > 0);
        }
    }

    /// Another process takes memory in the middle of a reply (`drafts`: with lookup drafts; `two`: with a second reply beside it).
    /// The store's memory is back on the card before the reply ends, and the text is the CPU engine's.
    fn check_pressure_inside(kind: DeviceKind, free: &dyn Fn() -> u64) {
        const STORE: u64 = 256 * MIB;
        const TOKENS: usize = 60;
        let file = large(&format!("inside-{kind:?}"), STORE / MIB + 32);
        let path = &file.0;
        let request = || GenRequest {
            checkpoint: false,
            ..request_greedy(PROMPT.to_vec(), TOKENS)
        };
        let run = |e: &CpuEngine, on_token: &mut dyn FnMut(usize)| {
            let mut out = Vec::new();
            e.generate(&request(), &AtomicBool::new(false), &mut |t| {
                out.push(t);
                on_token(out.len());
            })
            .unwrap();
            out
        };
        let want = run(&CpuEngine::load(path, "m", 256).unwrap(), &mut |_| {});
        assert_eq!(want.len(), TOKENS);
        for (drafts, two) in [(0, false), (4, false), (0, true)] {
            let at = format!("{drafts} drafts, two replies: {two}");
            let Some(before) = enough(free) else { return };
            let reserve = (before / MIB - BELOW_MIB) * MIB;
            let e = engine(kind, path, reserve, STORE / MIB).with_speculation(drafts);
            e.load().unwrap();
            let bare = own(kind);
            assert!(run(&e, &mut |_| {}) == want, "{at}: other text");
            wait_for_own(kind, bare + STORE, &at);
            let hits = stats(&e).expert_hits;
            let mut other = None;
            // the second reply is in its middle; the first one has started the other process
            let (waits, go_on) = (AtomicBool::new(!two), AtomicBool::new(false));
            let until = |flag: &AtomicBool| {
                let start = Instant::now();
                while !flag.load(Ordering::Relaxed) {
                    assert!(start.elapsed().as_secs() < 60, "the other reply is stuck");
                    std::thread::sleep(Duration::from_millis(2));
                }
            };
            let second = || {
                run(&e, &mut |n| {
                    if n == 5 {
                        waits.store(true, Ordering::Relaxed);
                        until(&go_on);
                    }
                })
            };
            let mut first = || {
                run(&e, &mut |n| {
                    if n == 5 {
                        until(&waits);
                        assert!(stats(&e).expert_hits > hits, "{at}: not served before");
                        assert_eq!(e.store_state(), Some(StoreState::On), "{at}");
                        other = Some(other_process(kind, OTHER_MIB));
                        let left = sysfs_free().unwrap();
                        assert!(left < reserve, "no pressure: {} MiB free", left / MIB);
                        past_the_clock();
                        go_on.store(true, Ordering::Relaxed);
                    }
                    // several passes later, also with drafts and when the second reply was in the store's way
                    if n == TOKENS - 5 {
                        assert_eq!(e.store_state(), Some(StoreState::Dropped), "{at}");
                        wait_for_own(kind, bare, &at);
                    }
                })
            };
            let texts = std::thread::scope(|s| {
                let second = two.then(|| s.spawn(second));
                let first = first();
                [Some(first), second.map(|t| t.join().unwrap())]
            });
            for text in texts.into_iter().flatten() {
                assert!(text == want, "{at}: other text across the drop");
            }
            assert_eq!(stats(&e).failed_calls, 0, "{at}");
            let hits = stats(&e).expert_hits;
            assert!(run(&e, &mut |_| {}) == want, "{at}: other text after it");
            assert_eq!(stats(&e).expert_hits, hits, "{at}: still dropped");
            drop(other);
            tick_until(&e, StoreState::On);
            assert!(run(&e, &mut |_| {}) == want, "{at}: other text at last");
            assert!(stats(&e).expert_hits > hits, "{at}: not built again");
        }
    }

    /// The reserve, not the option, bounds the store, which then fills the card up to it: ticks do not take that for another
    /// program's doing.
    fn check_full(kind: DeviceKind, free: &dyn Fn() -> u64) {
        // more than there is room for
        const FILE_MIB: u64 = 800;
        let file = large(&format!("full-{kind:?}"), FILE_MIB);
        let path = &file.0;
        let Some(before) = enough(free) else { return };
        let reserve = (before / MIB - BELOW_MIB) * MIB;
        let e = engine(kind, path, reserve, 6000);
        e.load().unwrap();
        let bare = own(kind);
        for round in 0..3 {
            reply(&e, &mut || {});
            let (left, took) = (free(), (own(kind) - bare) / MIB);
            assert!(
                (400..FILE_MIB).contains(&took),
                "round {round}: a store of {took} MiB"
            );
            assert!(
                left >= reserve,
                "round {round}: {took} MiB of {BELOW_MIB} taken"
            );
            for tick in 0..10 {
                e.governor_tick();
                let state = e.store_state();
                assert_eq!(state, Some(StoreState::On), "round {round} tick {tick}");
                std::thread::sleep(Duration::from_millis(20));
            }
        }
        assert!(stats(&e).expert_hits > 0);
    }

    /// A HIP device to ask for the free memory, after the runtime took what it keeps for a process's first four streams.
    #[cfg(feature = "hip")]
    fn hip() -> Option<strata_hip::Hip> {
        for _ in 0..4 {
            if strata_hip::Hip::open().is_err() {
                require::missing("hip", "no HIP device");
                return None;
            }
        }
        Some(strata_hip::Hip::open().unwrap())
    }

    /// A Vulkan device to ask, on a machine that can run the store.
    #[cfg(feature = "vulkan")]
    fn vulkan() -> Option<strata_vulkan::Vulkan> {
        let vk = strata_vulkan::Vulkan::new().ok().filter(|vk| {
            vk.float64()
                && vk.free_bytes_now().is_some()
                && strata_vulkan::shader("expert_mxfp4").is_some()
        });
        if vk.is_none() {
            require::missing(
                "vulkan",
                "no Vulkan device with double precision and a memory budget, or no shaders",
            );
        }
        vk
    }

    // covers S27-R025
    #[cfg(feature = "hip")]
    #[test]
    fn hip_under_pressure_gives_the_store_back_and_builds_it_again() {
        let _alone = ALONE.blocking_lock();
        if let Some(hip) = hip() {
            check_pressure(DeviceKind::Hip, &|| hip.free_bytes_now().unwrap() as u64);
        }
    }

    // covers S27-R025
    #[cfg(feature = "vulkan")]
    #[test]
    fn vulkan_under_pressure_gives_the_store_back_and_builds_it_again() {
        let _alone = ALONE.blocking_lock();
        if let Some(vk) = vulkan() {
            check_pressure(DeviceKind::Vulkan, &|| vk.free_bytes_now().unwrap());
        }
    }

    // covers S27-R025: the same inside a request
    #[cfg(feature = "hip")]
    #[test]
    fn hip_under_pressure_gives_the_store_back_inside_a_reply() {
        let _alone = ALONE.blocking_lock();
        if let Some(hip) = hip() {
            check_pressure_inside(DeviceKind::Hip, &|| hip.free_bytes_now().unwrap() as u64);
        }
    }

    // covers S27-R025: the same inside a request
    #[cfg(feature = "vulkan")]
    #[test]
    fn vulkan_under_pressure_gives_the_store_back_inside_a_reply() {
        let _alone = ALONE.blocking_lock();
        if let Some(vk) = vulkan() {
            check_pressure_inside(DeviceKind::Vulkan, &|| vk.free_bytes_now().unwrap());
        }
    }

    // covers S27-R025
    #[cfg(feature = "hip")]
    #[test]
    fn a_hip_store_under_pressure_of_its_own_size_stays() {
        let _alone = ALONE.blocking_lock();
        if let Some(hip) = hip() {
            check_full(DeviceKind::Hip, &|| hip.free_bytes_now().unwrap() as u64);
        }
    }

    // covers S27-R025
    #[cfg(feature = "vulkan")]
    #[test]
    fn a_vulkan_store_under_pressure_of_its_own_size_stays() {
        let _alone = ALONE.blocking_lock();
        if let Some(vk) = vulkan() {
            check_full(DeviceKind::Vulkan, &|| vk.free_bytes_now().unwrap());
        }
    }
}
