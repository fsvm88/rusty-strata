//! S27-R025: the card's reserve is kept while a matvec offload serves. First with a mock offload: when the server looks at the
//! reserve, and what `/health` and `/metrics` say about the store. Then on both backends with memory that another process takes.
#![allow(missing_docs)]

mod common;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use common::arch::{tokenizer_meta, write_fixture};
use common::generation::{PROMPT, request_greedy};
use common::http::send;
use serde_json::{Value, json};
use strata_engine::offload::{MatvecOffload, StoreState};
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

    fn take_log(&self) -> Vec<&'static str> {
        std::mem::take(&mut self.log.lock().unwrap())
    }
}

impl MatvecOffload for Mock {
    fn store_state(&self) -> StoreState {
        *self.state.lock().unwrap()
    }

    fn card_free(&self) -> Option<u64> {
        *self.card.lock().unwrap()
    }

    fn drop_store(&self) -> bool {
        self.turn(StoreState::On, StoreState::Dropped, "drop")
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
    let meta = tokenizer_meta();
    let extra: Vec<(&str, strata_gguf::Value)> =
        meta.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    Fixture(write_fixture(
        &format!("strata-guard-{tag}"),
        &strata_testkit::tiny_nemochonk_mxfp4_with(5, &extra),
    ))
}

type BesideLoad = Box<dyn FnOnce() + Send>;

/// An unloaded engine on a mock card, with or without the guard.
struct Rig {
    engine: Arc<CpuEngine>,
    /// The card's free memory.
    card: Arc<Mutex<Option<u64>>>,
    /// The offload of the latest load.
    latest: Arc<Mutex<Weak<Mock>>>,
    /// Run once by the next load, when its offload is there.
    beside_load: Arc<Mutex<Option<BesideLoad>>>,
    file: Fixture,
}

impl Rig {
    fn new(tag: &str, guard: bool) -> Self {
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
                    });
                    *seen.lock().unwrap() = Arc::downgrade(&mock);
                    let beside = beside.lock().unwrap().take();
                    if let Some(f) = beside {
                        f();
                    }
                    Ok((mock as Arc<dyn MatvecOffload>, "a mock".into()))
                }),
                guard: guard.then(|| StoreGuard::new(at_once(), RESERVE, 6000 * MIB)),
            });
        Self {
            engine: Arc::new(engine),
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
fn nothing_happens_to_the_store_inside_a_request() {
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
    reply(e, &mut || {});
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
    assert!(rig.engine.unload());
    let h = health(&a).await;
    assert!(has_null(&h), "after the unload: {h}");
    assert!(!prom().await.contains(series), "after the unload");
    // the plain CPU engine
    let e = CpuEngine::load(&rig.file.0, "m", 256).unwrap();
    let a = router(Arc::new(e), ServerConfig::default());
    let h = health(&a).await;
    assert!(has_null(&h), "no offload: {h}");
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
            for governor in [None, Some(true)] {
                let mut g = guard(Some(6000), governor).unwrap().expect("no guard");
                // of the reserve that was asked for
                let on = StoreState::On;
                assert_eq!(g.observe(0.0, Some(700 * MIB), on), StoreAction::Hold);
                assert_eq!(g.observe(1.0, Some(699 * MIB), on), StoreAction::Drop);
            }
            assert!(guard(Some(6000), Some(false)).unwrap().is_none());
            // no store: nothing to guard, and `true` cannot be done
            assert!(guard(None, None).unwrap().is_none());
            assert!(guard(None, Some(false)).unwrap().is_none());
            let Err(e) = guard(None, Some(true)) else {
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
        let file = fixture(&format!("pressure-{kind:?}"));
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

    /// The reserve, not the option, bounds the store, which then fills the card up to it: ticks do not take that for another
    /// program's doing.
    fn check_full(kind: DeviceKind, free: &dyn Fn() -> u64) {
        let Some(before) = enough(free) else { return };
        let file = fixture(&format!("full-{kind:?}"));
        let path = &file.0;
        let reserve = (before / MIB - BELOW_MIB) * MIB;
        let e = engine(kind, path, reserve, 6000);
        e.load().unwrap();
        let bare = own(kind);
        for round in 0..3 {
            reply(&e, &mut || {});
            let (left, took) = (free(), (own(kind) - bare) / MIB);
            assert!(took >= 400, "round {round}: a store of {took} MiB");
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
