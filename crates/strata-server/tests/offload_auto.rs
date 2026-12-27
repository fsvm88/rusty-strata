//! S27-R011: `--device auto` on a model that a matvec offload serves. First with mock backends that can be switched off: which one
//! serves, what is said about the others, and that the CPU serves when none loads. Then what a request rules out before any load,
//! and the backends of this build, without a device where a refusal comes before one is opened.
#![allow(missing_docs)]

mod common;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use common::arch::{tokenizer_meta, write_fixture};
use common::generation::{PROMPT, request_greedy};
use common::http::send;
use common::logs::Sink;
use serde_json::{Value, json};
use strata_engine::attention::KvFormat;
use strata_engine::offload::{MatvecOffload, OffloadStats, StoreState};
use strata_gguf::GgmlType;
use strata_server::cpu::CpuEngine;
use strata_server::device::{Choice, DeviceKind, DeviceRequest, Probe, Refusal, Skipped, choose};
use strata_server::engine::{Engine, GenRequest};
use strata_server::offload_device::{AutoOffload, Offload, for_auto, for_request};
use strata_server::vram_governor::{Policy, StoreGuard};
use strata_server::{ServerConfig, router};

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

#[cfg(feature = "hip")]
fn hip_backend_built() -> bool {
    strata_hip::Hip::is_built()
}

#[cfg(not(feature = "hip"))]
fn hip_backend_built() -> bool {
    false
}

/// The backends of `auto` in their order, and whether this build has their actual backend.
fn order() -> [(&'static str, DeviceKind, bool); 2] {
    [
        ("hip", DeviceKind::Hip, hip_backend_built()),
        ("vulkan", DeviceKind::Vulkan, cfg!(feature = "vulkan")),
    ]
}

fn assert_missing_hipcc(text: &str) {
    assert!(text.contains("hipcc"), "{text}");
    assert!(!text.contains("--features hip"), "{text}");
}

/// Held by every test that loads a model: the registry of offloads is the process's, so another test's products would reach this
/// one's mock.
static ALONE: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// Holds no matrix; counts what it is asked for.
struct Mock {
    products: AtomicU64,
    card: Arc<Mutex<u64>>,
    state: Mutex<StoreState>,
}

impl Mock {
    fn turn(&self, from: StoreState, to: StoreState) -> bool {
        let mut state = self.state.lock().unwrap();
        let turned = *state == from;
        if turned {
            *state = to;
        }
        turned
    }
}

impl MatvecOffload for Mock {
    fn stats(&self) -> OffloadStats {
        OffloadStats {
            products: self.products.load(Ordering::Relaxed),
            // every product failed on it
            failed_calls: self.products.load(Ordering::Relaxed),
            ..OffloadStats::default()
        }
    }

    fn store_state(&self) -> StoreState {
        *self.state.lock().unwrap()
    }

    fn card_free(&self) -> Option<u64> {
        Some(*self.card.lock().unwrap())
    }

    fn drop_store(&self) -> bool {
        self.turn(StoreState::On, StoreState::Dropped)
    }

    fn rebuild_store(&self) -> bool {
        self.turn(StoreState::Dropped, StoreState::On)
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
        self.products.fetch_add(1, Ordering::Relaxed);
        false
    }
}

/// A model file that goes with the test, also with one that fails.
struct Fixture(PathBuf);

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn fixture_of(tag: &str, bytes: impl Fn(&[(&str, strata_gguf::Value)]) -> Vec<u8>) -> Fixture {
    let meta = tokenizer_meta();
    let extra: Vec<(&str, strata_gguf::Value)> =
        meta.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    Fixture(write_fixture(&format!("strata-auto-{tag}"), &bytes(&extra)))
}

/// A model with matrices and experts that both backends take.
fn fixture(tag: &str) -> Fixture {
    fixture_of(tag, |extra| {
        strata_testkit::tiny_nemochonk_mxfp4_with(5, extra)
    })
}

/// One without a matrix that a backend takes: each refuses it before it opens a device.
fn fixture_f32(tag: &str) -> Fixture {
    fixture_of(tag, |extra| strata_testkit::tiny_nemochonk_with(5, extra))
}

type BesideLoad = Box<dyn FnMut() + Send>;

/// An unloaded engine under `auto` with the mock backends `hip` and `vulkan`, in this order.
struct Rig {
    engine: Arc<CpuEngine>,
    /// Whether each of them can load.
    up: [Arc<AtomicBool>; 2],
    /// The attempts since [`Rig::tries`] was last asked.
    tried: Arc<Mutex<Vec<&'static str>>>,
    /// The offload of the latest load that worked.
    latest: Arc<Mutex<Weak<Mock>>>,
    /// The card's free memory.
    card: Arc<Mutex<u64>>,
    /// Run in every attempt.
    beside: Arc<Mutex<Option<BesideLoad>>>,
    file: Fixture,
}

fn reason(device: &str) -> String {
    format!("{device}-mock: 4738 MiB needed, 12 MiB left")
}

impl Rig {
    fn new(tag: &str) -> Self {
        Self::with(tag, [None, None], |e| e)
    }

    /// With the guards of the two backends, on the engine that `setup` makes.
    fn with(
        tag: &str,
        guards: [Option<StoreGuard>; 2],
        setup: impl FnOnce(CpuEngine) -> CpuEngine,
    ) -> Self {
        let file = fixture(tag);
        let up = [(); 2].map(|()| Arc::new(AtomicBool::new(true)));
        let tried = Arc::new(Mutex::new(Vec::new()));
        let latest = Arc::new(Mutex::new(Weak::new()));
        let card = Arc::new(Mutex::new(9 * GIB));
        let beside = Arc::new(Mutex::new(None::<BesideLoad>));
        let backends = ["hip", "vulkan"]
            .into_iter()
            .zip(guards)
            .zip(up.clone())
            .map(|((device, guard), up)| {
                let (tried, latest, card, beside) =
                    (tried.clone(), latest.clone(), card.clone(), beside.clone());
                Offload {
                    device,
                    factory: Arc::new(move |_| {
                        tried.lock().unwrap().push(device);
                        if let Some(f) = beside.lock().unwrap().as_mut() {
                            f();
                        }
                        if !up.load(Ordering::Relaxed) {
                            return Err(reason(device));
                        }
                        let mock = Arc::new(Mock {
                            products: AtomicU64::new(0),
                            card: card.clone(),
                            state: Mutex::new(StoreState::On),
                        });
                        *latest.lock().unwrap() = Arc::downgrade(&mock);
                        Ok((mock as Arc<dyn MatvecOffload>, format!("{device}-mock")))
                    }),
                    guard,
                }
            })
            .collect();
        let engine = setup(CpuEngine::open_lazy(&file.0, "m", 256).unwrap()).with_auto_offload(
            AutoOffload {
                backends,
                skipped: Vec::new(),
            },
        );
        Self {
            engine: Arc::new(engine),
            up,
            tried,
            latest,
            card,
            beside,
            file,
        }
    }

    /// Whether HIP and Vulkan can load from now on.
    fn up(&self, hip: bool, vulkan: bool) {
        self.up[0].store(hip, Ordering::Relaxed);
        self.up[1].store(vulkan, Ordering::Relaxed);
    }

    fn tries(&self) -> Vec<&'static str> {
        std::mem::take(&mut self.tried.lock().unwrap())
    }

    fn free(&self, bytes: u64) {
        *self.card.lock().unwrap() = bytes;
    }

    /// The device that serves, by the load's report and by whether there is an offload.
    fn serves(&self) -> String {
        serves(&self.engine)
    }

    /// The text of the plain CPU engine.
    fn cpu_text(&self) -> Vec<u32> {
        reply(&CpuEngine::load(&self.file.0, "m", 256).unwrap())
    }
}

fn serves(e: &CpuEngine) -> String {
    let device = e.load_info().expect("not loaded").device;
    assert_eq!(e.offload_stats().is_some(), device != "cpu", "{device}");
    device.to_owned()
}

/// Six greedy tokens that no snapshot of an earlier request helps with.
fn request() -> GenRequest {
    GenRequest {
        checkpoint: false,
        ..request_greedy(PROMPT.to_vec(), 6)
    }
}

fn reply(e: &CpuEngine) -> Vec<u32> {
    let mut out = Vec::new();
    e.generate(&request(), &AtomicBool::new(false), &mut |t| out.push(t))
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(out.len(), 6);
    out
}

/// What `f` gives and what it logs, from level info on.
fn logged<T>(f: impl FnOnce() -> T) -> (T, Vec<String>) {
    let sink = Sink::default();
    let subscriber = tracing_subscriber::fmt()
        .with_writer(sink.clone())
        .with_ansi(false)
        .finish();
    let out = tracing::subscriber::with_default(subscriber, f);
    let text = String::from_utf8(sink.0.lock().unwrap().clone()).unwrap();
    (out, text.lines().map(str::to_owned).collect())
}

/// The lines about a skipped backend, in order: at level info, as for the other models (S19-R117).
fn skips(log: &[String]) -> Vec<&String> {
    let skips: Vec<_> = log.iter().filter(|l| l.contains("skipped")).collect();
    for l in &skips {
        assert!(l.contains(" INFO ") && l.contains("strata::device"), "{l}");
    }
    skips
}

fn warnings(log: &[String]) -> Vec<&String> {
    log.iter().filter(|l| l.contains(" WARN ")).collect()
}

/// The line of the end of the load names `device`.
fn assert_load_line(log: &[String], device: &str) {
    let lines: Vec<_> = log.iter().filter(|l| l.contains("model loaded")).collect();
    assert_eq!(lines.len(), 1, "{log:?}");
    let field = format!("device=\"{device}\"");
    assert!(lines[0].contains(&field), "{field}: {lines:?}");
}

async fn get(a: &Router, path: &str) -> String {
    let (st, b) = send(a, Request::get(path).body(Body::empty()).unwrap()).await;
    assert_eq!(st, StatusCode::OK, "{b}");
    b
}

async fn health(a: &Router) -> Value {
    serde_json::from_str(&get(a, "/health").await).unwrap()
}

/// `/health` and `/metrics` name `device`, with an offload or without one.
async fn assert_reported(a: &Router, device: &str) {
    let h = health(a).await;
    assert_eq!(h["device"], json!(device), "{h}");
    let t = get(a, "/metrics?format=prometheus").await;
    let info: Vec<&str> = t
        .lines()
        .filter(|l| l.starts_with("strata:model_info{"))
        .collect();
    assert_eq!(info.len(), 1, "{info:?}");
    let field = format!("device=\"{device}\"");
    assert!(info[0].contains(&field), "{field}: {info:?}");
    if device == "cpu" {
        for key in ["offload", "expert_store"] {
            assert_eq!(h.get(key), Some(&Value::Null), "{key}: {h}");
        }
        assert!(!info[0].contains("mode="), "{info:?}");
        assert!(!t.contains("strata:offload_"), "{t}");
    } else {
        assert_eq!(h["offload"], json!("matvec"), "{h}");
        assert_eq!(h["expert_store"], json!("on"), "{h}");
        assert!(info[0].contains("mode=\"matvec\""), "{info:?}");
        assert!(t.contains("strata:offload_products_total{"), "{t}");
    }
}

// covers S27-R011
#[test]
fn the_first_backend_that_loads_serves_and_the_next_is_not_opened() {
    let _alone = ALONE.blocking_lock();
    let rig = Rig::new("first");
    let (loaded, log) = logged(|| rig.engine.load());
    loaded.unwrap();
    assert_eq!(rig.tries(), ["hip"]);
    assert_eq!(rig.serves(), "hip");
    assert_eq!(skips(&log), [""; 0]);
    assert_eq!(warnings(&log), [""; 0]);
    assert_load_line(&log, "hip");
    assert_eq!(reply(&rig.engine), rig.cpu_text());
}

// covers S27-R011
#[test]
fn a_backend_that_cannot_load_is_skipped_and_the_next_one_serves() {
    let _alone = ALONE.blocking_lock();
    let rig = Rig::new("second");
    rig.up(false, true);
    let (loaded, log) = logged(|| rig.engine.load());
    loaded.unwrap();
    assert_eq!(rig.tries(), ["hip", "vulkan"]);
    assert_eq!(rig.serves(), "vulkan");
    let skipped = skips(&log);
    assert_eq!(skipped.len(), 1, "{log:?}");
    assert!(skipped[0].contains(&reason("hip")), "{skipped:?}");
    assert_eq!(warnings(&log), [""; 0]);
    assert_load_line(&log, "vulkan");
    assert_eq!(reply(&rig.engine), rig.cpu_text());
    assert!(rig.engine.offload_stats().unwrap().products > 0);
}

// covers S27-R011
#[test]
fn the_cpu_serves_when_no_backend_loads() {
    let _alone = ALONE.blocking_lock();
    let rig = Rig::new("none");
    rig.up(false, false);
    // by the request, as on a server that loads lazily
    let (text, log) = logged(|| reply(&rig.engine));
    assert_eq!(text, rig.cpu_text());
    assert_eq!(rig.tries(), ["hip", "vulkan"]);
    assert_eq!(rig.serves(), "cpu");
    let skipped = skips(&log);
    assert_eq!(skipped.len(), 2, "{log:?}");
    for (line, device) in skipped.iter().zip(["hip", "vulkan"]) {
        assert!(line.contains(&reason(device)), "{skipped:?}");
    }
    let warned = warnings(&log);
    assert_eq!(warned.len(), 1, "{log:?}");
    assert!(warned[0].contains("CPU"), "{warned:?}");
    assert_load_line(&log, "cpu");
}

// covers S27-R011: until the model is loaded again
#[test]
fn a_cpu_fallback_lasts_until_the_model_is_loaded_again() {
    let _alone = ALONE.blocking_lock();
    let rig = Rig::new("sticky");
    rig.up(false, false);
    reply(&rig.engine);
    rig.tries();
    rig.up(true, true);
    let (_, log) = logged(|| (0..3).for_each(|_| drop(reply(&rig.engine))));
    assert_eq!(rig.tries(), [""; 0]);
    assert_eq!(rig.serves(), "cpu");
    assert_eq!((skips(&log).len(), warnings(&log).len()), (0, 0), "{log:?}");
    assert!(rig.engine.unload());
    reply(&rig.engine);
    assert_eq!(rig.tries(), ["hip"]);
    assert_eq!(rig.serves(), "hip");
}

// covers S27-R011, S27-R009: every load starts at the first backend; what is reported follows, and nothing stays of the last load
#[tokio::test(flavor = "multi_thread")]
async fn every_load_tries_again_from_the_first_backend_and_is_reported() {
    let _alone = ALONE.lock().await;
    let rig = Rig::new("again");
    let a = router(rig.engine.clone(), ServerConfig::default());
    let both = &["hip", "vulkan"][..];
    for (hip, vulkan, tries, device) in [
        (true, true, &["hip"][..], "hip"),
        (false, true, both, "vulkan"),
        (false, false, both, "cpu"),
        (false, true, both, "vulkan"),
        (true, false, &["hip"], "hip"),
    ] {
        rig.up(hip, vulkan);
        rig.engine.load().unwrap();
        assert_eq!(rig.tries(), tries);
        assert_reported(&a, device).await;
        let offload = rig.latest.lock().unwrap().clone();
        assert_eq!(offload.upgrade().is_some(), device != "cpu", "{device}");
        assert!(rig.engine.unload());
        assert!(offload.upgrade().is_none(), "{device}: still there");
        let h = health(&a).await;
        assert_eq!((&h["device"], &h["offload"]), (&Value::Null, &Value::Null));
    }
}

// covers S27-R011: a call that fails later is computed by the CPU (S27-R010), and the backend stays
#[test]
fn a_device_that_fails_after_its_load_is_not_replaced() {
    let _alone = ALONE.blocking_lock();
    let rig = Rig::new("later");
    let want = rig.cpu_text();
    // no product works on the mock
    assert_eq!(reply(&rig.engine), want);
    rig.up(false, true);
    assert_eq!(reply(&rig.engine), want);
    assert!(rig.engine.offload_stats().unwrap().failed_calls > 0);
    assert_eq!(rig.tries(), ["hip"]);
    assert_eq!(rig.serves(), "hip");
}

// covers S27-R011, S13-R006: the program runs once a load, not once a backend
#[test]
fn before_load_runs_once_however_many_backends_are_tried() {
    let _alone = ALONE.blocking_lock();
    let dir = tempfile::tempdir().unwrap();
    let ran = dir.path().join("ran");
    let script = format!("echo x >> '{}'", ran.display());
    let hook = ["sh".to_owned(), "-c".to_owned(), script];
    let rig = Rig::with("hook", [None, None], |e| e.with_before_load(hook.to_vec()));
    rig.up(false, false);
    for load in 1..3 {
        rig.engine.load().unwrap();
        assert_eq!(rig.tries().len(), 2);
        let text = std::fs::read_to_string(&ran).unwrap();
        assert_eq!(text.lines().count(), load);
        rig.engine.unload();
    }
}

// covers S27-R011: only a device that does not load is skipped; the CPU does not serve in place of another error
#[test]
fn what_is_not_the_devices_fault_still_fails_the_load() {
    let _alone = ALONE.blocking_lock();
    let hook = |e: CpuEngine| e.with_before_load(vec!["false".into()]);
    let rig = Rig::with("badhook", [None, None], hook);
    assert!(rig.engine.load().is_err(), "the hook failed");
    assert_eq!(rig.tries(), [""; 0]);
    assert!(!rig.engine.is_loaded());

    let rig = Rig::new("badfile");
    std::fs::write(&rig.file.0, b"GGUF, once").unwrap();
    assert!(rig.engine.load().is_err(), "the file is broken");
    assert_eq!(rig.tries(), [""; 0]);
    assert!(!rig.engine.is_loaded());
}

/// A guard of `reserve` bytes that does not wait before the store comes back.
fn guard(reserve: u64) -> Option<StoreGuard> {
    let policy = Policy {
        dwell_secs: 0.0,
        ..Policy::default()
    };
    Some(StoreGuard::new(policy, reserve, 6 * GIB))
}

// covers S27-R011, S27-R025: the guard is the one of the backend that serves, at every load
#[test]
fn the_guard_belongs_to_the_backend_that_serves() {
    let _alone = ALONE.blocking_lock();
    // told apart by their reserves
    let rig = Rig::with("guard", [guard(GIB), guard(3 * GIB)], |e| e);
    let e = &rig.engine;
    for (hip, device, state) in [
        (false, "vulkan", StoreState::Dropped),
        (true, "hip", StoreState::On),
        (false, "vulkan", StoreState::Dropped),
    ] {
        rig.up(hip, true);
        rig.free(9 * GIB);
        e.load().unwrap();
        assert_eq!(rig.serves(), device);
        e.governor_tick();
        assert_eq!(e.store_state(), Some(StoreState::On), "{device}");
        rig.free(2 * GIB);
        e.governor_tick();
        assert_eq!(e.store_state(), Some(state), "{device}");
        e.unload();
    }
    // below both reserves
    rig.up(true, true);
    e.load().unwrap();
    rig.free(GIB - MIB);
    e.governor_tick();
    assert_eq!(e.store_state(), Some(StoreState::Dropped));
}

// covers S27-R011, S27-R025
#[test]
fn a_cpu_fallback_has_no_guard_and_ticks_do_nothing() {
    let _alone = ALONE.blocking_lock();
    let rig = Rig::with("noguard", [guard(GIB), guard(GIB)], |e| e);
    rig.up(false, false);
    rig.engine.load().unwrap();
    rig.tries();
    rig.free(0);
    let (_, log) = logged(|| (0..3).for_each(|_| rig.engine.governor_tick()));
    assert_eq!(log, [""; 0]);
    assert_eq!(rig.tries(), [""; 0]);
    assert_eq!(rig.serves(), "cpu");
    assert_eq!(rig.engine.store_state(), None);
    // without a guard on any backend the router starts no sampler
    let rig = Rig::new("unguarded");
    assert!(!rig.engine.governs_vram());
}

// covers S27-R011, S27-R025: the router asks once, at its start, whether to run the sampler. A server that starts on the CPU and
// loads its model onto the card later must have it too
#[tokio::test(flavor = "multi_thread")]
async fn a_server_that_started_on_the_cpu_still_watches_the_card_later() {
    let _alone = ALONE.lock().await;
    let rig = Rig::with("sampler", [guard(GIB), guard(GIB)], |e| e);
    rig.up(false, false);
    rig.engine.load().unwrap();
    let a = router(rig.engine.clone(), ServerConfig::default());
    assert_reported(&a, "cpu").await;
    rig.up(false, true);
    assert!(rig.engine.unload());
    rig.engine.load().unwrap();
    assert_reported(&a, "vulkan").await;
    rig.free(GIB - MIB);
    let start = Instant::now();
    loop {
        let h = health(&a).await;
        if h["expert_store"] == "dropped" {
            break;
        }
        assert!(start.elapsed().as_secs() < 10, "nobody looks: {h}");
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

// covers S27-R011, S27-R025: the sampler's tick comes while the backends are tried. It returns at once and changes nothing
#[test]
fn a_tick_beside_the_attempts_does_nothing() {
    let _alone = ALONE.blocking_lock();
    let rig = Rig::with("ticks", [guard(GIB), guard(GIB)], |e| e);
    rig.up(false, true);
    rig.free(0);
    let returned = Arc::new(Mutex::new(Vec::new()));
    let (engine, seen) = (Arc::downgrade(&rig.engine), returned.clone());
    *rig.beside.lock().unwrap() = Some(Box::new(move || {
        let engine = engine.upgrade().unwrap();
        let (tell, told) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            engine.governor_tick();
            let _ = tell.send(());
        });
        let told = told.recv_timeout(Duration::from_secs(5)).is_ok();
        seen.lock().unwrap().push(told);
    }));
    for load in ["first", "second"] {
        rig.engine.load().unwrap();
        assert_eq!(rig.tries(), ["hip", "vulkan"], "{load}");
        assert_eq!(*returned.lock().unwrap(), [true, true], "{load}: it waited");
        returned.lock().unwrap().clear();
        assert_eq!(rig.engine.store_state(), Some(StoreState::On), "{load}");
        rig.engine.governor_tick();
        let state = rig.engine.store_state();
        assert_eq!(state, Some(StoreState::Dropped), "after the {load}");
        assert!(rig.engine.unload());
    }
}

/// Without an expert store: unset, the option means as large a one as there is room for.
fn asks(kind: DeviceKind, path: &Path) -> DeviceRequest<'_> {
    DeviceRequest {
        kind,
        path,
        name: "m",
        context: 256,
        vram_reserve_mib: 0,
        vram_budget_mib: None,
        lookup_draft: 0,
        mtp_path: None,
        kv: KvFormat::F32,
        rope_scaling: false,
        rope_args: Default::default(),
        gumbel: false,
        expert_cache_mib: Some(0),
        kv_resident: None,
        mtp_draft_vocab: None,
        spec_adaptive: false,
        expert_adapt_every: None,
        expert_adapt_max_swaps: None,
        expert_profile_save: None,
        expert_profile_save_every: None,
        expert_profile: None,
        expert_segment_mib: None,
        vram_governor: None,
        mtp_tuning: Default::default(),
        before_load: &[],
        lazy: true,
    }
}

fn names(auto: &AutoOffload) -> Vec<&'static str> {
    auto.backends.iter().map(|b| b.device).collect()
}

// covers S27-R011: HIP before Vulkan, those that are built; the others are skipped by name
#[test]
fn auto_tries_the_backends_that_are_built_hip_first() {
    let file = fixture("order");
    let auto = for_auto(&asks(DeviceKind::Auto, &file.0)).expect("a nemochonk file");
    let built = |want: bool| {
        order()
            .into_iter()
            .filter(move |(_, _, built)| *built == want)
            .map(|(name, ..)| name)
    };
    assert_eq!(names(&auto), built(true).collect::<Vec<_>>());
    let skipped: Vec<_> = auto.skipped.iter().map(|s| s.backend).collect();
    assert_eq!(skipped, built(false).collect::<Vec<_>>());
    for s in &auto.skipped {
        let text = s.to_string();
        if s.backend == "hip" && cfg!(feature = "hip") && !hip_backend_built() {
            assert_missing_hipcc(&text);
        } else {
            let feature = format!("--features {}", s.backend);
            assert!(text.contains(&feature), "{text}");
        }
    }
}

// covers S27-R011: every other request goes the way it went
#[test]
fn auto_is_only_for_the_models_of_the_offload() {
    let file = fixture("other");
    for kind in [
        DeviceKind::Cpu,
        DeviceKind::Gpu,
        DeviceKind::Hip,
        DeviceKind::Vulkan,
    ] {
        assert!(for_auto(&asks(kind, &file.0)).is_none(), "{kind:?}");
    }
    let dir = tempfile::tempdir().unwrap();
    let moe = dir.path().join("qwen3moe.gguf");
    std::fs::write(&moe, strata_testkit::tiny_qwen3moe_bytes(11)).unwrap();
    assert!(for_auto(&asks(DeviceKind::Auto, &moe)).is_none());
    // the normal path reports a file that is not there
    let gone = dir.path().join("gone.gguf");
    assert!(for_auto(&asks(DeviceKind::Auto, &gone)).is_none());
}

// covers S27-R011: an option that only the device path refuses starts no failure under `auto`: the backends are skipped with it
#[test]
fn an_option_the_offload_does_not_have_skips_the_backends() {
    let file = fixture("options");
    let path = file.0.as_path();
    let base = asks(DeviceKind::Auto, path);
    let cached = DeviceRequest {
        expert_cache_mib: Some(64),
        ..base
    };
    for (key, req) in [
        (
            "device.expert_profile",
            DeviceRequest {
                expert_profile: Some(path),
                ..cached
            },
        ),
        (
            "device.kv_resident",
            DeviceRequest {
                kv_resident: Some(64),
                ..base
            },
        ),
        (
            "device.expert_adapt_every",
            DeviceRequest {
                expert_adapt_every: Some(8),
                ..cached
            },
        ),
        // the CPU engine refuses the draft file later, as it did
        (
            "--mtp",
            DeviceRequest {
                mtp_path: Some(path),
                ..base
            },
        ),
        // the guard gives the store's memory back: there has to be one
        (
            "device.vram_governor",
            DeviceRequest {
                vram_governor: Some(true),
                ..base
            },
        ),
        (
            "device.expert_cache_mib",
            DeviceRequest {
                vram_governor: Some(true),
                ..base
            },
        ),
    ] {
        let auto = for_auto(&req).unwrap_or_else(|| panic!("{key}: not for auto"));
        assert_eq!(names(&auto), [""; 0], "{key}");
        let skipped: Vec<_> = auto.skipped.iter().map(|s| s.backend).collect();
        assert_eq!(skipped, ["hip", "vulkan"], "{key}");
        for (s, (name, _, _)) in auto.skipped.iter().zip(order()) {
            assert!(s.to_string().contains(key), "{name}: {key}: {s}");
        }
    }
}

// covers S27-R027: a bad profile is named before an explicit backend can be opened
#[test]
fn a_bad_profile_is_refused_before_an_explicit_backend() {
    let file = fixture("bad-profile");
    let dir = tempfile::tempdir().unwrap();
    let profile = dir.path().join("broken.strp");
    std::fs::write(&profile, b"not an STRP profile").unwrap();
    let req = DeviceRequest {
        kind: DeviceKind::Hip,
        expert_cache_mib: Some(64),
        expert_profile: Some(&profile),
        ..asks(DeviceKind::Hip, &file.0)
    };
    let error = for_request(&req)
        .map(|_| ())
        .expect_err("the bad profile must refuse");
    let text = error.to_string();
    assert!(text.contains("device.expert_profile"), "{text}");
    assert!(text.contains(profile.to_str().unwrap()), "{text}");
    assert!(text.contains("magic"), "{text}");
}

// covers S27-R027: auto reports the same preflight failure for each backend and falls back
#[test]
fn a_bad_profile_skips_auto_backends_before_a_load() {
    let file = fixture("bad-profile-auto");
    let dir = tempfile::tempdir().unwrap();
    let profile = dir.path().join("missing.strp");
    let req = DeviceRequest {
        kind: DeviceKind::Auto,
        expert_cache_mib: Some(64),
        expert_profile: Some(&profile),
        ..asks(DeviceKind::Auto, &file.0)
    };
    let auto = for_auto(&req).expect("a nemochonk file");
    assert!(auto.backends.is_empty());
    assert_eq!(auto.skipped.len(), 2);
    for skipped in &auto.skipped {
        let text = skipped.to_string();
        assert!(text.contains("device.expert_profile"), "{text}");
        assert!(text.contains(profile.to_str().unwrap()), "{text}");
    }
}

// covers S27-R027: a profile is of a device store. The store of the unset option will do; without one both ways to have none are named
#[test]
fn a_profile_needs_a_store_but_not_its_size() {
    let file = fixture("profile-store");
    let dir = tempfile::tempdir().unwrap();
    let save = dir.path().join("learned.strp");
    let built = order().into_iter().filter(|(_, _, built)| *built).count();
    for (cache, governor, why) in [
        (None, None, None),
        (None, Some(true), None),
        (Some(64), Some(false), None),
        (Some(0), None, Some("device.expert_cache_mib")),
        (None, Some(false), Some("device.vram_governor")),
    ] {
        let req = DeviceRequest {
            expert_cache_mib: cache,
            vram_governor: governor,
            expert_profile_save: Some(&save),
            ..asks(DeviceKind::Auto, &file.0)
        };
        let auto = for_auto(&req).expect("a nemochonk file");
        let Some(why) = why else {
            assert_eq!(auto.backends.len(), built, "{cache:?} {governor:?}");
            continue;
        };
        assert_eq!(auto.skipped.len(), 2, "{cache:?} {governor:?}");
        for s in &auto.skipped {
            let text = s.to_string();
            assert!(text.contains("device.expert_profile_save"), "{text}");
            assert!(text.contains(why), "{why}: {text}");
        }
    }
}

// covers S27-R027: periodic save options are never silently ignored
#[test]
fn profile_save_interval_errors_name_the_option() {
    let file = fixture("profile-interval");
    let req = DeviceRequest {
        kind: DeviceKind::Hip,
        expert_cache_mib: Some(64),
        expert_profile_save_every: Some(0.0),
        ..asks(DeviceKind::Hip, &file.0)
    };
    let error = for_request(&req)
        .map(|_| ())
        .expect_err("a path is required");
    assert!(
        error
            .to_string()
            .contains("device.expert_profile_save_every")
    );
    let req = DeviceRequest {
        expert_profile_save: Some(&file.0),
        expert_profile_save_every: Some(f64::NAN),
        ..req
    };
    let error = for_request(&req)
        .map(|_| ())
        .expect_err("NaN is not a duration");
    assert!(
        error
            .to_string()
            .contains("device.expert_profile_save_every")
    );
}

// covers S27-R011, S27-R025: with a store each backend has the guard of the request, switched off with it
#[test]
fn each_backend_brings_the_guard_of_the_request() {
    let file = fixture("guards");
    for (cache, governor, guarded) in [
        (Some(64), None, true),
        (Some(64), Some(true), true),
        (Some(64), Some(false), false),
        // unset is a store too, which the guard makes possible
        (None, None, true),
        (None, Some(true), true),
        (None, Some(false), false),
        (Some(0), None, false),
        (Some(0), Some(false), false),
    ] {
        let req = DeviceRequest {
            expert_cache_mib: cache,
            vram_governor: governor,
            ..asks(DeviceKind::Auto, &file.0)
        };
        let auto = for_auto(&req).expect("a nemochonk file");
        let built = order().into_iter().filter(|(_, _, built)| *built).count();
        assert_eq!(auto.backends.len(), built, "{cache:?} {governor:?}");
        for b in &auto.backends {
            let name = b.device;
            assert_eq!(b.guard.is_some(), guarded, "{name} {cache:?} {governor:?}");
        }
    }
}

// covers S27-R011: what was ruled out before the load is said at the load, before the attempts, and the CPU serves
#[test]
fn a_model_with_every_backend_ruled_out_is_served_by_the_cpu() {
    let _alone = ALONE.blocking_lock();
    let file = fixture("ruledout");
    let skipped = ["hip", "vulkan"].map(|backend| Skipped {
        backend,
        reason: Refusal::Failed(reason(backend)),
    });
    let e = CpuEngine::open_lazy(&file.0, "m", 256)
        .unwrap()
        .with_auto_offload(AutoOffload {
            backends: Vec::new(),
            skipped: skipped.to_vec(),
        });
    let (loaded, log) = logged(|| e.load());
    loaded.unwrap();
    assert_eq!(serves(&e), "cpu");
    let skipped = skips(&log);
    assert_eq!(skipped.len(), 2, "{log:?}");
    for (line, device) in skipped.iter().zip(["hip", "vulkan"]) {
        assert!(line.contains(&reason(device)), "{skipped:?}");
    }
    assert_eq!(warnings(&log).len(), 1, "{log:?}");
    assert!(!e.governs_vram());
}

// covers S27-R011, S19-R117: `strata bench` asks `choose`, which reports the fallback with every backend that was tried. No
// backend takes a matrix of this file, so none opens a device
#[test]
fn choose_falls_back_to_the_cpu_and_names_the_backends_it_tried() {
    let _alone = ALONE.blocking_lock();
    let file = fixture_f32("choose");
    let req = DeviceRequest {
        lazy: false,
        ..asks(DeviceKind::Auto, &file.0)
    };
    let (reason, skipped) = match choose(&req, Probe::Real) {
        Ok(Choice::Cpu {
            reason: Some(r),
            skipped,
        }) => (r, skipped),
        Ok(Choice::Cpu { .. }) => panic!("no reason"),
        Ok(Choice::Device { summary, .. }) => panic!("a device: {summary}"),
        Err(e) => panic!("auto refused: {e}"),
    };
    let tried: Vec<_> = skipped.iter().map(|s| s.backend).collect();
    assert_eq!(tried, ["hip", "vulkan"]);
    assert_eq!(skipped[1].reason, reason);
    for (s, (name, _, built)) in skipped.iter().zip(order()) {
        let text = s.to_string();
        if !built && name == "hip" && cfg!(feature = "hip") {
            assert_missing_hipcc(&text);
            continue;
        }
        let part = if built {
            "Q8_0".to_owned()
        } else {
            format!("--features {name}")
        };
        assert!(text.contains(&part), "{part}: {text}");
    }
}

// covers S27-R011, S19-R117: `Probe::Absent` stands for a machine without a card
#[test]
fn choose_on_a_machine_without_a_card_is_the_cpu() {
    let _alone = ALONE.blocking_lock();
    let file = fixture("absent");
    let req = DeviceRequest {
        lazy: false,
        ..asks(DeviceKind::Auto, &file.0)
    };
    let choice = choose(&req, Probe::Absent);
    assert!(matches!(choice, Ok(Choice::Cpu { .. })));
}

#[cfg(any(feature = "hip", feature = "vulkan"))]
mod device {
    use super::*;
    use strata_server::offload_device::for_request;
    use strata_testkit::require;
    use strata_testkit::vram::{
        Holder, hold_when_asked, own_drm, own_hip, sysfs_free, wait_for_free,
    };

    /// The backends that load `path` on this machine, asked for by name, in the order of `auto`.
    fn able(path: &Path) -> Vec<&'static str> {
        order()
            .into_iter()
            .filter(|(_, _, built)| *built)
            .filter(|(name, kind, _)| {
                let loaded = load(&asks(*kind, path));
                if let Err(e) = &loaded {
                    require::not_loaded(name, e);
                }
                loaded.is_ok()
            })
            .map(|(name, ..)| name)
            .collect()
    }

    fn load(req: &DeviceRequest<'_>) -> Result<(), String> {
        let offload = for_request(req).unwrap().unwrap();
        let e = CpuEngine::open_lazy(req.path, "m", 256).unwrap();
        e.with_offload(offload).load().map_err(|e| e.to_string())
    }

    // covers S27-R026: a card that is only full is not a missing one, by the backends' own refusals
    #[test]
    fn a_full_card_is_not_a_missing_one() {
        let _alone = ALONE.blocking_lock();
        let file = fixture("full");
        for (name, kind, _) in order().into_iter().filter(|(_, _, built)| *built) {
            // the reserve is more than any card has, so nothing is left for the matrices
            let e = load(&DeviceRequest {
                vram_reserve_mib: 1 << 20,
                ..asks(kind, &file.0)
            })
            .expect_err("no room");
            if !e.contains("MiB are available") {
                require::not_loaded(name, &e);
                continue;
            }
            let said = require::load_verdict(Some(name), name, &e);
            assert!(said.as_ref().is_ok_and(|l| l.contains(&e)), "{said:?}");
            // another refusal is one, and has its reason
            let other = require::load_verdict(Some(name), name, "no such card");
            assert!(other.is_err_and(|e| e.contains("no such card")), "{name}");
        }
    }

    // covers S27-R026
    #[test]
    fn a_hidden_card_fails_these_tests_when_it_is_required() {
        let built: Vec<_> = order().iter().filter(|b| b.2).map(|b| b.0).collect();
        require::check_hidden_card("device::", &built);
    }

    fn auto_engine(req: &DeviceRequest<'_>) -> CpuEngine {
        CpuEngine::open_lazy(req.path, "m", 256)
            .unwrap()
            .with_auto_offload(for_auto(req).expect("a nemochonk file"))
    }

    fn cpu_text(path: &Path) -> Vec<u32> {
        reply(&CpuEngine::load(path, "m", 256).unwrap())
    }

    /// What this process holds of the card by the kernel's counters: through Vulkan, through HIP.
    fn own() -> [u64; 2] {
        [own_drm().unwrap_or(0), own_hip().unwrap_or(0)]
    }

    /// Waits until this process holds no more than `before`: the driver gives freed memory back a little later.
    fn wait_for_own(before: [u64; 2], at: &str) {
        const SMALL: u64 = 16 * MIB;
        let start = Instant::now();
        loop {
            let now = own();
            if now.iter().zip(before).all(|(n, b)| *n <= b + SMALL) {
                return;
            }
            let mib = |v: [u64; 2]| v.map(|b| b / MIB);
            assert!(
                start.elapsed().as_secs() < 5,
                "{at}: [Vulkan, HIP] {:?} MiB, {:?} before",
                mib(now),
                mib(before)
            );
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    // covers S27-R011, S27-R009
    #[test]
    fn auto_serves_on_the_first_backend_of_this_machine() {
        let _alone = ALONE.blocking_lock();
        let file = fixture("real");
        let Some(&first) = able(&file.0).first() else {
            return;
        };
        let e = auto_engine(&DeviceRequest {
            expert_cache_mib: Some(64),
            ..asks(DeviceKind::Auto, &file.0)
        });
        assert_eq!(reply(&e), cpu_text(&file.0));
        assert_eq!(serves(&e), first);
        let stats = e.offload_stats().unwrap();
        assert!(stats.products > 0 && stats.expert_hits > 0, "{stats:?}");
        assert_eq!(stats.failed_calls, 0);
        assert!(e.governs_vram());
        // and through `choose`, which says so
        let req = DeviceRequest {
            lazy: false,
            ..asks(DeviceKind::Auto, &file.0)
        };
        let Ok(Choice::Device { engine, .. }) = choose(&req, Probe::Real) else {
            panic!("no device");
        };
        assert_eq!(engine.load_info().unwrap().device, first);
    }

    // covers S27-R018, S27-R019, S27-R025: the option unset is a store that holds what the file has, and `/health` tells its size,
    // also through the wrapper that records a profile. 0, and no guard to take back what nobody asked for, are no store
    #[tokio::test(flavor = "multi_thread")]
    async fn a_store_whose_size_nobody_gave_is_there_and_reported() {
        let _alone = ALONE.lock().await;
        let file = fixture("unset");
        let want = cpu_text(&file.0);
        let able = able(&file.0);
        let dir = tempfile::tempdir().unwrap();
        let save = dir.path().join("learned.strp");
        // the three blocks with experts have 8 each
        let size = |auto: bool| Some((24, auto));
        for (name, kind, _) in order().into_iter().filter(|o| able.contains(&o.0)) {
            for (cache, governor, save, size) in [
                (None, None, None, size(true)),
                (None, None, Some(save.as_path()), size(true)),
                (Some(64), None, None, size(false)),
                (Some(64), Some(false), None, size(false)),
                (Some(0), None, None, None),
                (None, Some(false), None, None),
            ] {
                let at = format!("{name}: {cache:?}, {governor:?}, {save:?}");
                let req = DeviceRequest {
                    expert_cache_mib: cache,
                    vram_governor: governor,
                    expert_profile_save: save,
                    // whatever goes wrong here, it does not fill the card
                    vram_budget_mib: Some(256),
                    ..asks(kind, &file.0)
                };
                let e = CpuEngine::open_lazy(&file.0, "m", 256)
                    .unwrap()
                    .with_offload(for_request(&req).unwrap().unwrap());
                let e = Arc::new(e);
                let a = router(e.clone(), ServerConfig::default());
                assert_eq!(reply(&e), want, "{at}");
                let h = health(&a).await;
                let stats = e.offload_stats().unwrap();
                assert_eq!(stats.failed_calls, 0, "{at}");
                assert_eq!(stats.expert_hits > 0, size.is_some(), "{at}: {stats:?}");
                let state = if size.is_some() { "on" } else { "off" };
                assert_eq!(h["expert_store"], json!(state), "{at}: {h}");
                let told = &h["expert_store_size"];
                let Some((experts, auto)) = size else {
                    assert!(told.is_null(), "{at}: {h}");
                    continue;
                };
                assert_eq!(told["experts"], json!(experts), "{at}: {h}");
                assert_eq!(told["automatic"], json!(auto), "{at}: {h}");
                assert!(told["mib"].as_u64().is_some_and(|m| m < 64), "{at}: {h}");
            }
        }
    }

    // covers S27-R011: the usual reason for a fallback (S27-R018), in figures that can be read
    #[test]
    fn matrices_that_do_not_fit_leave_the_cpu_serving_and_the_card_as_it_was() {
        let _alone = ALONE.blocking_lock();
        let file = fixture("nofit");
        let able = able(&file.0);
        if able.is_empty() {
            return;
        }
        let want = cpu_text(&file.0);
        let e = auto_engine(&DeviceRequest {
            vram_budget_mib: Some(1),
            ..asks(DeviceKind::Auto, &file.0)
        });
        // what the HIP runtime keeps of the opens above; these loads do not open it (tested with the CLI)
        let before = own();
        for load in 0..3 {
            let (text, log) = logged(|| reply(&e));
            assert_eq!(text, want);
            assert_eq!(serves(&e), "cpu");
            wait_for_own(before, &format!("load {load}"));
            let skipped = skips(&log);
            assert_eq!(skipped.len(), 2, "{log:?}");
            for name in &able {
                let line = skipped.iter().find(|l| l.contains(&format!("{name}: ")));
                let line = line.unwrap_or_else(|| panic!("{name}: {skipped:?}"));
                assert!(line.contains(" 1 MiB"), "no figure in MiB: {line}");
            }
            assert_eq!(warnings(&log).len(), 1, "{log:?}");
            assert!(e.unload());
        }
    }

    // covers S27-R011: HIP by its name is opened whatever the counters say, so this is a refusal after the open. The runtime then
    // keeps memory until the process ends, also with every device closed: 198 MiB after the first open and 286 from the fourth
    // on (RX 9070 XT, HIP 10.2). A refused load adds nothing to that
    #[cfg(feature = "hip")]
    #[test]
    fn a_hip_load_refused_after_the_open_leaves_only_the_runtimes_memory() {
        let _alone = ALONE.blocking_lock();
        if !strata_hip::Hip::is_built() {
            eprintln!("SKIP: the HIP backend is not built");
            return;
        }
        if strata_hip::Hip::open().is_err() {
            require::missing("hip", "no HIP device");
            return;
        }
        let file = fixture("refused");
        let req = DeviceRequest {
            vram_reserve_mib: 1 << 20,
            ..asks(DeviceKind::Hip, &file.0)
        };
        let e = CpuEngine::open_lazy(&file.0, "m", 256)
            .unwrap()
            .with_auto_offload(AutoOffload {
                backends: vec![for_request(&req).unwrap().unwrap()],
                skipped: Vec::new(),
            });
        let mut before = own();
        for load in 0..8 {
            e.load().unwrap();
            assert_eq!(serves(&e), "cpu");
            assert!(e.unload());
            if load == 3 {
                before = own();
                let kept = before[1] / MIB;
                assert!((1..400).contains(&kept), "{kept} MiB");
            }
        }
        wait_for_own(before, "four more loads");
    }

    /// Both backends serve `path` on this machine, and the HIP runtime has all it keeps of the card: it grows with the first four
    /// opens of a process.
    #[cfg(all(feature = "hip", feature = "vulkan"))]
    fn both_after_the_first_opens(path: &Path) -> bool {
        let able = able(path);
        if able != ["hip", "vulkan"] {
            eprintln!("SKIP: only {able:?}");
            return false;
        }
        for _ in 0..4 {
            strata_hip::Hip::open().unwrap();
        }
        true
    }

    // covers S27-R011: the check before the open counts what the HIP runtime takes of the card, once a process: here it has it already,
    // so a model that was unloaded comes back to a card with room for little more than its matrices
    #[cfg(all(feature = "hip", feature = "vulkan"))]
    #[test]
    fn hip_under_pressure_is_not_charged_twice_for_its_runtime() {
        let _alone = ALONE.blocking_lock();
        let file = fixture("twice");
        if !both_after_the_first_opens(&file.0) || sysfs_free().is_none() {
            return;
        }
        let said = load(&DeviceRequest {
            vram_reserve_mib: 1 << 20,
            ..asks(DeviceKind::Hip, &file.0)
        });
        let said = said.expect_err("no room");
        let need: u64 = said
            .split_once("the dense matrices need ")
            .and_then(|(_, s)| s.split_once(" MiB"))
            .map(|(n, _)| n.parse().unwrap())
            .unwrap_or_else(|| panic!("no size: {said}"));
        let mut said = Vec::new();
        for _ in 0..5 {
            let free = sysfs_free().unwrap() / MIB;
            let e = auto_engine(&DeviceRequest {
                vram_reserve_mib: free - need - 100,
                ..asks(DeviceKind::Auto, &file.0)
            });
            let (loaded, log) = logged(|| e.load());
            loaded.unwrap();
            if serves(&e) == "hip" {
                return;
            }
            // the desktop may have taken the difference meanwhile
            said.push(skips(&log)[0].clone());
        }
        panic!("never on HIP: {said:#?}");
    }

    // covers S27-R011: a load that fails late, with everything on the card, before the next backend's
    #[cfg(all(feature = "hip", feature = "vulkan"))]
    #[test]
    fn a_load_that_fails_late_makes_room_for_the_next_backend() {
        let _alone = ALONE.blocking_lock();
        let file = fixture("late");
        if !both_after_the_first_opens(&file.0) {
            return;
        }
        let before = own();
        let mut auto = for_auto(&asks(DeviceKind::Auto, &file.0)).unwrap();
        assert_eq!(names(&auto), ["hip", "vulkan"]);
        let real = auto.backends[0].factory.clone();
        let loads = Arc::new(AtomicU64::new(0));
        let loaded = loads.clone();
        auto.backends[0].factory = Arc::new(move |set| {
            drop(real(set)?);
            loaded.fetch_add(1, Ordering::Relaxed);
            Err("too late".into())
        });
        let e = CpuEngine::open_lazy(&file.0, "m", 256)
            .unwrap()
            .with_auto_offload(auto);
        assert_eq!(reply(&e), cpu_text(&file.0));
        assert_eq!(serves(&e), "vulkan");
        assert_eq!(e.offload_stats().unwrap().failed_calls, 0);
        assert_eq!(loads.load(Ordering::Relaxed), 1, "HIP did not load");
        wait_for_own([u64::MAX / 2, before[1]], "HIP after its failed load");
    }

    // covers S27-R011: Vulkan's fit check counts what a failed HIP attempt keeps of the card in the same process. The runtime's 198
    // to 286 MiB are as small as the desktop's own changes, so the attempt here keeps more
    #[cfg(all(feature = "hip", feature = "vulkan"))]
    #[test]
    fn vulkan_under_pressure_of_a_failed_hip_attempt_counts_what_it_keeps() {
        const KEPT_MIB: u64 = 1400;
        const BELOW_MIB: u64 = 1000;
        let _alone = ALONE.blocking_lock();
        let file = fixture("kept");
        if !both_after_the_first_opens(&file.0) {
            return;
        }
        let Some(before) = sysfs_free().filter(|&f| f >= 3 * GIB) else {
            eprintln!("SKIP: no amdgpu counters or less than 3 GiB free");
            return;
        };
        let mut auto = for_auto(&DeviceRequest {
            vram_reserve_mib: before / MIB - BELOW_MIB,
            ..asks(DeviceKind::Auto, &file.0)
        })
        .unwrap();
        assert_eq!(names(&auto), ["hip", "vulkan"]);
        let keeps = Arc::new(AtomicBool::new(false));
        let kept = Arc::new(Mutex::new(None));
        let (keep, slot) = (keeps.clone(), kept.clone());
        auto.backends[0].factory = Arc::new(move |_| {
            if keep.load(Ordering::Relaxed) {
                let hip = strata_hip::Hip::open().unwrap();
                let buffer = hip.alloc((KEPT_MIB * MIB) as usize).unwrap();
                *slot.lock().unwrap() = Some((buffer, hip));
            }
            Err("failed after the open".into())
        });
        let e = CpuEngine::open_lazy(&file.0, "m", 256)
            .unwrap()
            .with_auto_offload(auto);
        let want = cpu_text(&file.0);
        for (keep, device) in [(false, "vulkan"), (true, "cpu"), (false, "vulkan")] {
            keeps.store(keep, Ordering::Relaxed);
            let (text, log) = logged(|| reply(&e));
            assert_eq!(text, want);
            assert_eq!(serves(&e), device, "HIP keeps memory: {keep}: {log:?}");
            let skipped = skips(&log);
            assert!(skipped[0].contains("failed after the open"), "{skipped:?}");
            if keep {
                assert_eq!(skipped.len(), 2, "{log:?}");
                assert!(skipped[1].contains("vulkan: "), "{skipped:?}");
                assert!(skipped[1].contains("MiB are available"), "{skipped:?}");
            }
            assert!(e.unload());
            drop(kept.lock().unwrap().take());
            wait_for_free(|| sysfs_free().unwrap(), before - 300 * MIB);
        }
    }

    #[cfg(feature = "hip")]
    #[test]
    fn hold_hip_memory_for_another_process() {
        if !strata_hip::Hip::is_built() {
            eprintln!("SKIP: the HIP backend is not built");
            return;
        }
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

    // covers S27-R011: another program has the memory at the load; when it is gone, the next load is on the card again
    #[test]
    fn auto_under_pressure_serves_on_the_cpu_and_returns_to_the_card() {
        /// What the other process takes, and the reserve: this much less than what is free at first. The desktop moves by 100 to
        /// 250 MiB in seconds.
        const OTHER_MIB: u64 = 1400;
        const BELOW_MIB: u64 = 1000;
        let _alone = ALONE.blocking_lock();
        let file = fixture("pressure");
        let Some(&first) = able(&file.0).first() else {
            return;
        };
        let Some(before) = sysfs_free().filter(|&f| f >= 3 * GIB) else {
            eprintln!("SKIP: no amdgpu counters or less than 3 GiB free");
            return;
        };
        let free = || sysfs_free().unwrap();
        let want = cpu_text(&file.0);
        let e = auto_engine(&DeviceRequest {
            vram_reserve_mib: before / MIB - BELOW_MIB,
            expert_cache_mib: Some(64),
            ..asks(DeviceKind::Auto, &file.0)
        });
        let hold = if cfg!(feature = "vulkan") {
            "device::hold_vulkan_memory_for_another_process"
        } else {
            "device::hold_hip_memory_for_another_process"
        };
        for round in 0..2 {
            let other = Holder::start(hold, OTHER_MIB * MIB);
            assert_eq!(reply(&e), want);
            assert_eq!(serves(&e), "cpu", "round {round}");
            assert!(e.unload());
            drop(other);
            wait_for_free(free, before - 300 * MIB);
            assert_eq!(reply(&e), want);
            assert_eq!(serves(&e), first, "round {round}");
            assert_eq!(e.offload_stats().unwrap().failed_calls, 0);
            assert!(e.unload());
        }
    }
}
