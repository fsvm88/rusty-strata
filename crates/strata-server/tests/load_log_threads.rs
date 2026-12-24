//! S27-R024: the load line names the worker threads and the side pool beside them, so a thread sweep shows what it ran.
#![allow(missing_docs)]

mod common;
use common::arch::{tokenizer_meta, write_fixture};
use common::logs::Sink;
use strata_server::cpu::CpuEngine;

// covers S27-R024; one test, because the subscriber and the worker count are the process's
#[test]
fn the_load_line_names_the_workers_and_the_side_pool() {
    let sink = Sink::default();
    tracing_subscriber::fmt()
        .with_writer(sink.clone())
        .with_ansi(false)
        .init();
    strata_engine::threads::init_global_pool(4).unwrap();
    let meta = tokenizer_meta();
    let extra: Vec<(&str, strata_gguf::Value)> =
        meta.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    let path = write_fixture(
        "strata-loadlog",
        &strata_testkit::tiny_nemochonk_with(3, &extra),
    );
    let loaded = CpuEngine::load(&path, "m", 256);
    std::fs::remove_file(&path).unwrap();
    loaded.unwrap();
    let text = String::from_utf8(sink.0.lock().unwrap().clone()).unwrap();
    let line = text
        .lines()
        .find(|l| l.contains("model loaded"))
        .unwrap_or_else(|| panic!("no load line in {text}"));
    let has = |field: &str| line.split_whitespace().any(|w| w == field);
    assert!(has("threads=4") && has("side_threads=2"), "{line}");
}
