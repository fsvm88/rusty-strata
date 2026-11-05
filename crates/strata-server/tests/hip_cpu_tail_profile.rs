//! Where decode time goes at long context on a HIP layer split (hand-run; ignored): the real Qwen3-30B-A3B Q4_K_M file
//! with a prefix of the layers on the device and the rest, and the head, on the CPU (the split a small VRAM cap gives).
//!
//! Uses the engine's own phase accounting (S23-R018: `layers_device`, `layers_cpu`, `head`, `embed`, `sample`), not
//! new timers. For each context length `L` the prompt prefix is read (a request that prefills), then the same prompt is
//! decoded for `DECODE` tokens (the prefix cache serves the prompt, so the timed request is decode at context about `L`).
//! The per-token milliseconds of each phase are printed, with the wall-clock total.
//!
//! ```text
//! STRATA_REAL_QWEN3MOE=/data/rusty-strata-models/Qwen3-30B-A3B-Q4_K_M.gguf STRATA_REAL_CAP_MIB=6144 \
//!     cargo test --release -p strata-server --features hip --test hip_cpu_tail_profile -- --ignored --nocapture
//! ```
//! `STRATA_REAL_LENGTHS` (comma-separated, default `64,256,512,1024,2048`) sets the context lengths;
//! `STRATA_REAL_DECODE` the tokens decoded per length (default 24); `STRATA_REAL_PERF=<file>` runs `perf record -p` on this
//! process around the timed decode of the last length only (so the prompt reading is not in the profile).
#![cfg(feature = "hip")]
#![allow(missing_docs)]

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64};
use std::time::Instant;

use strata_engine::sampler::SamplerParams;
use strata_server::engine::{Engine, GenRequest, Phase};
use strata_server::hip::HipEngine;

const DEFAULT_DECODE: usize = 24;

const TEXT: &str = "The night train left the station just after nine, and by midnight the fields outside the window \
    had turned to dark water under a low moon. Anna counted the stops on the printed timetable, folded it twice, and tried \
    to sleep, though the carriage smelled of coffee and wet wool. In the morning the sea would be waiting at the end of \
    the line, grey and loud, and she intended to be the first off the platform. Photosynthesis converts light energy into \
    chemical energy; chlorophyll absorbs mostly blue and red light, which is why leaves look green. The light reactions \
    split water and release oxygen, and the Calvin cycle fixes carbon dioxide into sugars that the plant can store. ";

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

#[test]
#[ignore = "real 17 GB file + HIP device; hand-run, GPU tests one at a time"]
fn where_decode_time_goes_on_a_layer_split_at_long_context() {
    let Some(path) = std::env::var_os("STRATA_REAL_QWEN3MOE") else {
        eprintln!("SKIP: STRATA_REAL_QWEN3MOE is not set");
        return;
    };
    let cap_mib: u64 = std::env::var("STRATA_REAL_CAP_MIB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(6144);
    let lengths: Vec<usize> = std::env::var("STRATA_REAL_LENGTHS")
        .unwrap_or_else(|_| "64,256,512,1024,2048".into())
        .split(',')
        .filter_map(|v| v.trim().parse().ok())
        .collect();
    let decode: usize = std::env::var("STRATA_REAL_DECODE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(DEFAULT_DECODE);
    let perf_out = std::env::var("STRATA_REAL_PERF").ok();
    let longest = *lengths.iter().max().unwrap();
    let context = longest + decode + 16;
    let t = Instant::now();
    let engine = HipEngine::open_with_budget(
        &PathBuf::from(path),
        "cpu-tail",
        context,
        0,
        Some(cap_mib << 20),
    )
    .expect("open the real file");
    eprintln!(
        "load {:.1}s; cap {cap_mib} MiB; context {context}; process threads available {}",
        t.elapsed().as_secs_f64(),
        std::thread::available_parallelism().map_or(1, |n| n.get())
    );
    let tok = engine.tokenizer();
    let mut ids = Vec::new();
    while ids.len() < longest {
        ids.extend(tok.encode(TEXT, false).expect("encode"));
    }
    ids.truncate(longest);
    let cancel = AtomicBool::new(false);
    eprintln!(
        "L, layers_on_device, ms/token: device, cpu_layers, head, embed, sample, other, total (wall), tokens"
    );
    for (n, &l) in lengths.iter().enumerate() {
        let prompt = ids[..l].to_vec();
        let t = Instant::now();
        let _ = engine
            .generate(&request(prompt.clone(), 1), &cancel, &mut |_| {})
            .expect("prefill");
        let prefill_s = t.elapsed().as_secs_f64();
        let mut perf = None;
        if n + 1 == lengths.len() {
            if let Some(out) = &perf_out {
                perf = std::process::Command::new("perf")
                    .args(["record", "-F", "199", "-g", "-o", out, "-p"])
                    .arg(std::process::id().to_string())
                    .stderr(std::process::Stdio::null())
                    .spawn()
                    .ok();
                std::thread::sleep(std::time::Duration::from_secs(2));
            }
        }
        let t = Instant::now();
        let mut got = 0usize;
        let stats = engine
            .generate(&request(prompt, decode), &cancel, &mut |_| got += 1)
            .expect("decode");
        let wall = t.elapsed().as_secs_f64();
        if let Some(mut child) = perf {
            let _ = std::process::Command::new("kill")
                .args(["-INT", &child.id().to_string()])
                .status();
            let _ = child.wait();
        }
        let per = |p: Phase| stats.steps.phase(p).unwrap_or(0.0) * 1e3 / got as f64;
        let named = per(Phase::LayersDevice)
            + per(Phase::LayersCpu)
            + per(Phase::Head)
            + per(Phase::Embed)
            + per(Phase::Sample);
        eprintln!(
            "{l:5}  {:?}  device {:.1}  cpu {:.1}  head {:.1}  embed {:.1}  sample {:.1}  other {:.1}  total {:.1}  ({got} tokens; prefill of {l} took {prefill_s:.1}s, cached {})",
            stats.steps.layers_on_device,
            per(Phase::LayersDevice),
            per(Phase::LayersCpu),
            per(Phase::Head),
            per(Phase::Embed),
            per(Phase::Sample),
            wall * 1e3 / got as f64 - named,
            wall * 1e3 / got as f64,
            stats.cached_tokens
        );
    }
}
