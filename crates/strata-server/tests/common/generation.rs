//! Generation requests for the engine-level tests: greedy and default-sampler requests and the stats of one run.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64};

use strata_engine::sampler::SamplerParams;
use strata_server::engine::{Engine, GenRequest, Prefill};

/// A request with the explicit sampling parameters.
pub fn request(ids: Vec<u32>, max_new: usize, sampling: SamplerParams) -> GenRequest {
    GenRequest {
        ids,
        max_new,
        sampling,
        progress: Arc::new(AtomicU64::new(0)),
        prefill: Arc::new(Prefill::default()),
        pin: None,
        checkpoint: true,
    }
}

pub fn greedy(max_new: usize, ids: Vec<u32>) -> GenRequest {
    request(
        ids,
        max_new,
        SamplerParams {
            temperature: 0.0,
            ..SamplerParams::default()
        },
    )
}

pub fn request_default(ids: Vec<u32>, max_new: usize) -> GenRequest {
    request(ids, max_new, SamplerParams::default())
}

pub fn request_greedy(ids: Vec<u32>, max_new: usize) -> GenRequest {
    greedy(max_new, ids)
}

pub fn gen_stats(e: &dyn Engine, req: &GenRequest) -> (Vec<u32>, strata_server::engine::GenStats) {
    let cancel = AtomicBool::new(false);
    let mut out = Vec::new();
    let stats = e
        .generate(req, &cancel, &mut |t| out.push(t))
        .expect("generate");
    (out, stats)
}

pub const PROMPT: [u32; 6] = [5, 17, 3, 9, 41, 2];
