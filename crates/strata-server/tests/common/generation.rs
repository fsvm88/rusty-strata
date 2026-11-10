//! Generation requests for the engine-level tests: greedy and default-sampler requests and the stats of one run.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64};

use strata_engine::sampler::SamplerParams;
use strata_server::engine::{Engine, GenRequest, Prefill};

pub fn greedy(max_new: usize, ids: Vec<u32>) -> GenRequest {
    GenRequest {
        ids,
        max_new,
        sampling: SamplerParams {
            temperature: 0.0,
            ..SamplerParams::default()
        },
        progress: Arc::new(AtomicU64::new(0)),
        prefill: Arc::new(Prefill::default()),
        pin: None,
        checkpoint: true,
    }
}

pub fn request_default(ids: Vec<u32>, max_new: usize) -> GenRequest {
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

pub fn request_greedy(ids: Vec<u32>, max_new: usize) -> GenRequest {
    GenRequest {
        ids,
        max_new,
        sampling: SamplerParams {
            temperature: 0.0,
            ..SamplerParams::default()
        },
        progress: Arc::new(AtomicU64::new(0)),
        prefill: Arc::new(Prefill::default()),
        pin: None,
        checkpoint: true,
    }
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
