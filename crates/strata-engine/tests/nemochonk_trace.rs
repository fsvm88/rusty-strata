//! S27-R001/R002: the CPU `nemochonk` engine's router trace (ADR 0044 format) is complete and changes nothing.
#![allow(missing_docs)]
use strata_testkit as common;

use common::moe_engine::with_bytes;
use strata_engine::attention::KvFormat;
use strata_engine::nemochonk::NemoChonk;
use strata_engine::routetrace::{self, Rec};

const TOKENS: [u32; 8] = [5, 17, 3, 90, 41, 41, 8, 63];

fn run(m: &NemoChonk<'_>) -> Vec<Vec<f32>> {
    let mut st = m.new_state_with(KvFormat::F32);
    TOKENS
        .iter()
        .map(|&t| m.forward(&mut st, t).unwrap())
        .collect()
}

// covers S27-R001, S27-R002
#[test]
fn the_route_trace_records_every_moe_block_and_changes_no_logit() {
    let dir = std::env::temp_dir().join(format!("strata-nc-trace-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    with_bytes(&common::tiny_nemochonk_with(3, &[]), |set| {
        let plain = NemoChonk::load(set).unwrap();
        let want = run(&plain);

        let traced = NemoChonk::load(set).unwrap();
        traced.enable_route_trace(&dir, 1 << 30).unwrap();
        let got = run(&traced);
        traced.flush_route_trace();
        assert_eq!(got, want, "tracing changed a logit");

        let files: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        assert_eq!(files.len(), 1, "one trace file per model load");
        let t = routetrace::read(&files[0]).unwrap();
        assert_eq!(usize::from(t.n_layer), traced.hp.n_layer);
        assert_eq!(usize::from(t.used), traced.hp.n_expert_used);
        assert_eq!(usize::from(t.n_expert), traced.hp.n_expert);

        let moe_blocks: Vec<u8> = (0..traced.hp.n_layer)
            .filter(|&il| traced.is_moe(il))
            .map(|il| il as u8)
            .collect();
        assert!(!moe_blocks.is_empty());
        let mut tok = Vec::new();
        let mut layers: Vec<(u32, u8, Vec<u16>)> = Vec::new();
        for r in &t.recs {
            match r {
                Rec::Token { pos, token, .. } => tok.push((*pos, *token)),
                Rec::Layer {
                    layer, pos, ids, ..
                } => layers.push((*pos, *layer, ids.clone())),
            }
        }
        let want_tok: Vec<(u32, u32)> = TOKENS
            .iter()
            .enumerate()
            .map(|(i, &t)| (i as u32, t))
            .collect();
        assert_eq!(tok, want_tok);
        assert_eq!(layers.len(), TOKENS.len() * moe_blocks.len());
        for (i, chunk) in layers.chunks(moe_blocks.len()).enumerate() {
            for ((pos, layer, ids), &want_layer) in chunk.iter().zip(&moe_blocks) {
                assert_eq!((*pos as usize, *layer), (i, want_layer));
                assert_eq!(ids.len(), traced.hp.n_expert_used);
                let mut d = ids.clone();
                d.sort_unstable();
                d.dedup();
                assert_eq!(d.len(), ids.len(), "duplicate expert in one choice");
                assert!(ids.iter().all(|&e| usize::from(e) < traced.hp.n_expert));
            }
        }
    });
    let _ = std::fs::remove_dir_all(&dir);
}
