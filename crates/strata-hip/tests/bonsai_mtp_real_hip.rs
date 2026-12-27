//! Draft acceptance of the MTP head of a real Bonsai file on HIP, the way the server uses it: propose, verify in one window, rewind to
//! the rows kept. Hand-run (`STRATA_REAL_BONSAI=<gguf>`). The prompts are cut from the repo's own markdown, short and long, and the first
//! rounds after the prompt are counted apart: rows the head never saw show there, and a long reply hides them.
//! `STRATA_MTP_DOCS` (12) prompts of each length, `STRATA_MTP_ROUNDS` (30) rounds each.
#![allow(missing_docs)]

mod common;
use common::argmax;
use strata_engine::attention::KvFormat;
use strata_gguf::GgufSet;
use strata_hip::Hip;
use strata_hip::model35::HipQwen35;

const DRAFTS: usize = 3;
const FIRST: usize = 4;

fn env(key: &str, default: usize) -> usize {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

#[test]
#[ignore = "real Bonsai file with an MTP head + HIP device; hand-run"]
fn the_mtp_acceptance_on_real_text() {
    let Some(path) = std::env::var_os("STRATA_REAL_BONSAI") else {
        eprintln!("SKIP: STRATA_REAL_BONSAI is not set");
        return;
    };
    let set = GgufSet::open(std::path::Path::new(&path)).expect("open");
    let hip = Hip::open().expect("hip");
    hip.set_fast_matvec(true);
    let (kf, vf) = strata_hip::format_codes(KvFormat::F16);
    hip.set_kv_format(kf, vf);
    let layers = strata_engine::model::Qwen35Moe::load(&set)
        .expect("cpu")
        .hp
        .n_layer;
    let mut model = HipQwen35::load_split(hip, &set, 1024, layers).expect("load");
    model.arm_mtp(&set, DRAFTS).expect("arm");
    let tok = strata_tok::Tokenizer::from_gguf(&set).expect("tokenizer");
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../ai-docs");
    let mut files: Vec<_> = std::fs::read_dir(root)
        .expect("ai-docs")
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "md"))
        .collect();
    files.sort();
    let (docs, rounds) = (env("STRATA_MTP_DOCS", 12), env("STRATA_MTP_ROUNDS", 30));
    for plen in [40, 160, 600] {
        // (accepted, proposed) of the first rounds and of all
        let (mut first, mut all) = ([0usize; 2], [0usize; 2]);
        for d in 0..docs {
            let text = std::fs::read_to_string(&files[d % files.len()]).expect("read");
            let start = (d / files.len()) * 3000 + 1000;
            let slice: String = text.chars().skip(start).take(6000).collect();
            let mut ids = tok.encode(&slice, false).expect("encode");
            ids.truncate(plen);
            if ids.len() < plen {
                continue;
            }
            model.reset().expect("reset");
            // as the server does: the last token of the prompt is a step of its own, with logits
            let (last, head) = ids.split_last().expect("a prompt");
            model.prefill(head).expect("prefill");
            let mut next = argmax(&model.forward(*last).expect("forward")) as u32;
            for round in 0..rounds {
                let drafts = model.mtp_propose(next, DRAFTS).expect("propose");
                let mut window = vec![next];
                window.extend(&drafts);
                let (rows, _) = model.window_rows(&window).expect("window");
                let vocab = rows.len() / window.len();
                let want: Vec<u32> = rows.chunks(vocab).map(|r| argmax(r) as u32).collect();
                let ok = drafts.iter().zip(&want).take_while(|(a, b)| a == b).count();
                if ok + 1 < window.len() {
                    model.rewind_window(ok + 1).expect("rewind");
                }
                next = want[ok];
                for (n, count) in [(FIRST, &mut first), (rounds, &mut all)] {
                    if round < n {
                        count[0] += ok;
                        count[1] += drafts.len();
                    }
                }
            }
        }
        eprintln!(
            "prompt {plen:4}: first {FIRST} rounds {} of {} accepted, all {rounds} rounds {} of {}",
            first[0], first[1], all[0], all[1]
        );
    }
}
