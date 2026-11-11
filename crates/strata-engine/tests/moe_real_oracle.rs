//! Real `gpt-oss` and `deepseek2` files against llama.cpp (spec S17e-R010, S17f-R010; ADR 0024 step "real file").
//!
//! Same method as `qwen2moe_real_oracle.rs`: the oracle harness (`tools/oracle/README.md` section 9) prints llama.cpp's
//! logits for five prompt tokens (CPU, one thread, F32 K/V, flash attention off, one batch); the engine's logits are
//! compared relatively against the model's own float-order sensitivity, measured by nudging every layer input.
//!
//! ```text
//! "$SCRATCH/oracle/oracle_qwen3moe" MODEL.gguf 760 6511 314 9338 369 > gptoss.logits
//! STRATA_REAL_GPTOSS=MODEL.gguf STRATA_LLAMA_LOGITS=gptoss.logits \
//!     cargo test --release -p strata-engine --test moe_real_oracle gptoss -- --ignored --nocapture
//! ```
//! (`STRATA_REAL_DEEPSEEK2` for the deepseek2 test, `STRATA_REAL_QWEN35MOE` for the qwen35moe test, `STRATA_REAL_BAILINGMOE3` for the bailingmoe3 test.)
#![allow(missing_docs)]

use std::path::PathBuf;

use strata_engine::attention::KvFormat;
use strata_engine::bailingmoe3::BailingMoe3;
use strata_engine::deepseek2::Deepseek2;
use strata_engine::deepseek4::Deepseek4;
use strata_engine::deepseek41::Deepseek41;
use strata_engine::gemma4::Gemma4;
use strata_engine::gptoss::GptOss;
use strata_engine::granitehybrid::GraniteHybrid;
use strata_engine::lfm2::Lfm2Moe;
use strata_engine::model::{Qwen35Moe, SeqState};
use strata_engine::nemotron_h::NemotronH;
use strata_gguf::GgufSet;

const PROMPT: [u32; 5] = [760, 6511, 314, 9338, 369];
const NOISE_FACTOR: f64 = 2.0;
const NOISE_EPS: [f64; 3] = [1e-7, 1e-6, 1e-5];

struct XorShift(u64);

impl XorShift {
    fn next_f64(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    }
}

/// What the comparison needs of a model.
trait Real {
    fn state(&self) -> SeqState;
    fn batch_all(&self, st: &mut SeqState, toks: &[u32]) -> Vec<f32>;
    /// The logits after the last of `toks` only (the default computes every row; a model overrides it to skip the head).
    fn batch_last(&self, st: &mut SeqState, toks: &[u32]) -> Vec<f32> {
        let rows = self.batch_all(st, toks);
        let n = rows.len() / toks.len();
        rows[(toks.len() - 1) * n..].to_vec()
    }
    /// The logits of `tok` with `nudge` applied to the hidden state before every layer.
    fn nudged(&self, st: &mut SeqState, tok: u32, nudge: &mut dyn FnMut(&mut [f32])) -> Vec<f32>;
}

macro_rules! real {
    ($ty:ty, $kv:expr) => {
        impl Real for $ty {
            fn state(&self) -> SeqState {
                self.new_state_with($kv)
            }
            fn batch_all(&self, st: &mut SeqState, toks: &[u32]) -> Vec<f32> {
                self.forward_batch_all(st, toks).expect("prompt")
            }
            fn nudged(
                &self,
                st: &mut SeqState,
                tok: u32,
                nudge: &mut dyn FnMut(&mut [f32]),
            ) -> Vec<f32> {
                let pos = st.pos;
                let mut h = <$ty>::embed(self, tok).expect("embed");
                for il in 0..self.hp.n_layer {
                    nudge(&mut h);
                    h = self.forward_layers(st, h, il..il + 1, pos).expect("layer");
                }
                <$ty>::head(self, &h).expect("head")
            }
        }
    };
}
real!(GptOss<'_>, KvFormat::F32);
real!(Deepseek2<'_>, KvFormat::F32);

impl Real for Qwen35Moe<'_> {
    fn state(&self) -> SeqState {
        self.new_state_with(KvFormat::F32)
    }
    fn batch_all(&self, st: &mut SeqState, toks: &[u32]) -> Vec<f32> {
        self.forward_batch_all(st, toks).expect("prompt")
    }
    fn nudged(&self, st: &mut SeqState, tok: u32, nudge: &mut dyn FnMut(&mut [f32])) -> Vec<f32> {
        let mut h = self.embed(tok, None).expect("embed");
        for il in 0..self.hp.n_layer {
            nudge(&mut h);
            self.forward_layers(st, &mut h, il..il + 1, None)
                .expect("layer");
        }
        let logits = self.head(&h, None).expect("head");
        self.advance(st);
        logits
    }
}

impl Real for BailingMoe3<'_> {
    fn state(&self) -> SeqState {
        self.new_state_with(KvFormat::F32)
    }
    fn batch_all(&self, st: &mut SeqState, toks: &[u32]) -> Vec<f32> {
        self.forward_batch_all(st, toks).expect("prompt")
    }
    fn nudged(&self, st: &mut SeqState, tok: u32, nudge: &mut dyn FnMut(&mut [f32])) -> Vec<f32> {
        let pos = st.pos;
        let mut h = self.embed(tok).expect("embed");
        for il in 0..self.hp.n_layer {
            nudge(&mut h);
            h = self.forward_layers(st, h, il..il + 1, pos).expect("layer");
        }
        st.pos += 1;
        self.head(&h).expect("head")
    }
}

impl Real for GraniteHybrid<'_> {
    fn state(&self) -> SeqState {
        self.new_state_with(KvFormat::F32)
    }
    fn batch_all(&self, st: &mut SeqState, toks: &[u32]) -> Vec<f32> {
        self.forward_batch_all(st, toks).expect("prompt")
    }
    fn nudged(&self, st: &mut SeqState, tok: u32, nudge: &mut dyn FnMut(&mut [f32])) -> Vec<f32> {
        let pos = st.pos;
        let mut h = self.embed(tok).expect("embed");
        for il in 0..self.hp.n_layer {
            nudge(&mut h);
            h = self.forward_layers(st, h, il..il + 1, pos).expect("layer");
        }
        st.pos += 1;
        self.head(&h).expect("head")
    }
}

impl Real for NemotronH<'_> {
    fn state(&self) -> SeqState {
        self.new_state_with(KvFormat::F32)
    }
    fn batch_all(&self, st: &mut SeqState, toks: &[u32]) -> Vec<f32> {
        self.forward_batch_all(st, toks).expect("prompt")
    }
    fn nudged(&self, st: &mut SeqState, tok: u32, nudge: &mut dyn FnMut(&mut [f32])) -> Vec<f32> {
        let pos = st.pos;
        let mut h = self.embed(tok).expect("embed");
        for il in 0..self.hp.n_layer {
            nudge(&mut h);
            h = self.forward_layers(st, h, il..il + 1, pos).expect("layer");
        }
        st.pos += 1;
        self.head(&h).expect("head")
    }
}

impl Real for Lfm2Moe<'_> {
    fn state(&self) -> SeqState {
        self.new_state_with(KvFormat::F32)
    }
    fn batch_all(&self, st: &mut SeqState, toks: &[u32]) -> Vec<f32> {
        self.forward_batch_all(st, toks).expect("prompt")
    }
    fn nudged(&self, st: &mut SeqState, tok: u32, nudge: &mut dyn FnMut(&mut [f32])) -> Vec<f32> {
        let pos = st.pos;
        let mut h = self.embed(tok).expect("embed");
        for il in 0..self.hp.n_layer {
            nudge(&mut h);
            h = self.forward_layers(st, h, il..il + 1, pos).expect("layer");
        }
        st.pos += 1;
        self.head(&h).expect("head")
    }
}

impl Real for Gemma4<'_> {
    fn state(&self) -> SeqState {
        self.new_state_with(KvFormat::F32)
    }
    fn batch_all(&self, st: &mut SeqState, toks: &[u32]) -> Vec<f32> {
        self.forward_batch_all(st, toks).expect("prompt")
    }
    fn nudged(&self, st: &mut SeqState, tok: u32, nudge: &mut dyn FnMut(&mut [f32])) -> Vec<f32> {
        let pos = st.pos;
        let mut h = self.embed(tok).expect("embed");
        for il in 0..self.hp.n_layer {
            nudge(&mut h);
            h = self.forward_layers(st, h, il..il + 1, pos).expect("layer");
        }
        st.pos += 1;
        self.head(&h).expect("head")
    }
}

impl Real for Deepseek4<'_> {
    fn state(&self) -> SeqState {
        self.new_state_with(KvFormat::F32)
    }
    fn batch_all(&self, st: &mut SeqState, toks: &[u32]) -> Vec<f32> {
        self.forward_batch_all(st, toks).expect("prompt")
    }
    fn nudged(&self, st: &mut SeqState, tok: u32, nudge: &mut dyn FnMut(&mut [f32])) -> Vec<f32> {
        self.forward_nudged(st, tok, nudge).expect("token")
    }
}

impl Real for Deepseek41<'_> {
    fn state(&self) -> SeqState {
        self.new_state_with(KvFormat::F32)
    }
    fn batch_all(&self, st: &mut SeqState, toks: &[u32]) -> Vec<f32> {
        self.forward_batch_all(st, toks).expect("prompt")
    }
    fn batch_last(&self, st: &mut SeqState, toks: &[u32]) -> Vec<f32> {
        self.forward_batch(st, toks).expect("prompt")
    }
    fn nudged(&self, st: &mut SeqState, tok: u32, nudge: &mut dyn FnMut(&mut [f32])) -> Vec<f32> {
        self.forward_nudged(st, tok, nudge).expect("token")
    }
}

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap()
}

/// The prompt and the positions whose logits the oracle printed: the five default tokens at every position, or
/// `STRATA_LLAMA_TOKENS` / `STRATA_LLAMA_POSITIONS` (whitespace-separated integers; `oracle_rows` output) for a long prompt.
fn prompt_and_positions() -> (Vec<u32>, Vec<usize>, &'static [f64]) {
    let ints = |var: &str| -> Option<Vec<usize>> {
        let path = std::env::var_os(var)?;
        let text = std::fs::read_to_string(path).expect("token or position file");
        Some(
            text.split_whitespace()
                .map(|t| t.parse().unwrap())
                .collect(),
        )
    };
    match (ints("STRATA_LLAMA_TOKENS"), ints("STRATA_LLAMA_POSITIONS")) {
        (Some(t), Some(p)) => (
            t.iter().map(|&v| v as u32).collect(),
            p,
            // a long prompt costs a full pass per nudge size: one size only
            &NOISE_EPS[1..2],
        ),
        _ => (PROMPT.to_vec(), (0..PROMPT.len()).collect(), &NOISE_EPS),
    }
}

fn compare(label: &str, m: &dyn Real, logits_path: &PathBuf) {
    let (prompt, positions, eps_list) = prompt_and_positions();
    let text = std::fs::read_to_string(logits_path).expect("the oracle's logits file");
    let want: Vec<Vec<f32>> = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            l.split_whitespace()
                .map(|x| x.parse().expect("logit"))
                .collect()
        })
        .collect();
    assert_eq!(want.len(), positions.len());
    let n_vocab = want[0].len();
    // STRATA_NOISE_FLOOR=<f64> (long prompts): skip the nudge passes and the all-rows head. The prompt is fed in pieces ending at
    // each listed position (ascending) and only those positions' logits are computed; the floor is the given value.
    let fixed_floor: Option<f64> = std::env::var("STRATA_NOISE_FLOOR")
        .ok()
        .map(|v| v.parse().expect("STRATA_NOISE_FLOOR is a number"));
    let mut sparse: Vec<Vec<f32>> = Vec::new();
    let mut rows: Vec<f32> = Vec::new();
    let mut floor = 0f64;
    if let Some(f) = fixed_floor {
        assert!(
            positions.windows(2).all(|w| w[0] < w[1]),
            "ascending positions"
        );
        let mut st = m.state();
        let mut at = 0;
        for &i in &positions {
            sparse.push(m.batch_last(&mut st, &prompt[at..=i]));
            at = i + 1;
            eprintln!("{label}: engine logits at position {i} done");
        }
        floor = f;
    } else {
        let mut st = m.state();
        rows = m.batch_all(&mut st, &prompt);
        assert_eq!(rows.len(), prompt.len() * n_vocab);
        for &eps in eps_list {
            let mut rng = XorShift(0x5eed_1234_abcd_ef01);
            let mut st = m.state();
            let mut noise = Vec::new();
            for &tok in &prompt {
                noise.extend(m.nudged(&mut st, tok, &mut |h| {
                    for v in h.iter_mut() {
                        *v *= (1.0 + eps * rng.next_f64()) as f32;
                    }
                }));
            }
            let mut at_eps = 0f64;
            for &i in &positions {
                let clean = &rows[i * n_vocab..(i + 1) * n_vocab];
                let scale = f64::from(clean.iter().fold(0f32, |a, &b| a.max(b.abs())));
                for (&c, &n) in clean.iter().zip(&noise[i * n_vocab..(i + 1) * n_vocab]) {
                    at_eps = at_eps.max(f64::from((c - n).abs()) / scale.max(1e-30));
                }
            }
            println!("{label}: a {eps:.0e} nudge moves the logits by up to {at_eps:.3e}");
            floor = floor.max(at_eps);
        }
    }
    println!("{label}: noise floor {floor:.3e}");
    let (mut worst, mut mism) = (0f64, 0);
    for (k, w) in want.iter().enumerate() {
        let i = positions[k];
        let got: &[f32] = if fixed_floor.is_some() {
            &sparse[k]
        } else {
            &rows[i * n_vocab..(i + 1) * n_vocab]
        };
        let scale = f64::from(w.iter().fold(0f32, |a, &b| a.max(b.abs())));
        for (j, &g) in got.iter().enumerate() {
            let e = f64::from((g - w[j]).abs()) / scale.max(1e-30);
            worst = worst.max(e);
            if e > NOISE_FACTOR * floor {
                println!(
                    "{label}: position {i} logit {j}: engine {g:.6e} llama.cpp {:.6e} relative {e:.3e}",
                    w[j]
                );
                panic!("beyond {NOISE_FACTOR}x the noise floor");
            }
        }
        // a top-1 difference only counts when llama.cpp's own gap between the two picks exceeds the noise bound: inside it the
        // two are a near tie the model's float-order sensitivity can flip (the nudge test moves the logits by that much)
        if argmax(got) != argmax(w)
            && f64::from(w[argmax(w)] - w[argmax(got)]) > NOISE_FACTOR * floor * scale
        {
            mism += 1;
        } else if argmax(got) != argmax(w) {
            println!(
                "{label}: position {i}: top-1 differs inside the noise bound (a near tie in llama.cpp's logits)"
            );
        }
        println!(
            "{label}: position {i}: top-1 engine {} llama.cpp {}",
            argmax(got),
            argmax(w)
        );
    }
    println!(
        "{label}: worst relative error {worst:.3e}, {:.2}x the noise floor {floor:.3e}, top-1 mismatches {mism}",
        worst / floor
    );
    assert_eq!(mism, 0);
}

fn paths(var: &str) -> Option<(PathBuf, PathBuf)> {
    let (Some(m), Some(l)) = (
        std::env::var_os(var),
        std::env::var_os("STRATA_LLAMA_LOGITS"),
    ) else {
        eprintln!("SKIP: {var} / STRATA_LLAMA_LOGITS not set");
        return None;
    };
    Some((m.into(), l.into()))
}

// covers S17e-R010
#[test]
#[ignore = "real file + llama.cpp oracle: set STRATA_REAL_GPTOSS and STRATA_LLAMA_LOGITS; run by hand, release"]
fn real_gptoss_logits_match_llama_cpp() {
    let Some((model, logits)) = paths("STRATA_REAL_GPTOSS") else {
        return;
    };
    let set = GgufSet::open(&model).unwrap();
    set.check_complete().unwrap();
    compare("gpt-oss", &GptOss::load(&set).unwrap(), &logits);
}

// covers S17f-R010
#[test]
#[ignore = "real file + llama.cpp oracle: set STRATA_REAL_DEEPSEEK2 and STRATA_LLAMA_LOGITS; run by hand, release"]
fn real_deepseek2_logits_match_llama_cpp() {
    let Some((model, logits)) = paths("STRATA_REAL_DEEPSEEK2") else {
        return;
    };
    let set = GgufSet::open(&model).unwrap();
    set.check_complete().unwrap();
    compare("deepseek2", &Deepseek2::load(&set).unwrap(), &logits);
}

// covers S17-R004
#[test]
#[ignore = "real file + llama.cpp oracle: set STRATA_REAL_QWEN35MOE and STRATA_LLAMA_LOGITS; run by hand, release"]
fn real_qwen35moe_logits_match_llama_cpp() {
    let Some((model, logits)) = paths("STRATA_REAL_QWEN35MOE") else {
        return;
    };
    let set = GgufSet::open(&model).unwrap();
    set.check_complete().unwrap();
    compare("qwen35moe", &Qwen35Moe::load(&set).unwrap(), &logits);
}

// covers S17-R010
#[test]
#[ignore = "real file + llama.cpp oracle: set STRATA_REAL_BAILINGMOE3 and STRATA_LLAMA_LOGITS; run by hand, release"]
fn real_bailingmoe3_logits_match_llama_cpp() {
    let Some((model, logits)) = paths("STRATA_REAL_BAILINGMOE3") else {
        return;
    };
    let set = GgufSet::open(&model).unwrap();
    set.check_complete().unwrap();
    compare("bailingmoe3", &BailingMoe3::load(&set).unwrap(), &logits);
}

// covers S17-R011
#[test]
#[ignore = "real file + llama.cpp oracle: set STRATA_REAL_GRANITEHYBRID and STRATA_LLAMA_LOGITS; run by hand, release"]
fn real_granitehybrid_logits_match_llama_cpp() {
    let Some((model, logits)) = paths("STRATA_REAL_GRANITEHYBRID") else {
        return;
    };
    let set = GgufSet::open(&model).unwrap();
    set.check_complete().unwrap();
    compare(
        "granitehybrid",
        &GraniteHybrid::load(&set).unwrap(),
        &logits,
    );
}

// covers S17-R011
#[test]
#[ignore = "real file + llama.cpp oracle: set STRATA_REAL_NEMOTRONH and STRATA_LLAMA_LOGITS; run by hand, release"]
fn real_nemotron_h_logits_match_llama_cpp() {
    let Some((model, logits)) = paths("STRATA_REAL_NEMOTRONH") else {
        return;
    };
    let set = GgufSet::open(&model).unwrap();
    set.check_complete().unwrap();
    compare("nemotron_h_moe", &NemotronH::load(&set).unwrap(), &logits);
}

// covers S17-R012
#[test]
#[ignore = "real file + llama.cpp oracle: set STRATA_REAL_LFM2MOE and STRATA_LLAMA_LOGITS; run by hand, release"]
fn real_lfm2moe_logits_match_llama_cpp() {
    let Some((model, logits)) = paths("STRATA_REAL_LFM2MOE") else {
        return;
    };
    let set = GgufSet::open(&model).unwrap();
    set.check_complete().unwrap();
    compare("lfm2moe", &Lfm2Moe::load(&set).unwrap(), &logits);
}

// covers S17-R013
#[test]
#[ignore = "real file + llama.cpp oracle: set STRATA_REAL_GEMMA4 and STRATA_LLAMA_LOGITS; run by hand, release"]
fn real_gemma4_logits_match_llama_cpp() {
    let Some((model, logits)) = paths("STRATA_REAL_GEMMA4") else {
        return;
    };
    let set = GgufSet::open(&model).unwrap();
    set.check_complete().unwrap();
    compare("gemma4", &Gemma4::load(&set).unwrap(), &logits);
}

// covers S17h-R010
#[test]
#[ignore = "real file + llama.cpp oracle: set STRATA_REAL_DEEPSEEK4 and STRATA_LLAMA_LOGITS; run by hand, release"]
fn real_deepseek4_logits_match_llama_cpp() {
    let Some((model, logits)) = paths("STRATA_REAL_DEEPSEEK4") else {
        return;
    };
    let set = GgufSet::open(&model).unwrap();
    set.check_complete().unwrap();
    compare("deepseek4", &Deepseek4::load(&set).unwrap(), &logits);
}

// covers S17i-R010
#[test]
#[ignore = "real file + llama.cpp oracle: set STRATA_REAL_DEEPSEEK41 and STRATA_LLAMA_LOGITS; run by hand, release"]
fn real_deepseek41_logits_match_llama_cpp() {
    let Some((model, logits)) = paths("STRATA_REAL_DEEPSEEK41") else {
        return;
    };
    let set = GgufSet::open(&model).unwrap();
    set.check_complete().unwrap();
    compare("deepseek41", &Deepseek41::load(&set).unwrap(), &logits);
}

/// Writes the engine's per-layer trace of a real V4.1 file in the format of `tools/oracle/oracle_trace41.c`
/// (`name-layer token v0 v1 ...`), for `tools/oracle/compare_trace41.py`.
#[test]
#[ignore = "real file: set STRATA_REAL_DEEPSEEK41 and STRATA_ENGINE_TRACE; run by hand, release"]
fn dump_deepseek41_trace() {
    use std::io::Write;
    let (Some(model), Some(out)) = (
        std::env::var_os("STRATA_REAL_DEEPSEEK41"),
        std::env::var_os("STRATA_ENGINE_TRACE"),
    ) else {
        eprintln!("SKIP: STRATA_REAL_DEEPSEEK41 / STRATA_ENGINE_TRACE not set");
        return;
    };
    let set = GgufSet::open(&PathBuf::from(model)).unwrap();
    let m = Deepseek41::load(&set).unwrap();
    let mut st = m.new_state_with(KvFormat::F32);
    let mut w = std::io::BufWriter::new(std::fs::File::create(out).unwrap());
    for (tok_i, &tok) in PROMPT.iter().enumerate() {
        m.forward_trace(&mut st, tok, &mut |name, il, v| {
            let label = if il == usize::MAX {
                name.to_owned()
            } else {
                format!("{name}-{il}")
            };
            write!(w, "{label} {tok_i}").unwrap();
            for x in v {
                write!(w, " {x:.9e}").unwrap();
            }
            writeln!(w).unwrap();
        })
        .unwrap();
    }
}

/// Feeds llama.cpp's own `ffn_norm-0` (position 0) into the engine's layer-0 FFN and compares the routed and shared outputs
/// with llama.cpp's `ffn_moe_out-0` and `ffn_shexp-0`: errors left are the FFN's own, not the layers before it.
#[test]
#[ignore = "real file + llama.cpp trace: set STRATA_REAL_DEEPSEEK41 and STRATA_LLAMA_TRACE; run by hand, release"]
fn isolate_deepseek41_layer0_ffn() {
    let (Some(model), Some(trace)) = (
        std::env::var_os("STRATA_REAL_DEEPSEEK41"),
        std::env::var_os("STRATA_LLAMA_TRACE"),
    ) else {
        eprintln!("SKIP: STRATA_REAL_DEEPSEEK41 / STRATA_LLAMA_TRACE not set");
        return;
    };
    let want = |name: &str| -> Vec<f32> {
        let text = std::fs::read_to_string(&trace).unwrap();
        let prefix = format!("{name} 0 ");
        let line = text.lines().find(|l| l.starts_with(&prefix)).unwrap();
        line[prefix.len()..]
            .split_whitespace()
            .map(|v| v.parse().unwrap())
            .collect()
    };
    let rel = |a: &[f32], b: &[f32]| {
        let scale = b.iter().fold(0f32, |m, v| m.max(v.abs()));
        a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / scale
    };
    let set = GgufSet::open(&PathBuf::from(model)).unwrap();
    let m = Deepseek41::load(&set).unwrap();
    let x = want("ffn_norm-0");
    let (moe, shexp, sel, weights) = m.ffn_isolated(0, &x);
    println!(
        "layer 0, llama.cpp's own ffn_norm: routed output relative difference {:.3e}, shared expert {:.3e}",
        rel(&moe, &want("ffn_moe_out-0")),
        rel(&shexp, &want("ffn_shexp-0"))
    );
    let mut ours: Vec<f32> = weights.clone();
    ours.sort_by(f32::total_cmp);
    let mut theirs = want("ffn_moe_weights-0");
    theirs.sort_by(f32::total_cmp);
    println!(
        "selected experts {sel:?}; sorted routing weights relative difference {:.3e}",
        rel(&ours, &theirs)
    );
}

/// As `isolate_deepseek41_layer0_ffn`, for layer 0's attention at position 0 (`attn_norm-0` in, `attn_out-0` out).
#[test]
#[ignore = "real file + llama.cpp trace: set STRATA_REAL_DEEPSEEK41 and STRATA_LLAMA_TRACE; run by hand, release"]
fn isolate_deepseek41_layer0_attention() {
    let (Some(model), Some(trace)) = (
        std::env::var_os("STRATA_REAL_DEEPSEEK41"),
        std::env::var_os("STRATA_LLAMA_TRACE"),
    ) else {
        eprintln!("SKIP: STRATA_REAL_DEEPSEEK41 / STRATA_LLAMA_TRACE not set");
        return;
    };
    let want = |name: &str| -> Vec<f32> {
        let text = std::fs::read_to_string(&trace).unwrap();
        let prefix = format!("{name} 0 ");
        let line = text.lines().find(|l| l.starts_with(&prefix)).unwrap();
        line[prefix.len()..]
            .split_whitespace()
            .map(|v| v.parse().unwrap())
            .collect()
    };
    let set = GgufSet::open(&PathBuf::from(model)).unwrap();
    let m = Deepseek41::load(&set).unwrap();
    let mut parts: Vec<(String, Vec<f32>)> = Vec::new();
    let got = m.attention_isolated(0, &want("attn_norm-0"), &mut |n, _, v| {
        parts.push((n.to_owned(), v.to_vec()));
    });
    for (n, v) in &parts {
        if n == "attn_wo_a" {
            // llama.cpp's node is [lora, tokens, groups]; its trace lines run over the groups, each line holding the tokens' rows
            let text = std::fs::read_to_string(&trace).unwrap();
            let (ol, og) = (m.hp.o_lora, m.hp.o_groups);
            let mut worst = 0f32;
            let mut scale = 0f32;
            for g in 0..og {
                let prefix = format!("attn_wo_a-0 {g} ");
                let line = text.lines().find(|l| l.starts_with(&prefix)).unwrap();
                let w: Vec<f32> = line[prefix.len()..]
                    .split_whitespace()
                    .take(ol)
                    .map(|x| x.parse().unwrap())
                    .collect();
                for (x, y) in v[g * ol..(g + 1) * ol].iter().zip(&w) {
                    worst = worst.max((x - y).abs());
                    scale = scale.max(y.abs());
                }
            }
            println!("layer 0, {n}: relative difference {:.3e}", worst / scale);
            continue;
        }
        let w = want(&format!("{n}-0"));
        let scale = w.iter().fold(0f32, |a, v| a.max(v.abs()));
        let diff = v
            .iter()
            .zip(&w)
            .fold(0f32, |a, (x, y)| a.max((x - y).abs()))
            / scale;
        println!("layer 0, {n}: relative difference {diff:.3e}");
    }
    let w = want("attn_out-0");
    let scale = w.iter().fold(0f32, |a, v| a.max(v.abs()));
    let diff = got
        .iter()
        .zip(&w)
        .fold(0f32, |a, (x, y)| a.max((x - y).abs()))
        / scale;
    println!(
        "layer 0 attention at position 0 from llama.cpp's own attn_norm: relative difference {diff:.3e}"
    );
}

/// Teacher forcing on the real V4.1 file: every layer of every token is fed llama.cpp's own input (the previous layer's
/// `l_out`, the previous FFN's pre-mix from llama.cpp's `hc_attn_post`) and its output is compared with llama.cpp's `l_out`.
/// Errors do not accumulate across layers, so the first layer that is wrong shows; set `STRATA_LLAMA_TRACE` to the file of
/// `tools/oracle/oracle_trace41.c`.
#[test]
#[ignore = "real file + llama.cpp trace: set STRATA_REAL_DEEPSEEK41 and STRATA_LLAMA_TRACE; run by hand, release"]
fn teacher_forced_deepseek41_layers() {
    use std::collections::HashMap;
    let (Some(model), Some(trace)) = (
        std::env::var_os("STRATA_REAL_DEEPSEEK41"),
        std::env::var_os("STRATA_LLAMA_TRACE"),
    ) else {
        eprintln!("SKIP: STRATA_REAL_DEEPSEEK41 / STRATA_LLAMA_TRACE not set");
        return;
    };
    let mut want: HashMap<(String, usize), Vec<f32>> = HashMap::new();
    for line in std::fs::read_to_string(&trace).unwrap().lines() {
        let mut it = line.splitn(3, ' ');
        let (name, tok) = (it.next().unwrap(), it.next().unwrap());
        if name.starts_with("l_out-") || name.starts_with("hc_attn_post-") {
            let vals = it
                .next()
                .unwrap()
                .split_whitespace()
                .map(|v| v.parse().unwrap())
                .collect();
            want.insert((name.to_owned(), tok.parse().unwrap()), vals);
        }
    }
    let set = GgufSet::open(&PathBuf::from(model)).unwrap();
    let m = Deepseek41::load(&set).unwrap();
    let mut st = m.new_state_with(KvFormat::F32);
    let mut worst: Vec<f32> = vec![0.0; m.hp.n_layer];
    for (t, &tok) in PROMPT.iter().enumerate() {
        let mut feed = |m: &Deepseek41, il: usize| {
            if il == 0 {
                (m.embed(tok).unwrap(), None)
            } else {
                let x = want[&(format!("l_out-{}", il - 1), t)].clone();
                let mid = &want[&(format!("hc_attn_post-{}", il - 1), t)];
                (x, Some(m.ffn_pre(il - 1, mid)))
            }
        };
        let mut got = |il: usize, out: &[f32]| {
            let w = &want[&(format!("l_out-{il}"), t)];
            let scale = w.iter().fold(0f32, |a, v| a.max(v.abs()));
            let d = out
                .iter()
                .zip(w)
                .fold(0f32, |a, (x, y)| a.max((x - y).abs()))
                / scale;
            worst[il] = worst[il].max(d);
        };
        m.forward_teacher_forced(&mut st, tok, &mut feed, &mut got)
            .unwrap();
    }
    for (il, w) in worst.iter().enumerate() {
        println!(
            "layer {il:2} (ratio {}): worst relative difference over the 5 tokens {w:.3e}",
            m.hp.ratios[il]
        );
    }
}
