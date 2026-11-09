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
//! (`STRATA_REAL_DEEPSEEK2` for the deepseek2 test.)
#![allow(missing_docs)]

use std::ops::Range;
use std::path::PathBuf;

use strata_engine::attention::KvFormat;
use strata_engine::deepseek2::Deepseek2;
use strata_engine::gptoss::GptOss;
use strata_engine::model::SeqState;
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
    fn n_layer(&self) -> usize;
    fn state(&self) -> SeqState;
    fn batch_all(&self, st: &mut SeqState, toks: &[u32]) -> Vec<f32>;
    fn embed(&self, t: u32) -> Vec<f32>;
    fn layers(&self, st: &mut SeqState, h: Vec<f32>, r: Range<usize>, pos: u32) -> Vec<f32>;
    fn head(&self, h: &[f32]) -> Vec<f32>;
}

macro_rules! real {
    ($ty:ty, $kv:expr) => {
        impl Real for $ty {
            fn n_layer(&self) -> usize {
                self.hp.n_layer
            }
            fn state(&self) -> SeqState {
                self.new_state_with($kv)
            }
            fn batch_all(&self, st: &mut SeqState, toks: &[u32]) -> Vec<f32> {
                self.forward_batch_all(st, toks).expect("prompt")
            }
            fn embed(&self, t: u32) -> Vec<f32> {
                <$ty>::embed(self, t).expect("embed")
            }
            fn layers(
                &self,
                st: &mut SeqState,
                h: Vec<f32>,
                r: Range<usize>,
                pos: u32,
            ) -> Vec<f32> {
                self.forward_layers(st, h, r, pos).expect("layer")
            }
            fn head(&self, h: &[f32]) -> Vec<f32> {
                <$ty>::head(self, h).expect("head")
            }
        }
    };
}
real!(GptOss<'_>, KvFormat::F32);
real!(Deepseek2<'_>, KvFormat::F32);

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap()
}

fn compare(label: &str, m: &dyn Real, logits_path: &PathBuf) {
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
    assert_eq!(want.len(), PROMPT.len());
    let mut st = m.state();
    let rows = m.batch_all(&mut st, &PROMPT);
    let n_vocab = want[0].len();
    assert_eq!(rows.len(), PROMPT.len() * n_vocab);
    let mut floor = 0f64;
    for &eps in &NOISE_EPS {
        let mut rng = XorShift(0x5eed_1234_abcd_ef01);
        let mut st = m.state();
        let mut noise = Vec::new();
        for (i, &tok) in PROMPT.iter().enumerate() {
            let mut h = m.embed(tok);
            for il in 0..m.n_layer() {
                for v in h.iter_mut() {
                    *v *= (1.0 + eps * rng.next_f64()) as f32;
                }
                h = m.layers(&mut st, h, il..il + 1, i as u32);
            }
            noise.extend(m.head(&h));
        }
        let mut at_eps = 0f64;
        for i in 0..PROMPT.len() {
            let clean = &rows[i * n_vocab..(i + 1) * n_vocab];
            let scale = f64::from(clean.iter().fold(0f32, |a, &b| a.max(b.abs())));
            for (&c, &n) in clean.iter().zip(&noise[i * n_vocab..(i + 1) * n_vocab]) {
                at_eps = at_eps.max(f64::from((c - n).abs()) / scale.max(1e-30));
            }
        }
        println!("{label}: a {eps:.0e} nudge moves the logits by up to {at_eps:.3e}");
        floor = floor.max(at_eps);
    }
    println!("{label}: noise floor {floor:.3e}");
    let (mut worst, mut mism) = (0f64, 0);
    for (i, w) in want.iter().enumerate() {
        let got = &rows[i * n_vocab..(i + 1) * n_vocab];
        let scale = f64::from(w.iter().fold(0f32, |a, &b| a.max(b.abs())));
        for (j, &g) in got.iter().enumerate() {
            let e = f64::from((g - w[j]).abs()) / scale.max(1e-30);
            worst = worst.max(e);
            if e > NOISE_FACTOR * floor {
                println!(
                    "{label}: token {i} logit {j}: engine {g:.6e} llama.cpp {:.6e} relative {e:.3e}",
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
                "{label}: token {i}: top-1 differs inside the noise bound (a near tie in llama.cpp's logits)"
            );
        }
        println!(
            "{label}: token {i}: top-1 engine {} llama.cpp {}",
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
