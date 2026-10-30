//! Diagnostics of the real-file error (S19-R079; ignored, not in CI, run by hand, release, one at a time). Each test needs
//! `STRATA_REAL_QWEN3MOE` (the Q4_K_M file) and writes its numbers to stdout; `--nocapture` shows them.
//!
//! - `real_bisect_feed0_by_layer`: feed 0. The traced device prefix of K = 36 layers against the CPU, layer by layer:
//!   the embedding, each device layer on its own input (outputs, router logits, routes, route margin), then the CPU tail
//!   from the device residual against the CPU's free route of each layer.
//! - `real_bisect_cpu_sensitivity`: CPU only. A clean teacher-forced stream and a stream with every layer input multiplied
//!   by `1 + eps * u`; route changes and logit errors per step.
//! - `real_bisect_own_layers_over_history`: positions 0 to 9 of raw prompt 1; each device layer on its own input against
//!   the CPU layer with a CPU cache filled from the device's inputs (attention over history).
//! - `real_bisect_query_chain`: `q_raw` against the CPU's `attn_q` matvec, `q_rot` against the CPU's norm and NEOX rope
//!   (base from the file), at each position.
//! - `real_bisect_kv_chain`: the device's cached K and V cells against the CPU's K and V paths, and `att` against a
//!   CPU attention over the device's own cache.
//! - `real_bisect_own_routes`: own-input layers with the output projection, routes, FFN input and quant flips, for the
//!   layer-steps whose output differs by more than 1e-5.
//! - `real_bisect_quant_chain`: the device's Q8_K quants of `h1`, `att` and `h2` against `quantize_q8_k` of the same
//!   device floats, with the location of every flip.
//!
//! ```text
//! STRATA_REAL_QWEN3MOE=/data/rusty-strata-models/Qwen3-30B-A3B-Q4_K_M.gguf \
//!   cargo test --release -p strata-gpu --test real_bisect -- --ignored --nocapture --test-threads=1 --exact <test name>
//! ```
mod common;

use std::path::PathBuf;

use common::{gpu_or_skip, rel_err};
use strata_engine::model::SeqState;
use strata_engine::qwen3moe::Qwen3Moe;
use strata_gguf::GgufSet;
use strata_gpu::{EngineOptions, load_prefix_traced};
use strata_tok::Tokenizer;

const BUDGET: u64 = 13312 << 20;
const KV: usize = 16;
const PROMPT: &str = "The capital of France is";
const K: usize = 36;

fn real_path() -> Option<PathBuf> {
    match std::env::var_os("STRATA_REAL_QWEN3MOE") {
        Some(p) => Some(PathBuf::from(p)),
        None => {
            eprintln!("SKIP real_bisect: STRATA_REAL_QWEN3MOE is not set");
            None
        }
    }
}

fn norm(x: &[f32]) -> f64 {
    x.iter()
        .map(|v| f64::from(*v) * f64::from(*v))
        .sum::<f64>()
        .sqrt()
}

/// The gap between the 8th and 9th largest router probabilities (the route margin).
fn margin(probs: &[f32], k: usize) -> f64 {
    let mut v: Vec<f32> = probs.to_vec();
    v.sort_by(|a, b| b.partial_cmp(a).expect("finite"));
    f64::from(v[k - 1] - v[k])
}

fn same_set(a: &[usize], b: &[usize]) -> bool {
    let (mut a, mut b) = (a.to_vec(), b.to_vec());
    a.sort_unstable();
    b.sort_unstable();
    a == b
}

fn argmax(x: &[f32]) -> u32 {
    let mut b = 0usize;
    for (i, &v) in x.iter().enumerate() {
        if v > x[b] {
            b = i;
        }
    }
    b as u32
}

// covers S19-R079
#[test]
#[ignore = "real file: set STRATA_REAL_QWEN3MOE; run by hand, release, one at a time"]
fn real_bisect_feed0_by_layer() {
    let Some(path) = real_path() else { return };
    let Some(gpu) = gpu_or_skip("real_bisect_feed0_by_layer") else {
        return;
    };
    let set = GgufSet::open(&path).expect("open the real file");
    set.check_complete().expect("complete");
    let tok = Tokenizer::from_gguf(&set).expect("tokenizer");
    let cpu = Qwen3Moe::load(&set).expect("cpu engine");
    let ids = tok.encode(PROMPT, true).expect("encode");
    let feed = ids[0];
    println!("feed 0 = {feed}");

    // CPU free chain: the embedding, then each layer in sequence at position 0 (one state, each layer its own cache)
    let emb = cpu.embed(feed).expect("cpu embed");
    let mut cpu_res = vec![emb.clone()];
    let mut free = Vec::new();
    let mut st_free: SeqState = cpu.new_state();
    for l in 0..48 {
        let p = cpu
            .layer_probe(&mut st_free, &cpu_res[l], l, 0)
            .expect("cpu layer probe");
        cpu_res.push(p.out.clone());
        free.push(p);
    }

    // device: the traced prefix of K layers, one token
    let mut stack = load_prefix_traced(
        &gpu,
        &set,
        EngineOptions {
            budget: BUDGET,
            kv_capacity: KV,
        },
        K,
    )
    .expect("traced prefix");
    let out = stack.forward_prefix(&gpu, feed).expect("device prefix");
    let tr = stack.trace(&gpu).expect("trace");
    drop(stack);
    println!(
        "embedding: device vs CPU rel err {:.3e}",
        rel_err(&tr.x_in, &emb)
    );

    // device layers: each on the device's own input, against the CPU on the same input
    for l in 0..K {
        let dev_in = if l == 0 {
            &tr.x_in
        } else {
            &tr.layers[l - 1].x_out
        };
        let mut st: SeqState = cpu.new_state();
        let p = cpu
            .layer_probe(&mut st, dev_in, l, 0)
            .expect("cpu probe on device input");
        let dl = &tr.layers[l];
        let dev_ids: Vec<usize> = dl.ids.iter().map(|&e| e as usize).collect();
        println!(
            "dev layer {l:2}: out rel err {:.3e} (own input) | router logits rel err {:.3e} | routes {} | CPU margin {:.3e} | residual vs CPU free chain {:.3e}",
            rel_err(&dl.x_out, &p.out),
            rel_err(&dl.logits, &p.router_logits),
            if same_set(&dev_ids, &p.ids) {
                "same"
            } else {
                "DIFFER"
            },
            margin(&p.probs, 8),
            rel_err(&dl.x_out, &cpu_res[l + 1]),
        );
    }

    // CPU tail from the device residual: each route against the CPU's free route of the same layer
    let mut st_tail: SeqState = cpu.new_state();
    let mut xt = out.hidden.clone();
    for l in K..48 {
        let p = cpu
            .layer_probe(&mut st_tail, &xt, l, 0)
            .expect("tail probe");
        let f = &free[l];
        println!(
            "tail layer {l:2}: out rel err vs free chain {:.3e} | router logits rel err {:.3e} | routes {} | margin {:.3e} (free {:.3e}) | out norm {:.1}",
            rel_err(&p.out, &cpu_res[l + 1]),
            rel_err(&p.router_logits, &f.router_logits),
            if same_set(&p.ids, &f.ids) {
                "same"
            } else {
                "DIFFER"
            },
            margin(&p.probs, 8),
            margin(&f.probs, 8),
            norm(&p.out),
        );
        xt = p.out;
    }
    let mut st_full: SeqState = cpu.new_state();
    let want = cpu.forward(&mut st_full, feed).expect("cpu forward");
    let logits = cpu.head(&xt).expect("cpu head");
    println!(
        "logits rel err: CPU tail on device residual vs CPU full forward {:.3e}",
        rel_err(&logits, &want)
    );
}

/// Deterministic uniform noise in [-1, 1) (a seeded LCG; no crate needed).
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 40) as f32 / (1u64 << 23) as f32) - 1.0
    }
}

// covers S19-R079
#[test]
#[ignore = "real file: set STRATA_REAL_QWEN3MOE; run by hand, release"]
fn real_bisect_cpu_sensitivity() {
    let Some(path) = real_path() else { return };
    let set = GgufSet::open(&path).expect("open the real file");
    let tok = Tokenizer::from_gguf(&set).expect("tokenizer");
    let cpu = Qwen3Moe::load(&set).expect("cpu engine");
    let ids = tok
        .encode("List three prime numbers greater than 50.", true)
        .expect("encode");
    let steps = ids.len() + 24;

    // the clean stream: its greedy tokens are fed to both streams; per step and layer, the route and the margin
    let mut st_c: SeqState = cpu.new_state();
    let mut feed = Vec::new();
    let mut clean: Vec<Vec<f32>> = Vec::new();
    let mut clean_routes: Vec<Vec<Vec<usize>>> = Vec::new();
    let mut clean_margin: Vec<Vec<f64>> = Vec::new();
    for i in 0..steps {
        let t = if i < ids.len() {
            ids[i]
        } else {
            argmax(&clean[i - 1])
        };
        feed.push(t);
        let pos = st_c.pos;
        let mut x = cpu.embed(t).expect("embed");
        let (mut routes, mut margins) = (Vec::new(), Vec::new());
        for l in 0..48 {
            let p = cpu.layer_probe(&mut st_c, &x, l, pos).expect("clean layer");
            routes.push(p.ids.clone());
            margins.push(margin(&p.probs, 8));
            x = p.out;
        }
        st_c.pos += 1;
        clean.push(cpu.head(&x).expect("head"));
        clean_routes.push(routes);
        clean_margin.push(margins);
    }

    for eps in [1e-7f32, 1e-6, 1e-5] {
        let mut rng = Lcg(0x5EED_0001);
        let mut st = cpu.new_state();
        let (mut worst, mut worst_at) = (0f64, 0usize);
        let (mut above_2e2, mut above_5e2, mut argmax_flips) = (0usize, 0usize, 0usize);
        let (mut route_flips, mut first_flip) = (0usize, None);
        let mut flip_margins: Vec<f64> = Vec::new();
        let mut steps_with_flip = 0usize;
        for (i, &t) in feed.iter().enumerate() {
            let pos = st.pos;
            let mut x = cpu.embed(t).expect("embed");
            let mut flipped = false;
            for l in 0..48 {
                for v in x.iter_mut() {
                    *v *= 1.0 + eps * rng.next();
                }
                let p = cpu
                    .layer_probe(&mut st, &x, l, pos)
                    .expect("perturbed layer");
                if !same_set(&p.ids, &clean_routes[i][l]) {
                    route_flips += 1;
                    flipped = true;
                    flip_margins.push(clean_margin[i][l]);
                    first_flip.get_or_insert((i, l));
                }
                x = p.out;
            }
            steps_with_flip += usize::from(flipped);
            st.pos += 1;
            let got = cpu.head(&x).expect("head");
            let rel = rel_err(&got, &clean[i]);
            if rel > worst {
                worst = rel;
                worst_at = i;
            }
            above_2e2 += usize::from(rel > 2e-2);
            above_5e2 += usize::from(rel > 5e-2);
            argmax_flips += usize::from(argmax(&got) != argmax(&clean[i]));
        }
        flip_margins.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
        let median = flip_margins
            .get(flip_margins.len() / 2)
            .copied()
            .unwrap_or(f64::NAN);
        println!(
            "CPU eps {eps:.0e} on every layer input: worst logit rel err {worst:.3e} (step {worst_at} of {steps}); steps above 2e-2: {above_2e2}, above 5e-2: {above_5e2}; argmax flips {argmax_flips}; route changes {route_flips} in {steps_with_flip} steps (first at step, layer {first_flip:?}; clean margin at a change: median {median:.2e}, min {:.2e})",
            flip_margins.first().copied().unwrap_or(f64::NAN),
        );
    }
}

/// Own-input check at positions above 0 (S19-R079): the prompt of raw prompt 1 is fed to the device prefix one token at a
/// time (its traced values read back each step). Each device layer's input is run through the CPU layer at the same
/// position, with a CPU cache filled by the device's own inputs, so the attention history is the device's own up to
/// noise. Rope base 1e6, GQA and the head width of the file are then exercised with history, not only at position 0.
// covers S19-R079
#[test]
#[ignore = "real file: set STRATA_REAL_QWEN3MOE; run by hand, release, one at a time"]
fn real_bisect_own_layers_over_history() {
    let Some(path) = real_path() else { return };
    let Some(gpu) = gpu_or_skip("real_bisect_own_layers_over_history") else {
        return;
    };
    let set = GgufSet::open(&path).expect("open the real file");
    set.check_complete().expect("complete");
    let tok = Tokenizer::from_gguf(&set).expect("tokenizer");
    let cpu = Qwen3Moe::load(&set).expect("cpu engine");
    let ids = tok
        .encode("List three prime numbers greater than 50.", true)
        .expect("encode");
    let mut stack = load_prefix_traced(
        &gpu,
        &set,
        EngineOptions {
            budget: BUDGET,
            kv_capacity: 64,
        },
        K,
    )
    .expect("traced prefix");
    let mut st: SeqState = cpu.new_state();
    let mut worst = (0f64, 0usize, 0usize);
    for (pos, &t) in ids.iter().enumerate() {
        stack.forward_prefix(&gpu, t).expect("device prefix");
        let tr = stack.trace(&gpu).expect("trace");
        let mut step_worst = (0f64, 0usize);
        for l in 0..K {
            let dev_in = if l == 0 {
                &tr.x_in
            } else {
                &tr.layers[l - 1].x_out
            };
            let p = cpu
                .layer_probe(&mut st, dev_in, l, pos as u32)
                .expect("cpu probe on device input");
            let rel = rel_err(&tr.layers[l].x_out, &p.out);
            if rel > step_worst.0 {
                step_worst = (rel, l);
            }
            if rel > worst.0 {
                worst = (rel, pos, l);
            }
        }
        println!(
            "pos {pos:2} (token {t}): worst own-input layer error {:.3e} at layer {}",
            step_worst.0, step_worst.1
        );
    }
    println!(
        "over {} positions and {K} device layers: worst own-input layer error {:.3e} (pos {}, layer {})",
        ids.len(),
        worst.0,
        worst.1,
        worst.2
    );
}

/// An F32 tensor of the file, as little-endian f32 values.
fn f32_gain(set: &GgufSet, name: &str) -> Vec<f32> {
    let info = set.tensor_info(name).expect("tensor");
    assert_eq!(info.ty, strata_gguf::GgmlType::F32, "{name} is F32");
    set.tensor_data(name)
        .expect("tensor data")
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

/// Query chain at every position (S19-R079): each device layer's `q_raw` against the CPU's `attn_q` matvec on the device's
/// `h1`, and `q_rot` against the CPU's per-head RMS norm and NEOX rope (base from the file) of the device's `q_raw`. The
/// NORM pairing is also printed, to show which pairing the device matches.
// covers S19-R079
#[test]
#[ignore = "real file: set STRATA_REAL_QWEN3MOE; run by hand, release, one at a time"]
fn real_bisect_query_chain() {
    let Some(path) = real_path() else { return };
    let Some(gpu) = gpu_or_skip("real_bisect_query_chain") else {
        return;
    };
    let set = GgufSet::open(&path).expect("open the real file");
    set.check_complete().expect("complete");
    let tok = Tokenizer::from_gguf(&set).expect("tokenizer");
    let ids = tok
        .encode("List three prime numbers greater than 50.", true)
        .expect("encode");
    let hd = 128usize;
    let eps = match set.get("qwen3moe.attention.layer_norm_rms_epsilon") {
        Some(strata_gguf::Value::F32(v)) => *v,
        other => panic!("eps: {other:?}"),
    };
    let freq = match set.get("qwen3moe.rope.freq_base") {
        Some(strata_gguf::Value::F32(v)) => *v,
        other => panic!("freq_base: {other:?}"),
    };
    println!("hd {hd}, eps {eps:e}, rope freq_base {freq}");
    let qnorm: Vec<Vec<f32>> = (0..K)
        .map(|l| f32_gain(&set, &format!("blk.{l}.attn_q_norm.weight")))
        .collect();
    let wq: Vec<strata_engine::linear::Matrix> = (0..K)
        .map(|l| {
            let info = set
                .tensor_info(&format!("blk.{l}.attn_q.weight"))
                .expect("attn_q");
            let (cols, rows) = (info.dims[0] as usize, info.dims[1] as usize);
            strata_engine::linear::Matrix::new(
                set.tensor_data(&format!("blk.{l}.attn_q.weight"))
                    .expect("attn_q data"),
                info.ty,
                rows,
                cols,
            )
            .expect("attn_q layout")
        })
        .collect();

    let mut stack = load_prefix_traced(
        &gpu,
        &set,
        EngineOptions {
            budget: BUDGET,
            kv_capacity: 64,
        },
        K,
    )
    .expect("traced prefix");
    let (mut worst_qraw, mut worst_qrot, mut worst_qrot_norm) = (0f64, 0f64, 0f64);
    for (pos, &t) in ids.iter().enumerate() {
        stack.forward_prefix(&gpu, t).expect("device prefix");
        let tr = stack.trace(&gpu).expect("trace");
        let (mut pw_qraw, mut pw_qrot, mut pw_norm) = (0f64, 0f64, 0f64);
        for l in 0..K {
            let dl = &tr.layers[l];
            let mut qraw = vec![0f32; wq[l].rows];
            wq[l].matvec(&dl.h1, &mut qraw);
            pw_qraw = pw_qraw.max(rel_err(&dl.q_raw, &qraw));
            let mut qn = common::layer_ref::head_norm(&dl.q_raw, &qnorm[l], hd, eps);
            strata_engine::rope::rope_text(&mut qn, hd, hd, pos as u32, freq);
            pw_qrot = pw_qrot.max(rel_err(&dl.q_rot, &qn));
            let mut qi = common::layer_ref::head_norm(&dl.q_raw, &qnorm[l], hd, eps);
            strata_engine::rope::rope_text_interleaved(&mut qi, hd, hd, pos as u32, freq);
            pw_norm = pw_norm.max(rel_err(&dl.q_rot, &qi));
        }
        println!(
            "pos {pos:2}: worst over {K} layers: q_raw vs CPU matvec {pw_qraw:.3e} | q_rot vs CPU NEOX rope {pw_qrot:.3e} | (q_rot vs NORM rope {pw_norm:.3e})"
        );
        worst_qraw = worst_qraw.max(pw_qraw);
        worst_qrot = worst_qrot.max(pw_qrot);
        worst_qrot_norm = worst_qrot_norm.max(pw_norm);
    }
    println!(
        "worst over positions: q_raw {worst_qraw:.3e}, q_rot NEOX {worst_qrot:.3e}, q_rot NORM {worst_qrot_norm:.3e}"
    );
}

/// The CPU projection of the file's tensor `name` (Q4_K, Q6_K or F32) on `x`, `rows` outputs.
fn project(set: &GgufSet, name: &str, x: &[f32]) -> Vec<f32> {
    let info = set.tensor_info(name).expect("tensor");
    let (cols, rows) = (info.dims[0] as usize, info.dims[1] as usize);
    let m = strata_engine::linear::Matrix::new(
        set.tensor_data(name).expect("tensor data"),
        info.ty,
        rows,
        cols,
    )
    .expect("layout");
    let mut out = vec![0f32; rows];
    m.matvec(x, &mut out);
    out
}

/// K, V and attention chain at every position (S19-R079): the device's cached K cell against the CPU's K path (projection,
/// per-head norm, NEOX rope at the position), the cached V cell against the CPU's V projection, and the device's `att`
/// against a plain CPU attention over the device's own cache (32 query heads, 8 per KV head, scale 1/sqrt(128)).
// covers S19-R079
#[test]
#[ignore = "real file: set STRATA_REAL_QWEN3MOE; run by hand, release, one at a time"]
#[allow(clippy::needless_range_loop)] // the layer index addresses several per-layer arrays at once
fn real_bisect_kv_chain() {
    let Some(path) = real_path() else { return };
    let Some(gpu) = gpu_or_skip("real_bisect_kv_chain") else {
        return;
    };
    let set = GgufSet::open(&path).expect("open the real file");
    set.check_complete().expect("complete");
    let tok = Tokenizer::from_gguf(&set).expect("tokenizer");
    let ids = tok
        .encode("List three prime numbers greater than 50.", true)
        .expect("encode");
    let (hd, nh, nkv) = (128usize, 32usize, 4usize);
    let group = nh / nkv;
    let eps = match set.get("qwen3moe.attention.layer_norm_rms_epsilon") {
        Some(strata_gguf::Value::F32(v)) => *v,
        other => panic!("eps: {other:?}"),
    };
    let freq = match set.get("qwen3moe.rope.freq_base") {
        Some(strata_gguf::Value::F32(v)) => *v,
        other => panic!("freq_base: {other:?}"),
    };
    let knorm: Vec<Vec<f32>> = (0..K)
        .map(|l| f32_gain(&set, &format!("blk.{l}.attn_k_norm.weight")))
        .collect();
    let mut stack = load_prefix_traced(
        &gpu,
        &set,
        EngineOptions {
            budget: BUDGET,
            kv_capacity: 64,
        },
        K,
    )
    .expect("traced prefix");
    let (mut w_k, mut w_v, mut w_att) = (0f64, 0f64, 0f64);
    let (mut at_k, mut at_v, mut at_att) = (0usize, 0usize, 0usize);
    for (pos, &t) in ids.iter().enumerate() {
        stack.forward_prefix(&gpu, t).expect("device prefix");
        let tr = stack.trace(&gpu).expect("trace");
        let (mut pk, mut pv, mut pa) = (0f64, 0f64, 0f64);
        let mut pa_layer = 0usize;
        for l in 0..K {
            let (kc, vc) = stack.kv_host(&gpu, l, pos + 1).expect("kv readback");
            let kvd = nkv * hd;
            let dev_k = &kc[pos * kvd..(pos + 1) * kvd];
            let dev_v = &vc[pos * kvd..(pos + 1) * kvd];
            // CPU K path: projection, per-head norm, NEOX rope at the position
            let mut k_ref = project(&set, &format!("blk.{l}.attn_k.weight"), &tr.layers[l].h1);
            let mut k_ref = common::layer_ref::head_norm(&k_ref.split_off(0), &knorm[l], hd, eps);
            strata_engine::rope::rope_text(&mut k_ref, hd, hd, pos as u32, freq);
            let v_ref = project(&set, &format!("blk.{l}.attn_v.weight"), &tr.layers[l].h1);
            let ek = rel_err(dev_k, &k_ref);
            let ev = rel_err(dev_v, &v_ref);
            pk = pk.max(ek);
            pv = pv.max(ev);
            // attention over the device's cells 0..=pos with the device's query
            let q = &tr.layers[l].q_rot;
            let mut att = vec![0f32; nh * hd];
            for h in 0..nh {
                let kvh = h / group;
                let scale = 1.0 / (hd as f32).sqrt();
                let mut sc: Vec<f32> = (0..=pos)
                    .map(|j| {
                        let kj = &kc[j * kvd + kvh * hd..j * kvd + (kvh + 1) * hd];
                        let qh = &q[h * hd..(h + 1) * hd];
                        qh.iter().zip(kj).map(|(a, b)| a * b).sum::<f32>() * scale
                    })
                    .collect();
                let m = sc.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
                let mut s = 0f32;
                for v in sc.iter_mut() {
                    *v = (*v - m).exp();
                    s += *v;
                }
                for (j, w) in sc.iter().enumerate() {
                    let vj = &vc[j * kvd + kvh * hd..j * kvd + (kvh + 1) * hd];
                    for d in 0..hd {
                        att[h * hd + d] += w / s * vj[d];
                    }
                }
            }
            let ea = rel_err(&tr.layers[l].att, &att);
            if ea > pa {
                pa = ea;
                pa_layer = l;
            }
            if ek > 1e-5 {
                at_k += 1;
            }
            if ev > 1e-5 {
                at_v += 1;
            }
            if ea > 1e-5 {
                at_att += 1;
            }
        }
        println!(
            "pos {pos:2}: worst over {K} layers: K cell vs CPU {pk:.3e} | V cell vs CPU {pv:.3e} | att vs CPU attention on device cache {pa:.3e} (layer {pa_layer})"
        );
        w_k = w_k.max(pk);
        w_v = w_v.max(pv);
        w_att = w_att.max(pa);
    }
    println!(
        "worst over positions: K {w_k:.3e}, V {w_v:.3e}, att {w_att:.3e}; layer-steps above 1e-5: K {at_k}, V {at_v}, att {at_att}"
    );
}

/// Own-input layers at every position with the output projection and the routes (S19-R079): as
/// `real_bisect_own_layers_over_history`, and for each device layer also `att_o` against the CPU's output projection of the
/// device's `att`, and whether the device's routes equal the CPU's on the same input. Lines are printed where the layer
/// output differs by more than 1e-5.
// covers S19-R079
#[test]
#[ignore = "real file: set STRATA_REAL_QWEN3MOE; run by hand, release, one at a time"]
fn real_bisect_own_routes() {
    let Some(path) = real_path() else { return };
    let Some(gpu) = gpu_or_skip("real_bisect_own_routes") else {
        return;
    };
    let set = GgufSet::open(&path).expect("open the real file");
    set.check_complete().expect("complete");
    let tok = Tokenizer::from_gguf(&set).expect("tokenizer");
    let cpu = Qwen3Moe::load(&set).expect("cpu engine");
    let ids = tok
        .encode("List three prime numbers greater than 50.", true)
        .expect("encode");
    let mut stack = load_prefix_traced(
        &gpu,
        &set,
        EngineOptions {
            budget: BUDGET,
            kv_capacity: 64,
        },
        K,
    )
    .expect("traced prefix");
    let mut st: SeqState = cpu.new_state();
    let hd_e = cpu.hp.n_embd;
    let eps_f = match set.get("qwen3moe.attention.layer_norm_rms_epsilon") {
        Some(strata_gguf::Value::F32(v)) => *v,
        other => panic!("eps: {other:?}"),
    };
    let (mut n_big, mut n_route_diff, mut n_checked) = (0usize, 0usize, 0usize);
    let mut worst_att_o = 0f64;
    for (pos, &t) in ids.iter().enumerate() {
        stack.forward_prefix(&gpu, t).expect("device prefix");
        let tr = stack.trace(&gpu).expect("trace");
        for l in 0..K {
            let dl = &tr.layers[l];
            let dev_in = if l == 0 {
                &tr.x_in
            } else {
                &tr.layers[l - 1].x_out
            };
            let p = cpu
                .layer_probe(&mut st, dev_in, l, pos as u32)
                .expect("cpu probe on device input");
            n_checked += 1;
            let att_o = project(&set, &format!("blk.{l}.attn_output.weight"), &dl.att);
            let ea = rel_err(&dl.att_o, &att_o);
            if ea > worst_att_o {
                worst_att_o = ea;
                println!(
                    "  att_o worst so far: pos {pos} layer {l}: rel {ea:.3e}, |att_o| {:.4e}, abs err {:.3e}",
                    norm(&att_o),
                    ea * norm(&att_o)
                );
            }
            let rel = rel_err(&dl.x_out, &p.out);
            let dev_ids: Vec<usize> = dl.ids.iter().map(|&e| e as usize).collect();
            let same = same_set(&dev_ids, &p.ids);
            n_route_diff += usize::from(!same);
            if rel > 1e-5 {
                n_big += 1;
                let mut sorted = p.probs.clone();
                sorted.sort_by(|a, b| b.partial_cmp(a).expect("finite"));
                println!(
                    "pos {pos} layer {l:2}: out rel err {rel:.3e} | att_o vs CPU {ea:.3e} | routes {} | CPU margin {:.3e} | router logits rel err {:.3e}",
                    if same { "same" } else { "DIFFER" },
                    margin(&p.probs, 8),
                    rel_err(&dl.logits, &p.router_logits),
                );
                // the attention output (slot 1): the device's quants against the CPU quantiser of the CPU probe's att
                if let Some(q) = &dl.quants[1] {
                    let cq = strata_engine::quant::quantize_q8_k(&p.att);
                    let flips = cq
                        .iter()
                        .enumerate()
                        .flat_map(|(blk, b)| {
                            b.qs.iter()
                                .enumerate()
                                .map(move |(i, &c)| (blk * 256 + i, c))
                        })
                        .filter(|&(e, c)| i32::from(q.q[e]) != i32::from(c))
                        .count();
                    println!(
                        "    att input (slot 1): Q8_K quant flips, device vs CPU probe {flips}"
                    );
                }
                // the routed FFN input (slot 2): the device's own quants against the CPU quantiser of the CPU's h2
                if let Some(q) = &dl.quants[2] {
                    let cq = strata_engine::quant::quantize_q8_k(&p.h2);
                    let mut flips = 0usize;
                    let mut max_d = 0i32;
                    for (blk, b) in cq.iter().enumerate() {
                        for (i, &c) in b.qs.iter().enumerate() {
                            let dq = i32::from(q.q[blk * 256 + i]);
                            if dq != i32::from(c) {
                                flips += 1;
                                max_d = max_d.max((dq - i32::from(c)).abs());
                            }
                        }
                    }
                    let gain = f32_gain(&set, &format!("blk.{l}.ffn_norm.weight"));
                    let mut chained = vec![0f32; hd_e];
                    strata_engine::ops::rms_norm_weighted(&dl.x1, &gain, eps_f, &mut chained);
                    println!(
                        "    attention: device att vs CPU probe att {:.3e} (|att| {:.2})",
                        rel_err(&dl.att, &p.att),
                        norm(&dl.att)
                    );
                    println!(
                        "    FFN input (slot 2): h2 rel err device vs CPU {:.3e}; Q8_K quant flips {flips} (largest step {max_d}); |att_o| {:.2} |x1| {:.3} |x_in| {:.2}; x1 device vs CPU mixed {:.3e}; device h2 vs rmsnorm of device x1 {:.3e}; CPU h2 vs rmsnorm of CPU mixed {:.3e}",
                        rel_err(&dl.h2, &p.h2),
                        norm(&dl.att_o),
                        norm(&dl.x1),
                        norm(dev_in),
                        rel_err(&dl.x1, &p.mixed),
                        rel_err(&dl.h2, &chained),
                        {
                            let mut c2 = vec![0f32; hd_e];
                            strata_engine::ops::rms_norm_weighted(&p.mixed, &gain, eps_f, &mut c2);
                            rel_err(&p.h2, &c2)
                        },
                    );
                }
            }
        }
        // the CPU history for the next position: the same layers on the device's own inputs
        st.pos += 1;
    }
    println!(
        "checked {n_checked} layer-steps: {n_big} with out rel err above 1e-5; route sets differing from the CPU {n_route_diff}; worst att_o vs CPU {worst_att_o:.3e}"
    );
}

/// Quantiser check on the device's own inputs at every position (S19-R079): the device's Q8_K quants of `h1` (slot 0),
/// `att` (slot 1) and `h2` (slot 2) against the CPU quantiser (`quantize_q8_k`) of the same device floats. Any difference
/// is a quantiser fault on identical inputs (not a cascade).
// covers S19-R079
#[test]
#[ignore = "real file: set STRATA_REAL_QWEN3MOE; run by hand, release, one at a time"]
fn real_bisect_quant_chain() {
    let Some(path) = real_path() else { return };
    let Some(gpu) = gpu_or_skip("real_bisect_quant_chain") else {
        return;
    };
    let set = GgufSet::open(&path).expect("open the real file");
    set.check_complete().expect("complete");
    let tok = Tokenizer::from_gguf(&set).expect("tokenizer");
    let ids = tok
        .encode("List three prime numbers greater than 50.", true)
        .expect("encode");
    let mut stack = load_prefix_traced(
        &gpu,
        &set,
        EngineOptions {
            budget: BUDGET,
            kv_capacity: 64,
        },
        K,
    )
    .expect("traced prefix");
    let mut total = [0usize; 3];
    let mut worst_diff = [0i32; 3];
    let mut scale_diff = [0f32; 3];
    for (pos, &t) in ids.iter().enumerate() {
        stack.forward_prefix(&gpu, t).expect("device prefix");
        let tr = stack.trace(&gpu).expect("trace");
        for (li, dl) in tr.layers[..K].iter().enumerate() {
            let inputs = [&dl.h1, &dl.att, &dl.h2];
            for (slot, x) in inputs.iter().enumerate() {
                let Some(q) = &dl.quants[slot] else { continue };
                let cq = strata_engine::quant::quantize_q8_k(x);
                for (blk, b) in cq.iter().enumerate() {
                    scale_diff[slot] =
                        scale_diff[slot].max((q.d[blk] - b.d).abs() / b.d.abs().max(1e-30));
                    for (i, &c) in b.qs.iter().enumerate() {
                        let dq = i32::from(q.q[blk * 256 + i]);
                        if dq != i32::from(c) {
                            total[slot] += 1;
                            worst_diff[slot] = worst_diff[slot].max((dq - i32::from(c)).abs());
                            println!(
                                "  flip: position {pos} (token {t}), layer {li}, slot {slot}, element {}: device {dq}, CPU {c}",
                                blk * 256 + i
                            );
                        }
                    }
                }
            }
        }
    }
    println!(
        "device quants vs CPU quantize_q8_k on identical inputs, {} tokens x {K} layers: h1 {} flips (largest step {}), att {} (largest step {}), h2 {} (largest step {}); largest relative scale difference {:.2e}, {:.2e}, {:.2e}",
        ids.len(),
        total[0],
        worst_diff[0],
        total[1],
        worst_diff[1],
        total[2],
        worst_diff[2],
        scale_diff[0],
        scale_diff[1],
        scale_diff[2],
    );
}
