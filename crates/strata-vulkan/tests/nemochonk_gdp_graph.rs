//! S27-R028..R031: the GDP mixer on the device gives the CPU engine's bits, stage by stage. Skips without a device, `glslc` or
//! double precision in shaders.
#![allow(missing_docs)]
use strata_testkit as common;

use common::moe_engine::with_bytes;
use strata_engine::deltanet::LinearState;
use strata_engine::nemochonk::{GdpBlock, NemoChonk};
use strata_engine::offload::Stored;
use strata_gguf::vecdot::{quantize_q8_0, vec_dot_q8_0_scalar};
use strata_vulkan::nemochonk::{GdpGraph, Stage, math_probe};
use strata_vulkan::{Vulkan, shader};

fn device() -> Option<Vulkan> {
    let vk = Vulkan::new()
        .ok()
        .filter(|vk| vk.float64() && shader("gdp_delta").is_some());
    if vk.is_none() {
        common::require::missing(
            "vulkan",
            "no Vulkan device with double precision, or no shaders",
        );
    }
    vk
}

/// A repeatable value in `[-1, 1)`.
fn next(state: &mut u64) -> f32 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    ((*state >> 40) as f32) / ((1u64 << 23) as f32) - 1.0
}

#[track_caller]
fn bits(got: &[f32], want: &[f32], row: usize, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    let same = |i: &usize| got[*i].to_bits() == want[*i].to_bits();
    let bad: Vec<usize> = (0..got.len()).filter(|i| !same(i)).collect();
    if let Some(&i) = bad.first() {
        panic!(
            "{what}: {} of {} differ, first (row {}, {}): {:e}, CPU {:e}",
            bad.len(),
            got.len(),
            i / row,
            i % row,
            got[i],
            want[i]
        );
    }
}

/// `w` times every row of `x`, as the CPU's `Q8_0` kernel.
fn product(w: Stored<'_>, x: &[f32]) -> Vec<f32> {
    let mut out = Vec::new();
    for x in x.chunks(w.cols) {
        let mut d = vec![0f32; x.len() / 32];
        let mut q = vec![0u8; x.len()];
        quantize_q8_0(x, &mut d, &mut q);
        let q: Vec<i8> = q.iter().map(|&v| v as i8).collect();
        for row in w.data.chunks(w.data.len() / w.rows) {
            out.push(vec_dot_q8_0_scalar(w.ty, row, &d, &q).unwrap());
        }
    }
    out
}

/// One run of the graph against the CPU, every stage in the order it runs, so the first failure names the kernel.
fn step(m: &NemoChonk<'_>, il: usize, g: &mut GdpGraph, st: &mut LinearState, cur: &[f32]) {
    let b: GdpBlock<'_> = m.gdp_block(il).unwrap();
    let (h, dv, cd) = (m.hp.gdp_heads, m.hp.gdp_dv, m.hp.conv_dim());
    let n = cur.len() / m.hp.n_embd;
    let what = |s: &str| format!("block {il}, {h} heads, {n} tokens: {s}");
    let [q, k, v, beta, alpha, gate] =
        [b.q, b.k, b.v, b.beta, b.alpha, b.gate].map(|w| product(w, cur));
    let mut raw = st.conv.clone();
    for t in 0..n {
        for (y, each) in [(&q, b.q.rows), (&k, b.k.rows), (&v, b.v.rows)] {
            raw.extend_from_slice(&y[t * each..(t + 1) * each]);
        }
    }
    let steps: Vec<_> = (0..n)
        .map(|t| {
            let window = &raw[t * cd..(t + m.hp.conv_kernel) * cd];
            let (beta, alpha) = (
                &beta[t * b.beta.rows..][..b.beta.rows],
                &alpha[t * h..][..h],
            );
            m.gdp_inputs_reference(il, window, beta, alpha).unwrap()
        })
        .collect();

    let out = g.run(cur).unwrap();

    // the history holds the run's raw projections: the matrix products
    bits(
        &g.state().unwrap().conv,
        &raw[n * cd..],
        cd,
        &what("matrix products (history)"),
    );
    let got = g.intermediate(Stage::Inputs).unwrap();
    let values = m.hp.gdp_heads * m.hp.gdp_dk * 4;
    for (t, (got, s)) in got.chunks(cd).zip(&steps).enumerate() {
        // the values are only copied by the norm: convolution and SiLU alone; then the normalised queries and keys
        bits(
            &got[values..],
            &s.v,
            dv,
            &what(&format!("conv and SiLU, token {t}")),
        );
        let qk: Vec<f32> = s.q.iter().chain(&s.k).copied().collect();
        bits(
            &got[..values],
            &qk,
            m.hp.gdp_dk,
            &what(&format!("L2 norm, token {t}")),
        );
    }

    let gates: Vec<f32> = steps
        .iter()
        .flat_map(|s| s.beta.iter().chain(&s.decay).copied())
        .collect();
    bits(
        &g.intermediate(Stage::Gates).unwrap(),
        &gates,
        h * 4,
        &what("gates"),
    );
    let mut s = st.s.clone();
    let delta = m.gdp_delta_reference(&steps, &mut s);
    bits(
        &g.intermediate(Stage::Delta).unwrap(),
        &delta,
        h * dv,
        &what("delta rule"),
    );
    bits(&g.state().unwrap().s, &s, m.hp.gdp_dk, &what("state"));
    let normed = m.gdp_head_reference(il, &delta, &gate).unwrap();
    bits(
        &g.intermediate(Stage::Normed).unwrap(),
        &normed,
        h * dv,
        &what("gate and head norm"),
    );

    let want = m.gdp_mix_reference(il, st, cur).unwrap();
    bits(&out, &want, m.hp.n_embd, &what("output"));
    let got = g.state().unwrap();
    bits(
        &got.s,
        &st.s,
        m.hp.gdp_dk,
        &what("state against the whole mixer"),
    );
    bits(&got.conv, &st.conv, cd, &what("convolution history"));
}

fn zero_state(m: &NemoChonk<'_>) -> LinearState {
    LinearState {
        conv: vec![0.0; (m.hp.conv_kernel - 1) * m.hp.conv_dim()],
        s: vec![0.0; m.hp.gdp_heads * m.hp.gdp_dv * m.hp.gdp_dk],
    }
}

fn rows(m: &NemoChonk<'_>, n: usize, seed: &mut u64) -> Vec<f32> {
    (0..n * m.hp.n_embd).map(|_| 3.0 * next(seed)).collect()
}

/// Chunks of several sizes, one after the other, on blocks `blocks` of `bytes`.
fn run_blocks(bytes: &[u8], blocks: &[usize], decay_min: f32) {
    with_bytes(bytes, |set| {
        let mut m = NemoChonk::load(set).unwrap();
        m.hp.decay_min = decay_min;
        for &il in blocks {
            let Some(vk) = device() else { return };
            let mut g = GdpGraph::new(vk, &m.gdp_block(il).unwrap(), &m.hp).unwrap();
            let mut st = zero_state(&m);
            let mut seed = 0x9e37_79b9 + il as u64;
            for n in [1, 1, 2, 31, 32, 1] {
                let cur = rows(&m, n, &mut seed);
                step(&m, il, &mut g, &mut st, &cur);
            }
        }
    });
}

// covers S27-R028
#[test]
fn a_1_shader_maths_has_the_cpu_bits() {
    let Some(vk) = device() else { return };
    let mut seed = 0x1234_5678_9abc_def1u64;
    let mut word = || {
        next(&mut seed);
        (seed >> 16) as u32
    };
    let mut a: Vec<f32> = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        20.0,
        88.0,
        89.0,
        -90.0,
        -104.0,
        f32::INFINITY,
        -f32::INFINITY,
        f32::NAN,
    ]
    .to_vec();
    // any bit pattern, then values where the mixer has them
    a.extend((0..200_000).map(|_| f32::from_bits(word())));
    a.extend((0..200_000).map(|_| (word() as f32 / u32::MAX as f32 - 0.5) * 60.0));
    // any divisor, small ones as the mixer has them, and ones from 2^100 up (as `silu` of a large negative value divides by)
    let mut b: Vec<f32> = (0..a.len())
        .map(|i| match i % 3 {
            0 => f32::from_bits(word()),
            1 => (word() as f32 / u32::MAX as f32) * 8.0 + 0.5,
            _ => f32::from_bits(0x7180_0000 + word() % 0x0E00_0000),
        })
        .collect();
    for i in 0..1000u16 {
        let x = -87.4 - 1.3 * f32::from(i) / 1000.0;
        a.push(x);
        b.push(1.0 + (-x).exp());
    }
    let got = math_probe(&vk, &a, &b).unwrap();
    let normal = |v: f32| v == 0.0 || v.is_nan() || v.is_infinite() || v.abs() > 1e-37;
    let names = ["expf", "logf", "sqrt", "divide"];
    let mut bad = [0usize; 4];
    let mut first = [String::new(), String::new(), String::new(), String::new()];
    for (i, (&x, &y)) in a.iter().zip(&b).enumerate() {
        if x.is_subnormal() || y.is_subnormal() {
            continue;
        }
        let want = [x.exp(), x.ln(), x.sqrt(), x / y];
        for (f, &w) in want.iter().enumerate() {
            // results and, for the quotient, operands near the ends of the range are outside the requirement
            if !normal(w) || (f == 3 && !normal(y)) || w.is_subnormal() {
                continue;
            }
            let r = got[4 * i + f];
            if r.to_bits() != w.to_bits() && !(r.is_nan() && w.is_nan()) {
                bad[f] += 1;
                if first[f].is_empty() {
                    first[f] = format!("{}({x:e}, {y:e}) = {r:e}, CPU {w:e}", names[f]);
                }
            }
        }
    }
    assert_eq!(bad, [0; 4], "{first:?}");
}

// covers S27-R029, S27-R030
#[test]
fn b_mixer_of_two_heads_has_the_cpu_bits() {
    // the fixture's four GDP blocks
    run_blocks(&common::tiny_nemochonk_q8(7), &[0, 1, 3, 5], 0.0);
}

// covers S27-R029
#[test]
fn c_mixer_of_the_real_head_count_has_the_cpu_bits() {
    run_blocks(&common::tiny_nemochonk_gdp_heads(11, 24), &[0], 0.0);
}

// covers S27-R029
#[test]
fn d_a_decay_floor_has_the_cpu_bits() {
    run_blocks(&common::tiny_nemochonk_q8(13), &[0], -0.25);
}

// covers S27-R030
#[test]
fn e_a_cpu_state_moved_to_the_card_continues_with_the_cpu_bits() {
    with_bytes(&common::tiny_nemochonk_q8(17), |set| {
        let m = NemoChonk::load(set).unwrap();
        let Some(vk) = device() else { return };
        let mut g = GdpGraph::new(vk, &m.gdp_block(0).unwrap(), &m.hp).unwrap();
        let mut st = zero_state(&m);
        let mut seed = 5;
        m.gdp_mix_reference(0, &mut st, &rows(&m, 9, &mut seed))
            .unwrap();
        g.set_state(&st).unwrap();
        step(&m, 0, &mut g, &mut st, &rows(&m, 3, &mut seed));
    });
}

// covers S27-R031
#[test]
fn f_what_the_graph_does_not_take_is_refused() {
    with_bytes(&common::tiny_nemochonk_q8(3), |set| {
        let m = NemoChonk::load(set).unwrap();
        let Some(vk) = device() else { return };
        let mut g = GdpGraph::new(vk, &m.gdp_block(0).unwrap(), &m.hp).unwrap();
        with_bytes(&common::tiny_nemochonk_with(3, &[]), |set| {
            let f32s = NemoChonk::load(set).unwrap();
            let Some(vk) = device() else { return };
            let e = GdpGraph::new(vk, &f32s.gdp_block(0).unwrap(), &f32s.hp)
                .err()
                .unwrap();
            assert!(e.to_string().contains("Q8_0"), "{e}");
        });
        assert!(g.run(&[]).is_err());
        assert!(g.run(&vec![0.0; 33 * m.hp.n_embd]).is_err());
        assert!(g.run(&vec![0.0; m.hp.n_embd + 32]).is_err());
        if let Ok(vk) = Vulkan::new_without_float64() {
            let e = GdpGraph::new(vk, &m.gdp_block(0).unwrap(), &m.hp)
                .err()
                .unwrap();
            assert!(e.to_string().contains("double precision"), "{e}");
        }
    });
}

// Outside the requirements: the shaders set no denormal mode. By hand, to know what the card does.
#[test]
#[ignore = "subnormal state values: the shaders set no denormal mode"]
fn g_a_subnormal_state_has_the_cpu_bits() {
    with_bytes(&common::tiny_nemochonk_q8(19), |set| {
        let m = NemoChonk::load(set).unwrap();
        let Some(vk) = device() else { return };
        let mut g = GdpGraph::new(vk, &m.gdp_block(0).unwrap(), &m.hp).unwrap();
        let mut st = zero_state(&m);
        st.s.iter_mut()
            .for_each(|v| *v = f32::from_bits(0x0000_1234));
        g.set_state(&st).unwrap();
        step(&m, 0, &mut g, &mut st, &rows(&m, 2, &mut 7));
    });
}
