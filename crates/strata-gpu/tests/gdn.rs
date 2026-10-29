//! Device gated delta-net step against `strata_engine::deltanet::delta_step` over a multi-step sequence
//! (spec S11-R013; tolerance 1e-4 norm-wise relative, checked on every step's output and on the whole state).

mod common;

use common::{Rng, gpu_or_skip, rel_err};
use strata_engine::deltanet::{LinearShape, delta_step};
use strata_gpu::GdnStep;

// covers S11-R013
#[test]
fn gdn_step_matches_cpu_delta_step_over_a_sequence() {
    let Some(gpu) = gpu_or_skip("gdn_step_matches_cpu_delta_step_over_a_sequence") else {
        return;
    };
    let shapes = [
        LinearShape {
            conv_kernel: 4,
            head_dim: 16,
            n_k_heads: 2,
            n_v_heads: 4,
        },
        LinearShape {
            conv_kernel: 4,
            head_dim: 64,
            n_k_heads: 4,
            n_v_heads: 8,
        },
        LinearShape {
            conv_kernel: 4,
            head_dim: 128,
            n_k_heads: 16,
            n_v_heads: 32,
        },
    ];
    let steps = 24;
    let eps = 1e-6f32;
    for (i, shape) in shapes.iter().enumerate() {
        let seed = 300 + i as u64;
        let mut rng = Rng::new(seed);
        let mut cpu = shape.new_state();
        for v in cpu.s.iter_mut() {
            *v = 0.05 * rng.unit();
        }
        let gdn = GdnStep::new(&gpu, *shape, eps, &cpu).expect("gdn step");
        let (kd, vd) = (shape.key_dim(), shape.value_dim());
        let conv_len = 2 * kd + vd;
        let mut worst_out = 0f64;
        let mut worst_state = 0f64;
        for t in 0..steps {
            let conv: Vec<f32> = (0..conv_len).map(|_| 0.5 * rng.unit()).collect();
            // log decay in (-0.3, 0], beta in (0, 1) as sigmoid of a random value
            let g: Vec<f32> = (0..shape.n_v_heads)
                .map(|_| -0.15 * (rng.unit() + 1.0))
                .collect();
            let beta: Vec<f32> = (0..shape.n_v_heads)
                .map(|_| 1.0 / (1.0 + (-2.0 * rng.unit()).exp()))
                .collect();

            let mut want = vec![0f32; vd];
            delta_step(shape, &mut cpu, &conv, &g, &beta, eps, &mut want);
            let got = gdn.step(&gpu, &conv, &g, &beta).expect("step");
            let err_out = rel_err(&got, &want);
            let err_state = rel_err(&gdn.read_state(&gpu).expect("state"), &cpu.s);
            worst_out = worst_out.max(err_out);
            worst_state = worst_state.max(err_state);
            assert!(
                err_out < 1e-4 && err_state < 1e-4,
                "gdn dk={} step {t} (seed {seed}): output rel err {err_out:e}, state rel err {err_state:e}",
                shape.head_dim
            );
        }
        eprintln!(
            "gdn dk={} nk={} nv={}: {steps} steps, worst output rel err {worst_out:e}, worst state rel err {worst_state:e}",
            shape.head_dim, shape.n_k_heads, shape.n_v_heads
        );
    }
}
