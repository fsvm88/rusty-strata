//! The first rust-gpu kernels against their GLSL twins on the same buffers (ADR 0061): the same arithmetic order, so
//! they are checked bit-for-bit where the operations are exact and within a few ulps for the transcendentals.
#![allow(
    missing_docs,
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::if_same_then_else,
    clippy::chunks_exact_to_as_chunks,
    clippy::excessive_precision,
    clippy::single_element_loop
)]
mod common;
use common::{Rng, buf, device, floats, pc};
use strata_vulkan::{Bind, Buffer, Vulkan, rust_shader, shader};

fn run(
    vk: &Vulkan,
    name: &str,
    rust: bool,
    bufs: &[&Buffer],
    out_len: &[(usize, usize)],
    push: &[u8],
    groups: [u32; 3],
    sg: Option<u32>,
) -> Vec<Vec<f32>> {
    let spv = if rust {
        rust_shader(name)
    } else {
        shader(name)
    }
    .unwrap_or_else(|| panic!("shader {name}"));
    let pipe = if rust {
        vk.pipeline_named(name, spv, bufs.len() as u32, push.len() as u32, sg)
            .expect("rust pipeline")
    } else {
        vk.pipeline(spv, bufs.len() as u32, push.len() as u32, sg)
            .expect("glsl pipeline")
    };
    let binds: Vec<_> = bufs.iter().map(|b| Bind::all(b)).collect();
    let mut rec = vk.record().unwrap();
    vk.dispatch(&mut rec, &pipe, &binds, push, groups).unwrap();
    vk.finish(&rec).unwrap();
    vk.submit(&rec).unwrap();
    let out = out_len
        .iter()
        .map(|&(i, len)| {
            let b = vk.download(bufs[i], (len * 4) as u64).unwrap();
            floats(&b)
        })
        .collect();
    vk.free_recorder(rec);
    vk.free_pipeline(pipe);
    out
}

fn close(a: &[f32], b: &[f32], tol: f32) {
    assert_eq!(a.len(), b.len());
    let m = a
        .iter()
        .zip(b)
        .fold(0.0f32, |m, (x, y)| m.max((x - y).abs() / y.abs().max(1e-6)));
    assert!(m <= tol, "worst relative diff {m} > {tol}: {a:?} vs {b:?}");
}

#[test]
fn rust_rmsnorm_matches_glsl() {
    let Some(vk) = device() else { return };
    let mut rng = Rng(11);
    for (n, rows) in [(512usize, 1usize), (5120, 3), (1000, 2)] {
        let x = rng.vec(n * rows, 4.0);
        let g = rng
            .vec(n, 1.0)
            .iter()
            .map(|v| 0.5 + v.abs())
            .collect::<Vec<_>>();
        let bx = buf(&vk, &x);
        let bg = buf(&vk, &g);
        let by = vk.buffer((n * rows * 4) as u64).unwrap();
        let by2 = vk.buffer((n * rows * 4) as u64).unwrap();
        let push = pc(&[n as u32, rows as u32, 1e-6f32.to_bits()]);
        let glsl = run(
            &vk,
            "rmsnorm",
            false,
            &[&bx, &bg, &by],
            &[(2, n * rows)],
            &push,
            [rows as u32, 1, 1],
            None,
        );
        let rust = run(
            &vk,
            "rmsnorm",
            true,
            &[&bx, &bg, &by2],
            &[(2, n * rows)],
            &push,
            [rows as u32, 1, 1],
            None,
        );
        close(&rust[0], &glsl[0], 1e-6);
        for b in [bx, bg, by, by2] {
            vk.free_buffer(b);
        }
    }
}

#[test]
fn rust_add_silu_sigmoid_match_glsl() {
    let Some(vk) = device() else { return };
    let mut rng = Rng(23);
    for n in [1usize, 7, 64, 257, 4096] {
        let a = rng.vec(n, 3.0);
        let b = rng.vec(n, 2.0);
        let ba = buf(&vk, &a);
        let bb = buf(&vk, &b);
        let bo1 = vk.buffer((n * 4) as u64).unwrap();
        let bo2 = vk.buffer((n * 4) as u64).unwrap();
        let push = pc(&[n as u32]);
        let g = (n as u32).div_ceil(64);
        let glsl = run(
            &vk,
            "add",
            false,
            &[&ba, &bb, &bo1],
            &[(2, n)],
            &push,
            [g, 1, 1],
            None,
        );
        let rust = run(
            &vk,
            "add",
            true,
            &[&ba, &bb, &bo2],
            &[(2, n)],
            &push,
            [g, 1, 1],
            None,
        );
        close(&rust[0], &glsl[0], 0.0);
        for name in ["silu_mul"] {
            let glsl = run(
                &vk,
                name,
                false,
                &[&ba, &bb, &bo1],
                &[(2, n)],
                &push,
                [g, 1, 1],
                None,
            );
            let rust = run(
                &vk,
                name,
                true,
                &[&ba, &bb, &bo2],
                &[(2, n)],
                &push,
                [g, 1, 1],
                None,
            );
            close(&rust[0], &glsl[0], 1e-6);
        }
        // sigmoid_gate: binding 0 is in/out. Copy `a` into both.
        let bo1c = buf(&vk, &a);
        let bo2c = buf(&vk, &a);
        let glsl = run(
            &vk,
            "sigmoid_gate",
            false,
            &[&bo1c, &bb],
            &[(0, n)],
            &push,
            [g, 1, 1],
            None,
        );
        let rust = run(
            &vk,
            "sigmoid_gate",
            true,
            &[&bo2c, &bb],
            &[(0, n)],
            &push,
            [g, 1, 1],
            None,
        );
        close(&rust[0], &glsl[0], 1e-6);
        for x in [ba, bb, bo1, bo2, bo1c, bo2c] {
            vk.free_buffer(x);
        }
    }
}

#[test]
fn rust_argmax_matches_glsl() {
    let Some(vk) = device() else { return };
    let mut rng = Rng(31);
    for n in [1usize, 17, 1024, 2048, 10000] {
        let mut x = rng.vec(n, 1.0);
        if n > 2 {
            x[n / 2] = 5.0;
        }
        let bx = buf(&vk, &x);
        let bo1 = vk.buffer(4).unwrap();
        let bo2 = vk.buffer(4).unwrap();
        let push = pc(&[n as u32]);
        run(
            &vk,
            "argmax_f32",
            false,
            &[&bx, &bo1],
            &[],
            &push,
            [1, 1, 1],
            None,
        );
        run(
            &vk,
            "argmax_f32",
            true,
            &[&bx, &bo2],
            &[],
            &push,
            [1, 1, 1],
            None,
        );
        let raw1 = vk.download(&bo1, 4).unwrap();
        let raw2 = vk.download(&bo2, 4).unwrap();
        assert_eq!(raw1, raw2, "n={n}");
        vk.free_buffer(bx);
        vk.free_buffer(bo1);
        vk.free_buffer(bo2);
    }
}
