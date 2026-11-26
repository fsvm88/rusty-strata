//! Hand-run probe of the matrix cores through the native Vulkan layer (ADR 0047): the cooperative-matrix shapes of the device and the
//! throughput of an f16 GEMM kernel in GLSL. `cargo test -p strata-vulkan --release --test coopmat_bench -- --ignored --nocapture`.
#![allow(missing_docs)]

use strata_vulkan::{Vulkan, shader};

#[test]
#[ignore = "needs a Vulkan device with cooperative matrices; hand-run"]
fn the_matrix_cores_reach_a_useful_rate_from_glsl() {
    let Ok(vk) = Vulkan::new() else {
        eprintln!("SKIP: no Vulkan device with cooperative matrices");
        return;
    };
    eprintln!(
        "device: {} | subgroup sizes {:?}",
        vk.name(),
        vk.subgroup_range()
    );
    for s in vk.coop_shapes().expect("shapes") {
        eprintln!(
            "coopmat {}x{}x{} A {:?} B {:?} C {:?} R {:?} saturating {}",
            s.m, s.n, s.k, s.types[0], s.types[1], s.types[2], s.types[3], s.saturating
        );
    }
    let Some(spv) = shader("gemm_f16_bench") else {
        eprintln!("SKIP: glslc was not available at build time");
        return;
    };
    let pipe = vk.pipeline(spv, 3, 12, Some(32)).expect("pipeline");
    for (m, n, k) in [
        (1024u32, 1024u32, 1024u32),
        (4096, 4096, 4096),
        (4096, 17408, 5120),
    ] {
        let a = vk.buffer(u64::from(m) * u64::from(k) * 2).expect("A");
        let b = vk.buffer(u64::from(k) * u64::from(n) * 2).expect("B");
        let c = vk.buffer(u64::from(m) * u64::from(n) * 4).expect("C");
        let mut pc = Vec::new();
        for v in [m, n, k] {
            pc.extend(v.to_le_bytes());
        }
        // f16 1.0 in both halves of the fill word
        let _ = vk
            .time_dispatches(
                &pipe,
                &[&a, &b, &c],
                &pc,
                [n / 64, m / 64, 1],
                2,
                Some(0x3C00_3C00),
            )
            .expect("warm");
        let iters = 10;
        let ns = vk
            .time_dispatches(
                &pipe,
                &[&a, &b, &c],
                &pc,
                [n / 64, m / 64, 1],
                iters,
                Some(0x3C00_3C00),
            )
            .expect("run");
        let flops = 2.0 * f64::from(m) * f64::from(n) * f64::from(k) * f64::from(iters);
        eprintln!(
            "gemm f16 {m}x{n}x{k}: {:.2} ms per call, {:.1} TFLOP/s",
            ns / 1e6 / f64::from(iters),
            flops / ns / 1e3
        );
        vk.free_buffer(a);
        vk.free_buffer(b);
        vk.free_buffer(c);
    }
    vk.free_pipeline(pipe);
}
