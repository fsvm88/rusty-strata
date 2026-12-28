//! `round_act` rust-gpu kernel against the CPU's F16/BF16 reference conversions.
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
use common::{Rng, buf, device, floats};
use strata_vulkan::{Bind, rust_shader};

#[test]
fn round_act_matches_cpu() {
    let Some(vk) = device() else { return };
    let spv = rust_shader("round_act::round_act").expect("rust shader");
    let pipe = vk
        .pipeline_named("round_act::round_act", spv, 2, 16, None)
        .expect("pipeline");
    let mut rng = Rng(77);
    // Includes a wide range of exponents, subnormals, values near the f16 overflow boundary and signed zeros.
    let mut x: Vec<f32> = vec![
        0.0,
        -0.0,
        1.0,
        -1.0,
        65504.0,
        65519.0,
        65520.0,
        1e-8,
        -1e-8,
        3.4028235e38,
        1.17549435e-38,
    ];
    x.extend((0..1000).map(|_| rng.unit() * 100.0));
    x.extend((0..1000).map(|_| rng.unit() * 1e-4));
    x.extend((0..500).map(|_| rng.unit() * 1e5));
    let n = x.len();
    let bx = buf(&vk, &x);
    for (mode, want) in [
        (
            0u32,
            x.iter()
                .map(|&v| {
                    if v == 0.0 {
                        v
                    } else {
                        strata_gguf::f16_to_f32(strata_gguf::f32_to_f16(v))
                    }
                })
                .collect::<Vec<f32>>(),
        ),
        (
            1u32,
            x.iter()
                .map(|&v| {
                    let u = v.to_bits();
                    let r = (u.wrapping_add(0x7FFF).wrapping_add((u >> 16) & 1)) & 0xFFFF_0000;
                    f32::from_bits(r)
                })
                .collect::<Vec<f32>>(),
        ),
    ] {
        let by = vk.buffer((n * 4) as u64).unwrap();
        let mut push = Vec::new();
        push.extend_from_slice(&(n as u32).to_le_bytes());
        push.extend_from_slice(&mode.to_le_bytes());
        push.extend_from_slice(&0u32.to_le_bytes());
        push.extend_from_slice(&0u32.to_le_bytes());
        let mut rec = vk.record().unwrap();
        vk.dispatch(
            &mut rec,
            &pipe,
            &[Bind::all(&bx), Bind::all(&by)],
            &push,
            [(n as u32).div_ceil(64), 1, 1],
        )
        .unwrap();
        vk.finish(&rec).unwrap();
        vk.submit(&rec).unwrap();
        let got = floats(&vk.download(&by, (n * 4) as u64).unwrap());
        for i in 0..n {
            assert_eq!(
                got[i].to_bits(),
                want[i].to_bits(),
                "mode {mode} x={} got={} want={}",
                x[i],
                got[i],
                want[i]
            );
        }
        vk.free_recorder(rec);
        vk.free_buffer(by);
    }
    vk.free_buffer(bx);
    vk.free_pipeline(pipe);
}
