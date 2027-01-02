//! S27-R039: the constants of `strata-vulkan/shaders/expf_ggml.glsl`, read from the file into a Rust twin of the shader, give
//! `ops::expf_ggml`'s bits (what the CPU engine's `softmax` calls). That the card does the same operations with the same bits
//! is `strata-vulkan/tests/nemochonk_block_graph.rs`'s to show.
#![allow(missing_docs)]
use strata_engine::ops::expf_ggml;

const GLSL: &str = include_str!("../../strata-vulkan/shaders/expf_ggml.glsl");

fn word(name: &str) -> f32 {
    let decl = format!("const uint {name} = 0x");
    let at = GLSL
        .find(&decl)
        .unwrap_or_else(|| panic!("{name} is not in expf_ggml.glsl"));
    let rest = &GLSL[at + decl.len()..];
    f32::from_bits(u32::from_str_radix(&rest[..rest.find('u').unwrap()], 16).unwrap())
}

fn twin() -> impl Fn(f32) -> f32 {
    let [r, log2e, hi, lo, t1a, t1c, t2a, t2b, j1] = [
        "GG_R",
        "GG_LOG2E",
        "GG_LN2_HI",
        "GG_LN2_LO",
        "GG_T1A",
        "GG_T1C",
        "GG_T2A",
        "GG_T2B",
        "GG_J1",
    ]
    .map(word);
    move |x| {
        let z = x.mul_add(log2e, r);
        let n = z - r;
        let b = (-n).mul_add(lo, (-n).mul_add(hi, x));
        let e = z.to_bits() << 23;
        let k = f32::from_bits(e.wrapping_add(0x3f80_0000));
        let u = b * b;
        let t1 = t1a.mul_add(b, t1c);
        let t2 = t2a.mul_add(b, t2b);
        let j = t1.mul_add(u, t2).mul_add(u, j1 * b);
        let far = n.abs() > 126.0;
        if !far {
            return j.mul_add(k, k);
        }
        let g = if n <= 0.0 { 0x8200_0000u32 } else { 0 };
        let s1 = f32::from_bits(g.wrapping_add(0x7f00_0000));
        if n.abs() > 192.0 {
            return s1 * s1;
        }
        let s2 = f32::from_bits(e.wrapping_sub(g));
        s2.mul_add(j, s2) * s1
    }
}

#[test]
fn the_shader_constants_give_the_cpu_functions_bits() {
    let twin = twin();
    // every 9973rd bit pattern, and the neighbourhood of the branches
    let spread = (0..=u32::MAX).step_by(9973).map(f32::from_bits);
    let edges = [
        -200.0f32, -133.1, -126.5, -104.0, -87.4, -0.0, 0.0, 87.4, 133.1,
    ];
    let near = edges
        .iter()
        .flat_map(|e| (-2000..2000).map(move |i| e + i as f32 * 1e-3));
    for x in spread.chain(near) {
        let (got, want) = (twin(x), expf_ggml(x));
        assert!(
            got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()),
            "{x:e}: {got:e}, CPU {want:e}"
        );
    }
}
