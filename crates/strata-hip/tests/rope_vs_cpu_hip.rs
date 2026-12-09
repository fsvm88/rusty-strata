//! The HIP rotary kernels' cosine and sine against the CPU engine's `rope_pair_cos_sin`, bit for bit.
//!
//! With the input pair (1, 0) a kernel's two outputs are `fma(1, c, -(0 * s)) = c` and `fma(1, s, 0 * c) = s`, so the output
//! is exactly the device's (cos, sin) of each pair's angle. The CPU side is the engine's host `cos`/`sin`. The device's own
//! `cosf`/`sinf` differ from the host libm's in the last bit for about one value in seven, which is why the kernels read a
//! host-made table; these tests pin that: every position the models use, single-token and row-batched launches, two rotate
//! lengths sharing the table cache, and a change of scaling in between (the cache must not serve the old angles).
#![allow(missing_docs)]

mod common;
use common::hip_or_skip;
use strata_engine::rope::{RopeScaling, RopeScalingArgs, RopeScalingType, rope_pair_cos_sin};
use strata_hip::{Buffer, Hip};

const HD: usize = 128;

/// A head whose first `n_rot / 2` values are 1 and the rest 0, `rows` times.
fn probe(hip: &Hip, n_rot: usize, rows: usize) -> Buffer {
    let mut x = vec![0f32; HD * rows];
    for r in 0..rows {
        x[r * HD..r * HD + n_rot / 2].fill(1.0);
    }
    hip.buffer(&x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())
        .expect("x")
}

fn floats(hip: &Hip, b: &Buffer, n: usize) -> Vec<f32> {
    hip.download(b, n * 4)
        .expect("download")
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

/// The number of (cos, sin) values of `rows` positions from `pos0` that differ from the CPU's, and the first one.
fn diff(
    got: &[f32],
    scaling: &RopeScaling,
    n_rot: usize,
    pos0: u32,
    rows: usize,
) -> (usize, String) {
    let (mut bad, mut first) = (0, String::new());
    for r in 0..rows {
        let want = rope_pair_cos_sin(n_rot, pos0 + r as u32, scaling, None);
        for (i, &(c, s)) in want.iter().enumerate() {
            for (name, g, w) in [
                ("cos", got[r * HD + i], c),
                ("sin", got[r * HD + i + n_rot / 2], s),
            ] {
                if g.to_bits() != w.to_bits() {
                    bad += 1;
                    if first.is_empty() {
                        first = format!(
                            "pos {} pair {i} {name}: device {g:e}, cpu {w:e}",
                            pos0 + r as u32
                        );
                    }
                }
            }
        }
    }
    (bad, first)
}

fn theta_scale(scaling: &RopeScaling, n_rot: usize) -> f32 {
    (scaling.freq_base as f32).powf(-2.0 / n_rot as f32)
}

/// Single-token launches at every position of a long context.
fn single_token(hip: &Hip, scaling: &RopeScaling, n_rot: usize, positions: u32) -> (usize, String) {
    let (xb, out) = (probe(hip, n_rot, 1), hip.alloc(HD * 4).expect("out"));
    let (mut bad, mut first) = (0, String::new());
    for pos in 0..positions {
        hip.rope(
            &xb,
            1,
            HD,
            n_rot,
            pos,
            theta_scale(scaling, n_rot),
            false,
            &out,
        )
        .expect("rope");
        let (b, f) = diff(&floats(hip, &out, HD), scaling, n_rot, pos, 1);
        bad += b;
        if first.is_empty() {
            first = f;
        }
    }
    (bad, first)
}

/// Row-batched launches (a prompt chunk) at several start positions and chunk sizes.
fn row_batched(hip: &Hip, scaling: &RopeScaling, n_rot: usize) -> (usize, String) {
    let (mut bad, mut first) = (0, String::new());
    for rows in [2usize, 3, 16] {
        let (xb, out) = (
            probe(hip, n_rot, rows),
            hip.alloc(HD * rows * 4).expect("out"),
        );
        for pos0 in [0usize, 1, 7, 64, 1000, 2040] {
            hip.rope_rows(
                &xb,
                1,
                HD,
                n_rot,
                pos0,
                theta_scale(scaling, n_rot),
                false,
                &out,
                rows,
            )
            .expect("rope_rows");
            let (b, f) = diff(
                &floats(hip, &out, HD * rows),
                scaling,
                n_rot,
                pos0 as u32,
                rows,
            );
            bad += b;
            if first.is_empty() {
                first = f;
            }
        }
    }
    (bad, first)
}

fn scalings() -> Vec<(&'static str, RopeScaling)> {
    let file = RopeScaling::unscaled(1_000_000.0);
    let args = |kind, factor| RopeScalingArgs {
        kind: Some(kind),
        factor: Some(factor),
        orig_ctx: Some(4096.0),
        ..RopeScalingArgs::default()
    };
    vec![
        ("base 1e6", file),
        ("base 1e4", RopeScaling::unscaled(10_000.0)),
        (
            "linear x4",
            args(RopeScalingType::Linear, 4.0)
                .resolve(&file)
                .expect("linear"),
        ),
        (
            "yarn x8",
            args(RopeScalingType::Yarn, 8.0)
                .resolve(&file)
                .expect("yarn"),
        ),
    ]
}

#[test]
fn the_device_cos_and_sin_of_every_rope_angle_are_the_cpu_engines() {
    let Some(hip) = hip_or_skip() else { return };
    for (name, scaling) in scalings() {
        // the device runs under this scaling (a model load sets it the same way)
        hip.resolve_rope(&scaling).expect("scaling");
        for n_rot in [128usize, 64] {
            let (bad, first) = single_token(&hip, &scaling, n_rot, 2100);
            assert_eq!(
                bad, 0,
                "{name}, n_rot {n_rot}, one token per launch: {first}"
            );
            let (bad, first) = row_batched(&hip, &scaling, n_rot);
            assert_eq!(bad, 0, "{name}, n_rot {n_rot}, row-batched: {first}");
        }
    }
}

/// Two rotate lengths alternate at the same position (as a model with partial rotation does per layer), then the scaling
/// changes: neither the second table nor the first scaling's table may be served.
#[test]
fn the_table_cache_keeps_rotate_lengths_apart_and_follows_a_scaling_change() {
    let Some(hip) = hip_or_skip() else { return };
    let all = scalings();
    let (_, a) = all[0];
    let (_, b) = all[3];
    hip.resolve_rope(&a).expect("scaling a");
    let out = hip.alloc(HD * 4).expect("out");
    let (x128, x64) = (probe(&hip, 128, 1), probe(&hip, 64, 1));
    for pos in [5u32, 6, 6, 7] {
        for (n_rot, x) in [(128usize, &x128), (64, &x64), (128, &x128)] {
            hip.rope(x, 1, HD, n_rot, pos, theta_scale(&a, n_rot), false, &out)
                .expect("rope");
            let (bad, first) = diff(&floats(&hip, &out, HD), &a, n_rot, pos, 1);
            assert_eq!(bad, 0, "pos {pos} n_rot {n_rot}: {first}");
        }
    }
    hip.resolve_rope(&b).expect("scaling b");
    hip.rope(&x128, 1, HD, 128, 6, theta_scale(&b, 128), false, &out)
        .expect("rope");
    let (bad, first) = diff(&floats(&hip, &out, HD), &b, 128, 6, 1);
    assert_eq!(
        bad, 0,
        "after the scaling changed (the cached table of pos 6 was the old scaling's): {first}"
    );
}

// covers S19-R154
/// Row-batched launches of shrinking, growing and repeated sizes at the same and at new start positions share one table
/// per shape class (the prompt's tail chunk sizes): every launch gets its own positions' angles. That no launch allocates
/// once the largest size was seen is checked at the engine level
/// (`a_governed_load_is_warmed_up_and_its_requests_allocate_nothing_late`).
#[test]
fn row_tables_serve_any_size_from_one_buffer_and_stay_exact() {
    let Some(hip) = hip_or_skip() else { return };
    let scaling = RopeScaling::unscaled(1_000_000.0);
    hip.resolve_rope(&scaling).expect("scaling");
    let n_rot = 128;
    let big = 40;
    let (xb, out) = (
        probe(&hip, n_rot, big),
        hip.alloc(HD * big * 4).expect("out"),
    );
    let run = |pos0: usize, rows: usize| {
        hip.rope_rows(
            &xb,
            1,
            HD,
            n_rot,
            pos0,
            theta_scale(&scaling, n_rot),
            false,
            &out,
            rows,
        )
        .expect("rope_rows");
        let (bad, first) = diff(
            &floats(&hip, &out, HD * rows),
            &scaling,
            n_rot,
            pos0 as u32,
            rows,
        );
        assert_eq!(bad, 0, "pos0 {pos0} rows {rows}: {first}");
    };
    run(0, big);
    for (pos0, rows) in [
        (0, 7),
        (0, big),
        (40, 33),
        (40, 2),
        (73, 39),
        (0, 5),
        (1000, 17),
        (1000, 17),
    ] {
        run(pos0, rows);
    }
}
