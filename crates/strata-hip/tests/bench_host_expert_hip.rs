//! Hand-run microbenchmark: the expert-indexed native matvec reading its weights from pinned host memory
//! versus video memory. Not part of the default suite (`#[ignore]`).

#![allow(missing_docs)]

mod common;
use common::hip_or_skip_device_named;
use std::time::Instant;
use strata_gguf::GgmlType;
use strata_hip::Hip;

fn elapsed(
    hip: &Hip,
    kind: GgmlType,
    weights: &strata_hip::Buffer,
    cols: usize,
    rows: usize,
    ntok: usize,
    reps: usize,
) -> (f64, f64) {
    let per = (cols / kind.block_elems()) * kind.block_bytes() * rows;
    let ids_host: Vec<i32> = (0..ntok as i32).collect();
    let ids = hip
        .buffer(
            &ids_host
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        )
        .unwrap();
    let x = strata_hip::f32_buffer_of(hip, &vec![1.0f32; cols]).unwrap();
    let y = strata_hip::f32_buffer(hip, ntok * rows).unwrap();
    let scratch = hip.alloc(Hip::q8_1_bytes(cols, 8) * 2).unwrap();
    hip.mmvq_ids(
        kind, weights, per, &x, true, &scratch, &ids, 1, 0, &y, cols, rows, ntok,
    )
    .unwrap();
    hip.sync().unwrap();
    let t = Instant::now();
    for _ in 0..reps {
        hip.mmvq_ids(
            kind, weights, per, &x, true, &scratch, &ids, 1, 0, &y, cols, rows, ntok,
        )
        .unwrap();
    }
    hip.sync().unwrap();
    let secs = t.elapsed().as_secs_f64();
    (secs, per as f64 * ntok as f64 * reps as f64 / secs / 1e9)
}

#[test]
#[ignore = "hand-run microbenchmark on a HIP device"]
fn host_and_device_expert_matvec_bandwidth() {
    let Some(hip) = hip_or_skip_device_named("host_and_device_expert_matvec_bandwidth") else {
        return;
    };
    let kind = GgmlType::Iq2S;
    let (cols, rows, ne, ntok, reps) = (2560usize, 640usize, 16usize, 10usize, 200usize);
    let per = (cols / kind.block_elems()) * kind.block_bytes() * rows;
    let data = vec![0u8; per * ne];
    let host = hip.buffer_host(&data).unwrap();
    let device = hip.buffer(&data).unwrap();
    let (ht, hgb) = elapsed(&hip, kind, &host, cols, rows, ntok, reps);
    let (dt, dgb) = elapsed(&hip, kind, &device, cols, rows, ntok, reps);
    println!(
        "IQ2_S {cols}x{rows} x {ntok} slots, {reps} reps: host {ht:.3}s {hgb:.1} GB/s, device {dt:.3}s {dgb:.1} GB/s"
    );
}
