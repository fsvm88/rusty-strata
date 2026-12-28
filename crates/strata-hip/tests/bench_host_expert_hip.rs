//! Hand-run microbenchmark: the expert-indexed native matvec reading its weights from pinned host memory
//! versus video memory. Not part of the default suite (`#[ignore]`).

#![allow(missing_docs)]
#![allow(unsafe_code)] // tests call the ADR 0060 unsafe boundary APIs with the documented contracts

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
    // SAFETY: the host ids are `0..ntok`, inside the `ne`-expert weight buffer, and all buffers match the shape.
    unsafe {
        hip.mmvq_ids(
            kind, weights, per, &x, true, &scratch, &ids, 1, 0, &y, cols, rows, ntok,
        )
        .unwrap();
    }
    hip.sync().unwrap();
    let t = Instant::now();
    for _ in 0..reps {
        // SAFETY: as above, with the same valid ids and buffers.
        unsafe {
            hip.mmvq_ids(
                kind, weights, per, &x, true, &scratch, &ids, 1, 0, &y, cols, rows, ntok,
            )
            .unwrap();
        }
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

#[test]
#[ignore = "hand-run microbenchmark on a HIP device"]
fn exact_pair_kernel_host_and_device_bandwidth() {
    use strata_hip::RowSel;
    let Some(hip) = hip_or_skip_device_named("exact_pair_kernel_host_and_device_bandwidth") else {
        return;
    };
    let kind = GgmlType::Iq2Xs;
    let (cols, rows, ne, ntok0, reps) = (2560usize, 640usize, 32usize, 10usize, 300usize);
    let per = (cols / kind.block_elems()) * kind.block_bytes() * rows;
    let mut data = vec![0u8; per * ne * 2];
    let mut s = 12345u32;
    for b in data.iter_mut() {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        *b = (s >> 24) as u8;
    }
    for ntok in [1usize, 2, 4, ntok0] {
        let ids_host: Vec<i32> = (0..ntok as i32).collect();
        let ids = hip
            .buffer(
                &ids_host
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>(),
            )
            .unwrap();
        let x = strata_hip::f32_buffer_of(&hip, &vec![0.5f32; cols]).unwrap();
        let qd = hip.alloc(cols / 256 * 4).unwrap();
        let qs = hip.alloc(cols).unwrap();
        hip.quantize_q8_k(&x, &qd, &qs, cols).unwrap();
        let y1 = strata_hip::f32_buffer(&hip, ntok * rows).unwrap();
        let y2 = strata_hip::f32_buffer(&hip, ntok * rows).unwrap();
        for (name, host) in [("host", true), ("device", false)] {
            let w1 = if host {
                hip.buffer_host(&data[..per * ne]).unwrap()
            } else {
                hip.buffer(&data[..per * ne]).unwrap()
            };
            let w2 = if host {
                hip.buffer_host(&data[per * ne..]).unwrap()
            } else {
                hip.buffer(&data[per * ne..]).unwrap()
            };
            // SAFETY: `ids` holds the host ids `0..ntok` (within the 32-expert stacks) and the table-free selection
            // reads expert rows `per` bytes apart inside both live weight buffers.
            let sel = unsafe { RowSel::rows(ntok, 0, 0, rows).with_experts(&ids, 0, 1, per) };
            for r in 0..2 {
                let t = Instant::now();
                let n = if r == 0 { 20 } else { reps };
                for _ in 0..n {
                    // SAFETY: `sel` satisfies its contract for both weight buffers and the pair buffers are sized.
                    unsafe {
                        hip.matvec_q8k_pair_rows(
                            kind,
                            (&w1, &w2),
                            (&qd, &qs),
                            (&y1, &y2),
                            cols,
                            rows,
                            (&sel, &sel),
                        )
                        .unwrap();
                    }
                }
                hip.sync().unwrap();
                let secs = t.elapsed().as_secs_f64();
                if r == 1 {
                    let bytes = 2.0 * per as f64 * ntok as f64 * n as f64;
                    println!(
                        "exact pair {name}: {:.1} us per launch, {:.1} GB/s",
                        secs / n as f64 * 1e6,
                        bytes / secs / 1e9
                    );
                }
            }
        }
    }
}
