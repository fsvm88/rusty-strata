//! ADR 0060 D3: the CPU expert pool's device join has one wait decision and one status word.
//!
//! The old kernels polled the publication flag independently in every workgroup and let only block 0 write the error word,
//! so a publication near the deadline could make some workgroups include the CPU result and others omit it without any
//! error. These tests pin the stream-ordered wait-then-combine contract: `0` includes the result, `1` is a device timeout,
//! `2` is a CPU-job failure, and every output agrees with the status.
//!
//! Host publications/clears go through a second `Hip` handle: its stream is idle, so `host_write_f32` and `host_read_f32`
//! touch the shared pinned coherent cell without waiting for the join queued on the first handle's stream. (The model's
//! host code writes the cell directly; this keeps the test on the safe API.)
#![allow(missing_docs)]

mod common;
use common::hip_or_skip;

use std::thread;
use std::time::{Duration, Instant};

use strata_hip::{Buffer, Hip};

const INCLUDE: u32 = 0;
const TIMEOUT: u32 = 1;
const CPU_FAILED: u32 = 2;

fn cell(hip: &Hip, n: usize) -> Buffer {
    // `n` result values, then the flag word, then the status word (the layout of `Hip::cpu_join`).
    hip.buffer_host_coherent((n + 2) * 4).unwrap()
}

fn write_word(host: &Hip, cell: &Buffer, at: usize, value: u32) {
    host.host_write_f32(cell, at, &[f32::from_bits(value)])
        .unwrap();
}

fn read_word(host: &Hip, cell: &Buffer, at: usize) -> u32 {
    host.host_read_f32(cell, at, 1).unwrap()[0].to_bits()
}

fn write_y(host: &Hip, cell: &Buffer, y: &[f32]) {
    host.host_write_f32(cell, 0, y).unwrap();
}

/// Writes `y` and then publishes `want` into the flag, as a CPU worker does (`y` first, flag last).
fn publish(host: &Hip, cell: &Buffer, y: &[f32], want: u32) {
    write_y(host, cell, y);
    write_word(host, cell, y.len(), want);
}

/// Prepares a cell before a launch: results, status, then flag.
fn prepare(host: &Hip, cell: &Buffer, y: &[f32], flag: u32, err: u32) {
    write_y(host, cell, y);
    write_word(host, cell, y.len() + 1, err);
    write_word(host, cell, y.len(), flag);
}

/// The host clearing contract for a new generation: only while the stream is idle (after the previous join was consumed).
fn clear(host: &Hip, cell: &Buffer, n: usize) {
    write_word(host, cell, n + 1, INCLUDE);
    write_word(host, cell, n, 0);
}

fn read_cell(hip: &Hip, cell: &Buffer, n: usize) -> (u32, u32) {
    let words = hip.host_read_f32(cell, 0, n + 2).unwrap();
    (words[n].to_bits(), words[n + 1].to_bits())
}

fn upload(hip: &Hip, data: &[f32]) -> Buffer {
    let b = hip.alloc(data.len() * 4).unwrap();
    hip.upload_f32(&b, data).unwrap();
    b
}

fn assert_bits(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert_eq!(g.to_bits(), w.to_bits(), "{what}: element {i}");
    }
}

// covers ADR 0060 D3
#[test]
fn cpu_join_publication_before_deadline_includes_every_output_over_256() {
    let Some(hip) = hip_or_skip() else { return };
    let host = Hip::open().unwrap();
    let n = 300; // more than one 256-thread workgroup
    let init: Vec<f32> = (0..n).map(|i| i as f32 * 0.25).collect();
    let y: Vec<f32> = (0..n).map(|i| (i as f32 + 1.0) * 0.5).collect();
    let a = upload(&hip, &init);
    let cell = cell(&hip, n);
    let want = 11;
    prepare(&host, &cell, &y, want, INCLUDE);
    hip.cpu_join(&a, &cell, want, n).unwrap();
    let (flag, err) = read_cell(&hip, &cell, n);
    assert_eq!(flag, want);
    assert_eq!(err, INCLUDE, "a published CPU result must report success");
    let want_out: Vec<f32> = init.iter().zip(&y).map(|(a, y)| a + y).collect();
    assert_bits(
        &hip.download_f32(&a, n).unwrap(),
        &want_out,
        "included result",
    );
}

// covers ADR 0060 D3
#[test]
fn cpu_join_cpu_failure_is_preserved_and_omitted_over_256() {
    let Some(hip) = hip_or_skip() else { return };
    let host = Hip::open().unwrap();
    let n = 300;
    let init = vec![1.0f32; n];
    let y = vec![7.0f32; n];
    let a = upload(&hip, &init);
    let cell = cell(&hip, n);
    let want = 19;
    // A failed CPU job writes zeros (here a nonzero sentinel proves the combine omits it) and status 2, then publishes.
    prepare(&host, &cell, &y, want, CPU_FAILED);
    hip.cpu_join(&a, &cell, want, n).unwrap();
    let (flag, err) = read_cell(&hip, &cell, n);
    assert_eq!(flag, want);
    assert_eq!(
        err, CPU_FAILED,
        "the wait must leave a CPU-written 2 intact"
    );
    assert_bits(
        &hip.download_f32(&a, n).unwrap(),
        &init,
        "CPU failure omits every output",
    );
}

// covers ADR 0060 D3
#[test]
fn combine_join_gate_agrees_in_every_workgroup_over_256() {
    let Some(hip) = hip_or_skip() else { return };
    let host = Hip::open().unwrap();
    let (used, e) = (1usize, 300usize);
    let tmp_data: Vec<f32> = (0..e).map(|i| i as f32).collect();
    let tmp = upload(&hip, &tmp_data);
    let wts = upload(&hip, &[1.0]);
    let stmp = upload(&hip, &vec![0.0f32; e]);
    let z = upload(&hip, &[0.0f32]);
    let out = upload(&hip, &vec![0.0f32; e]);
    let cell = cell(&hip, e);
    let y: Vec<f32> = (0..e).map(|i| 10.0 + i as f32).collect();

    // 0: include the published result in every workgroup.
    let want = 21;
    prepare(&host, &cell, &y, want, INCLUDE);
    hip.combine_join_gate((&out, &tmp, &wts), (used, e), (&stmp, &z), (&cell, want))
        .unwrap();
    let (flag, err) = read_cell(&hip, &cell, e);
    assert_eq!((flag, err), (want, INCLUDE));
    let want_out: Vec<f32> = tmp_data.iter().zip(&y).map(|(t, y)| t + y).collect();
    assert_bits(
        &hip.download_f32(&out, e).unwrap(),
        &want_out,
        "included combine",
    );

    // 2: CPU failure, published; the wait preserves 2 and every workgroup omits the result.
    hip.upload_f32(&out, &vec![0.0f32; e]).unwrap();
    let y_fail = vec![99.0f32; e];
    let want_fail = want + 1;
    prepare(&host, &cell, &y_fail, want_fail, CPU_FAILED);
    hip.combine_join_gate(
        (&out, &tmp, &wts),
        (used, e),
        (&stmp, &z),
        (&cell, want_fail),
    )
    .unwrap();
    let (flag, err) = read_cell(&hip, &cell, e);
    assert_eq!((flag, err), (want_fail, CPU_FAILED));
    assert_bits(
        &hip.download_f32(&out, e).unwrap(),
        &tmp_data,
        "CPU-failure combine omits every output",
    );

    // 1: an existing timeout status (as written by the wait kernel) is preserved and every workgroup omits.
    hip.upload_f32(&out, &vec![0.0f32; e]).unwrap();
    let want_timeout = want + 2;
    prepare(&host, &cell, &y, want_timeout, TIMEOUT);
    hip.combine_join_gate(
        (&out, &tmp, &wts),
        (used, e),
        (&stmp, &z),
        (&cell, want_timeout),
    )
    .unwrap();
    let (flag, err) = read_cell(&hip, &cell, e);
    assert_eq!((flag, err), (want_timeout, TIMEOUT));
    assert_bits(
        &hip.download_f32(&out, e).unwrap(),
        &tmp_data,
        "timeout combine omits every output",
    );
}

// covers ADR 0060 D3
#[test]
fn cpu_join_timeout_after_deadline_publication_and_reset_keep_one_decision() {
    let Some(hip) = hip_or_skip() else { return };
    let host = Hip::open().unwrap();
    let n = 300;
    let init: Vec<f32> = (0..n).map(|i| (i as f32 + 1.0) * 0.25).collect();
    let y: Vec<f32> = (0..n).map(|i| (i as f32 + 1.0) * 0.5).collect();
    let a = upload(&hip, &init);
    let cell = cell(&hip, n);
    let want = 31;

    // No publication: the wait times out, writes status 1 and every workgroup omits the CPU result.
    prepare(&host, &cell, &y, 0, INCLUDE);
    let t0 = Instant::now();
    hip.cpu_join(&a, &cell, want, n).unwrap();
    let deadline = loop {
        if read_word(&host, &cell, n + 1) == TIMEOUT {
            break t0.elapsed();
        }
        assert!(
            t0.elapsed() < Duration::from_secs(120),
            "the join did not reach its timeout"
        );
        thread::sleep(Duration::from_micros(100));
    };
    // Publishing after the wait timed out (the status is already 1) must not include the late result.
    publish(&host, &cell, &y, want);
    hip.sync().unwrap();
    let (flag, err) = read_cell(&hip, &cell, n);
    assert_eq!(flag, want);
    assert_eq!(err, TIMEOUT, "every timeout must be visible to the caller");
    assert_bits(
        &hip.download_f32(&a, n).unwrap(),
        &init,
        "publication after the deadline omits every output",
    );

    // Reset/clear contract: only after the previous join was consumed (the sync above), clear the status and flag.
    clear(&host, &cell, n);
    let init2 = vec![1.0f32; n];
    let y2 = vec![2.0f32; n];
    hip.upload_f32(&a, &init2).unwrap();
    let want2 = want + 1;
    prepare(&host, &cell, &y2, 0, INCLUDE);
    // Publish at the measured deadline: the result is a race the kernel must resolve uniformly in all workgroups.
    thread::scope(|s| {
        let (host_ref, cell_ref, y_ref) = (&host, &cell, &y2);
        s.spawn(move || {
            thread::sleep(deadline);
            publish(host_ref, cell_ref, y_ref, want2);
        });
        hip.cpu_join(&a, &cell, want2, n).unwrap();
    });
    hip.sync().unwrap();
    let (flag, err) = read_cell(&hip, &cell, n);
    let got = hip.download_f32(&a, n).unwrap();
    match err {
        INCLUDE => {
            assert_eq!(flag, want2);
            let want_out: Vec<f32> = init2.iter().zip(&y2).map(|(a, y)| a + y).collect();
            assert_bits(
                &got,
                &want_out,
                "status 0 must include every workgroup's output",
            );
        }
        TIMEOUT => {
            assert_bits(&got, &init2, "status 1 must omit every workgroup's output");
        }
        other => panic!("unexpected join status {other}"),
    }

    // Reset followed by a successful step: clear while idle, then a fresh generation includes every output.
    clear(&host, &cell, n);
    let init3 = vec![3.0f32; n];
    let y3 = vec![4.0f32; n];
    hip.upload_f32(&a, &init3).unwrap();
    let want3 = want + 2;
    prepare(&host, &cell, &y3, want3, INCLUDE);
    hip.cpu_join(&a, &cell, want3, n).unwrap();
    let (flag, err) = read_cell(&hip, &cell, n);
    assert_eq!((flag, err), (want3, INCLUDE));
    let want_out: Vec<f32> = init3.iter().zip(&y3).map(|(a, y)| a + y).collect();
    assert_bits(
        &hip.download_f32(&a, n).unwrap(),
        &want_out,
        "reset followed by a successful step",
    );
}
