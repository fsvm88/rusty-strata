//! Typed errors and device loss on the device (spec S19-R035..R038). Each case provokes one failure through the public
//! API and asserts its typed variant. Device loss is forced with `Gpu::destroy` (no real driver fault is produced); the
//! loss test runs on its own thread with a deadline, so a hang fails the test instead of stalling the run.

mod common;

use std::sync::mpsc;
use std::time::Duration;

use common::gpu_or_skip;
use strata_gpu::{Gpu, GpuError, Ops};

/// The deadline of a whole loss scenario: generous for a debug build, far below any hang.
const DEADLINE: Duration = Duration::from_secs(120);

// covers S19-R037
#[test]
fn an_oversized_zero_buffer_is_refused_at_the_call_site() {
    let Some(gpu) = gpu_or_skip("an_oversized_zero_buffer_is_refused_at_the_call_site") else {
        return;
    };
    let ops = Ops::new(&gpu);
    let limit = gpu.max_storage_binding().min(gpu.max_buffer());
    let before = gpu.created_bytes();
    // `buf_zero`/`buf_f32` used to record the size error and hand back a 4-byte stand-in; a caller that ignored it
    // failed later, on an unrelated dispatch. The Result is the only way to get the buffer now.
    let err = ops
        .buf_zero(limit + 4)
        .expect_err("an oversized zero buffer must be refused at the call");
    assert!(
        matches!(err, GpuError::BufferTooBig { .. }),
        "want BufferTooBig, got {err:?}"
    );
    assert_eq!(
        gpu.created_bytes(),
        before,
        "a refused zero buffer must not be allocated"
    );
    // the same handle still allocates a normal buffer, and `buf_f32` follows the same fallible path
    ops.buf_zero(16).expect("a small zero buffer");
    ops.buf_f32(&[0.0f32; 4]).expect("a small f32 buffer");
}

// covers S19-R037
#[test]
fn oversized_buffer_is_refused_before_allocation() {
    let Some(gpu) = gpu_or_skip("oversized_buffer_is_refused_before_allocation") else {
        return;
    };
    let limit = gpu.max_storage_binding().min(gpu.max_buffer());
    let before = gpu.created_bytes();
    let err = gpu
        .buffer(limit + 4, wgpu::BufferUsages::STORAGE)
        .expect_err("a buffer past the storage limit must be refused");
    match err {
        GpuError::BufferTooBig {
            what,
            bytes,
            limit: l,
        } => {
            assert_eq!(what, "buffer");
            assert_eq!(l, limit);
            assert!(bytes > limit, "requested {bytes}, limit {limit}");
        }
        other => panic!("want BufferTooBig, got {other:?}"),
    }
    assert_eq!(
        gpu.created_bytes(),
        before,
        "a refused buffer must not be allocated"
    );
    // A buffer under the limit still works on the same handle.
    gpu.buffer(4096, wgpu::BufferUsages::STORAGE)
        .expect("a small buffer after a refusal");
}

// covers S19-R035
#[test]
fn map_read_past_the_buffer_is_a_typed_error() {
    let Some(gpu) = gpu_or_skip("map_read_past_the_buffer_is_a_typed_error") else {
        return;
    };
    let small = gpu.staging(64);
    match gpu.map_read(&small, 128) {
        Err(GpuError::Shape(message)) => assert!(message.contains("map_read"), "{message}"),
        other => panic!("want a typed Shape error, got {other:?}"),
    }
}

// covers S19-R035
#[test]
fn a_download_past_the_source_is_a_typed_error_not_zeroed_data() {
    let Some(gpu) = gpu_or_skip("a_download_past_the_source_is_a_typed_error_not_zeroed_data")
    else {
        return;
    };
    let src = gpu
        .buffer(
            64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        )
        .expect("a source buffer");
    for got in [gpu.download(&src, 128), gpu.download_at(&src, 32, 64)] {
        match got {
            Err(GpuError::Shape(message)) => {
                assert!(message.contains("download"), "{message}");
            }
            other => panic!("want a typed Shape error, got {other:?}"),
        }
    }
    // the refusal must not have queued an uncaptured validation error for the next call
    gpu.check().expect("no deferred device error");
}

// covers S19-R035, S19-R036
#[test]
fn invalid_buffer_usage_is_a_typed_validation_error() {
    let Some(gpu) = gpu_or_skip("invalid_buffer_usage_is_a_typed_validation_error") else {
        return;
    };
    // MAP_READ may only be combined with COPY_DST: wgpu rejects the rest, inside the scope of `Gpu::buffer`.
    let err = gpu
        .buffer(
            64,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::STORAGE,
        )
        .expect_err("MAP_READ with STORAGE must be rejected");
    match err {
        GpuError::Validation { context, message } => {
            assert_eq!(context, "buffer");
            assert!(message.contains("MAP_READ"), "message: {message}");
        }
        other => panic!("want Validation, got {other:?}"),
    }
    // The handle still creates valid buffers, so the error did not poison it.
    gpu.buffer(
        64,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    )
    .expect("a valid buffer after a validation error");
}

/// Device loss, forced: every call after `destroy` is `DeviceLost`, nothing hangs, and a new `Gpu` works.
// covers S19-R038
#[test]
fn device_loss_is_typed_bounded_and_a_new_gpu_works() {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let body = || {
            let Some(gpu) = gpu_or_skip("device_loss_is_typed_bounded_and_a_new_gpu_works") else {
                return;
            };
            let buf = gpu
                .buffer(
                    64,
                    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                )
                .expect("buffer before the loss");
            gpu.destroy();
            let lost = |what: &str, r: Result<(), GpuError>| match r {
                Err(GpuError::DeviceLost { .. }) => {}
                other => panic!("{what}: want DeviceLost, got {other:?}"),
            };
            lost("check", gpu.check());
            lost(
                "buffer",
                gpu.buffer(64, wgpu::BufferUsages::STORAGE).map(|_| ()),
            );
            lost("download", gpu.download(&buf, 16).map(|_| ()));
            lost("wait", gpu.wait());
            // A fresh device after the loss.
            drop(gpu);
            let fresh: Gpu =
                gpu_or_skip("device_loss: fresh gpu").expect("a new device after the loss");
            fresh
                .buffer(64, wgpu::BufferUsages::STORAGE)
                .expect("the new device creates buffers");
        };
        body();
        let _ = tx.send(());
    });
    match rx.recv_timeout(DEADLINE) {
        Ok(()) => {}
        Err(mpsc::RecvTimeoutError::Timeout) => {
            panic!("device loss scenario did not finish within {DEADLINE:?}")
        }
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            panic!("device loss scenario panicked (see the output above)")
        }
    }
}
