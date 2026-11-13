//! Edge cases of the benchmark timing helpers: empty call lists, zero passes and empty step lists must not divide by
//! zero, create a zero-count query set, or report a bogus batch time.

mod common;

use common::gpu_or_skip;
use strata_gpu::{
    Call, DeviceMatrix, GpuError, MatvecKernels, Weights, batch_wall_ns, gpu_spans_ns,
    step_spans_ns,
};

#[test]
fn empty_call_lists_are_rejected() {
    let Some(gpu) = gpu_or_skip("empty_call_lists_are_rejected") else {
        return;
    };
    let calls: Vec<&Call> = Vec::new();
    assert!(
        matches!(gpu_spans_ns(&gpu, &calls, 1), Err(GpuError::Shape(_))),
        "gpu_spans_ns must reject an empty call list instead of taking a remainder by zero"
    );
    assert!(
        matches!(batch_wall_ns(&gpu, &calls, 1), Err(GpuError::Shape(_))),
        "batch_wall_ns must reject an empty call list instead of taking a remainder by zero"
    );
}

#[test]
fn zero_passes_measure_nothing() {
    let Some(gpu) = gpu_or_skip("zero_passes_measure_nothing") else {
        return;
    };
    let kernels = MatvecKernels::new(&gpu);
    let data = vec![0u8; 34];
    let matrix =
        DeviceMatrix::upload(&gpu, &kernels, Weights::Q8_0, &data, 1, 32).expect("one Q8_0 row");
    let call = matrix.call(&gpu, &[0.0; 32]).expect("call on 32 values");
    let calls = [&call];
    assert_eq!(
        gpu_spans_ns(&gpu, &calls, 0).expect("zero passes"),
        Vec::new()
    );
    assert_eq!(batch_wall_ns(&gpu, &calls, 0).expect("zero passes"), 0.0);
}

#[test]
fn empty_step_lists_measure_nothing() {
    let Some(gpu) = gpu_or_skip("empty_step_lists_measure_nothing") else {
        return;
    };
    assert_eq!(step_spans_ns(&gpu, &[]).expect("no steps"), Vec::new());
}
