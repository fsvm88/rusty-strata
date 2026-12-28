//! ADR 0060 D4: failures in the vendored IQ/native kernels and the BLAS helper are values, not process exits,
//! unsupported kinds and malformed arguments keep their validation code, partial BLAS construction cleans up, and the
//! split-K Q8_128 pipeline matches its single-plane product. Host-only tests do not open a device.
#![allow(missing_docs, unsafe_code, clippy::expect_used, clippy::unwrap_used)]

use std::ffi::c_void;
use std::os::raw::c_int;
use std::path::PathBuf;
use std::process::Command;

use strata_hip::Hip;

const K_NULL: c_int = 2001;
const K_POSITIVE: c_int = 2002;
const K_RANGE: c_int = 2004;
const K_OVERFLOW: c_int = 2005;
const K_KIND: c_int = 2007;
const K_ALIGNMENT: c_int = 2008;
const K_SHAPE: c_int = 2009;

// SAFETY: every declaration is implemented by `hip/kernels.hip` or `hip/blas.hip` (or the stub when no HIP backend is
// built); calls pass owned or dangling pointers only where the C entry validates them before use, and device tests free
// what they allocate.
unsafe extern "C" {
    fn strata_hip_stream_create(out: *mut *mut c_void) -> c_int;
    fn strata_hip_stream_destroy(stream: *mut c_void) -> c_int;
    fn strata_hip_stream_sync(stream: *mut c_void) -> c_int;
    fn strata_hip_malloc(p: *mut *mut c_void, bytes: usize) -> c_int;
    fn strata_hip_free(p: *mut c_void) -> c_int;
    fn strata_hip_memcpy_h2d(
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> c_int;
    fn strata_hip_memcpy_d2h(
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> c_int;
    fn strata_hip_mmvq_pre(
        ty: c_int,
        weights: *const c_void,
        xq: *const c_void,
        y: *mut f32,
        n_in: c_int,
        n_out: c_int,
        ncols: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn strata_hip_mmvq_f32(
        ty: c_int,
        weights: *const c_void,
        x: *const f32,
        scratch: *mut c_void,
        y: *mut f32,
        n_in: c_int,
        n_out: c_int,
        ncols: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn strata_hip_mmvq_pair_pre(
        ty: c_int,
        w1: *const c_void,
        w2: *const c_void,
        xq: *const c_void,
        y1: *mut f32,
        y2: *mut f32,
        n_in: c_int,
        n_out: c_int,
        n_out2: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn strata_hip_mmvq_triple_pre(
        ty: c_int,
        w1: *const c_void,
        w2: *const c_void,
        w3: *const c_void,
        xq: *const c_void,
        y1: *mut f32,
        y2: *mut f32,
        y3: *mut f32,
        n_in: c_int,
        n1: c_int,
        n2: c_int,
        n3: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn strata_hip_mmvq_ids_f32(
        ty: c_int,
        weights: *const c_void,
        x: *const f32,
        broadcast: c_int,
        scratch: *mut c_void,
        ids: *const i32,
        id_stride: c_int,
        id_slot: c_int,
        y: *mut f32,
        n_in: c_int,
        n_out: c_int,
        ntok: c_int,
        per_expert_bytes: usize,
        stream: *mut c_void,
    ) -> c_int;
    fn strata_hip_q8_1_bytes(n_in: c_int, ncols: c_int) -> usize;
    fn strata_hip_quantize_q8_1_native(
        x: *const f32,
        scratch: *mut c_void,
        n_in: c_int,
        ncols: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn strata_hip_silu_mul_quantize_q8_1(
        gate: *const f32,
        up: *const f32,
        scratch: *mut c_void,
        n_in: c_int,
        ncols: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn strata_hip_mmq(
        ty: c_int,
        weights: *const c_void,
        x_q8_1: *const c_void,
        y: *mut f32,
        n_in: c_int,
        n_out: c_int,
        ntok: c_int,
        partial: *mut f32,
        split_max: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn strata_hip_mmvq_grouped(
        ty: c_int,
        w: *const c_void,
        table: *const *const c_void,
        per_expert: usize,
        x_q8_1: *const c_void,
        x_div: c_int,
        y: *mut f32,
        n_in: c_int,
        n_out: c_int,
        perm: *const i32,
        tiles: *const c_void,
        n_tiles: *const i32,
        max_tiles: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn strata_hip_group_build(
        ids: *const i32,
        n_pairs: c_int,
        experts: c_int,
        perm: *mut i32,
        tiles: *mut c_void,
        n_tiles: *mut i32,
        stream: *mut c_void,
    ) -> c_int;
    fn strata_hip_norm_had_q8(
        x: *const f32,
        res: *const f32,
        gain: *const f32,
        eps: f32,
        signs: *const f32,
        width: c_int,
        block: c_int,
        raw: *mut f32,
        sum_out: *mut f32,
        y: *mut c_void,
        rows: c_int,
        q128: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn strata_hip_had_q8(
        x: *const f32,
        signs: *const f32,
        width: c_int,
        block: c_int,
        hd: c_int,
        nk: c_int,
        rep: c_int,
        y: *mut c_void,
        rows: c_int,
        q128: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn strata_hip_silu_had_q8(
        gate: *const f32,
        up: *const f32,
        signs: *const f32,
        width: c_int,
        block: c_int,
        y: *mut c_void,
        rows: c_int,
        q128: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn strata_hip_mmq128_pre(
        ty: c_int,
        weights: *const c_void,
        x_q128: *const c_void,
        y: *mut f32,
        n_in: c_int,
        n_out: c_int,
        ntok: c_int,
        partial: *mut f32,
        split_max: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn strata_hip_dequant_f16(
        kind: c_int,
        w: *const c_void,
        out: *mut c_void,
        total: usize,
        stream: *mut c_void,
    ) -> c_int;
    fn strata_hip_blas_create(out: *mut *mut c_void, stream: *mut c_void) -> c_int;
    fn strata_hip_blas_destroy(h: *mut c_void);
}

fn aligned_ptr() -> *mut c_void {
    std::ptr::dangling_mut::<u32>().cast()
}

fn aligned_const_ptr() -> *const c_void {
    std::ptr::dangling::<u32>().cast()
}

fn stream_ptr() -> *mut c_void {
    std::ptr::dangling_mut::<u32>().cast()
}

/// Runs `f` in the current test process only when `STRATA_VENDORED_CHILD_CASE` names it; parent tests spawn the test
/// binary with that variable so a crash or a `std::exit` fails the child's exit status instead of the test runner.
fn child_case(name: &str) -> bool {
    std::env::var("STRATA_VENDORED_CHILD_CASE").is_ok_and(|v| v == name)
}

fn spawn_child(test: &str, case: Option<&str>, env: &[(&str, String)]) {
    let mut cmd = Command::new(std::env::current_exe().expect("test binary path"));
    cmd.args(["--exact", test, "--nocapture", "--test-threads=1"]);
    if let Some(case) = case {
        cmd.env("STRATA_VENDORED_CHILD_CASE", case);
    }
    for (key, value) in env {
        cmd.env(key, value);
    }
    let out = cmd.output().expect("spawn child test process");
    assert!(
        out.status.success(),
        "child {test} ({case:?}) failed with {:?}\nstdout:\n{}\nstderr:\n{}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
}

fn temp_dir(tag: &str) -> PathBuf {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static N: AtomicUsize = AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!(
        "strata-vendored-{tag}-{}-{}",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&path).expect("temp directory");
    path
}

fn rocm_include() -> Option<PathBuf> {
    let root = std::env::var_os("ROCM_PATH")
        .or_else(|| std::env::var_os("HIP_PATH"))
        .map_or_else(|| PathBuf::from("/opt/rocm"), PathBuf::from);
    let include = root.join("include");
    include
        .join("hip/hip_runtime.h")
        .exists()
        .then_some(include)
}

fn check_unsupported_kinds() {
    if !Hip::is_built() {
        return;
    }
    let p = aligned_const_ptr();
    let pm = aligned_ptr();
    let pm_f32 = pm.cast::<f32>();
    // SAFETY: the kinds are rejected before the pointers or the stream are read; every pointer is dangling or null.
    unsafe {
        assert_eq!(
            strata_hip_mmvq_pre(999, p, p, pm_f32, 32, 1, 1, std::ptr::null_mut()),
            K_KIND
        );
        assert_eq!(
            strata_hip_mmvq_f32(
                999,
                p,
                p.cast::<f32>(),
                pm,
                pm_f32,
                32,
                1,
                1,
                std::ptr::null_mut()
            ),
            K_KIND
        );
        assert_eq!(
            strata_hip_mmvq_grouped(
                999,
                p,
                std::ptr::null(),
                1,
                p,
                1,
                pm_f32,
                32,
                1,
                pm.cast::<i32>(),
                pm,
                pm.cast::<i32>(),
                1,
                std::ptr::null_mut()
            ),
            K_KIND
        );
        assert_eq!(
            strata_hip_dequant_f16(999, p, pm, 256, stream_ptr()),
            K_KIND
        );
        assert_eq!(
            strata_hip_mmq128_pre(
                999,
                p,
                p,
                pm_f32,
                128,
                64,
                1,
                std::ptr::null_mut(),
                1,
                stream_ptr()
            ),
            K_KIND
        );
    }
}

// covers ADR 0060 D4: unsupported kinds keep the validation class instead of a generic HIP error and the process survives
#[test]
fn unsupported_kinds_keep_their_validation_code_without_exiting() {
    if std::env::var_os("STRATA_VENDORED_CHILD_CASE").is_some() {
        if child_case("unsupported_kinds") {
            check_unsupported_kinds();
        }
        return;
    }
    if !Hip::is_built() {
        return;
    }
    spawn_child(
        "unsupported_kinds_keep_their_validation_code_without_exiting",
        Some("unsupported_kinds"),
        &[],
    );
}

// covers ADR 0060 D4: malformed arguments keep 2001..=2011 instead of being caught as hipErrorInvalidValue
#[test]
fn native_and_hadamard_validation_codes_survive_the_c_boundary() {
    if !Hip::is_built() {
        return;
    }
    let p = aligned_const_ptr();
    let pm = aligned_ptr();
    let pm_f32 = pm.cast::<f32>();
    // SAFETY: each call is rejected by a host validation check before any kernel launch or pointer dereference.
    unsafe {
        // 33 is not a whole Q8_0 block for the native launch helper (old code returned hipErrorInvalidValue = 1).
        assert_eq!(
            strata_hip_mmvq_pre(8, p, p, pm_f32, 33, 1, 1, stream_ptr()),
            K_ALIGNMENT
        );
        assert_eq!(
            strata_hip_mmvq_f32(8, p, p.cast::<f32>(), pm, pm_f32, 33, 1, 1, stream_ptr()),
            K_ALIGNMENT
        );
        // A null stream reaches the native validator (the C wrapper does not require it) and keeps the null class.
        assert_eq!(
            strata_hip_mmvq_pre(8, p, p, pm_f32, 32, 1, 1, std::ptr::null_mut()),
            K_NULL
        );
        assert_eq!(
            strata_hip_mmvq_f32(
                8,
                p,
                p.cast::<f32>(),
                pm,
                pm_f32,
                32,
                1,
                1,
                std::ptr::null_mut()
            ),
            K_NULL
        );
        // The per-128 format needs the 1024-value block; the shape is valid for a Q8_1 launch otherwise.
        assert_eq!(
            strata_hip_norm_had_q8(
                p.cast::<f32>(),
                std::ptr::null(),
                p.cast::<f32>(),
                1e-5,
                std::ptr::null(),
                1024,
                512,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                pm,
                1,
                1,
                stream_ptr()
            ),
            K_SHAPE
        );
        // Reorder dimensions must cover the width.
        assert_eq!(
            strata_hip_had_q8(
                p.cast::<f32>(),
                std::ptr::null(),
                64,
                8,
                1,
                2,
                2,
                pm,
                1,
                0,
                stream_ptr()
            ),
            K_SHAPE
        );
        // A non-power-of-two block is outside the documented range.
        assert_eq!(
            strata_hip_silu_had_q8(
                p.cast::<f32>(),
                p.cast::<f32>(),
                std::ptr::null(),
                64,
                6,
                pm,
                1,
                0,
                stream_ptr()
            ),
            K_RANGE
        );
        // The sum output may not alias an input.
        assert_eq!(
            strata_hip_norm_had_q8(
                pm.cast::<f32>(),
                std::ptr::null(),
                p.cast::<f32>(),
                1e-5,
                std::ptr::null(),
                64,
                8,
                std::ptr::null_mut(),
                pm_f32,
                pm,
                1,
                0,
                stream_ptr()
            ),
            K_RANGE
        );
        // Positive counts still use the positive class.
        assert_eq!(
            strata_hip_mmvq_pre(8, p, p, pm_f32, 32, 0, 1, stream_ptr()),
            K_POSITIVE
        );
    }
}

// covers ADR 0060 D4: the Q8_1 capacity query returns its invalid sentinel when n_in*ncols overflows signed int
#[test]
fn q8_1_capacity_rejects_an_int_product_overflow() {
    if !Hip::is_built() {
        return;
    }
    const N_IN: c_int = 2_147_483_616; // INT_MAX - 31, divisible by 32
    // SAFETY: the capacity query only does arithmetic and returns 0 for invalid shapes; no pointers are involved.
    unsafe {
        assert_eq!(strata_hip_q8_1_bytes(N_IN, 2), 0);
        assert!(strata_hip_q8_1_bytes(N_IN, 1) > 0);
    }
}

// covers ADR 0060 D4: n_in*ncols, n_in*ntok and ntok*n_out are checked as signed-int products before any multiplication
// or launch. The extreme n_in is positive, divisible by 32 and near INT_MAX; n_out is a multiple of 64 near INT_MAX.
#[test]
fn integer_products_are_checked_before_multiplying() {
    if !Hip::is_built() {
        return;
    }
    const N_IN: c_int = 2_147_483_616; // INT_MAX - 31, divisible by 32
    const N_OUT: c_int = 2_147_483_584; // INT_MAX - 63, divisible by 64
    let p = aligned_const_ptr();
    let pm = aligned_ptr();
    let pm_f32 = pm.cast::<f32>();
    // SAFETY: every call below is rejected by a host validation check before any kernel launch or pointer dereference.
    unsafe {
        let null_stream = std::ptr::null_mut();
        assert_eq!(
            strata_hip_quantize_q8_1_native(p.cast::<f32>(), pm, N_IN, 2, null_stream),
            K_OVERFLOW
        );
        assert_eq!(
            strata_hip_silu_mul_quantize_q8_1(
                p.cast::<f32>(),
                p.cast::<f32>(),
                pm,
                N_IN,
                2,
                null_stream
            ),
            K_OVERFLOW
        );
        assert_eq!(
            strata_hip_mmvq_pre(8, p, p, pm_f32, N_IN, 1, 2, null_stream),
            K_OVERFLOW
        );
        assert_eq!(
            strata_hip_mmvq_f32(8, p, p.cast::<f32>(), pm, pm_f32, N_IN, 1, 2, null_stream),
            K_OVERFLOW
        );
        // The same count with one column is valid up to the null-stream check (not over-rejected).
        assert_eq!(
            strata_hip_quantize_q8_1_native(p.cast::<f32>(), pm, N_IN, 1, null_stream),
            K_NULL
        );
        // n_in * ntok for the expert-indexed launch; broadcast uses one row and is not a product overflow.
        assert_eq!(
            strata_hip_mmvq_ids_f32(
                8,
                p,
                p.cast::<f32>(),
                0,
                pm,
                pm.cast::<i32>(),
                1,
                0,
                pm_f32,
                N_IN,
                1,
                2,
                1,
                null_stream
            ),
            K_OVERFLOW
        );
        assert_eq!(
            strata_hip_mmvq_ids_f32(
                8,
                p,
                p.cast::<f32>(),
                1,
                pm,
                pm.cast::<i32>(),
                1,
                0,
                pm_f32,
                N_IN,
                1,
                2,
                1,
                null_stream
            ),
            K_NULL
        );
        // ntok * n_out for the sum planes of both matrix-core launchers.
        assert_eq!(
            strata_hip_mmq128_pre(
                42,
                p,
                p,
                pm_f32,
                128,
                N_OUT,
                2,
                std::ptr::null_mut(),
                1,
                null_stream
            ),
            K_OVERFLOW
        );
        assert_eq!(
            strata_hip_mmq(
                42,
                p,
                p,
                pm_f32,
                128,
                N_OUT,
                2,
                std::ptr::null_mut(),
                1,
                null_stream
            ),
            K_OVERFLOW
        );
        // ntok=1 with the same n_out fits the int product and reaches the null-stream check.
        assert_eq!(
            strata_hip_mmq128_pre(
                42,
                p,
                p,
                pm_f32,
                128,
                N_OUT,
                1,
                std::ptr::null_mut(),
                1,
                null_stream
            ),
            K_NULL
        );
    }
}

// covers ADR 0060 D4: an injected HIP launch error is preserved through IQ, native, grouped and dequant entry points;
// the child process survives instead of `std::exit`ing.
#[test]
fn fault_child() {
    let Some(case) = std::env::var("STRATA_VENDORED_CHILD_CASE").ok() else {
        return;
    };
    if !Hip::is_built() {
        return;
    }
    let p = aligned_const_ptr();
    let pm = aligned_ptr();
    let pm_f32 = pm.cast::<f32>();
    let s = stream_ptr();
    let fake_error = 400; // a distinct non-validation HIP error code set by the preload shim
    // SAFETY: the preload library intercepts the launch/error calls; all pointers are valid for the host-side validation
    // and are never dereferenced by a kernel because no kernel is queued.
    let (code, want) = unsafe {
        match case.as_str() {
            "iq_mmvq" => (
                strata_hip_mmvq_pre(16, p, p, pm_f32, 256, 1, 1, s),
                fake_error,
            ),
            "iq_group_build" => (
                strata_hip_group_build(
                    pm.cast::<i32>(),
                    1,
                    1,
                    pm.cast::<i32>(),
                    pm,
                    pm.cast::<i32>(),
                    s,
                ),
                fake_error,
            ),
            "iq_mmvq_grouped" => (
                strata_hip_mmvq_grouped(
                    2,
                    p,
                    std::ptr::null(),
                    0,
                    p,
                    1,
                    pm_f32,
                    32,
                    1,
                    pm.cast::<i32>(),
                    pm,
                    pm.cast::<i32>(),
                    1,
                    s,
                ),
                fake_error,
            ),
            "iq_dequant" => (strata_hip_dequant_f16(16, p, pm, 256, s), fake_error),
            "native_launch" => (
                strata_hip_mmvq_pre(8, p, p, pm_f32, 32, 1, 1, s),
                fake_error,
            ),
            "mmq128_launch" => (
                strata_hip_mmq128_pre(42, p, p, pm_f32, 128, 64, 1, std::ptr::null_mut(), 1, s),
                fake_error,
            ),
            // 2 * n_out in the Q8_0 pair grid would overflow a signed int; the old path launched instead.
            "pair_overflow" => (
                strata_hip_mmvq_pair_pre(8, p, p, p, pm_f32, pm_f32, 1024, c_int::MAX, 0, s),
                K_OVERFLOW,
            ),
            // 1 * 65536 * 65537 wraps to 64 in 32 bits, matching width 64; the checked path rejects it as kShape.
            "had_reorder_overflow" => (
                strata_hip_had_q8(
                    p.cast::<f32>(),
                    std::ptr::null(),
                    64,
                    8,
                    1,
                    65_536,
                    65_537,
                    pm,
                    1,
                    0,
                    s,
                ),
                K_SHAPE,
            ),
            // small_grid single: padded grid.x INT_MAX + 2 would overflow the device's signed blockIdx.x.
            "small_grid_single" => (
                strata_hip_mmvq_pre(8, p, p, pm_f32, 1024, c_int::MAX, 1, s),
                K_OVERFLOW,
            ),
            // Pair sum 2 * n_out = INT_MAX - 1 fits, but padding pushes grid.x past INT_MAX.
            "small_grid_pair" => (
                strata_hip_mmvq_pair_pre(8, p, p, p, pm_f32, pm_f32, 1024, 1_073_741_823, 0, s),
                K_OVERFLOW,
            ),
            // Triple default ROWS=2: 3 * (2_000_000_000 / 2) = 3e9 blocks before padding.
            "triple_default" => (
                strata_hip_mmvq_triple_pre(
                    42,
                    p,
                    p,
                    p,
                    p,
                    pm_f32,
                    pm_f32,
                    pm_f32,
                    64,
                    2_000_000_000,
                    2_000_000_000,
                    2_000_000_000,
                    s,
                ),
                K_OVERFLOW,
            ),
            // Triple STRATA_MMVQ1=1,1: 3 * 1.5e9 wraps unsigned to 205,032,704 in the old code.
            "triple_rows1" => (
                strata_hip_mmvq_triple_pre(
                    42,
                    p,
                    p,
                    p,
                    p,
                    pm_f32,
                    pm_f32,
                    pm_f32,
                    64,
                    1_500_000_000,
                    1_500_000_000,
                    1_500_000_000,
                    s,
                ),
                K_OVERFLOW,
            ),
            // Triple with padding off: the unpadded 3e9 block sum must still be rejected.
            "triple_pad_off" => (
                strata_hip_mmvq_triple_pre(
                    42,
                    p,
                    p,
                    p,
                    p,
                    pm_f32,
                    pm_f32,
                    pm_f32,
                    64,
                    2_000_000_000,
                    2_000_000_000,
                    2_000_000_000,
                    s,
                ),
                K_OVERFLOW,
            ),
            // IQ signed rounding: n_out + 3, + 15 and + 63 would overflow signed int.
            "iq_mmvq_single" => (
                strata_hip_mmvq_pre(16, p, p, pm_f32, 256, c_int::MAX, 1, s),
                K_OVERFLOW,
            ),
            "iq_mmvq_f32" => (
                strata_hip_mmvq_f32(16, p, p.cast::<f32>(), pm, pm_f32, 256, c_int::MAX, 1, s),
                K_OVERFLOW,
            ),
            "iq_mmvq_ids" => (
                strata_hip_mmvq_ids_f32(
                    16,
                    p,
                    p.cast::<f32>(),
                    1,
                    pm,
                    p.cast::<i32>(),
                    1,
                    0,
                    pm_f32,
                    256,
                    c_int::MAX,
                    1,
                    1,
                    s,
                ),
                K_OVERFLOW,
            ),
            "iq_grouped_plus3" => (
                strata_hip_mmvq_grouped(
                    2,
                    p,
                    std::ptr::null(),
                    0,
                    p,
                    1,
                    pm_f32,
                    32,
                    c_int::MAX,
                    pm.cast::<i32>(),
                    pm,
                    pm.cast::<i32>(),
                    1,
                    s,
                ),
                K_OVERFLOW,
            ),
            "iq_grouped_plus15" => (
                strata_hip_mmvq_grouped(
                    2,
                    p,
                    std::ptr::null(),
                    0,
                    p,
                    1,
                    pm_f32,
                    32,
                    2_147_483_633,
                    pm.cast::<i32>(),
                    pm,
                    pm.cast::<i32>(),
                    1,
                    s,
                ),
                K_OVERFLOW,
            ),
            "iq_grouped_plus63" => (
                strata_hip_mmvq_grouped(
                    13,
                    p,
                    std::ptr::null(),
                    0,
                    p,
                    1,
                    pm_f32,
                    256,
                    2_147_483_585,
                    pm.cast::<i32>(),
                    pm,
                    pm.cast::<i32>(),
                    1,
                    s,
                ),
                K_OVERFLOW,
            ),
            other => panic!("unknown child case {other}"),
        }
    };
    assert_eq!(code, want, "case {case} returned the wrong code");
}

// covers ADR 0060 D4: old `std::exit`/generic-catch paths fail in a child and new code returns the injected code
#[test]
fn launch_errors_survive_and_preserve_the_actual_code() {
    if !Hip::is_built() {
        return;
    }
    let Some(include) = rocm_include() else {
        eprintln!("SKIP: ROCm HIP headers absent");
        return;
    };
    let dir = temp_dir("fakehip");
    let source = dir.join("fakehip.cpp");
    let lib = dir.join("libfakehip.so");
    std::fs::write(
        &source,
        r#"#include <cstdlib>
typedef unsigned int u32;
typedef struct { u32 x, y, z; } dim3;
extern "C" {
int __hipPushCallConfiguration(dim3, dim3, unsigned long, void*) { return 0; }
int __hipPopCallConfiguration(dim3* g, dim3* b, unsigned long* smem, void** stream) {
    *g = dim3{1, 1, 1};
    *b = dim3{1, 1, 1};
    *smem = 0;
    *stream = nullptr;
    return 0;
}
int hipLaunchKernel(const void*, dim3, dim3, void**, unsigned long, void*) { return 0; }
int hipGetLastError(void) {
    const char* v = std::getenv("STRATA_TEST_HIP_FAKE_ERROR");
    return v ? std::atoi(v) : 0;
}
}
"#,
    )
    .expect("write fake HIP shim");
    let compile = Command::new("c++")
        .args(["-shared", "-fPIC", "-O0", "-std=c++17"])
        .arg("-I")
        .arg(&include)
        .arg(&source)
        .arg("-o")
        .arg(&lib)
        .output();
    let compile = match compile {
        Ok(out) => out,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            eprintln!("SKIP: no host c++ compiler");
            return;
        }
        Err(e) => panic!("cannot run c++: {e}"),
    };
    assert!(
        compile.status.success(),
        "fake HIP shim did not compile: {}",
        String::from_utf8_lossy(&compile.stderr)
    );
    let preload = lib.to_string_lossy().into_owned();
    let prior = std::env::var("LD_PRELOAD").ok();
    let ld_preload = prior.map_or_else(|| preload.clone(), |p| format!("{preload}:{p}"));
    let cases: &[(&str, &[(&str, &str)])] = &[
        ("iq_mmvq", &[]),
        ("iq_group_build", &[]),
        ("iq_mmvq_grouped", &[]),
        ("iq_dequant", &[]),
        ("native_launch", &[]),
        ("mmq128_launch", &[]),
        ("pair_overflow", &[]),
        ("had_reorder_overflow", &[]),
        ("small_grid_single", &[]),
        ("small_grid_pair", &[]),
        ("triple_default", &[]),
        ("triple_rows1", &[("STRATA_MMVQ1", "1,1")]),
        ("triple_pad_off", &[("STRATA_SMALL_GRID_PAD", "0")]),
        ("iq_mmvq_single", &[]),
        ("iq_mmvq_f32", &[]),
        ("iq_mmvq_ids", &[]),
        ("iq_grouped_plus3", &[]),
        ("iq_grouped_plus15", &[]),
        ("iq_grouped_plus63", &[]),
    ];
    for &(case, extra) in cases {
        let mut env = vec![
            ("LD_PRELOAD", ld_preload.clone()),
            ("STRATA_TEST_HIP_FAKE_ERROR", "400".into()),
        ];
        for &(key, value) in extra {
            env.push((key, value.into()));
        }
        spawn_child("fault_child", Some(case), &env);
    }
    let _ = std::fs::remove_dir_all(dir);
}

// covers ADR 0060 D4: null BLAS destruction is safe and does not crash the process
#[test]
fn null_blas_destroy_child() {
    if child_case("null_blas_destroy") {
        if !Hip::is_built() {
            return;
        }
        // SAFETY: the null output and handle are the values under test; both are refused on the host before allocation.
        unsafe {
            assert_eq!(
                strata_hip_blas_create(std::ptr::null_mut(), std::ptr::null_mut()),
                K_NULL
            );
            strata_hip_blas_destroy(std::ptr::null_mut());
        }
        return;
    }
    if std::env::var_os("STRATA_VENDORED_CHILD_CASE").is_some() || !Hip::is_built() {
        return;
    }
    spawn_child("null_blas_destroy_child", Some("null_blas_destroy"), &[]);
}

// covers ADR 0060 D4: every partial BLAS construction destroys what it already created, using a fake library
#[test]
fn partial_blas_construction_cleans_up() {
    let Some(include) = rocm_include() else {
        eprintln!("SKIP: ROCm HIP headers absent");
        return;
    };
    let dir = temp_dir("blas");
    let harness = dir.join("harness.cpp");
    let exe = dir.join("harness");
    std::fs::write(&harness, BLAS_HARNESS).expect("write BLAS harness");
    let hip = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("hip");
    let compile = Command::new("c++")
        .args([
            "-std=c++20",
            "-O0",
            "-D__HIP_PLATFORM_AMD__=1",
            "-D__HIP_ROCclr__=1",
        ])
        .arg("-I")
        .arg(&include)
        .arg("-I")
        .arg(&hip)
        .arg("-I")
        .arg(hip.join("include"))
        .arg(&harness)
        .args(["-x", "c++"])
        .arg(hip.join("blas.hip"))
        .arg("-o")
        .arg(&exe)
        .output();
    let compile = match compile {
        Ok(out) => out,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            eprintln!("SKIP: no host c++ compiler");
            return;
        }
        Err(e) => panic!("cannot run c++: {e}"),
    };
    assert!(
        compile.status.success(),
        "BLAS harness did not compile:\n{}",
        String::from_utf8_lossy(&compile.stderr)
    );
    let run = Command::new(&exe).output().expect("run BLAS harness");
    assert!(
        run.status.success(),
        "BLAS cleanup harness failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    let _ = std::fs::remove_dir_all(dir);
}

// covers ADR 0060 D4: the split-K Q8_128 path (fixed-order sum of partial planes) equals the single-plane product on
// exact integer data, and both equal the scalar reference.
#[test]
fn q8_128_split_k_matches_the_single_plane_product() {
    if std::env::var("STRATA_TEST_HIP").is_ok_and(|v| v == "0") || !Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let (n_in, n_out, ntok) = (5120usize, 64usize, 3usize);
    let groups = n_in / 64;
    let mut weights = Vec::with_capacity(n_out * groups * 18);
    let mut expected_codes = Vec::with_capacity(n_out * groups * 64);
    for r in 0..n_out {
        for g in 0..groups {
            weights.extend_from_slice(&0x3c00u16.to_le_bytes()); // f16 1.0 weight scale
            let mut bytes = [0u8; 16];
            for j in 0..64 {
                let code = ((r * 13 + g * 17 + j * 31) % 4) as u8;
                expected_codes.push(code as i32 - 1);
                bytes[j / 4] |= code << (2 * (j % 4));
            }
            weights.extend_from_slice(&bytes);
        }
    }
    let mut xq = Vec::with_capacity(ntok * (n_in / 128) * 144);
    let mut q = vec![0i8; ntok * n_in];
    for t in 0..ntok {
        for b in 0..n_in / 128 {
            xq.extend_from_slice(&1.0f32.to_le_bytes()); // activation scale 1.0
            xq.extend_from_slice(&[0u8; 12]);
            for k in 0..128 {
                let e = b * 128 + k;
                let v = (((t * 37 + e * 7 + (e / 64) * 3) % 255) as i32 - 127) as i8;
                q[t * n_in + e] = v;
                xq.push(v as u8);
            }
        }
    }
    let mut expected = vec![0f32; ntok * n_out];
    for t in 0..ntok {
        for r in 0..n_out {
            let mut sum = 0i64;
            for g in 0..groups {
                for j in 0..64 {
                    let e = g * 64 + j;
                    sum += i64::from(expected_codes[(r * groups + g) * 64 + j])
                        * i64::from(q[t * n_in + e]);
                }
            }
            expected[t * n_out + r] = sum as f32;
        }
    }
    let mut stream = std::ptr::null_mut::<c_void>();
    // SAFETY: a device test; the stream and buffers are freed below before returning.
    unsafe {
        assert_eq!(strata_hip_stream_create(&mut stream), 0);
        let alloc = |bytes: usize| {
            let mut p = std::ptr::null_mut::<c_void>();
            assert_eq!(strata_hip_malloc(&mut p, bytes), 0);
            p
        };
        let wb = alloc(weights.len());
        let xqb = alloc(xq.len());
        let y_plain = alloc(n_out * ntok * 4);
        let y_split = alloc(n_out * ntok * 4);
        let partial = alloc(8 * n_out * ntok * 4);
        assert_eq!(
            strata_hip_memcpy_h2d(wb, weights.as_ptr().cast(), weights.len(), stream),
            0
        );
        assert_eq!(
            strata_hip_memcpy_h2d(xqb, xq.as_ptr().cast(), xq.len(), stream),
            0
        );
        assert_eq!(
            strata_hip_mmq128_pre(
                42,
                wb,
                xqb,
                y_plain.cast::<f32>(),
                n_in as c_int,
                n_out as c_int,
                ntok as c_int,
                std::ptr::null_mut(),
                1,
                stream,
            ),
            0
        );
        assert_eq!(
            strata_hip_mmq128_pre(
                42,
                wb,
                xqb,
                y_split.cast::<f32>(),
                n_in as c_int,
                n_out as c_int,
                ntok as c_int,
                partial.cast::<f32>(),
                8,
                stream,
            ),
            0
        );
        assert_eq!(strata_hip_stream_sync(stream), 0);
        let mut plain = vec![0f32; n_out * ntok];
        let mut split = vec![0f32; n_out * ntok];
        assert_eq!(
            strata_hip_memcpy_d2h(plain.as_mut_ptr().cast(), y_plain, plain.len() * 4, stream),
            0
        );
        assert_eq!(
            strata_hip_memcpy_d2h(split.as_mut_ptr().cast(), y_split, split.len() * 4, stream),
            0
        );
        assert_eq!(strata_hip_stream_sync(stream), 0);
        for (i, (&p, &s)) in plain.iter().zip(&split).enumerate() {
            assert_eq!(
                p.to_bits(),
                s.to_bits(),
                "value {i}: plain {p} vs split {s}"
            );
            assert_eq!(
                p.to_bits(),
                expected[i].to_bits(),
                "value {i}: {p} vs {}",
                expected[i]
            );
            assert_eq!(
                s.to_bits(),
                expected[i].to_bits(),
                "value {i}: {s} vs {}",
                expected[i]
            );
        }
        for p in [wb, xqb, y_plain, y_split, partial] {
            assert_eq!(strata_hip_free(p), 0);
        }
        assert_eq!(strata_hip_stream_destroy(stream), 0);
    }
}

const BLAS_HARNESS: &str = r#"#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include <rocblas/rocblas.h>
#include <cstdint>
#include <cstdio>

extern "C" int strata_hip_blas_create(void** out, void* stream);
extern "C" void strata_hip_blas_destroy(void* h);
extern "C" int strata_hip_gemm_f16(void* h, int m, int n, int k, const void* a, const void* b, void* c);

static int fail_mode = 0;
static int rb_create = 0, rb_destroy = 0, set_stream = 0, lt_create = 0, lt_destroy = 0;
static int ws_alloc = 0, ws_free = 0;

extern "C" hipError_t hipMalloc(void** ptr, size_t bytes) {
    if (fail_mode == 1) return hipErrorOutOfMemory;
    ++ws_alloc;
    *ptr = reinterpret_cast<void*>(0x1000);
    (void)bytes;
    return hipSuccess;
}
extern "C" hipError_t hipFree(void* ptr) {
    if (ptr) ++ws_free;
    return hipSuccess;
}
extern "C" rocblas_status rocblas_create_handle(rocblas_handle* handle) {
    if (fail_mode == 2) return rocblas_status_internal_error;
    ++rb_create;
    *handle = reinterpret_cast<rocblas_handle>(0x2000);
    return rocblas_status_success;
}
extern "C" rocblas_status rocblas_set_stream(rocblas_handle handle, hipStream_t stream) {
    (void)handle;
    (void)stream;
    if (fail_mode == 3) return rocblas_status_internal_error;
    ++set_stream;
    return rocblas_status_success;
}
extern "C" rocblas_status rocblas_destroy_handle(rocblas_handle handle) {
    if (handle) ++rb_destroy;
    return rocblas_status_success;
}
extern "C" rocblas_status rocblas_get_stream(rocblas_handle handle, hipStream_t* stream) {
    (void)handle;
    if (stream) *stream = nullptr;
    return rocblas_status_success;
}
#undef rocblas_gemm_ex
extern "C" rocblas_status rocblas_gemm_ex(
    rocblas_handle, rocblas_operation, rocblas_operation, rocblas_int, rocblas_int,
    rocblas_int, const void*, const void*, rocblas_datatype, rocblas_int, const void*,
    rocblas_datatype, rocblas_int, const void*, const void*, rocblas_datatype, rocblas_int,
    void*, rocblas_datatype, rocblas_int, rocblas_datatype, rocblas_gemm_algo, int32_t,
    uint32_t) {
    return rocblas_status_success;
}
extern "C" hipblasStatus_t hipblasLtCreate(hipblasLtHandle_t* handle) {
    if (fail_mode == 4) return HIPBLAS_STATUS_ALLOC_FAILED;
    ++lt_create;
    *handle = reinterpret_cast<hipblasLtHandle_t>(0x3000);
    return HIPBLAS_STATUS_SUCCESS;
}
extern "C" hipblasStatus_t hipblasLtDestroy(const hipblasLtHandle_t handle) {
    if (handle) ++lt_destroy;
    return HIPBLAS_STATUS_SUCCESS;
}
extern "C" hipblasStatus_t hipblasLtMatmul(
    hipblasLtHandle_t, hipblasLtMatmulDesc_t, const void*, const void*,
    hipblasLtMatrixLayout_t, const void*, hipblasLtMatrixLayout_t, const void*, const void*,
    hipblasLtMatrixLayout_t, void*, hipblasLtMatrixLayout_t, const hipblasLtMatmulAlgo_t*,
    void*, size_t, hipStream_t) {
    return HIPBLAS_STATUS_SUCCESS;
}
extern "C" hipblasStatus_t hipblasLtMatmulAlgoGetHeuristic(
    hipblasLtHandle_t, hipblasLtMatmulDesc_t, hipblasLtMatrixLayout_t,
    hipblasLtMatrixLayout_t, hipblasLtMatrixLayout_t, hipblasLtMatrixLayout_t,
    hipblasLtMatmulPreference_t, int, hipblasLtMatmulHeuristicResult_t[], int* count) {
    if (count) *count = 0;
    return HIPBLAS_STATUS_NOT_SUPPORTED;
}
extern "C" hipblasStatus_t hipblasLtMatmulDescCreate(
    hipblasLtMatmulDesc_t* desc, hipblasComputeType_t, hipDataType) {
    if (desc) *desc = reinterpret_cast<hipblasLtMatmulDesc_t>(0x4000);
    return HIPBLAS_STATUS_SUCCESS;
}
extern "C" hipblasStatus_t hipblasLtMatmulDescDestroy(const hipblasLtMatmulDesc_t) {
    return HIPBLAS_STATUS_SUCCESS;
}
extern "C" hipblasStatus_t hipblasLtMatmulDescSetAttribute(
    hipblasLtMatmulDesc_t, hipblasLtMatmulDescAttributes_t, const void*, size_t) {
    return HIPBLAS_STATUS_SUCCESS;
}
extern "C" hipblasStatus_t hipblasLtMatmulPreferenceCreate(hipblasLtMatmulPreference_t* pref) {
    if (pref) *pref = reinterpret_cast<hipblasLtMatmulPreference_t>(0x5000);
    return HIPBLAS_STATUS_SUCCESS;
}
extern "C" hipblasStatus_t hipblasLtMatmulPreferenceDestroy(const hipblasLtMatmulPreference_t) {
    return HIPBLAS_STATUS_SUCCESS;
}
extern "C" hipblasStatus_t hipblasLtMatmulPreferenceSetAttribute(
    hipblasLtMatmulPreference_t, hipblasLtMatmulPreferenceAttributes_t, const void*, size_t) {
    return HIPBLAS_STATUS_SUCCESS;
}
extern "C" hipblasStatus_t hipblasLtMatrixLayoutCreate(
    hipblasLtMatrixLayout_t* layout, hipDataType, uint64_t, uint64_t, int64_t) {
    if (layout) *layout = reinterpret_cast<hipblasLtMatrixLayout_t>(0x6000);
    return HIPBLAS_STATUS_SUCCESS;
}
extern "C" hipblasStatus_t hipblasLtMatrixLayoutDestroy(const hipblasLtMatrixLayout_t) {
    return HIPBLAS_STATUS_SUCCESS;
}

static void reset() {
    fail_mode = 0;
    rb_create = rb_destroy = set_stream = lt_create = lt_destroy = ws_alloc = ws_free = 0;
}

int main() {
    int failures = 0;
    auto check = [&](bool ok, int line, const char* what) {
        if (!ok) {
            std::fprintf(stderr, "FAIL line %d: %s\n", line, what);
            ++failures;
        }
    };
#define CHECK(cond) check((cond), __LINE__, #cond)

    strata_hip_blas_destroy(nullptr);
    CHECK(strata_hip_blas_create(nullptr, nullptr) == 2001);

    // rocblas_set_stream failure must destroy the rocblas handle created just before it.
    reset();
    fail_mode = 3;
    void* out = reinterpret_cast<void*>(0xdead);
    int code = strata_hip_blas_create(&out, reinterpret_cast<void*>(0x10));
    CHECK(code != 0);
    CHECK(out == reinterpret_cast<void*>(0xdead));
    CHECK(rb_create == 1);
    CHECK(rb_destroy == 1);
    CHECK(set_stream == 0);
    CHECK(lt_create == 0);
    CHECK(ws_alloc == 0);

    // rocblas_create_handle failure has nothing to destroy.
    reset();
    fail_mode = 2;
    out = reinterpret_cast<void*>(0xdead);
    code = strata_hip_blas_create(&out, reinterpret_cast<void*>(0x10));
    CHECK(code != 0);
    CHECK(out == reinterpret_cast<void*>(0xdead));
    CHECK(rb_create == 0);
    CHECK(rb_destroy == 0);
    CHECK(lt_create == 0);

    // hipblasLt failure keeps the rocBLAS fallback, and destroy frees rocBLAS only.
    reset();
    fail_mode = 4;
    out = reinterpret_cast<void*>(0xdead);
    code = strata_hip_blas_create(&out, reinterpret_cast<void*>(0x10));
    CHECK(code == 0);
    CHECK(out != reinterpret_cast<void*>(0xdead));
    CHECK(lt_create == 0);
    CHECK(ws_alloc == 0);
    strata_hip_blas_destroy(out);
    CHECK(rb_destroy == 1);
    CHECK(lt_destroy == 0);
    CHECK(ws_free == 0);

    // Workspace allocation failure keeps the handle usable through rocBLAS; both handles are destroyed.
    reset();
    fail_mode = 1;
    out = reinterpret_cast<void*>(0xdead);
    code = strata_hip_blas_create(&out, reinterpret_cast<void*>(0x10));
    CHECK(code == 0);
    CHECK(out != reinterpret_cast<void*>(0xdead));
    CHECK(lt_create == 1);
    CHECK(ws_alloc == 0);
    strata_hip_blas_destroy(out);
    CHECK(rb_destroy == 1);
    CHECK(lt_destroy == 1);
    CHECK(ws_free == 0);

    // Full success destroys rocBLAS, hipBLASLt and the workspace.
    reset();
    out = reinterpret_cast<void*>(0xdead);
    code = strata_hip_blas_create(&out, reinterpret_cast<void*>(0x10));
    CHECK(code == 0);
    CHECK(out != reinterpret_cast<void*>(0xdead));
    CHECK(ws_alloc == 1);
    // int products m*k and k*n past INT_MAX are rejected before the plan lookup or BLAS call.
    const void* dummy = reinterpret_cast<const void*>(0x10);
    CHECK(strata_hip_gemm_f16(out, 2147483647, 1, 2, dummy, dummy, const_cast<void*>(dummy)) == 2005);
    CHECK(strata_hip_gemm_f16(out, 1, 2147483647, 2, dummy, dummy, const_cast<void*>(dummy)) == 2005);
    strata_hip_blas_destroy(out);
    CHECK(rb_destroy == 1);
    CHECK(lt_destroy == 1);
    CHECK(ws_free == 1);

    return failures == 0 ? 0 : 1;
}
"#;
