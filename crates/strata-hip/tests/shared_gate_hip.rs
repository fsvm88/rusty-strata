//! The shared expert's scalar gate at its removable singularity (S04-R040): `silu(z) / z` is `0 / 0` at a zero logit,
//! which would turn the residual stream into NaN. The kernel and the CPU engine both take the limit 0.5.

mod common;

use common::{f32_bytes, hip_or_skip};

// covers S04-R040
#[test]
fn a_zero_shared_gate_logit_gives_the_limit_not_nan() {
    let Some(hip) = hip_or_skip() else { return };
    // two values per row, three rows: z = 0, 1, -1
    let z = hip.buffer(&f32_bytes(&[0.0f32, 1.0, -1.0])).unwrap();
    let tmp = hip.buffer(&f32_bytes(&[1.0f32; 6])).unwrap();
    let out = hip.buffer(&f32_bytes(&[2.0f32; 6])).unwrap();
    hip.axpy_silu_gate(&out, &tmp, &z, 2, 3).unwrap();
    let got = hip.download_f32(&out, 6).unwrap();

    assert!(got.iter().all(|v| v.is_finite()), "{got:?}");
    assert!((got[0] - 2.5).abs() <= 1e-6, "z=0 must add 0.5: {got:?}");
    assert!((got[1] - 2.5).abs() <= 1e-6, "z=0 must add 0.5: {got:?}");
    let plus = 1.0 / (1.0 + (-1.0f32).exp());
    let minus = 1.0 / (1.0 + 1.0f32.exp());
    assert!((got[2] - (2.0 + plus)).abs() <= 1e-6, "{got:?}");
    assert!((got[3] - (2.0 + plus)).abs() <= 1e-6, "{got:?}");
    assert!((got[4] - (2.0 + minus)).abs() <= 1e-6, "{got:?}");
    assert!((got[5] - (2.0 + minus)).abs() <= 1e-6, "{got:?}");
}
