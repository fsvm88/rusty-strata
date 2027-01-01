//! Helpers the attention and routing kernels share.

use spirv_std::memory::{Scope, Semantics};
use spirv_std::num_traits::Float;

/// Combined control/memory barrier ordering storage-buffer writes before reads by other threads in the workgroup.
pub(crate) fn sync_all() {
    spirv_std::arch::control_barrier::<
        { Scope::Workgroup as u32 },
        { Scope::Workgroup as u32 },
        {
            Semantics::WORKGROUP_MEMORY.bits()
                | Semantics::UNIFORM_MEMORY.bits()
                | Semantics::CROSS_WORKGROUP_MEMORY.bits()
                | Semantics::ACQUIRE_RELEASE.bits()
        },
    >();
}

/// `ggml_v_expf` (the CPU engine's softmax polynomial): rounded exponent, base-2 split with fma, and a degree-5
/// polynomial; `abs(n) > 126` keeps the shader `exp` fallback.
pub(crate) fn exp_ggml(x: f32) -> f32 {
    let n = (x * 1.442_695_0).round();
    let b = (-n).mul_add(1.428_606_8e-6, (-n).mul_add(0.693_145_75, x));
    if n.abs() > 126.0 {
        return x.exp();
    }
    let k = f32::from_bits((((n as i32) + 127) as u32) << 23);
    let u = b * b;
    let t1 = 0.008_247_39f32.mul_add(b, 0.041_899_767);
    let t2 = 0.166_683_96f32.mul_add(b, 0.499_991_27);
    let j = t1.mul_add(u, t2).mul_add(u, 0.999_999_4 * b);
    j.mul_add(k, k)
}
