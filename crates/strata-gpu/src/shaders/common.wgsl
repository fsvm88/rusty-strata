// Shared helpers, prepended to the kernels that read GGUF scales or round activation scales (S19-R003, S19-R004).

// IEEE binary16 bits (low 16 bits of h) to f32, exact, including subnormals. Infinities and NaNs are not produced
// by valid GGUF scales and are not handled.
fn f16_to_f32(h: u32) -> f32 {
    let e = (h >> 10u) & 31u;
    let m = h & 1023u;
    let s = select(1.0, -1.0, (h & 0x8000u) != 0u);
    if (e == 0u) {
        return s * f32(m) * 5.9604644775390625e-08; // m * 2^-24
    }
    return s * ldexp(f32(1024u + m), i32(e) - 25); // (1 + m/1024) * 2^(e-15)
}

// The f32 value of x rounded to binary16 precision, round-to-nearest-even, as the CPU's f32_to_f16 then f16_to_f32.
// Normal range: the rounding trick on the f32 bits (keep 10 mantissa bits; a carry moves into the exponent).
// Subnormal range (|x| < 2^-14): round to a multiple of 2^-24 with round(), which is ties-to-even in WGSL.
fn f16_round(x: f32) -> f32 {
    let a = abs(x);
    let s = select(1.0, -1.0, x < 0.0);
    // Past the binary16 range the CPU's f32->f16 conversion is an infinity; the bit trick below is a no-op once the
    // exponent is beyond f16 and used to pass 70000 through, so a later comparison could differ from the CPU.
    if (a > 65504.0) {
        return bitcast<f32>(select(0x7f800000u, 0xff800000u, x < 0.0));
    }
    if (a < 6.103515625e-05) {
        return s * round(a * 16777216.0) * 5.9604644775390625e-08;
    }
    let b = bitcast<u32>(a);
    let r = (b + 0x0FFFu + ((b >> 13u) & 1u)) & 0xFFFFE000u;
    return s * bitcast<f32>(r);
}

// ggml's AVX2 `ggml_v_expf` for one lane (S17c-U12): the CPU engine's softmax and SiLU now use this polynomial, so the
// device kernels use it too instead of the shader `exp`. Same fma order and special-case bit paths as llama.cpp.
fn exp_ggml(x: f32) -> f32 {
    // The CPU's `ggml_v_expf` polynomial with fma terms (S17c-U12). `n` is the rounded exponent and `ldexp` builds
    // 2^n; the C kernel's magic-number trick computes the same n. `fma` keeps the CPU's contraction.
    let n = round(x * 1.4426950216293335);
    let b = fma(-n, 1.428606765330187e-06, fma(-n, 0.693145751953125, x));
    let k = ldexp(1.0, i32(n));
    let u = b * b;
    let t1 = fma(0.008247390389442444, b, 0.04189976677298546);
    let t2 = fma(0.16668395698070526, b, 0.4999912679195404);
    let j = fma(fma(t1, u, t2), u, 0.9999994039535522 * b);
    if (abs(n) > 126.0) {
        return exp(x);
    }
    return fma(j, k, k);
}
