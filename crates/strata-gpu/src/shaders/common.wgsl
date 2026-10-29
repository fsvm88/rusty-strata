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
    if (a < 6.103515625e-05) {
        return s * round(a * 16777216.0) * 5.9604644775390625e-08;
    }
    let b = bitcast<u32>(a);
    let r = (b + 0x0FFFu + ((b >> 13u) & 1u)) & 0xFFFFE000u;
    return s * bitcast<f32>(r);
}
