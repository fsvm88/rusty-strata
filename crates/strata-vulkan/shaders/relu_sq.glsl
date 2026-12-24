// `max(tanhf(v * inv) * clamp, 0)^2` in the CPU engine's bits (S27-R019). GLSL has no double `tanh`: it is built from `expm1`
// here, far more exact than the float it is rounded to, and `tests/nemochonk_expert_cache_vk.rs` checks every `f32` there is.
double expm1_pos(double y) {
    // y = k ln 2 + r with |r| <= ln 2 / 2
    const double k = floor(y * 1.4426950408889634074lf + 0.5lf);
    const double r = (y - k * 0.69314718036912381649lf) - k * 1.90821492927058770002e-10lf;
    double p = 1.0lf / 6227020800.0lf; // 1/13!
    p = p * r + 1.0lf / 479001600.0lf;
    p = p * r + 1.0lf / 39916800.0lf;
    p = p * r + 1.0lf / 3628800.0lf;
    p = p * r + 1.0lf / 362880.0lf;
    p = p * r + 1.0lf / 40320.0lf;
    p = p * r + 1.0lf / 5040.0lf;
    p = p * r + 1.0lf / 720.0lf;
    p = p * r + 1.0lf / 120.0lf;
    p = p * r + 1.0lf / 24.0lf;
    p = p * r + 1.0lf / 6.0lf;
    p = p * r + 0.5lf;
    const double e = r + r * r * p; // expm1(r)
    if (k == 0.0lf) { return e; }
    const double two_k = ldexp(1.0lf, int(k));
    return two_k * e + (two_k - 1.0lf);
}

float tanh_exact(float x) {
    const uint bits = floatBitsToUint(x);
    const uint mag = bits & 0x7FFFFFFFu;
    // zero, and anything so small that tanh(x) rounds to x
    if (mag < 0x39000000u) { return x; }
    // from 10 on the float result is 1
    if (mag >= 0x41200000u) { return uintBitsToFloat((bits & 0x80000000u) | 0x3F800000u); }
    const double e = expm1_pos(2.0lf * double(uintBitsToFloat(mag)));
    const float t = float(e / (e + 2.0lf));
    return uintBitsToFloat((bits & 0x80000000u) | floatBitsToUint(t));
}

float relu_sq(float v, float inv, float clamp_to) {
    precise float x = v * inv;
    // NaN gives 0, as the CPU's `max` does
    if ((floatBitsToUint(x) & 0x7FFFFFFFu) > 0x7F800000u) { return 0.0; }
    precise float y = tanh_exact(x) * clamp_to;
    if (!(y > 0.0)) { return 0.0; }
    precise float z = y * y;
    return z;
}
