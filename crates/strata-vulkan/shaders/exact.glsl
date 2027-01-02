// Scalar maths with the CPU engine's bits (S27-R028), for shaders that need `shaderFloat64`.
// `expf` and `logf` are glibc's (the ARM optimized-routines algorithm, MIT, and its tables): all the work is done in double, so a
// shader that does the same double operations rounds to the same float. They are the builds glibc picks on a CPU with FMA
// (`__expf_fma`, `__logf_fma`), with the fused operations where those have them: a CPU without FMA rounds a few arguments
// otherwise. Division and square root are corrected to the correctly
// rounded result, which is what the CPU gives. A subnormal operand or result is not covered: no denormal mode is set.
//
// The algorithm and tables of `expf` and `logf` are from Arm's optimized-routines:
//   MIT License. Copyright (c) 1999-2022, Arm Limited.
//   Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation
//   files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy,
//   modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
//   Software is furnished to do so, subject to the following conditions: The above copyright notice and this permission notice
//   shall be included in all copies or substantial portions of the Software.
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
//   WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
//   COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
//   OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
//
// The doubles are written as their bits (low word, high word); `strata-testkit/tests/glsl_exact_math.rs` reads them from this
// file and checks a Rust twin of `expf` and `logf` against the C library.

// 2^(i/32) as double bits, less i << 47
const uvec2 EXPF_TAB[32] = uvec2[](
    uvec2(0x00000000u, 0x3FF00000u), uvec2(0xD3158574u, 0x3FEFD9B0u), uvec2(0x6CF9890Fu, 0x3FEFB558u), uvec2(0xD0125B51u, 0x3FEF9301u),
    uvec2(0x3C7D517Bu, 0x3FEF72B8u), uvec2(0x3168B9AAu, 0x3FEF5487u), uvec2(0x6E756238u, 0x3FEF387Au), uvec2(0xF51FDEE1u, 0x3FEF1E9Du),
    uvec2(0x0A31B715u, 0x3FEF06FEu), uvec2(0x373AA9CBu, 0x3FEEF1A7u), uvec2(0x4C123422u, 0x3FEEDEA6u), uvec2(0x6061892Du, 0x3FEECE08u),
    uvec2(0xD5362A27u, 0x3FEEBFDAu), uvec2(0x569D4F82u, 0x3FEEB42Bu), uvec2(0xDD485429u, 0x3FEEAB07u), uvec2(0xB03A5585u, 0x3FEEA47Eu),
    uvec2(0x667F3BCDu, 0x3FEEA09Eu), uvec2(0xE8EC5F74u, 0x3FEE9F75u), uvec2(0x73EB0187u, 0x3FEEA114u), uvec2(0x994CCE13u, 0x3FEEA589u),
    uvec2(0x422AA0DBu, 0x3FEEACE5u), uvec2(0xB0CDC5E5u, 0x3FEEB737u), uvec2(0x82A3F090u, 0x3FEEC491u), uvec2(0xB23E255Du, 0x3FEED503u),
    uvec2(0x995AD3ADu, 0x3FEEE89Fu), uvec2(0xF2FB5E47u, 0x3FEEFF76u), uvec2(0xDD85529Cu, 0x3FEF199Bu), uvec2(0xDCEF9069u, 0x3FEF3720u),
    uvec2(0xDCFBA487u, 0x3FEF5818u), uvec2(0x337B9B5Fu, 0x3FEF7C97u), uvec2(0xA2A490DAu, 0x3FEFA4AFu), uvec2(0x5B6E4540u, 0x3FEFD076u));
// (invc, logc) for 16 subintervals
const uvec2 LOGF_TAB[32] = uvec2[](
    uvec2(0x79F8F3BEu, 0x3FF661ECu), uvec2(0x808CAADEu, 0xBFD57BF7u), uvec2(0x4AAF883Du, 0x3FF571EDu), uvec2(0xA7C06DDBu, 0xBFD2BEF0u),
    uvec2(0xF0F010B0u, 0x3FF49539u), uvec2(0x7F513A67u, 0xBFD01EAEu), uvec2(0xB0B80385u, 0x3FF3C995u), uvec2(0xA68224E9u, 0xBFCB31D8u),
    uvec2(0x0C8864A5u, 0x3FF30D19u), uvec2(0x0AC07758u, 0xBFC6574Fu), uvec2(0x7B0B8EA0u, 0x3FF25E22u), uvec2(0xC79C8100u, 0xBFC1AA2Bu),
    uvec2(0x4A1A343Fu, 0x3FF1BB4Au), uvec2(0xCE8C0E5Eu, 0xBFBA4E76u), uvec2(0xF08AE5BAu, 0x3FF12358u), uvec2(0x5A611CCCu, 0xBFB1973Cu),
    uvec2(0x419900A7u, 0x3FF0953Fu), uvec2(0x38E10C1Eu, 0xBFA252F4u), uvec2(0x00000000u, 0x3FF00000u), uvec2(0x00000000u, 0x00000000u),
    uvec2(0xFD9A47ACu, 0x3FEE608Cu), uvec2(0x5DF25984u, 0x3FAAA5AAu), uvec2(0x1F026AA0u, 0x3FECA4B3u), uvec2(0xAA362EB4u, 0x3FBC5E53u),
    uvec2(0x576AFCE6u, 0x3FEB2036u), uvec2(0x7720DB08u, 0x3FC526E5u), uvec2(0x63A1AA2Du, 0x3FE9C2D1u), uvec2(0x0D224770u, 0x3FCBC286u),
    uvec2(0x037841EDu, 0x3FE886E6u), uvec2(0xC8A07EE1u, 0x3FD1058Bu), uvec2(0xF5534862u, 0x3FE767DCu), uvec2(0x57B6EE09u, 0x3FD40430u));
const uvec2 EXPF_INVLN2N = uvec2(0x652B82FEu, 0x40471547u); // 0x1.71547652b82fep+5
const uvec2 EXPF_SHIFT = uvec2(0x00000000u, 0x43380000u); // 0x1.8p+52
const uvec2 EXPF_C0 = uvec2(0x4B912394u, 0x3EBC6AF8u); // 0x1.c6af84b912394p-20
const uvec2 EXPF_C1 = uvec2(0x50FAC4F3u, 0x3F2EBFCEu); // 0x1.ebfce50fac4f3p-13
const uvec2 EXPF_C2 = uvec2(0xFF0C52D6u, 0x3F962E42u); // 0x1.62e42ff0c52d6p-6
const uvec2 LOGF_LN2 = uvec2(0xFEFA39EFu, 0x3FE62E42u); // 0x1.62e42fefa39efp-1
const uvec2 LOGF_A0 = uvec2(0x48B88334u, 0xBFD00EA3u); // -0x1.00ea348b88334p-2
const uvec2 LOGF_A1 = uvec2(0x0BE00B6Au, 0x3FD5575Bu); // 0x1.5575b0be00b6ap-2
const uvec2 LOGF_A2 = uvec2(0xF20A4123u, 0xBFDFFFFEu); // -0x1.ffffef20a4123p-2

const uint F_INF = 0x7F800000u;

float expf_libm(float x) {
    const uint ux = floatBitsToUint(x);
    const uint mag = ux & 0x7FFFFFFFu;
    if (mag > F_INF) { return x; }
    // 88 and over, either sign
    if (mag >= 0x42B00000u) {
        if (ux == 0xFF800000u) { return 0.0; }
        if (mag == F_INF) { return x; }
        if (x > 88.72283172607421875) { return uintBitsToFloat(F_INF); } // 0x1.62e42ep6
        if (x < -103.972076416015625) { return 0.0; }                    // -0x1.9fe368p6
    }
    const double inv = packDouble2x32(EXPF_INVLN2N);
    const double shift = packDouble2x32(EXPF_SHIFT);
    precise double kd = fma(inv, double(x), shift);
    const uint ki = unpackDouble2x32(kd).x;
    precise double back = kd - shift;
    precise double r = fma(inv, double(x), -back);
    uvec2 t = EXPF_TAB[ki % 32u];
    t.y += ki << 15u;
    const double s = packDouble2x32(t);
    precise double p = fma(packDouble2x32(EXPF_C0), r, packDouble2x32(EXPF_C1));
    precise double r2 = r * r;
    precise double y = fma(packDouble2x32(EXPF_C2), r, 1.0lf);
    precise double sum = fma(p, r2, y);
    precise double res = sum * s;
    return float(res);
}

float logf_libm(float x) {
    uint ix = floatBitsToUint(x);
    if (ix == 0x3F800000u) { return 0.0; }
    if ((ix & 0x7FFFFFFFu) > F_INF) { return x; }
    if (ix == F_INF) { return x; }
    if ((ix << 1u) == 0u) { return uintBitsToFloat(0xFF800000u); }
    // negative: NaN; a subnormal argument is not covered
    if ((ix & 0x80000000u) != 0u) { return uintBitsToFloat(0x7FC00000u); }
    const uint tmp = ix - 0x3F330000u;
    const uint i = (tmp >> 19u) % 16u;
    const int k = int(tmp) >> 23;
    const uint iz = ix - (tmp & 0xFF800000u);
    const double invc = packDouble2x32(LOGF_TAB[2u * i]);
    const double logc = packDouble2x32(LOGF_TAB[2u * i + 1u]);
    const double z = double(uintBitsToFloat(iz));
    precise double r = fma(z, invc, -1.0lf);
    precise double y0 = fma(double(k), packDouble2x32(LOGF_LN2), logc);
    precise double r2 = r * r;
    precise double y = fma(packDouble2x32(LOGF_A1), r, packDouble2x32(LOGF_A2));
    precise double y2 = fma(packDouble2x32(LOGF_A0), r2, y);
    precise double base = y0 + r;
    precise double res = fma(y2, r2, base);
    return float(res);
}

// a / b correctly rounded. The device's quotient is a few ULP off at most; of its neighbours, the one with the smallest
// remainder a - b q is the nearest to a / b, and that remainder is exact in double this close to the quotient.
float div_exact(float a, float b) {
    const uint sign = (floatBitsToUint(a) ^ floatBitsToUint(b)) & 0x80000000u;
    float x = abs(a);
    float d = abs(b);
    // A divisor from 2^100 on: the device may divide through a reciprocal, which would be subnormal. Both operands are scaled by
    // 2^-64, which is exact; a dividend under 2^-62 over such a divisor is under the smallest normal float.
    if (d >= 1.2676506e30 && floatBitsToUint(d) < F_INF) {
        if (x < 2.1684043e-19) { return uintBitsToFloat(sign); }
        x *= 5.421010862427522e-20;
        d *= 5.421010862427522e-20;
    }
    const float q0 = x / d;
    const uint at = floatBitsToUint(q0);
    // zero, infinite, NaN, and quotients too small or too large to have neighbours: the device's own
    if (x == 0.0 || d == 0.0 || (floatBitsToUint(d) >= F_INF) || at < 4u || at >= F_INF - 4u) {
        return uintBitsToFloat((at & 0x7FFFFFFFu) | sign);
    }
    uint best = at;
    double left = 0.0lf;
    for (int step = -3; step <= 3; ++step) {
        const uint c = uint(int(at) + step);
        precise double bq = double(d) * double(uintBitsToFloat(c));
        precise double r = abs(double(x) - bq);
        if (step == -3 || r < left) {
            best = c;
            left = r;
        }
    }
    return uintBitsToFloat(best | sign);
}

// the correctly rounded square root: `a` is compared with the squares of the midpoints to the neighbouring floats, which are
// exact in double
float sqrt_exact(float a) {
    const uint ua = floatBitsToUint(a);
    // the signed zeros and +inf are their own roots; another negative value or a NaN has none
    if ((ua << 1u) == 0u || ua == F_INF) { return a; }
    if (ua > F_INF) { return uintBitsToFloat(0x7FC00000u); }
    uint q = floatBitsToUint(sqrt(a));
    for (int step = 0; step < 4; ++step) {
        const double v = double(uintBitsToFloat(q));
        precise double down = (v + double(uintBitsToFloat(q - 1u))) * 0.5lf;
        precise double up = (v + double(uintBitsToFloat(q + 1u))) * 0.5lf;
        if (down * down > double(a)) { q -= 1u; }
        else if (up * up < double(a)) { q += 1u; }
        else { break; }
    }
    return uintBitsToFloat(q);
}

// `ops::sigmoid`, `ops::silu` and `ops::softplus`, with the C library's exp and log
float sigmoid_libm(float x) {
    precise float d = 1.0 + expf_libm(-x);
    return div_exact(1.0, d);
}

float silu_libm(float x) {
    precise float d = 1.0 + expf_libm(-x);
    return div_exact(x, d);
}

float softplus_libm(float x) {
    if (x > 20.0) { return x; }
    precise float d = 1.0 + expf_libm(x);
    return logf_libm(d);
}

// a sum of f32 squares in double, over `n`, as `ops::rms_scale` takes the mean (the quotient corrected by its exact remainder)
float mean_of(double sum, uint n) {
    precise double q = sum / double(n);
    precise double r = fma(-q, double(n), sum);
    precise double c = q + r / double(n);
    return float(c);
}

// the RMS scale from the f32 mean (`mean_of`): the only thing the scale depends on of the sum
float rms_scale_of_mean(float m, float eps) {
    precise float v = m + eps;
    return div_exact(1.0, sqrt_exact(v));
}

float rms_scale_of(double sum, uint n, float eps) {
    return rms_scale_of_mean(mean_of(sum, n), eps);
}

// The f32 mean that `mean_of` gives for the CPU's sum, when a sum of the same `n` non-negative terms computed in another order
// (`t`) already fixes it. Any order of the sum is within (n + d) * 2^-53 relative of the exact sum, where d is the depth of the other
// order's adds (about n / 64 + 63 for a 64-lane tree; the bound is 4n + 64 here). `mean_of` is `q + r / n` for `q = sum / n`, with `r`
// exact, so it is within a few 2^-53 of sum / n. The margins below (64 * 2^-53) cover that and the roundings of these few operations.
// Then the CPU's mean lies between float(lo) and float(hi), because rounding to float is monotonic, and when they are equal it is
// that float. Returns false when they differ: the caller then sums as the CPU does.
// The f32 add, `sqrt_exact` and `div_exact` after the mean are correctly rounded, so the scale is the same float for the same mean.
// Note: `mean_of` itself is NOT monotonic in the raw double sum (its rounding can move by one double ulp), which is why this works
// with a margin and not by monotonicity of the whole chain.
bool mean_bracket(double t, uint n, out float m) {
    const double u = 1.1102230246251565e-16lf; // 2^-53
    const double b = (4.0lf * double(n) + 64.0lf) * u;
    precise double lo = t * (1.0lf - b) / double(n) * (1.0lf - 64.0lf * u);
    precise double hi = t * (1.0lf + b) / double(n) * (1.0lf + 64.0lf * u);
    m = float(lo);
    return m == float(hi);
}

// The same for `float(1 / sum)` (`attn_attend`'s scaling): `fixed_inv` is within a few 2^-53 of 1 / sum and decreases in the sum, so the
// CPU's result lies between float(1 / (t (1 + b))) and float(1 / (t (1 - b))), and when they are equal it is that float.
bool inv_bracket(double t, uint n, out float r) {
    const double u = 1.1102230246251565e-16lf; // 2^-53
    const double b = (4.0lf * double(n) + 64.0lf) * u;
    precise double lo = 1.0lf / (t * (1.0lf + b)) * (1.0lf - 64.0lf * u);
    precise double hi = 1.0lf / (t * (1.0lf - b)) * (1.0lf + 64.0lf * u);
    r = float(lo);
    return r == float(hi);
}
