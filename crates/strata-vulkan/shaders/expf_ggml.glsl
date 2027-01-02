// `ops::expf_ggml`, ggml's AVX2 `ggml_v_expf` for one lane (MIT), bit for bit for normal results (S27-R039). The constants are
// written as bits; `strata-testkit/tests/glsl_expf_ggml.rs` runs a Rust twin of this file against the CPU function.
const uint GG_R = 0x4B400000u;    // 0x1.8p23
const uint GG_LOG2E = 0x3FB8AA3Bu;
const uint GG_LN2_HI = 0x3F317200u;
const uint GG_LN2_LO = 0x35BFBE8Eu;
const uint GG_T1A = 0x3C072010u;
const uint GG_T1C = 0x3D2B9F17u;
const uint GG_T2A = 0x3E2AAF33u;
const uint GG_T2B = 0x3EFFFEDBu;
const uint GG_J1 = 0x3F7FFFF6u;

float expf_ggml(float x) {
    const float r = uintBitsToFloat(GG_R);
    precise float z = fma(x, uintBitsToFloat(GG_LOG2E), r);
    precise float n = z - r;
    precise float inner = fma(-n, uintBitsToFloat(GG_LN2_HI), x);
    precise float b = fma(-n, uintBitsToFloat(GG_LN2_LO), inner);
    const uint e = floatBitsToUint(z) << 23u;
    const float k = uintBitsToFloat(e + 0x3F800000u);
    precise float u = b * b;
    precise float t1 = fma(uintBitsToFloat(GG_T1A), b, uintBitsToFloat(GG_T1C));
    precise float t2 = fma(uintBitsToFloat(GG_T2A), b, uintBitsToFloat(GG_T2B));
    precise float low = uintBitsToFloat(GG_J1) * b;
    precise float inner_j = fma(t1, u, t2);
    precise float j = fma(inner_j, u, low);
    if (!(abs(n) > 126.0)) {
        precise float y = fma(j, k, k);
        return y;
    }
    const uint g = n <= 0.0 ? 0x82000000u : 0u;
    const float s1 = uintBitsToFloat(g + 0x7F000000u);
    const float s2 = uintBitsToFloat(e - g);
    if (abs(n) > 192.0) {
        precise float y = s1 * s1;
        return y;
    }
    precise float two = fma(s2, j, s2);
    precise float y = two * s1;
    return y;
}
