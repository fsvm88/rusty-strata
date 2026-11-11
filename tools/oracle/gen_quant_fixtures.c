// Generates testdata/quant/<TYPE>.bin: random + special quant blocks and ggml's dequantised f32 output (S01 test vectors).
// Build: gcc -O1 gen_quant_fixtures.c -I$ORACLE/src/ggml/include -L$ORACLE/build/bin -lggml-base -Wl,-rpath,$ORACLE/build/bin -lm
// File: "QFX1", u32 type, u32 blck_elems, u32 blck_bytes, u32 nblocks, input bytes, f32 outputs (little endian).
#include "ggml.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t s;
static uint64_t rnd(void) { s ^= s >> 12; s ^= s << 25; s ^= s >> 27; return s * 0x2545F4914F6CDD1DULL; }

static int finite_out(const float *y, int n) {
    for (int i = 0; i < n; i++) if (!isfinite(y[i]) || fabsf(y[i]) > 1e30f) return 0;
    return 1;
}

int main(int argc, char **argv) {
    const char *dir = argc > 1 ? argv[1] : ".";
    const int types[] = {GGML_TYPE_Q8_0, GGML_TYPE_Q6_K, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ2_S,
                         GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS, GGML_TYPE_IQ1_M, GGML_TYPE_Q2_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_IQ3_XXS,
                         GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_MXFP4,
                         GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_IQ1_S, GGML_TYPE_IQ2_XS};
    // Optional extra type ids from STRATA_FIXTURE_EXTRA_TYPES (comma separated), for types only a fork's ggml knows
    // (PrismML PQ2_0 = 142 and PTQ1_0 = 143: build against PrismML-Eng/llama.cpp's libggml-base, S01-R033).
    int all[64];
    unsigned nall = 0;
    for (unsigned t = 0; t < sizeof types / sizeof *types; t++) all[nall++] = types[t];
    const char *extra = getenv("STRATA_FIXTURE_EXTRA_TYPES");
    if (extra) {
        char *dup = strdup(extra);
        for (char *tok = strtok(dup, ","); tok && nall < 64; tok = strtok(NULL, ",")) all[nall++] = atoi(tok);
        free(dup);
    }
    const char *only = getenv("STRATA_FIXTURE_ONLY_EXTRA");  // set: write only the extra types
    for (unsigned t = only ? (unsigned) (sizeof types / sizeof *types) : 0; t < nall; t++) {
        int ty = all[t];
        const struct ggml_type_traits *tr = ggml_get_type_traits(ty);
        int be = (int) tr->blck_size, bb = (int) tr->type_size;
        enum { N = 24 };
        uint8_t *in = calloc(N + 2, bb);
        float *out = calloc(N + 2, be * sizeof(float));
        int nb = 0;
        s = 0x5EED0000ULL + ty;
        // block 0: all zeros (d = 0)
        memset(in, 0, bb);
        tr->to_float(in, out, be);
        nb = 1;
        for (int i = 0; i < N; i++) {
            uint8_t *blk = in + (size_t) nb * bb;
            for (int tries = 0; tries < 200; tries++) {
                for (int j = 0; j < bb; j++) blk[j] = (uint8_t) rnd();
                tr->to_float(blk, out + (size_t) nb * be, be);
                if (finite_out(out + (size_t) nb * be, be)) { nb++; break; }
            }
        }
        // last block: all 0xFF if finite
        {
            uint8_t *blk = in + (size_t) nb * bb;
            memset(blk, 0xFF, bb);
            tr->to_float(blk, out + (size_t) nb * be, be);
            if (finite_out(out + (size_t) nb * be, be)) nb++;
        }
        char path[512];
        snprintf(path, sizeof path, "%s/%s.bin", dir, tr->type_name);
        FILE *f = fopen(path, "wb");
        uint32_t hdr[4] = {(uint32_t) ty, (uint32_t) be, (uint32_t) bb, (uint32_t) nb};
        fwrite("QFX1", 1, 4, f); fwrite(hdr, 4, 4, f);
        fwrite(in, bb, nb, f); fwrite(out, sizeof(float) * be, nb, f);
        fclose(f);
        printf("%s type=%d elems=%d bytes=%d blocks=%d\n", tr->type_name, ty, be, bb, nb);
    }
    return 0;
}
