// Fixtures for the activation quantisers ggml applies before quantised dot products (S11): quantize_row_q8_K_ref and
// quantize_row_q8_0_ref, plus f32->f16 conversion. Build: see tools/README.md (link libggml-base).
// actquant.bin: "QAX1", u32 n_cases, per case: u32 kind (0=q8_K,1=q8_0), u32 n (multiple of block), f32 x[n], then
//   kind 0: per 256-block {f32 d, i8 qs[256]}; kind 1: per 32-block {u16 d_f16, i8 qs[32]}.
// f16.bin: "QF16", u32 n, n x {u32 f32 bits, u16 f16 bits} (ggml_fp32_to_fp16 reference).
#include "ggml.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
extern void quantize_row_q8_K_ref(const float *x, void *y, int64_t k);
static uint64_t st = 0x1234567ULL;
static uint64_t rnd(void) { st ^= st >> 12; st ^= st << 25; st ^= st >> 27; return st * 0x2545F4914F6CDD1DULL; }
static double unif(void) { return (rnd() >> 11) * (1.0 / 9007199254740992.0); }
int main(int argc, char **argv) {
    char path[512]; const char *dir = argc > 1 ? argv[1] : ".";
    snprintf(path, sizeof path, "%s/actquant.bin", dir);
    FILE *f = fopen(path, "wb"); uint32_t ncases = 80; fwrite("QAX1", 1, 4, f); fwrite(&ncases, 4, 1, f);
    for (uint32_t c = 0; c < ncases; c++) {
        uint32_t kind = c % 2, blk = kind ? 32 : 256, n = blk * (1 + rnd() % 8);
        float *x = malloc(n * 4); int style = (c / 2) % 8; float scale = (float[]){0.01f, 1.0f, 30.0f, 1000.0f}[(c / 16) % 4];
        for (uint32_t i = 0; i < n; i++) {
            double g = unif() + unif() + unif() + unif() - 2.0; x[i] = (float) (g * 1.732 * scale);
            if (style == 1) x[i] = roundf(x[i] * 2.0f) / 2.0f;             // many exact .5 ties after scaling
            if (style == 2 && rnd() % 4) x[i] = 0.0f;                       // sparse
            if (style == 3) x[i] = (i % blk == 0) ? 1000.0f * scale : x[i] * 0.01f; // one dominant value per block
            if (style == 4) x[i] = (rnd() % 2 ? 1.0f : -1.0f) * scale;      // all equal magnitude
            if (style == 5 && i < blk) x[i] = 0.0f;                         // an all-zero first block
            if (style == 6) x[i] = (float) ((int) (rnd() % 255) - 127) * scale / 127.0f; // already on the grid
        }
        fwrite(&kind, 4, 1, f); fwrite(&n, 4, 1, f); fwrite(x, 4, n, f);
        if (kind == 0) { uint8_t *y = malloc((n / 256) * (4 + 256 + 32)); quantize_row_q8_K_ref(x, y, n);
            for (uint32_t b = 0; b < n / 256; b++) { uint8_t *blkp = y + b * (4 + 256 + 32); fwrite(blkp, 4, 1, f); fwrite(blkp + 4, 1, 256, f); } free(y); }
        else { const struct ggml_type_traits *tr = ggml_get_type_traits(GGML_TYPE_Q8_0); uint8_t *y = malloc((n / 32) * 34); tr->from_float_ref(x, y, n);
            for (uint32_t b = 0; b < n / 32; b++) { fwrite(y + b * 34, 2, 1, f); fwrite(y + b * 34 + 2, 1, 32, f); } free(y); }
        free(x);
    }
    fclose(f);
    snprintf(path, sizeof path, "%s/f16.bin", dir); f = fopen(path, "wb"); uint32_t n = 4000; fwrite("QF16", 1, 4, f); fwrite(&n, 4, 1, f);
    for (uint32_t i = 0; i < n; i++) {
        uint32_t bits;
        if (i < 40) { const uint32_t sp[] = {0, 0x80000000, 0x3f800000, 0x477fe000, 0x477fef00, 0x477ff000, 0x47800000, 0x38800000, 0x33800000, 0x33000000, 0x33800001, 0x7f800000, 0xff800000, 0x7fc00000,
                       0x387fc000, 0x38800800, 0x38801000, 0x38801800, 0x477fe001, 0x7149f2ca, 0x1, 0x00800000, 0x3eaaaaab, 0xb380d959, 0x337ffae5, 0x322bcc77, 0x3727c5ac, 0x3a001800, 0x3a800800, 0x39001000,
                       0x39001800, 0x3b001800, 0x3c000800, 0x3c801000, 0x3d001800, 0x477fe800, 0x477fdfff, 0x3f801000, 0x3f800fff, 0x3f801001};
            bits = sp[i]; }
        else { uint64_t r = rnd(); int e = (int) (r % 60) - 40; float v = ldexpf((float) (unif() * 2.0 - 1.0), e); memcpy(&bits, &v, 4); }
        float v; memcpy(&v, &bits, 4); uint16_t h = ggml_fp32_to_fp16(v); fwrite(&bits, 4, 1, f); fwrite(&h, 2, 1, f);
    }
    fclose(f);
    // bf16.bin: "QBF1", u32 n, n x {u32 f32 bits, u16 bf16 bits}: ggml_fp32_to_bf16 (round to nearest even)
    snprintf(path, sizeof path, "%s/bf16.bin", dir); f = fopen(path, "wb"); n = 4000; fwrite("QBF1", 1, 4, f); fwrite(&n, 4, 1, f);
    for (uint32_t i = 0; i < n; i++) {
        uint32_t bits;
        if (i < 16) { const uint32_t sp[] = {0, 0x80000000, 0x3f800000, 0x3f808000, 0x3f818000, 0x3f800001, 0x3f80ffff, 0x7f7fffff, 0x7f800000, 0xff800000, 0x00000001, 0x007fffff, 0x3f7fffff, 0x477fe000, 0x38800000, 0xbf808000}; bits = sp[i]; }
        else { uint64_t r = rnd(); int e = (int) (r % 80) - 50; float v = ldexpf((float) (unif() * 2.0 - 1.0), e); memcpy(&bits, &v, 4); }
        float v; memcpy(&v, &bits, 4); ggml_bf16_t h = ggml_fp32_to_bf16(v); uint16_t hb; memcpy(&hb, &h, 2); fwrite(&bits, 4, 1, f); fwrite(&hb, 2, 1, f);
    }
    fclose(f); printf("ok\n"); return 0;
}
