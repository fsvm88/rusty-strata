// Host-C transcription of upstream Strata's sampler chain (src/kernels/cuda/sampler.cu: apply_penalties, the one-block
// selection order, sampled_tail_warp, philox_uniform) used to generate S05 test vectors. Single thread, same float/double
// arithmetic as the device code. Build: gcc -O1 -ffp-contract=off gen_sampler_fixtures.c -lm
// Files: philox.bin = u32 n, then n x {u64 seed, u64 counter, u32 float_bits}.
//        cases.bin  = "SMP1", u32 n, then per case the fields in `Hdr`, f32 logits[n_vocab], i32 history[hist_len].
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t mulhi(uint32_t a, uint32_t b) { return (uint32_t) (((uint64_t) a * b) >> 32); }
static float philox_uniform(uint64_t seed, uint64_t counter) {
    uint32_t c0 = (uint32_t) counter, c1 = (uint32_t) (counter >> 32), c2 = (uint32_t) seed, c3 = (uint32_t) (seed >> 32);
    for (int i = 0; i < 10; ++i) {
        uint32_t hi0 = mulhi(0x9E3779B9u, c0), hi1 = mulhi(0xBB67AE85u, c2);
        uint32_t lo0 = 0x9E3779B9u * c0, lo1 = 0xBB67AE85u * c2;
        uint32_t n0 = hi1 ^ c1 ^ (uint32_t) i, n1 = lo1, n2 = hi0 ^ c3 ^ 0u, n3 = lo0;
        c0 = n0; c1 = n1; c2 = n2; c3 = n3;
    }
    return (float) (c0 >> 8) * (1.0f / 16777216.0f);
}

typedef struct { int32_t n_vocab, top_k; float top_p, min_p, temperature; int32_t penalty_last_n; float repeat, freq, present;
                 uint64_t seed, counter; int32_t hist_len, min_keep, expected; } Hdr;

static float apply_pen(float logit, int count, const Hdr *p) {
    if (count <= 0) return logit;
    if (logit <= 0.0f) logit *= p->repeat; else logit /= p->repeat;
    logit -= (float) count * p->freq + (count > 0 ? 1.0f : 0.0f) * p->present;
    return logit;
}

static int sample(const Hdr *p, const float *l, const int32_t *hist) {
    int n = p->n_vocab;
    int hlen = p->penalty_last_n < p->hist_len ? p->penalty_last_n : p->hist_len; if (hlen < 0) hlen = 0;
    const int32_t *h = hist + (p->hist_len - hlen);
    int *cnt = calloc(n, sizeof(int));
    for (int i = 0; i < hlen; i++) if (h[i] >= 0 && h[i] < n) cnt[h[i]]++;
    float *s = malloc(n * sizeof(float));
    for (int v = 0; v < n; v++) s[v] = apply_pen(l[v], cnt[v], p);
    int result;
    if (p->temperature <= 0.0f) { // greedy: lowest index wins ties
        float bv = -INFINITY; int best = n;
        for (int v = 0; v < n; v++) if (s[v] > bv) { bv = s[v]; best = v; }
        result = best < n ? best : 0;
    } else {
        int k = (p->top_k > 0 && p->top_k < 64) ? p->top_k : 64; if (k > n) k = n;
        int sel_ids[64]; float sel[64]; double ex[64];
        float prev_v = INFINITY; int prev_i = -1;
        for (int i = 0; i < k; i++) {
            float bv = -INFINITY; int best = n;
            for (int v = 0; v < n; v++) if ((s[v] < prev_v || (s[v] == prev_v && v > prev_i)) && s[v] > bv) { bv = s[v]; best = v; }
            sel_ids[i] = best < n ? best : 0; sel[i] = bv; prev_v = sel[i]; prev_i = sel_ids[i];
        }
        float inv_t = 1.0f / p->temperature;
        int n_keep = k; float mx = sel[0];
        for (int i = 1; i < k; i++) mx = fmaxf(mx, sel[i]);
        if (p->top_p < 1.0f) {
            for (int i = 0; i < k; i++) ex[i] = exp((double) sel[i] - (double) mx);
            double sum = 0; for (int i = 0; i < k; i++) sum += ex[i];
            for (int i = 0; i < k; i++) ex[i] = ex[i] / sum;
            int cut = k; double cum = 0;
            for (int i = 0; i < k; i++) { cum += ex[i]; if (cum >= (double) p->top_p) { cut = i + 1; break; } }
            if (cut < p->min_keep) cut = p->min_keep < k ? p->min_keep : k;
            n_keep = cut;
        }
        if (p->min_p > 0.0f) {
            float thresh = sel[0] + logf(p->min_p);
            for (int i = 0; i < n_keep; i++) if (sel[i] < thresh) { n_keep = i; break; }
        }
        float smx = sel[0] * inv_t;
        for (int i = 1; i < n_keep; i++) smx = fmaxf(smx, sel[i] * inv_t);
        for (int i = 0; i < n_keep; i++) ex[i] = exp((double) (sel[i] * inv_t) - (double) smx);
        double sum = 0; for (int i = 0; i < n_keep; i++) sum += ex[i];
        for (int i = 0; i < n_keep; i++) ex[i] = ex[i] / sum;
        int pi = n_keep > 0 ? n_keep - 1 : 0; int pick = sel_ids[pi];
        float u = philox_uniform(p->seed, p->counter);
        double cum = 0;
        for (int i = 0; i < n_keep; i++) { cum += ex[i]; if ((double) u < cum) { pick = sel_ids[i]; break; } }
        result = pick;
    }
    free(cnt); free(s);
    return result;
}

static uint64_t st = 0x9E3779B97F4A7C15ULL;
static uint64_t rnd(void) { st ^= st >> 12; st ^= st << 25; st ^= st >> 27; return st * 0x2545F4914F6CDD1DULL; }
static double unif(void) { return (rnd() >> 11) * (1.0 / 9007199254740992.0); }
int main(int argc, char **argv) {
    const char *dir = argc > 1 ? argv[1] : ".";
    char path[512];
    snprintf(path, sizeof path, "%s/philox.bin", dir);
    FILE *f = fopen(path, "wb");
    uint32_t n = 256; fwrite(&n, 4, 1, f);
    for (uint32_t i = 0; i < n; i++) {
        uint64_t seed = i == 0 ? 0 : i == 1 ? ~0ULL : i == 2 ? 1 : rnd(), counter = i == 0 ? 0 : i == 1 ? ~0ULL : i == 3 ? 0xFFFFFFFFULL : i == 4 ? 0x100000000ULL : (i & 1) ? rnd() >> 20 : rnd() & 0xFFFF;
        float u = philox_uniform(seed, counter); uint32_t bits; memcpy(&bits, &u, 4);
        fwrite(&seed, 8, 1, f); fwrite(&counter, 8, 1, f); fwrite(&bits, 4, 1, f);
    }
    fclose(f);
    snprintf(path, sizeof path, "%s/cases.bin", dir);
    f = fopen(path, "wb");
    n = 300; fwrite("SMP1", 1, 4, f); fwrite(&n, 4, 1, f);
    const int vocabs[] = {40, 257, 600}, topks[] = {0, 1, 5, 20, 64, 100}, lasts[] = {0, 8, 64}, hlens[] = {0, 5, 64, 100};
    const float topps[] = {1.0f, 0.95f, 0.5f, 0.05f}, minps[] = {0, 0, 0.05f, 0.5f}, temps[] = {0, 0.3f, 0.7f, 1.0f, 1.0f, 1.5f}, reps[] = {1.0f, 1.0f, 1.1f, 1.3f}, freqs[] = {0, 0, 0.2f}, pres[] = {0, 0, 0.5f};
    for (uint32_t c = 0; c < n; c++) {
        Hdr h; memset(&h, 0, sizeof h);
        h.n_vocab = vocabs[rnd() % 3]; h.top_k = topks[rnd() % 6]; h.top_p = topps[rnd() % 4]; h.min_p = minps[rnd() % 4]; h.temperature = temps[rnd() % 6];
        h.penalty_last_n = lasts[rnd() % 3]; h.repeat = reps[rnd() % 4]; h.freq = freqs[rnd() % 3]; h.present = pres[rnd() % 3];
        h.seed = (rnd() % 4 == 0) ? rnd() : (rnd() % 100000) + 1; h.counter = (rnd() % 3 == 0) ? rnd() >> 24 : rnd() % 4096; h.hist_len = hlens[rnd() % 4]; h.min_keep = 1;
        float scale = (float[]){1.0f, 4.0f, 10.0f}[rnd() % 3]; int quant = rnd() % 3 == 0, ninf = rnd() % 20 == 0;
        float *l = malloc(h.n_vocab * sizeof(float));
        for (int v = 0; v < h.n_vocab; v++) {
            double g = unif() + unif() + unif() + unif() - 2.0; float x = (float) (g * 1.7320508 * scale);
            if (quant) x = roundf(x * 4.0f) / 4.0f;
            if (ninf && rnd() % 7 == 0) x = -INFINITY;
            l[v] = x;
        }
        l[rnd() % h.n_vocab] = scale * 1.5f; // keep at least one finite, large logit
        int32_t *hist = malloc((h.hist_len + 1) * sizeof(int32_t));
        for (int i = 0; i < h.hist_len; i++) { uint64_t r = rnd() % 12; hist[i] = r == 0 ? -1 : r == 1 ? h.n_vocab + (int) (rnd() % 5) : (int32_t) (rnd() % (h.n_vocab < 30 ? h.n_vocab : 30)); }
        h.expected = sample(&h, l, hist);
        fwrite(&h, sizeof h, 1, f); fwrite(l, 4, h.n_vocab, f); fwrite(hist, 4, h.hist_len, f);
        free(l); free(hist);
    }
    fclose(f);
    printf("wrote philox.bin and cases.bin\n");
    return 0;
}
