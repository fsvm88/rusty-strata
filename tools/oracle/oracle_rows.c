/*
 * Oracle harness for long sequences (spec S17h-R010, see tools/oracle/README.md): like oracle_qwen3moe.c (CPU only, one thread,
 * F32 K/V cache, flash attention disabled, all tokens in one batch) but reading the tokens from a file, with a context sized to
 * the sequence, and printing the logits only at the listed positions (the compressed-attention models need hundreds of tokens
 * before a block completes, and every position's row would make the fixtures large).
 *
 * Attribution: uses the public C API of llama.cpp (MIT License, Copyright (c) 2023-2026 The ggml authors), built from a copy of
 * the vendored tree in upstream Strata (third_party/llama.cpp). No llama.cpp source is copied here.
 *
 * Usage: oracle_rows model.gguf tokens.txt positions.txt   (whitespace-separated integers in both files)
 * Output: one line per listed position, values as %.9e.
 */
#include "llama.h"

#include <stdio.h>
#include <stdlib.h>

static int read_ints(const char *path, int **out) {
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    int cap = 1024, n = 0, v;
    int *a = malloc(cap * sizeof(int));
    while (fscanf(f, "%d", &v) == 1) {
        if (n == cap) a = realloc(a, (cap *= 2) * sizeof(int));
        a[n++] = v;
    }
    fclose(f);
    *out = a;
    return n;
}

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s model.gguf tokens.txt positions.txt\n", argv[0]);
        return 2;
    }
    int *toks = NULL, *pos = NULL;
    const int n = read_ints(argv[2], &toks);
    const int np = read_ints(argv[3], &pos);
    if (n <= 0 || np <= 0) {
        fprintf(stderr, "no tokens or positions\n");
        return 2;
    }
    char *want = calloc(n, 1);
    for (int i = 0; i < np; i++) {
        if (pos[i] < 0 || pos[i] >= n) return 2;
        want[pos[i]] = 1;
    }

    llama_backend_init();

    struct llama_model_params mp = llama_model_default_params();
    /* STRATA_ORACLE_NO_REPACK=1: no CPU weight repacking (it copies the expert tensors into anonymous memory, which a 150 GB file cannot afford) */
    if (getenv("STRATA_ORACLE_NO_REPACK")) {
        mp.use_extra_bufts = false;
    }
    mp.n_gpu_layers = 0;
    struct llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        fprintf(stderr, "failed to load %s\n", argv[1]);
        return 3;
    }

    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n + 16;
    cp.n_batch = n;
    cp.n_ubatch = n;
    cp.n_threads = 1;
    cp.n_threads_batch = 1;
    /* STRATA_ORACLE_UBATCH=<rows>: decode in micro-batches of that many rows (the compute buffer of one n-row batch grows with n);
       STRATA_ORACLE_THREADS=<n>: worker threads (default 1) */
    if (getenv("STRATA_ORACLE_UBATCH")) cp.n_ubatch = atoi(getenv("STRATA_ORACLE_UBATCH"));
    if (getenv("STRATA_ORACLE_THREADS")) cp.n_threads = cp.n_threads_batch = atoi(getenv("STRATA_ORACLE_THREADS"));
    cp.type_k = GGML_TYPE_F32;
    cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;

    struct llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        fprintf(stderr, "failed to create context\n");
        return 4;
    }

    struct llama_batch batch = llama_batch_init(n, 0, 1);
    for (int i = 0; i < n; i++) {
        batch.token[i] = (llama_token) toks[i];
        batch.pos[i] = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = want[i];
    }
    batch.n_tokens = n;
    if (llama_decode(ctx, batch) != 0) {
        fprintf(stderr, "llama_decode failed\n");
        return 5;
    }

    const struct llama_vocab *vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    for (int i = 0; i < np; i++) {
        const float *logits = llama_get_logits_ith(ctx, pos[i]);
        for (int j = 0; j < n_vocab; j++) {
            printf(j ? " %.9e" : "%.9e", logits[j]);
        }
        printf("\n");
    }

    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
