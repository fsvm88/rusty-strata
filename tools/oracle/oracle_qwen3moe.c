/*
 * Oracle harness for spec S17b-R010 (see tools/oracle/README.md, ADR 0005).
 *
 * Loads a GGUF file with libllama and prints the logits after every input token, one line per token, values as
 * %.9e (enough digits to round-trip an f32). Fixed configuration: CPU only, one thread, F32 K/V cache, flash
 * attention disabled, all tokens in one batch, context of 64.
 *
 * Attribution: uses the public C API of llama.cpp (MIT License, Copyright (c) 2023-2026 The ggml authors),
 * built from a copy of the vendored tree in upstream Strata (third_party/llama.cpp). No llama.cpp source is copied here.
 *
 * Usage: oracle_qwen3moe model.gguf tok0 [tok1 ...]
 */
#include "llama.h"

#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s model.gguf token...\n", argv[0]);
        return 2;
    }
    const int n = argc - 2;

    llama_backend_init();

    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    struct llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        fprintf(stderr, "failed to load %s\n", argv[1]);
        return 3;
    }

    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 64;
    cp.n_batch = 64;
    cp.n_ubatch = 64;
    cp.n_threads = 1;
    cp.n_threads_batch = 1;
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
        batch.token[i] = (llama_token) atoi(argv[2 + i]);
        batch.pos[i] = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = 1;
    }
    batch.n_tokens = n;
    if (llama_decode(ctx, batch) != 0) {
        fprintf(stderr, "llama_decode failed\n");
        return 5;
    }

    const struct llama_vocab *vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    for (int i = 0; i < n; i++) {
        const float *logits = llama_get_logits_ith(ctx, i);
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
