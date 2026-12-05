/*
 * Oracle harness for the in-file MTP block of Qwen4-35B-A3B (spec S06-R030, ADR 0005).
 *
 * Runs the target over the given tokens with `llama_set_embeddings_nextn` on (all rows), then runs the MTP context (a context of
 * type LLAMA_CONTEXT_TYPE_MTP on the same model, paired with the target context) over the pairs (x_k, h_{k-1}) at position k for
 * k = 1..n-1, and prints:
 *   H k v0 v1 ...   the target's h_nextn row k (the residual after the last layer, HC*E values)
 *   L k v0 v1 ...   the MTP context's logits for the pair (x_k, h_{k-1}), i.e. the draft for the token after x_k
 * Values as %.9e. Fixed configuration: CPU only, one thread, F32 K/V cache, flash attention disabled.
 *
 * Attribution: uses the public C API of llama.cpp (MIT License, Copyright (c) 2023-2026 The ggml authors). No llama.cpp source is copied.
 * Usage: oracle_mtp_qwen4 model.gguf tok0 [tok1 ...]
 */
#include "llama.h"

#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s model.gguf token token...\n", argv[0]);
        return 2;
    }
    const int n = argc - 2;
    llama_backend_init();

    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mtp = true;
    struct llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "failed to load %s\n", argv[1]); return 3; }

    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 64; cp.n_batch = 64; cp.n_ubatch = 64;
    cp.n_threads = 1; cp.n_threads_batch = 1;
    cp.type_k = GGML_TYPE_F32; cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;

    struct llama_context *tgt = llama_init_from_model(model, cp);
    if (!tgt) { fprintf(stderr, "target context failed\n"); return 4; }
    struct llama_context_params dp = cp;
    dp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    dp.n_rs_seq = 0;
    dp.ctx_other = tgt;
    struct llama_context *dft = llama_init_from_model(model, dp);
    if (!dft) { fprintf(stderr, "MTP context failed\n"); return 5; }
    llama_set_embeddings_nextn(tgt, true, false);
    llama_set_embeddings_nextn(dft, true, true);

    struct llama_batch_ext *b = llama_batch_ext_init(tgt);
    int *toks = malloc(sizeof(int) * n);
    for (int i = 0; i < n; i++) {
        toks[i] = atoi(argv[2 + i]);
        int32_t idx = llama_batch_ext_add_token(b, 0, toks[i]);
        { llama_pos p = i; llama_batch_ext_set_pos(b, idx, &p); }
        llama_batch_ext_set_output_logits(b, idx, true);
    }
    if (llama_process(tgt, LLAMA_PROCESS_TYPE_DECODE, b) != 0) { fprintf(stderr, "target decode failed\n"); return 6; }

    const int n_embd_h = (int) llama_model_n_embd_out(model);
    float *h = malloc(sizeof(float) * (size_t) n_embd_h * n);
    for (int i = 0; i < n; i++) {
        const float *row = llama_get_embeddings_nextn_ith(tgt, i);
        if (!row) { fprintf(stderr, "no h_nextn row %d\n", i); return 7; }
        for (int j = 0; j < n_embd_h; j++) h[(size_t) i * n_embd_h + j] = row[j];
        printf("H %d", i);
        for (int j = 0; j < n_embd_h; j++) printf(" %.9e", row[j]);
        printf("\n");
    }

    const struct llama_vocab *vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    for (int k = 1; k < n; k++) {
        struct llama_batch_ext *d = llama_batch_ext_init(dft);
        int32_t idx = llama_batch_ext_add_token(d, 0, toks[k]);
        { llama_pos p = k; llama_batch_ext_set_pos(d, idx, &p); }
        llama_batch_ext_set_output_logits(d, idx, true);
        struct llama_embd st = { h + (size_t) (k - 1) * n_embd_h, 1, (size_t) n_embd_h };
        if (!llama_batch_ext_set_embd_state(d, idx, st)) { fprintf(stderr, "state rejected\n"); return 8; }
        if (llama_process(dft, LLAMA_PROCESS_TYPE_DECODE, d) != 0) { fprintf(stderr, "MTP decode failed at %d\n", k); return 9; }
        const float *lg = llama_get_logits_ith(dft, 0);
        printf("L %d", k);
        for (int j = 0; j < n_vocab; j++) printf(" %.9e", lg[j]);
        printf("\n");
        llama_batch_ext_free(d);
    }
    llama_batch_ext_free(b);
    llama_free(dft); llama_free(tgt); llama_model_free(model); llama_backend_free();
    return 0;
}
