/*
 * Oracle harness with MoE routing trace (spec S17d-U6, tools/oracle/README.md section 7).
 *
 * Same configuration as oracle_qwen3moe.c (CPU, one thread, F32 K/V, flash attention off, one batch, context 64), and the
 * same logits on stdout (one line per token, %.9e). In addition it writes the routed experts and their normalised weights
 * of every MoE layer to ROUTES_OUT, one line per (layer, token): `layer token id_0 .. id_{k-1} w_0 .. w_{k-1}`. The values
 * are read from llama.cpp's graph nodes `ffn_moe_topk-<layer>` (I32 [k, n_tokens]) and `ffn_moe_weights_norm-<layer>`
 * (F32 [1, k, n_tokens]) through the scheduler's eval callback. Only layers with routing nodes appear.
 *
 * Attribution: uses the public C API of llama.cpp (MIT License, Copyright (c) 2023-2026 The ggml authors), built from a
 * copy of the vendored tree in upstream Strata (third_party/llama.cpp). No llama.cpp source is copied here.
 *
 * Usage: oracle_routing model.gguf ROUTES_OUT tok0 [tok1 ...]
 */
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_LAYERS 256
#define MAX_TOKENS 64
#define MAX_K 32

static int ids[MAX_LAYERS][MAX_TOKENS][MAX_K];
static float wts[MAX_LAYERS][MAX_TOKENS][MAX_K];
static int seen_ids[MAX_LAYERS];
static int seen_wts[MAX_LAYERS];
static float pre[MAX_LAYERS][MAX_TOKENS][MAX_K];
static int seen_pre[MAX_LAYERS];
static int k_used = 0;
static int n_tok = 0;

static bool eval_cb(struct ggml_tensor *t, bool ask, void *user) {
    (void) user;
    const char *name = ggml_get_name(t);
    int il = -1;
    int is_ids = sscanf(name, "ffn_moe_topk-%d", &il) == 1;
    int is_wts = !is_ids && sscanf(name, "ffn_moe_weights_norm-%d", &il) == 1;
    /* without normalisation (norm_w = false, qwen2moe) the weights are the gathered softmax probabilities */
    int is_pre = !is_ids && !is_wts && sscanf(name, "ffn_moe_weights-%d", &il) == 1;
    if (!is_ids && !is_wts && !is_pre) {
        return false;
    }
    if (ask) {
        return true;
    }
    if (il < 0 || il >= MAX_LAYERS || !ggml_backend_buffer_is_host(t->buffer)) {
        fprintf(stderr, "unexpected routing tensor %s (not host memory)\n", name);
        exit(6);
    }
    if (is_ids) {
        /* [k, n_tokens] int32 */
        int k = (int) t->ne[0];
        int n = (int) t->ne[1];
        if (k > MAX_K || n > MAX_TOKENS || t->type != GGML_TYPE_I32) {
            fprintf(stderr, "routing tensor %s has an unexpected shape\n", name);
            exit(6);
        }
        /* a strided view (argsort_top_k), so read with the tensor's byte strides */
        const char *base = (const char *) t->data;
        for (int tok = 0; tok < n; tok++) {
            for (int j = 0; j < k; j++) {
                int v;
                memcpy(&v, base + tok * t->nb[1] + j * t->nb[0], sizeof v);
                ids[il][tok][j] = v;
            }
        }
        k_used = k;
        n_tok = n;
        seen_ids[il] = 1;
    } else if (is_wts) {
        /* [1, k, n_tokens] float32 */
        int k = (int) t->ne[1];
        int n = (int) t->ne[2];
        if (k > MAX_K || n > MAX_TOKENS || t->type != GGML_TYPE_F32) {
            fprintf(stderr, "routing tensor %s has an unexpected shape\n", name);
            exit(6);
        }
        const char *base = (const char *) t->data;
        for (int tok = 0; tok < n; tok++) {
            for (int j = 0; j < k; j++) {
                float v;
                memcpy(&v, base + tok * t->nb[2] + j * t->nb[1], sizeof v);
                wts[il][tok][j] = v;
            }
        }
        seen_wts[il] = 1;
    }
    if (is_pre) {
        /* same layout as the normalised weights; used only when the normalised ones are absent */
        int k = (int) t->ne[1];
        int n = (int) t->ne[2];
        const char *base = (const char *) t->data;
        for (int tok = 0; tok < n && k <= MAX_K; tok++) {
            for (int j = 0; j < k; j++) {
                float v;
                memcpy(&v, base + tok * t->nb[2] + j * t->nb[1], sizeof v);
                pre[il][tok][j] = v;
            }
        }
        seen_pre[il] = 1;
    }
    return true;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s model.gguf routes_out token...\n", argv[0]);
        return 2;
    }
    const char *routes_path = argv[2];
    const int n = argc - 3;
    if (n > MAX_TOKENS) {
        fprintf(stderr, "at most %d tokens\n", MAX_TOKENS);
        return 2;
    }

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
    cp.cb_eval = eval_cb;
    cp.cb_eval_user_data = NULL;

    struct llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        fprintf(stderr, "failed to create context\n");
        return 4;
    }

    struct llama_batch batch = llama_batch_init(n, 0, 1);
    for (int i = 0; i < n; i++) {
        batch.token[i] = (llama_token) atoi(argv[3 + i]);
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

    FILE *rf = fopen(routes_path, "w");
    if (!rf) {
        fprintf(stderr, "cannot write %s\n", routes_path);
        return 7;
    }
    int layers_out = 0;
    for (int il = 0; il < MAX_LAYERS; il++) {
        if (!seen_ids[il] && !seen_wts[il] && !seen_pre[il]) {
            continue;
        }
        if (!seen_ids[il] || (!seen_wts[il] && !seen_pre[il])) {
            fprintf(stderr, "layer %d: routing ids and weights not both seen\n", il);
            return 8;
        }
        if (!seen_wts[il]) {
            memcpy(wts[il], pre[il], sizeof wts[il]);
        }
        layers_out++;
        for (int tok = 0; tok < n_tok; tok++) {
            fprintf(rf, "%d %d", il, tok);
            for (int j = 0; j < k_used; j++) {
                fprintf(rf, " %d", ids[il][tok][j]);
            }
            for (int j = 0; j < k_used; j++) {
                fprintf(rf, " %.9e", wts[il][tok][j]);
            }
            fprintf(rf, "\n");
        }
    }
    fclose(rf);
    fprintf(stderr, "routing: %d layers, k=%d, %d tokens\n", layers_out, k_used, n_tok);

    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
