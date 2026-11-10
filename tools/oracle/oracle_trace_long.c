/*
 * Per-layer trace of a long decode (tokens from a file; names l_out, hc_attn_post, attn_out): the trace harness of section 8
 * (oracle_trace.c) for the deepseek4 / deepseek41 graphs. Used to localise the difference between two libllama builds.
 *
 * Same configuration as oracle_qwen3moe.c (CPU, one thread, F32 K/V, flash attention off, one batch, context 64), and the
 * same logits on stdout (one line per token, %.9e). In addition, the scheduler's eval callback writes the named
 * intermediate tensors of the graph to TRACE_OUT, one line per tensor and token: `name token v0 v1 ...` (%.9e, row-major
 * over the non-token dimensions). Tensors are selected by their llama.cpp name (base name without the `-<layer>` suffix):
 * the per-layer residual, attention and MoE nodes of `llm_build_qwen2moe` (models/qwen2moe.cpp) and the logits.
 * A name that the graph emits more than once (`Qcur-N` before and after RoPE) is written once per occurrence, in graph
 * order, so the last occurrence of a (name, token) pair is the value the next node read.
 *
 * Attribution: uses the public C API of llama.cpp (MIT License, Copyright (c) 2023-2026 The ggml authors), built from a
 * copy of the vendored tree in upstream Strata (third_party/llama.cpp). No llama.cpp source is copied here.
 *
 * Usage: oracle_trace model.gguf TRACE_OUT tok0 [tok1 ...]
 */
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_TOKENS 512

static FILE *tf = NULL;
static int n_tok = 0;
static int dumped = 0;

/* the base names (without `-<layer>`) of the tensors written; qwen2moe graph nodes, see models/qwen2moe.cpp */
static const char *wanted_base[] = {
    "l_out", "hc_attn_post", "attn_out", "qr_norm", "q_norm", "q", "kv_norm", "kv", "hc_attn_pre", "attn_norm", "ffn_norm", "ffn_moe_out", "ffn_shexp", "ffn_out", "hc_ffn_pre", NULL,
};

/* returns the base name (suffix "-<digits>" removed) into buf and 1 if the tensor is one we write */
static int wanted(const char *name, char *buf, size_t cap) {
    size_t n = strlen(name);
    size_t cut = n;
    size_t i = n;
    while (i > 0 && name[i - 1] >= '0' && name[i - 1] <= '9') {
        i--;
    }
    if (i < n && i > 0 && name[i - 1] == '-') {
        cut = i - 1;
    }
    if (cut + 1 > cap) {
        return 0;
    }
    memcpy(buf, name, cut);
    buf[cut] = '\0';
    for (int k = 0; wanted_base[k]; k++) {
        if (strcmp(buf, wanted_base[k]) == 0) {
            return 1;
        }
    }
    return 0;
}

static bool eval_cb(struct ggml_tensor *t, bool ask, void *user) {
    (void) user;
    const char *name = ggml_get_name(t);
    char base[128];
    if (!wanted(name, base, sizeof base)) {
        return false;
    }
    if (ask) {
        return true;
    }
    if (t->type != GGML_TYPE_F32 || !ggml_backend_buffer_is_host(t->buffer)) {
        fprintf(stderr, "trace tensor %s: not host f32\n", name);
        exit(6);
    }
    /* token dimension: the last non-trivial one; features: the dimensions before it, flattened, innermost first */
    int last = 0;
    for (int d = 0; d < GGML_MAX_DIMS; d++) {
        if (t->ne[d] > 1) {
            last = d;
        }
    }
    int n = (int) t->ne[last];
    if (last == 0 || n > MAX_TOKENS) {
        /* a vector without a token dimension (not expected for these nodes) */
        n = 1;
        last = 0;
    }
    const char *base_ptr = (const char *) t->data;
    size_t feat = 1;
    for (int d = 0; d < last; d++) {
        feat *= (size_t) t->ne[d];
    }
    for (int tok = 0; tok < n; tok++) {
        fprintf(tf, "%s %d", name, tok);
        /* read the features of token `tok` with the tensor's byte strides, innermost dimension first */
        for (size_t f = 0; f < feat; f++) {
            size_t rem = f;
            size_t off = (size_t) tok * t->nb[last];
            for (int d = 0; d < last; d++) {
                size_t c = rem % (size_t) t->ne[d];
                rem /= (size_t) t->ne[d];
                off += c * t->nb[d];
            }
            float v;
            memcpy(&v, base_ptr + off, sizeof v);
            fprintf(tf, " %.9e", v);
        }
        fprintf(tf, "\n");
    }
    dumped++;
    return true;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s model.gguf trace_out tokens.txt\n", argv[0]);
        return 2;
    }
    const char *trace_path = argv[2];
    static int toks[MAX_TOKENS];
    int n = 0;
    {
        FILE *tfp = fopen(argv[3], "r");
        int v;
        while (tfp && n < MAX_TOKENS && fscanf(tfp, "%d", &v) == 1) toks[n++] = v;
        if (tfp) fclose(tfp);
    }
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

    tf = fopen(trace_path, "w");
    if (!tf) {
        fprintf(stderr, "cannot write %s\n", trace_path);
        return 7;
    }

    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n + 16;
    cp.n_batch = n;
    cp.n_ubatch = n;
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
        batch.token[i] = (llama_token) toks[i];
        batch.pos[i] = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = 1;
    }
    batch.n_tokens = n;
    n_tok = n;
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

    fclose(tf);
    fprintf(stderr, "trace: %d tensors (%d tokens) written to %s\n", dumped, n_tok, trace_path);

    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
