/*
 * Shared implementation of the per-tensor llama.cpp trace harnesses: oracle_trace.c, oracle_trace_qwen4.c,
 * oracle_trace_long.c and oracle_trace41.c (tools/oracle/README.md sections 8 and 13). Each executable keeps its own
 * wanted node names; this header holds the suffix matcher, the strided trace writer, the eval callback, the llama.cpp
 * setup and the ordinary argv entry point (trace_argv).
 *
 * Same configuration as oracle_qwen3moe.c (CPU, one thread, F32 K/V, flash attention off, one batch), and the same
 * logits on stdout (one line per token, %.9e). In addition, the scheduler's eval callback writes the named
 * intermediate tensors of the graph to TRACE_OUT, one line per tensor and token: `name token v0 v1 ...` (%.9e, row-major
 * over the non-token dimensions). Tensors are selected by their llama.cpp name (base name without the `-<layer>` suffix).
 * A name that the graph emits more than once (`Qcur-N` before and after RoPE) is written once per occurrence, in graph
 * order, so the last occurrence of a (name, token) pair is the value the next node read.
 *
 * Attribution: uses the public C API of llama.cpp (MIT License, Copyright (c) 2023-2026 The ggml authors), built from a
 * copy of the vendored tree in upstream Strata (third_party/llama.cpp). No llama.cpp source is copied here.
 */
#ifndef ORACLE_TRACE_COMMON_H
#define ORACLE_TRACE_COMMON_H

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* state of one traced run; passed to the eval callback as its user data */
struct trace_state {
    FILE *out;
    const char *const *wanted_base;
    int max_tokens;
    int dumped;
};

/* one run: the entry point supplies the wanted names, tokens, token limit and context/batch sizes */
struct trace_run_spec {
    const char *const *wanted_base;
    const int *tokens;
    int n_tokens;
    int max_tokens;
    int n_ctx;
    int n_batch; /* also the micro-batch size */
};

/* returns the base name (suffix "-<digits>" removed) into buf and 1 if the tensor is one we write */
static inline int trace_wanted_name(const char *name, const char *const *wanted_base, char *buf, size_t cap) {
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

/* writes the features of every token with the tensor's byte strides; the last non-trivial dim is the token dim */
static inline void trace_write_tensor(FILE *out, const char *name, const void *data,
                                      const int64_t ne[GGML_MAX_DIMS], const size_t nb[GGML_MAX_DIMS],
                                      int max_tokens) {
    /* token dimension: the last non-trivial one; features: the dimensions before it, flattened, innermost first */
    int last = 0;
    for (int d = 0; d < GGML_MAX_DIMS; d++) {
        if (ne[d] > 1) {
            last = d;
        }
    }
    int n = (int) ne[last];
    if (last == 0 || n > max_tokens) {
        /* a vector without a token dimension (not expected for these nodes) */
        n = 1;
        last = 0;
    }
    const char *base_ptr = (const char *) data;
    size_t feat = 1;
    for (int d = 0; d < last; d++) {
        feat *= (size_t) ne[d];
    }
    for (int tok = 0; tok < n; tok++) {
        fprintf(out, "%s %d", name, tok);
        /* read the features of token `tok` with the tensor's byte strides, innermost dimension first */
        for (size_t f = 0; f < feat; f++) {
            size_t rem = f;
            size_t off = (size_t) tok * nb[last];
            for (int d = 0; d < last; d++) {
                size_t c = rem % (size_t) ne[d];
                rem /= (size_t) ne[d];
                off += c * nb[d];
            }
            float v;
            memcpy(&v, base_ptr + off, sizeof v);
            fprintf(out, " %.9e", v);
        }
        fprintf(out, "\n");
    }
}

static inline bool trace_eval_cb(struct ggml_tensor *t, bool ask, void *user) {
    struct trace_state *state = (struct trace_state *) user;
    const char *name = ggml_get_name(t);
    char base[128];
    if (!trace_wanted_name(name, state->wanted_base, base, sizeof base)) {
        return false;
    }
    if (ask) {
        return true;
    }
    if (t->type != GGML_TYPE_F32 || !ggml_backend_buffer_is_host(t->buffer)) {
        fprintf(stderr, "trace tensor %s: not host f32\n", name);
        exit(6);
    }
    trace_write_tensor(state->out, name, t->data, t->ne, t->nb, state->max_tokens);
    state->dumped++;
    return true;
}

static inline int trace_run(const char *model_path, const char *trace_path, const struct trace_run_spec *spec) {
    llama_backend_init();

    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    struct llama_model *model = llama_model_load_from_file(model_path, mp);
    if (!model) {
        fprintf(stderr, "failed to load %s\n", model_path);
        return 3;
    }

    struct trace_state state = {
        .out = NULL,
        .wanted_base = spec->wanted_base,
        .max_tokens = spec->max_tokens,
        .dumped = 0,
    };
    state.out = fopen(trace_path, "w");
    if (!state.out) {
        fprintf(stderr, "cannot write %s\n", trace_path);
        return 7;
    }

    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = spec->n_ctx;
    cp.n_batch = spec->n_batch;
    cp.n_ubatch = spec->n_batch;
    cp.n_threads = 1;
    cp.n_threads_batch = 1;
    cp.type_k = GGML_TYPE_F32;
    cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.cb_eval = trace_eval_cb;
    cp.cb_eval_user_data = &state;

    struct llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        fprintf(stderr, "failed to create context\n");
        return 4;
    }

    const int n = spec->n_tokens;
    struct llama_batch batch = llama_batch_init(n, 0, 1);
    for (int i = 0; i < n; i++) {
        batch.token[i] = (llama_token) spec->tokens[i];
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

    fclose(state.out);
    fprintf(stderr, "trace: %d tensors (%d tokens) written to %s\n", state.dumped, n, trace_path);

    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}

/* the ordinary harnesses: argv tokens, at most 64, context and batch 64 */
static inline int trace_argv(int argc, char **argv, const char *const *wanted_base) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s model.gguf trace_out token...\n", argv[0]);
        return 2;
    }
    const int n = argc - 3;
    if (n > 64) {
        fprintf(stderr, "at most %d tokens\n", 64);
        return 2;
    }
    int tokens[64];
    for (int i = 0; i < n; i++) {
        tokens[i] = atoi(argv[3 + i]);
    }
    const struct trace_run_spec spec = {
        .wanted_base = wanted_base,
        .tokens = tokens,
        .n_tokens = n,
        .max_tokens = 64,
        .n_ctx = 64,
        .n_batch = 64,
    };
    return trace_run(argv[1], argv[2], &spec);
}

#endif
