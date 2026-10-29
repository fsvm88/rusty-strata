/*
 * detokenize_batch: llama.cpp detokenizer oracle for many id sequences in one process (S02-R034..R036, S02-R041).
 *
 * Loads only the vocabulary of a GGUF (vocab_only), then detokenizes each input line with
 * llama_detokenize(remove_special = false, unparse_special = true): specials are rendered, BOS/EOS are not removed.
 * Input: one id sequence per line, ids in decimal separated by single spaces; an empty line is the empty sequence.
 * Output: one line per input, the RAW output bytes as lowercase hex (no UTF-8 replacement, so invalid byte sequences are kept).
 *
 * Build (see tools/oracle/README.md section 9), from the repo root:
 *   gcc -O2 -Wall -Wextra -I"$SRC/include" -I"$SRC/ggml/include" tools/oracle/detokenize_batch.c -o "$OUT" \
 *       -L"$BUILD/bin" -lllama -lggml -lggml-base -Wl,-rpath,"$BUILD/bin"
 * Usage: detokenize_batch MODEL.gguf INPUT_ID_LINES
 */
#include "llama.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* llama.cpp logs go to stderr; only errors are kept. */
static void quiet_log(enum ggml_log_level level, const char * text, void * user_data) {
    (void) user_data;
    if (level >= GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
}

int main(int argc, char ** argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s MODEL.gguf INPUT_ID_LINES\n", argv[0]);
        return 2;
    }
    llama_log_set(quiet_log, NULL);
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    struct llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        fprintf(stderr, "detokenize_batch: cannot load vocabulary of %s\n", argv[1]);
        return 1;
    }
    const struct llama_vocab * vocab = llama_model_get_vocab(model);
    FILE * in = fopen(argv[2], "r");
    if (!in) {
        fprintf(stderr, "detokenize_batch: cannot open %s\n", argv[2]);
        return 1;
    }
    char * line = NULL;
    size_t cap = 0;
    ssize_t got;
    while ((got = getline(&line, &cap, in)) != -1) {
        /* parse the ids of this line */
        size_t n_ids = 0, ids_cap = 16;
        llama_token * ids = malloc(ids_cap * sizeof(llama_token));
        const char * p = line;
        while (*p == ' ') p++;
        while (*p && *p != '\n' && *p != '\r') {
            char * end = NULL;
            long v = strtol(p, &end, 10);
            if (end == p || v < 0) {
                fprintf(stderr, "detokenize_batch: bad id at %s", p);
                return 1;
            }
            if (n_ids == ids_cap) {
                ids_cap *= 2;
                ids = realloc(ids, ids_cap * sizeof(llama_token));
            }
            ids[n_ids++] = (llama_token) v;
            p = end;
            while (*p == ' ') p++;
        }
        /* output buffer: generous, retried once with the size llama.cpp reports if it is too small */
        int32_t buf_cap = (int32_t) (16 * n_ids + 64);
        char * buf = malloc((size_t) buf_cap);
        int32_t written = llama_detokenize(vocab, ids, (int32_t) n_ids, buf, buf_cap, false, true);
        if (written < 0) {
            buf_cap = -written;
            buf = realloc(buf, (size_t) buf_cap);
            written = llama_detokenize(vocab, ids, (int32_t) n_ids, buf, buf_cap, false, true);
        }
        if (written < 0) {
            fprintf(stderr, "detokenize_batch: llama_detokenize returned %d\n", written);
            return 1;
        }
        for (int32_t i = 0; i < written; i++) {
            printf("%02x", (unsigned char) buf[i]);
        }
        printf("\n");
        free(buf);
        free(ids);
    }
    free(line);
    fclose(in);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
