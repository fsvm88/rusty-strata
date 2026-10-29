/*
 * tokenize_batch: llama.cpp tokenizer oracle for many strings in one process (S02-R016..R019, S17-R005).
 *
 * Loads only the vocabulary of a GGUF (vocab_only), then tokenizes each input line with llama_tokenize(add_special=false),
 * i.e. the same settings as `llama-tokenize --ids --no-bos` (`--no-parse-special` when PARSE_SPECIAL is 0).
 * Input: one string per line, UTF-8 encoded as lowercase hex (so no shell or newline quoting is involved; an empty line is
 * the empty string). Output: one line per input, the token ids separated by single spaces.
 *
 * ADD_SPECIAL (optional fourth argument, default 0) is llama_tokenize's add_special: with 1, llama.cpp adds the BOS (and
 * EOS, when the model sets add_eos). S02-R033 uses it. The default keeps the earlier BPE goldens unchanged.
 *
 * Build (see tools/oracle/README.md section 5), from the repo root:
 *   gcc -O2 -Wall -Wextra -I"$SRC/include" -I"$SRC/ggml/include" tools/oracle/tokenize_batch.c -o "$OUT" \
 *       -L"$BUILD/bin" -lllama -lggml -lggml-base -Wl,-rpath,"$BUILD/bin"
 * Usage: tokenize_batch MODEL.gguf PARSE_SPECIAL(0|1) INPUT_HEX_LINES [ADD_SPECIAL(0|1)]
 */
#include "llama.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* llama.cpp logs (model load, tokenizer info) go to stderr; only errors are kept. */
static void quiet_log(enum ggml_log_level level, const char * text, void * user_data) {
    (void) user_data;
    if (level >= GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
}

static int hex_val(int c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

int main(int argc, char ** argv) {
    if (argc != 4 && argc != 5) {
        fprintf(stderr, "usage: %s MODEL.gguf PARSE_SPECIAL(0|1) INPUT_HEX_LINES [ADD_SPECIAL(0|1)]\n", argv[0]);
        return 2;
    }
    const int parse_special = atoi(argv[2]);
    const int add_special = argc == 5 ? atoi(argv[4]) : 0;
    llama_log_set(quiet_log, NULL);
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    struct llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        fprintf(stderr, "tokenize_batch: cannot load vocabulary of %s\n", argv[1]);
        return 1;
    }
    const struct llama_vocab * vocab = llama_model_get_vocab(model);
    FILE * in = fopen(argv[3], "r");
    if (!in) {
        fprintf(stderr, "tokenize_batch: cannot open %s\n", argv[3]);
        return 1;
    }
    char * line = NULL;
    size_t cap = 0;
    ssize_t got;
    while ((got = getline(&line, &cap, in)) != -1) {
        size_t n = (size_t) got;
        while (n > 0 && (line[n - 1] == '\n' || line[n - 1] == '\r')) n--;
        if (n % 2 != 0) {
            fprintf(stderr, "tokenize_batch: odd-length hex line\n");
            return 1;
        }
        size_t len = n / 2;
        char * text = malloc(len + 1);
        for (size_t i = 0; i < len; i++) {
            int hi = hex_val(line[2 * i]), lo = hex_val(line[2 * i + 1]);
            if (hi < 0 || lo < 0) {
                fprintf(stderr, "tokenize_batch: bad hex digit\n");
                return 1;
            }
            text[i] = (char) (hi * 16 + lo);
        }
        text[len] = '\0';
        /* every token is at least one byte, so len + 8 slots always suffice */
        llama_token * toks = malloc((len + 8) * sizeof(llama_token));
        int32_t count = llama_tokenize(vocab, text, (int32_t) len, toks, (int32_t) (len + 8), add_special != 0, parse_special != 0);
        if (count < 0) {
            fprintf(stderr, "tokenize_batch: llama_tokenize returned %d\n", count);
            return 1;
        }
        for (int32_t i = 0; i < count; i++) {
            printf(i ? " %d" : "%d", (int) toks[i]);
        }
        printf("\n");
        free(toks);
        free(text);
    }
    free(line);
    fclose(in);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
