/* llama.cpp's `clean_spaces` detokenizer pass (S02-O6).
 *
 * The function below is the `if (clean_spaces) { ... }` block of `llama_vocab::impl::tokenizer_decode`,
 * `third_party/llama.cpp/src/llama-vocab.cpp` L3835-3901 of the upstream checkout, copied verbatim into a function
 * (only the trailing `return total <= text_len_max ? -total : total;` becomes `return total;`: the block only shrinks
 * the buffer, so the comparison always holds).
 *
 * Reads length-prefixed records (u32 LE length, bytes) from stdin and writes the cleaned records to stdout in the same
 * form. Used by `gen_clean_spaces.py` to produce `testdata/tokenizer/clean_spaces.json`.
 *
 *   cc -O2 -o /tmp/opencode/clean_spaces clean_spaces.c
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int32_t clean_spaces(char * text, int32_t total) {
    // first pass: characters ?!.,
    const int32_t total1 = total;
    total = total ? 1 : 0;
    for (int32_t i = 1; i < total1; ++i) {
        const char x = text[i];
        if (text[i - 1] == ' ') {
            if (x == '?' || x == '!' || x == '.' || x == ',') {  // " ?", " !", " .", " ,"
                total--;  // remove space
            }
        }
        text[total++] = x;
    }

    // second pass: strip single apostrophe between spaces
    const int32_t total2 = total;
    total = total ? 1 : 0;
    for (int32_t i = 1; i < total2; ++i) {
        const char x = text[i];
        if (x == '\'' && i + 1 < total2 && text[i - 1] == ' ' && text[i + 1] == ' ') {  // " ' "
            total--;           // remove prev space
            text[++i] = '\0';  // remove next space
        }
        text[total++] = x;
    }

    // third pass: apostrophe contractions
    const int32_t total3 = total;
    total = total ? 1 : 0;
    for (int32_t i = 1; i < total3; ++i) {
        const char x = text[i];
        if (text[i - 1] == ' ') {
            if (x == '\'' && i + 1 < total3) {
                const char x1 = text[i + 1];
                if (x1 == 't' || x1 == 'd') {  // " 't", " 'd"
                    //total--;  // remove space
                } else if (x1 == 's' || x1 == 'm') {  // " 's", " 'm"
                    total--;  // remove space
                } else if (i + 2 < total3) {
                    const char x2 = text[i + 2];
                    if ((x1 == 'l' && x2 == 'l')) {  // " 'll"
                        //total--;  // remove space
                    } else if ((x1 == 'r' && x2 == 'e') || (x1 == 'v' && x2 == 'e')) {  // " 're", " 've"
                        total--;  // remove space
                    } else {
                        //total--;  // remove space
                    }
                } else {
                    //total--;  // remove space
                }
            }
        }
        text[total++] = x;
    }

    return total;
}

static int read_u32(uint32_t * v) {
    unsigned char b[4];
    if (fread(b, 1, 4, stdin) != 4) {
        return 0;
    }
    *v = (uint32_t) b[0] | (uint32_t) b[1] << 8 | (uint32_t) b[2] << 16 | (uint32_t) b[3] << 24;
    return 1;
}

int main(void) {
    uint32_t n;
    while (read_u32(&n)) {
        char * buf = malloc((size_t) n + 1);
        if (!buf) {
            return 1;
        }
        if (fread(buf, 1, n, stdin) != n) {
            return 1;
        }
        const int32_t out = clean_spaces(buf, (int32_t) n);
        unsigned char h[4] = { (unsigned char) out, (unsigned char) (out >> 8), (unsigned char) (out >> 16),
                               (unsigned char) (out >> 24) };
        fwrite(h, 1, 4, stdout);
        fwrite(buf, 1, (size_t) out, stdout);
        free(buf);
    }
    return 0;
}
