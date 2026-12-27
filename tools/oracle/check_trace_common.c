/*
 * Checks for the shared code of the per-tensor trace harnesses (oracle_trace_common.h): the suffix matcher, the
 * strided tensor writer and the eval-callback filter. Build against the same libllama build as the harnesses
 * (tools/oracle/README.md section 8):
 *
 *   gcc -O2 -Wall -Wextra -I"$SCRATCH/oracle/src/include" -I"$SCRATCH/oracle/src/ggml/include" \
 *     tools/oracle/check_trace_common.c -o "$SCRATCH/oracle/check_trace_common" \
 *     -L"$SCRATCH/oracle/build/bin" -lllama -lggml -lggml-base -Wl,-rpath,"$SCRATCH/oracle/build/bin"
 *   "$SCRATCH/oracle/check_trace_common"
 */
#include "oracle_trace_common.h"

static int failures = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        failures++; \
    } \
} while (0)

static void check_wanted_names(void) {
    static const char *const wanted[] = {"attn_norm", "name", "Qcur", NULL};
    char buf[128];

    CHECK(trace_wanted_name("name", wanted, buf, sizeof buf) == 1 && strcmp(buf, "name") == 0);
    CHECK(trace_wanted_name("name-12", wanted, buf, sizeof buf) == 1 && strcmp(buf, "name") == 0);
    CHECK(trace_wanted_name("name-0", wanted, buf, sizeof buf) == 1 && strcmp(buf, "name") == 0);
    CHECK(trace_wanted_name("attn_norm-7", wanted, buf, sizeof buf) == 1 && strcmp(buf, "attn_norm") == 0);
    CHECK(trace_wanted_name("Qcur-3", wanted, buf, sizeof buf) == 1 && strcmp(buf, "Qcur") == 0);

    /* nonnumeric suffixes and names that only look like a layer suffix are not stripped */
    CHECK(trace_wanted_name("name-abc", wanted, buf, sizeof buf) == 0);
    CHECK(trace_wanted_name("name-", wanted, buf, sizeof buf) == 0);
    CHECK(trace_wanted_name("name-12x", wanted, buf, sizeof buf) == 0);
    CHECK(trace_wanted_name("name12", wanted, buf, sizeof buf) == 0);
    CHECK(trace_wanted_name("name--12", wanted, buf, sizeof buf) == 0);
    CHECK(trace_wanted_name("name-12-3", wanted, buf, sizeof buf) == 0);
    CHECK(trace_wanted_name("-12", wanted, buf, sizeof buf) == 0);
    CHECK(trace_wanted_name("12", wanted, buf, sizeof buf) == 0);
    CHECK(trace_wanted_name("", wanted, buf, sizeof buf) == 0);
    CHECK(trace_wanted_name("xname-12", wanted, buf, sizeof buf) == 0);

    /* the base plus its terminator must fit */
    CHECK(trace_wanted_name("name-12", wanted, buf, 5) == 1 && strcmp(buf, "name") == 0);
    CHECK(trace_wanted_name("name-12", wanted, buf, 4) == 0);
}

static void check_written(const char *name, const void *data,
                          const int64_t ne[GGML_MAX_DIMS], const size_t nb[GGML_MAX_DIMS],
                          int max_tokens, const char *want) {
    FILE *tmp = tmpfile();
    CHECK(tmp != NULL);
    if (!tmp) {
        return;
    }
    trace_write_tensor(tmp, name, data, ne, nb, max_tokens);
    rewind(tmp);
    char got[4096];
    size_t n = fread(got, 1, sizeof got - 1, tmp);
    got[n] = '\0';
    CHECK(strcmp(got, want) == 0);
    if (strcmp(got, want) != 0) {
        fprintf(stderr, "expected:\n%s\ngot:\n%s\n", want, got);
    }
    fclose(tmp);
}

static void check_strided_writer(void) {
    float data[256];
    for (int i = 0; i < 256; i++) {
        data[i] = (float) (i + 1);
    }
    const int64_t ne[4] = {2, 3, 2, 1};
    const size_t nb[4] = {2 * sizeof(float), 5 * sizeof(float), 31 * sizeof(float), 0};
    /* d0 stride 2 floats, d1 stride 5 floats (innermost dim first), token stride 31 floats */
    const float expect[2][6] = {
        {1, 3, 6, 8, 11, 13},
        {32, 34, 37, 39, 42, 44},
    };
    char want[4096];
    size_t pos = 0;
    for (int tok = 0; tok < 2; tok++) {
        pos += (size_t) snprintf(want + pos, sizeof want - pos, "strided-7 %d", tok);
        for (int f = 0; f < 6; f++) {
            pos += (size_t) snprintf(want + pos, sizeof want - pos, " %.9e", (double) expect[tok][f]);
        }
        pos += (size_t) snprintf(want + pos, sizeof want - pos, "\n");
    }
    check_written("strided-7", data, ne, nb, 64, want);
}

static void check_writer_boundaries(void) {
    const float vec[3] = {1.5f, -2.25f, 3.75f};
    const int64_t ne_vec[4] = {3, 1, 1, 1};
    const size_t nb_vec[4] = {sizeof(float), 3 * sizeof(float), 3 * sizeof(float), 3 * sizeof(float)};

    /* a tensor without a non-trivial token dimension writes its first value as token 0 */
    check_written("vec", vec, ne_vec, nb_vec, 64, "vec 0 1.500000000e+00\n");

    /* a token count equal to max_tokens is written in full; one above is treated as a vector */
    const float mat[4] = {1, 2, 3, 4};
    const int64_t ne_mat[4] = {2, 2, 1, 1};
    const size_t nb_mat[4] = {sizeof(float), 2 * sizeof(float), 4 * sizeof(float), 4 * sizeof(float)};
    check_written("mat", mat, ne_mat, nb_mat, 2,
                  "mat 0 1.000000000e+00 2.000000000e+00\nmat 1 3.000000000e+00 4.000000000e+00\n");
    check_written("lim", mat, ne_mat, nb_mat, 1, "lim 0 1.000000000e+00\n");
}

static void check_eval_filter(void) {
    static const char *const wanted[] = {"name", NULL};
    struct trace_state state = {
        .out = NULL,
        .wanted_base = wanted,
        .max_tokens = 64,
        .dumped = 0,
    };
    struct ggml_tensor t;
    memset(&t, 0, sizeof t);
    snprintf(t.name, sizeof t.name, "name-12");
    CHECK(trace_eval_cb(&t, true, &state) == true);
    snprintf(t.name, sizeof t.name, "name-abc");
    CHECK(trace_eval_cb(&t, true, &state) == false);
    snprintf(t.name, sizeof t.name, "other-12");
    CHECK(trace_eval_cb(&t, true, &state) == false);
}

int main(void) {
    check_wanted_names();
    check_strided_writer();
    check_writer_boundaries();
    check_eval_filter();
    if (failures != 0) {
        fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    printf("all trace-common checks passed\n");
    return 0;
}
