/*
 * Per-layer trace of a long decode for the deepseek4 / deepseek41 graphs (spec S17i, tools/oracle/README.md section 13):
 * reads up to 512 tokens from tokens.txt, with context n + 16 and batch n.
 * Shared implementation and MIT attribution: tools/oracle/oracle_trace_common.h.
 * Usage: oracle_trace model.gguf TRACE_OUT tokens.txt
 */
#include "oracle_trace_common.h"

#define MAX_TOKENS 512

/* the base names (without `-<layer>`) of the tensors written */
static const char *const wanted_base[] = {
    "l_out", "hc_attn_post", "attn_out", "qr_norm", "q_norm", "q", "kv_norm", "kv", "hc_attn_pre", "attn_norm", "ffn_norm", "ffn_moe_out", "ffn_shexp", "ffn_out", "hc_ffn_pre", NULL,
};

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s model.gguf trace_out tokens.txt\n", argv[0]);
        return 2;
    }
    static int tokens[MAX_TOKENS];
    int n = 0;
    {
        FILE *tfp = fopen(argv[3], "r");
        int v;
        while (tfp && n < MAX_TOKENS && fscanf(tfp, "%d", &v) == 1) tokens[n++] = v;
        if (tfp) fclose(tfp);
    }
    const struct trace_run_spec spec = {
        .wanted_base = wanted_base,
        .tokens = tokens,
        .n_tokens = n,
        .max_tokens = MAX_TOKENS,
        .n_ctx = n + 16,
        .n_batch = n,
    };
    return trace_run(argv[1], argv[2], &spec);
}
