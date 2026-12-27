/*
 * Oracle harness with a per-tensor trace of the DeepSeek V4.1 graph (spec S17i, tools/oracle/README.md section 13).
 * Shared implementation and MIT attribution: tools/oracle/oracle_trace_common.h.
 * Usage: oracle_trace model.gguf TRACE_OUT tok0 [tok1 ...]
 */
#include "oracle_trace_common.h"

/* the base names (without `-<layer>`) of the tensors written; DeepSeek V4.1 graph nodes, see models/deepseek41.cpp */
static const char *const wanted_base[] = {
    "engram_out", "attn_norm", "qr_norm", "q", "kv", "attn_derope", "attn_wo_a", "attn_out", "hc_attn_post", "ffn_norm", "ffn_moe_weights", "ffn_moe_out", "ffn_shexp", "ffn_out", "l_out", "hc_out", "result_norm", NULL,
};

int main(int argc, char **argv) {
    return trace_argv(argc, argv, wanted_base);
}
