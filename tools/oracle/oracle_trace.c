/*
 * Oracle harness with a per-tensor trace of the qwen2moe graph (spec S17c-U12, tools/oracle/README.md section 8).
 * Shared implementation and MIT attribution: tools/oracle/oracle_trace_common.h.
 * Usage: oracle_trace model.gguf TRACE_OUT tok0 [tok1 ...]
 */
#include "oracle_trace_common.h"

/* the base names (without `-<layer>`) of the tensors written; qwen2moe graph nodes, see models/qwen2moe.cpp */
static const char *const wanted_base[] = {
    "attn_norm", "Qcur", "Kcur", "Vcur", "kqv_out", "ffn_inp", "ffn_norm",
    "ffn_moe_logits", "ffn_moe_probs", "ffn_moe_weights", "ffn_moe_out",
    "ffn_shexp_gate_inp", "ffn_shexp_gate", "ffn_shexp", "ffn_shexp_out",
    "ffn_out", "l_out", "result_norm", "result_output", NULL,
};

int main(int argc, char **argv) {
    return trace_argv(argc, argv, wanted_base);
}
