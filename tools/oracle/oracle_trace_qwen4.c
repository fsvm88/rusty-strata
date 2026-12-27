/*
 * Oracle harness with a per-tensor trace of the qwen4exp graph (spec S17c-U12, tools/oracle/README.md section 8).
 * Shared implementation and MIT attribution: tools/oracle/oracle_trace_common.h.
 * Usage: oracle_trace_qwen4 model.gguf TRACE_OUT tok0 [tok1 ...]
 */
#include "oracle_trace_common.h"

/* the base names (without `-<layer>`) of the tensors written */
static const char *const wanted_base[] = {
    "hc_combine", "ffn_out", "linear_attn_out", "attn_output", "hc_mixed", "hc_inject", "ple_embd", "ple_conv_out",
    "ple_gated_value", "result_norm", "result_output", NULL,
};

int main(int argc, char **argv) {
    return trace_argv(argc, argv, wanted_base);
}
