/* Stub HIP ABI for builds without ROCm's hipcc (spec S11-R013): every call reports "not built" (1000). The safe API
 * maps that code to HipError::Missing, so the crate and the workspace build everywhere. */
#include <stddef.h>
#include <stdint.h>

#define STUB 1000

int strata_hip_device_count(void) { return 0; }
int strata_hip_device_info(int dev, char* name, int name_len, size_t* total, size_t* free_bytes) {
    (void)dev; (void)total; (void)free_bytes;
    if (name != NULL && name_len > 0) name[0] = '\0';
    return STUB;
}
const char* strata_hip_error_string(int code) {
    /* the validation codes of include/strata/kernels/validate.h: the stub never returns them, but the text stays in step */
    switch (code) {
        case 2001: return "invalid argument: a required pointer is null";
        case 2002: return "invalid argument: a count or dimension must be at least 1";
        case 2003: return "invalid argument: a count, offset or position must not be negative";
        case 2004: return "invalid argument: a value is outside its documented range";
        case 2005: return "invalid argument: a size or index computation overflows";
        case 2006: return "invalid argument: a stride does not cover its rows";
        case 2007: return "invalid argument: an unknown weight type, cache format or selector";
        case 2008: return "invalid argument: a row is not a whole number of quantization blocks";
        case 2009: return "invalid argument: the shape relation between arguments is broken";
        case 2010: return "invalid argument: an index or id is outside its table";
        case 2011: return "invalid argument: a byte count does not match the shape";
        default: return "HIP backend not built (no ROCm hipcc)";
    }
}
int strata_hip_stream_create(void** out) { (void)out; return STUB; }
int strata_hip_stream_destroy(void* stream) { (void)stream; return STUB; }
int strata_hip_stream_sync(void* stream) { (void)stream; return STUB; }
int strata_hip_event_create(void** out) { (void)out; return STUB; }
int strata_hip_event_destroy(void* ev) { (void)ev; return STUB; }
int strata_hip_event_record(void* ev, void* stream) { (void)ev; (void)stream; return STUB; }
int strata_hip_stream_wait_event(void* stream, void* ev) { (void)stream; (void)ev; return STUB; }
int strata_hip_event_sync(void* ev) { (void)ev; return STUB; }
int strata_hip_malloc(void** p, size_t bytes) { (void)p; (void)bytes; return STUB; }
int strata_hip_free(void* p) { (void)p; return STUB; }
int strata_hip_memset(void* p, int value, size_t bytes, void* stream) { (void)p; (void)value; (void)bytes; (void)stream; return STUB; }
int strata_hip_memcpy_h2d(void* dst, const void* src, size_t bytes, void* stream) { (void)dst; (void)src; (void)bytes; (void)stream; return STUB; }
int strata_hip_memcpy_d2h(void* dst, const void* src, size_t bytes, void* stream) { (void)dst; (void)src; (void)bytes; (void)stream; return STUB; }
int strata_hip_memcpy_d2d(void* dst, const void* src, size_t bytes, void* stream) { (void)dst; (void)src; (void)bytes; (void)stream; return STUB; }
size_t strata_hip_q8_1_bytes(int n_in, int ncols) { (void)n_in; (void)ncols; return 0; }
int strata_hip_mmvq_f32(int ty, const void* weights, const float* x, void* scratch, float* y, int n_in, int n_out, int ncols, void* stream) { (void)ty; (void)weights; (void)x; (void)scratch; (void)y; (void)n_in; (void)n_out; (void)ncols; (void)stream; return STUB; }
int strata_hip_mmvq_supported(int ty) { (void)ty; return 0; }
int strata_hip_mmvq_ids_supported(int ty) { (void)ty; return 0; }
int strata_hip_mmvq_ids_f32(int ty, const void* weights, const float* x, int broadcast, void* scratch, const int* ids, int id_stride, int id_slot, float* y, int n_in, int n_out, int ntok, size_t per_expert_bytes, void* stream) { (void)ty; (void)weights; (void)x; (void)broadcast; (void)scratch; (void)ids; (void)id_stride; (void)id_slot; (void)y; (void)n_in; (void)n_out; (void)ntok; (void)per_expert_bytes; (void)stream; return STUB; }
int strata_hip_embed(int kind, const void* table, int e, const int32_t* tokens, int n, float* out, void* stream) { (void)kind; (void)table; (void)e; (void)tokens; (void)n; (void)out; (void)stream; return STUB; }
int strata_hip_rms_norm(const float* x, const float* w, int n, float eps, float* out, void* stream) { (void)x; (void)w; (void)n; (void)eps; (void)out; (void)stream; return STUB; }
int strata_hip_qk_norm_rope(const float* x, const float* gain, int n_head, int hd, int n_rot, float eps, int pos, float theta_scale, const int* sections, float* out, const void* rc, void* stream) { (void)rc; (void)x; (void)gain; (void)n_head; (void)hd; (void)n_rot; (void)eps; (void)pos; (void)theta_scale; (void)sections; (void)out; (void)stream; return STUB; }
int strata_hip_kv_append(const float* k, const float* v, float* kc, float* vc, float* ks, float* vs, int nkv, int hd, int pos, int kfmt, int vfmt, void* stream) { (void)ks; (void)vs; (void)kfmt; (void)vfmt; (void)k; (void)v; (void)kc; (void)vc; (void)nkv; (void)hd; (void)pos; (void)stream; return STUB; }
int strata_hip_attention(const float* q, const float* kc, const float* vc, const float* gate, const int* cells, int n_pos, int n_head, int nkv, int hd, float* scores, float* out, int kmode, int vmode, const float* kscale, const float* vscale, void* stream) { (void)kmode; (void)vmode; (void)kscale; (void)vscale; (void)q; (void)kc; (void)vc; (void)gate; (void)cells; (void)n_pos; (void)n_head; (void)nkv; (void)hd; (void)scores; (void)out; (void)stream; return STUB; }
int strata_hip_gdn_conv(float* state, const float* qkv, const float* w, float* out, int channels, int kernel, void* stream) { (void)state; (void)qkv; (void)w; (void)out; (void)channels; (void)kernel; (void)stream; return STUB; }
int strata_hip_gdn_l2(float* x, int rows, int cols, float eps, void* stream) { (void)x; (void)rows; (void)cols; (void)eps; (void)stream; return STUB; }
int strata_hip_gdn_scale(float* x, int n, float scale, void* stream) { (void)x; (void)n; (void)scale; (void)stream; return STUB; }
int strata_hip_gdn_delta(float* state, const float* q, const float* k, const float* v, const float* g, const float* beta, float* out, int n_v, int n_k, int hd, void* stream) { (void)state; (void)q; (void)k; (void)v; (void)g; (void)beta; (void)out; (void)n_v; (void)n_k; (void)hd; (void)stream; return STUB; }
int strata_hip_gdn_norm_gate(const float* o, const float* z, const float* norm, float eps, int n_v, int hd, int sigmoid_gate, float* out, void* stream) { (void)o; (void)z; (void)norm; (void)eps; (void)n_v; (void)hd; (void)sigmoid_gate; (void)out; (void)stream; return STUB; }
int strata_hip_copy_at(const float* src, float* dst, int at, int n, void* stream) { (void)src; (void)dst; (void)at; (void)n; (void)stream; return STUB; }
int strata_hip_indexer_append(float* raw, const float* k, int pos, int dim, void* stream) { (void)raw; (void)k; (void)pos; (void)dim; (void)stream; return STUB; }
int strata_hip_indexer_pool(const float* raw, int first, int ratio, int dim, int blocks, float* out, void* stream) { (void)raw; (void)first; (void)ratio; (void)dim; (void)blocks; (void)out; (void)stream; return STUB; }
int strata_hip_indexer_scores(const float* qn, const float* pooled, int n_blocks, int n_head, int dim, float* scores, void* stream) { (void)qn; (void)pooled; (void)n_blocks; (void)n_head; (void)dim; (void)scores; (void)stream; return STUB; }
int strata_hip_qsa_select(const float* scores, int n_blocks, int ratio, int whole, int rest, int rem, int budget, int* cells, void* stream) { (void)scores; (void)n_blocks; (void)ratio; (void)whole; (void)rest; (void)rem; (void)budget; (void)cells; (void)stream; return STUB; }
int strata_hip_ple_gates(const float* key, const float* query, int e, int h, float scale, float* gates, void* stream) { (void)key; (void)query; (void)e; (void)h; (void)scale; (void)gates; (void)stream; return STUB; }
int strata_hip_ple_gated(const float* value, const float* gates, int e, int h, float* gated, void* stream) { (void)value; (void)gates; (void)e; (void)h; (void)gated; (void)stream; return STUB; }
int strata_hip_ple_conv(float* hist, const float* normalized, const float* w, float* out, int dh, int kern, int dil, void* stream) { (void)hist; (void)normalized; (void)w; (void)out; (void)dh; (void)kern; (void)dil; (void)stream; return STUB; }
int strata_hip_ple_add(float* res, const float* gated, const float* conv, int dh, void* stream) { (void)res; (void)gated; (void)conv; (void)dh; (void)stream; return STUB; }
int strata_hip_repeat(const float* x, int n, int times, float* out, void* stream) { (void)x; (void)n; (void)times; (void)out; (void)stream; return STUB; }
int strata_hip_hc_norm(const float* res, const float* norm, int e, int h, float eps, float* xn, void* stream) { (void)res; (void)norm; (void)e; (void)h; (void)eps; (void)xn; (void)stream; return STUB; }
int strata_hip_silu_scale(float* x, int n, float scale, void* stream) { (void)x; (void)n; (void)scale; (void)stream; return STUB; }
int strata_hip_hc_sum(const float* xn, const float* gate, int e, int h, float* out, void* stream) { (void)xn; (void)gate; (void)e; (void)h; (void)out; (void)stream; return STUB; }
int strata_hip_hc_combine(float* res, const float* block_out, const float* inject, int e, int h, void* stream) { (void)res; (void)block_out; (void)inject; (void)e; (void)h; (void)stream; return STUB; }
int strata_hip_split_qgate(const float* qfull, float* q, float* gate, int n_head, int hd, void* stream) { (void)qfull; (void)q; (void)gate; (void)n_head; (void)hd; (void)stream; return STUB; }
int strata_hip_router(const float* logits, int n, int k, int norm, float* probs, int32_t* ids, float* wts, void* stream) { (void)logits; (void)n; (void)k; (void)norm; (void)probs; (void)ids; (void)wts; (void)stream; return STUB; }
int strata_hip_rope(const float* x, int n_head, int hd, int n_rot, int pos, float theta_scale, int interleaved, float* out, const void* rc, void* stream) { (void)rc; (void)x; (void)n_head; (void)hd; (void)n_rot; (void)pos; (void)theta_scale; (void)interleaved; (void)out; (void)stream; return STUB; }
int strata_hip_silu_mul(float* gate, const float* up, int n, void* stream) { (void)gate; (void)up; (void)n; (void)stream; return STUB; }
int strata_hip_fill_zero(float* a, int n, void* stream) { (void)a; (void)n; (void)stream; return STUB; }
int strata_hip_moe_combine(const float* dn, const float* bias, const int* ids, const float* wts, const float* mixed, float* out, int used, int e, void* stream) { (void)dn; (void)bias; (void)ids; (void)wts; (void)mixed; (void)out; (void)used; (void)e; (void)stream; return STUB; }
int strata_hip_swiglu_oai_ids(const float* gu, const float* gate_b, const float* up_b, const int* ids, int used, int nff, float* act, void* stream) { (void)gu; (void)gate_b; (void)up_b; (void)ids; (void)used; (void)nff; (void)act; (void)stream; return STUB; }
int strata_hip_lfm2_conv(const float* bcx, const float* conv_w, float* state, float* y, int e, int l, void* stream) { (void)bcx; (void)conv_w; (void)state; (void)y; (void)e; (void)l; (void)stream; return STUB; }
int strata_hip_attention_split(const float* q, const float* kc, const float* vc, const float* sinks, const float* gate, int n_pos0, int n_head, int nkv, int hd, float* part, int stride, float* out, int rows, int n_swa, float attn_scale, int kmode, int vmode, const float* kscale, const float* vscale, int wmma_min_rows, int wmma_sub, void* stream) { (void)wmma_sub; (void)wmma_min_rows; (void)kmode; (void)vmode; (void)kscale; (void)vscale; (void)q; (void)kc; (void)vc; (void)sinks; (void)gate; (void)n_pos0; (void)n_head; (void)nkv; (void)hd; (void)part; (void)stride; (void)out; (void)rows; (void)n_swa; (void)attn_scale; (void)stream; return STUB; }
int strata_hip_kv_pack_rows(const float* src, void* kc, float* ks, int w, int pos0, int rows, int kmode, void* stream) { (void)src; (void)kc; (void)ks; (void)w; (void)pos0; (void)rows; (void)kmode; (void)stream; return STUB; }
int strata_hip_layer_norm_bias(const float* x, const float* w, const float* b, int n, float eps, float* out, void* stream) { (void)x; (void)w; (void)b; (void)n; (void)eps; (void)out; (void)stream; return STUB; }
int strata_hip_idx_select(const float* iq, const float* ik, const float* wts, int n, int n_head, int hd, float scale, int k, float* scores, int* cells, void* stream) { (void)iq; (void)ik; (void)wts; (void)n; (void)n_head; (void)hd; (void)scale; (void)k; (void)scores; (void)cells; (void)stream; return STUB; }
int strata_hip_scale_all(float* x, float s, int n, void* stream) { (void)x; (void)s; (void)n; (void)stream; return STUB; }
int strata_hip_relu_sq(float* x, int n, void* stream) { (void)x; (void)n; (void)stream; return STUB; }
int strata_hip_gelu_mul(float* g, const float* u, int n, void* stream) { (void)g; (void)u; (void)n; (void)stream; return STUB; }
int strata_hip_gelu_mul_fused(const float* gu, float* out, int ff, int used, void* stream) { (void)gu; (void)out; (void)ff; (void)used; (void)stream; return STUB; }
int strata_hip_rope_neox_tab(const float* x, float* out, int n_head, int hd, int n_rot, const float* tab, void* stream) { (void)x; (void)out; (void)n_head; (void)hd; (void)n_rot; (void)tab; (void)stream; return STUB; }
int strata_hip_scale_wts(float* wts, const int* ids, const float* scale, int used, void* stream) { (void)wts; (void)ids; (void)scale; (void)used; (void)stream; return STUB; }
int strata_hip_kda_step(const float* conv_out, const float* g_raw, const float* dt_b, const float* a, const float* beta_raw, float* s, float* out, int n_head, int di, int dk, float bound, float eps, void* stream) { (void)conv_out; (void)g_raw; (void)dt_b; (void)a; (void)beta_raw; (void)s; (void)out; (void)n_head; (void)di; (void)dk; (void)bound; (void)eps; (void)stream; return STUB; }
int strata_hip_kda_out(const float* out, const float* o_norm, const float* og, float* normed, int n_head, int dk, float eps, void* stream) { (void)out; (void)o_norm; (void)og; (void)normed; (void)n_head; (void)dk; (void)eps; (void)stream; return STUB; }
int strata_hip_head_sigmoid_gate(float* att, const float* gl, int n_head, int vd, int rows, void* stream) { (void)att; (void)gl; (void)n_head; (void)vd; (void)rows; (void)stream; return STUB; }
int strata_hip_mamba2_conv(const float* zxbcdt, const float* conv_w, const float* conv_b, float* state, float* conv_out, int di, int cd, int kernel, void* stream) { (void)zxbcdt; (void)conv_w; (void)conv_b; (void)state; (void)conv_out; (void)di; (void)cd; (void)kernel; (void)stream; return STUB; }
int strata_hip_mamba2_scan(const float* zxbcdt, const float* conv_out, const float* dt_b, const float* a, const float* dd, float* s, float* y, int di, int cd, int ds, int nh, int ng, void* stream) { (void)zxbcdt; (void)conv_out; (void)dt_b; (void)a; (void)dd; (void)s; (void)y; (void)di; (void)cd; (void)ds; (void)nh; (void)ng; (void)stream; return STUB; }
int strata_hip_group_rms_norm(const float* y, const float* w, float* out, int gw, int ng, float eps, void* stream) { (void)y; (void)w; (void)out; (void)gw; (void)ng; (void)eps; (void)stream; return STUB; }
int strata_hip_swiglu_oai_pairs(const float* gate, const float* up, const float* gate_b, const float* up_b, const int* ids, int n_pairs, int nff, float* act, void* stream) { (void)gate; (void)up; (void)gate_b; (void)up_b; (void)ids; (void)n_pairs; (void)nff; (void)act; (void)stream; return STUB; }
int strata_hip_moe_combine_rows(const float* dn, const float* bias, const int* ids, const float* wts, const float* mixed, float* out, int used, int e, int rows, void* stream) { (void)dn; (void)bias; (void)ids; (void)wts; (void)mixed; (void)out; (void)used; (void)e; (void)rows; (void)stream; return STUB; }
int strata_hip_grouped_supported(int ty) { (void)ty; return 0; }
int strata_hip_group_max_tiles(int n_pairs, int experts) { (void)n_pairs; (void)experts; return 0; }
int strata_hip_group_build(const int* ids, int n_pairs, int experts, int* perm, void* tiles, int* n_tiles, void* stream) { (void)ids; (void)n_pairs; (void)experts; (void)perm; (void)tiles; (void)n_tiles; (void)stream; return STUB; }
int strata_hip_quantize_q8_1(const float* x, void* scratch, int n_in, int ncols, void* stream) { (void)x; (void)scratch; (void)n_in; (void)ncols; (void)stream; return STUB; }
int strata_hip_mmvq_grouped(int ty, const void* w, size_t per_expert, const void* x_q8_1, int x_div, float* y, int n_in, int n_out, const int* perm, const void* tiles, const int* n_tiles, int max_tiles, void* stream) { (void)ty; (void)w; (void)per_expert; (void)x_q8_1; (void)x_div; (void)y; (void)n_in; (void)n_out; (void)perm; (void)tiles; (void)n_tiles; (void)max_tiles; (void)stream; return STUB; }
struct RopeCfg;
int strata_hip_mla_q(const float* q, float* qn, float* qpe, int n_head, int nope, int rp, int rows, const struct RopeCfg* rc, void* stream) { (void)q; (void)qn; (void)qpe; (void)n_head; (void)nope; (void)rp; (void)rows; (void)rc; (void)stream; return STUB; }
int strata_hip_mla_cache_rows(const float* kv, const float* norm_w, float* kc, int base, int kl, int rp, float eps, int rows, const struct RopeCfg* rc, void* stream) { (void)kv; (void)norm_w; (void)kc; (void)base; (void)kl; (void)rp; (void)eps; (void)rows; (void)rc; (void)stream; return STUB; }
int strata_hip_mla_attention(const float* qa, const float* qpe, const float* kc, int n_pos0, int n_head, int kl, int rp, float* scores, int score_stride, float* lat, float scale, int rows, void* stream) { (void)qa; (void)qpe; (void)kc; (void)n_pos0; (void)n_head; (void)kl; (void)rp; (void)scores; (void)score_stride; (void)lat; (void)scale; (void)rows; (void)stream; return STUB; }
int strata_hip_mla_attention_split(const float* qa, const float* qpe, const float* kc, int n0, int n_head, int kl, int rp, float* part, float* lat, float scale, int rows, int kmode, const float* kscale, const int* cells, void* stream) { (void)cells; (void)kmode; (void)kscale; (void)qa; (void)qpe; (void)kc; (void)n0; (void)n_head; (void)kl; (void)rp; (void)part; (void)lat; (void)scale; (void)rows; (void)stream; return STUB; }
int strata_hip_route_ds2(const float* logits, const float* bias, int n, int k, int sigmoid, int groups, int group_used, int norm, float scale, int* ids, float* wts, int rows, void* stream) { (void)logits; (void)bias; (void)n; (void)k; (void)sigmoid; (void)groups; (void)group_used; (void)norm; (void)scale; (void)ids; (void)wts; (void)rows; (void)stream; return STUB; }
int strata_hip_attention_sink(const float* q, const float* kc, const float* vc, const float* sinks, int n_pos0, int n_head, int nkv, int hd, float* scores, int score_stride, float* out, int rows, int n_swa, float attn_scale, void* stream) { (void)q; (void)kc; (void)vc; (void)sinks; (void)n_pos0; (void)n_head; (void)nkv; (void)hd; (void)scores; (void)score_stride; (void)out; (void)rows; (void)n_swa; (void)attn_scale; (void)stream; return STUB; }
int strata_hip_cpu_join(float* a, const float* y, const unsigned* flag, unsigned want, unsigned* err, int n, void* stream) { (void)a; (void)y; (void)flag; (void)want; (void)err; (void)n; (void)stream; return STUB; }
int strata_hip_pub_words(const int* src, int* dst, int n, unsigned* flag, unsigned gen, unsigned* counts, int layer_off, int n_expert, void* stream) { (void)src; (void)dst; (void)n; (void)flag; (void)gen; (void)counts; (void)layer_off; (void)n_expert; (void)stream; return STUB; }
int strata_hip_hc_sum_quant3(const float* xn, const float* gate, int e, int h, float* out, int flags, uint16_t* d8, int8_t* q8, void* q81, float* kd, int8_t* kq, void* stream) { (void)xn; (void)gate; (void)e; (void)h; (void)out; (void)flags; (void)d8; (void)q8; (void)q81; (void)kd; (void)kq; (void)stream; return STUB; }
int strata_hip_quantize_triple(const float* x, int n, int flags, uint16_t* d8, int8_t* q8, void* q81, float* kd, int8_t* kq, void* stream) { (void)x; (void)n; (void)flags; (void)d8; (void)q8; (void)q81; (void)kd; (void)kq; (void)stream; return STUB; }
int strata_hip_combine_pairs_gate(float* out, const float* tmp, const float* wts, int used, int e, int n, const float* stmp, const float* z, void* stream) { (void)out; (void)tmp; (void)wts; (void)used; (void)e; (void)n; (void)stmp; (void)z; (void)stream; return STUB; }
int strata_hip_mmvq_pair_pre(int ty, const void* w1, const void* w2, const void* xq, float* y1, float* y2, int n_in, int n_out, void* stream) { (void)ty; (void)w1; (void)w2; (void)xq; (void)y1; (void)y2; (void)n_in; (void)n_out; (void)stream; return STUB; }
int strata_hip_mmvq_triple_pre(int ty, const void* w1, const void* w2, const void* w3, const void* xq, float* y1, float* y2, float* y3, int n_in, int n1, int n2, int n3, void* stream) { (void)ty; (void)w1; (void)w2; (void)w3; (void)xq; (void)y1; (void)y2; (void)y3; (void)n_in; (void)n1; (void)n2; (void)n3; (void)stream; return STUB; }
int strata_hip_silu_scale_q81(float* x, int n, float scale, void* q81, void* stream) { (void)x; (void)n; (void)scale; (void)q81; (void)stream; return STUB; }
int strata_hip_hc_up_sum_inject(const void* w, const void* xq, const float* xn, float* out, int e, int h, int rank, const void* inj_w, float* y_inj, int inj_rows, void* stream) { (void)w; (void)xq; (void)xn; (void)out; (void)e; (void)h; (void)rank; (void)inj_w; (void)y_inj; (void)inj_rows; (void)stream; return STUB; }
int strata_hip_gdn_conv_gates_l2(float* state, const float* qkv, const float* cw, float* conv_out, int channels, int kernel, const float* braw, const float* araw, const float* dt, const float* a, float* beta, float* g, int nv, int l2_heads, float l2_eps, int l2_nscale, float l2_scale, void* stream) { (void)state; (void)qkv; (void)cw; (void)conv_out; (void)channels; (void)kernel; (void)braw; (void)araw; (void)dt; (void)a; (void)beta; (void)g; (void)nv; (void)l2_heads; (void)l2_eps; (void)l2_nscale; (void)l2_scale; (void)stream; return STUB; }
int strata_hip_gdn_delta_norm_gate_q81(float* state, const float* conv, int q_off, int k_off, int v_off, int stride, const float* g, const float* beta, const float* z, const float* normw, float eps, int sigmoid_gate, float* out, void* q81, int n_v, int n_k, void* stream) { (void)state; (void)conv; (void)q_off; (void)k_off; (void)v_off; (void)stride; (void)g; (void)beta; (void)z; (void)normw; (void)eps; (void)sigmoid_gate; (void)out; (void)q81; (void)n_v; (void)n_k; (void)stream; return STUB; }
int strata_hip_add_inplace(float* a, const float* b, int n, void* stream) { (void)a; (void)b; (void)n; (void)stream; return STUB; }
int strata_hip_axpy_weight(float* out, const float* tmp, float w, int n, void* stream) { (void)out; (void)tmp; (void)w; (void)n; (void)stream; return STUB; }
int strata_hip_argmax(const float* x, int n, int32_t* out, void* stream) { (void)x; (void)n; (void)out; (void)stream; return STUB; }
int strata_hip_logits_topk_scratch_ints(int n) { (void)n; return 0; }
int strata_hip_logits_topk(const float* x, int n, int k, int* scratch, int* out, void* stream) { (void)x; (void)n; (void)k; (void)scratch; (void)out; (void)stream; return STUB; }
int strata_hip_quantize_q8_0(const float* x, uint16_t* d, int8_t* qs, int n, void* stream) { (void)x; (void)d; (void)qs; (void)n; (void)stream; return STUB; }
int strata_hip_quantize_q8_k(const float* x, float* d, int8_t* qs, int n, void* stream) { (void)x; (void)d; (void)qs; (void)n; (void)stream; return STUB; }
int strata_hip_matvec_q8k(int ty, const uint8_t* w, const float* xd, const int8_t* xq, float* y, int n_in, int n_out, void* stream) { (void)ty; (void)w; (void)xd; (void)xq; (void)y; (void)n_in; (void)n_out; (void)stream; return STUB; }
int strata_hip_matvec_q8_0(const uint8_t* w, const uint16_t* xd, const int8_t* xq, float* y, int n_in, int n_out, void* stream) { (void)w; (void)xd; (void)xq; (void)y; (void)n_in; (void)n_out; (void)stream; return STUB; }
int strata_hip_matvec_f32(const float* w, const float* x, float* y, int n_in, int n_out, void* stream) { (void)w; (void)x; (void)y; (void)n_in; (void)n_out; (void)stream; return STUB; }
int strata_hip_matvec_f16(const uint16_t* w, const float* x, float* y, int n_in, int n_out, void* stream) { (void)w; (void)x; (void)y; (void)n_in; (void)n_out; (void)stream; return STUB; }
int strata_hip_matvec_bf16(const uint16_t* w, const float* x, float* y, int n_in, int n_out, void* stream) { (void)w; (void)x; (void)y; (void)n_in; (void)n_out; (void)stream; return STUB; }
typedef struct { int rows; int x_stride; int xd_stride; int y_stride; const int32_t* eids; int eslot; int eid_stride; size_t per_expert; } RowSel;
int strata_hip_matvec_q8k_rows(int ty, const uint8_t* w, const float* xd, const int8_t* xq, float* y, int n_in, int n_out, const RowSel* sel, void* stream) { (void)ty; (void)w; (void)xd; (void)xq; (void)y; (void)n_in; (void)n_out; (void)sel; (void)stream; return STUB; }
int strata_hip_matvec_q8_0_rows(const uint8_t* w, const uint16_t* xd, const int8_t* xq, float* y, int n_in, int n_out, const RowSel* sel, void* stream) { (void)w; (void)xd; (void)xq; (void)y; (void)n_in; (void)n_out; (void)sel; (void)stream; return STUB; }
int strata_hip_matvec_f32_rows(const float* w, const float* x, float* y, int n_in, int n_out, const RowSel* sel, void* stream) { (void)w; (void)x; (void)y; (void)n_in; (void)n_out; (void)sel; (void)stream; return STUB; }
int strata_hip_matvec_f16_rows(const uint16_t* w, const float* x, float* y, int n_in, int n_out, const RowSel* sel, void* stream) { (void)w; (void)x; (void)y; (void)n_in; (void)n_out; (void)sel; (void)stream; return STUB; }
int strata_hip_matvec_bf16_rows(const uint16_t* w, const float* x, float* y, int n_in, int n_out, const RowSel* sel, void* stream) { (void)w; (void)x; (void)y; (void)n_in; (void)n_out; (void)sel; (void)stream; return STUB; }
int strata_hip_attention_rows(const float* q, const float* kc, const float* vc, const float* gate, const int* cells, int n_pos0, int n_head, int nkv, int hd, float* scores, int score_stride, float* out, int rows, const float* kh, const float* vh, int ring, int win_start, int kmode, int vmode, const float* kscale, const float* vscale, void* stream) { (void)kmode; (void)vmode; (void)kscale; (void)vscale; (void)kh; (void)vh; (void)ring; (void)win_start; (void)q; (void)kc; (void)vc; (void)gate; (void)cells; (void)n_pos0; (void)n_head; (void)nkv; (void)hd; (void)scores; (void)score_stride; (void)out; (void)rows; (void)stream; return STUB; }
int strata_hip_hadamard_rows(const float* x, const float* signs, int width, int block, int hd, int nk, int rep, float scale, float* out, int rows, void* stream) { (void)x; (void)signs; (void)width; (void)block; (void)hd; (void)nk; (void)rep; (void)scale; (void)out; (void)rows; (void)stream; return STUB; }
int strata_hip_norm_had_q8(const float* x, const float* res, const float* gain, float eps, const float* signs, int width, int block, float* raw, float* sum_out, void* y, int rows, int q128, void* stream) { (void)x; (void)res; (void)gain; (void)eps; (void)signs; (void)width; (void)block; (void)raw; (void)sum_out; (void)y; (void)rows; (void)stream; return STUB; }
int strata_hip_had_q8(const float* x, const float* signs, int width, int block, int hd, int nk, int rep, void* y, int rows, int q128, void* stream) { (void)x; (void)signs; (void)width; (void)block; (void)hd; (void)nk; (void)rep; (void)y; (void)rows; (void)stream; return STUB; }
int strata_hip_silu_had_q8(const float* gate, const float* up, const float* signs, int width, int block, void* y, int rows, int q128, void* stream) { (void)gate; (void)up; (void)signs; (void)width; (void)block; (void)y; (void)rows; (void)stream; return STUB; }
int strata_hip_mmq(int ty, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ntok, float* partial, int split_max, void* stream) { (void)partial; (void)split_max; (void)ty; (void)weights; (void)x_q8_1; (void)y; (void)n_in; (void)n_out; (void)ntok; (void)stream; return STUB; }
int strata_hip_gdn_delta_rows_snap(float* state, const float* conv, int q_off, int k_off, int v_off, int stride, const float* g, const float* beta, float* out, int n_v, int n_k, int rows, float* snap, void* stream) { (void)state; (void)conv; (void)q_off; (void)k_off; (void)v_off; (void)stride; (void)g; (void)beta; (void)out; (void)n_v; (void)n_k; (void)rows; (void)snap; (void)stream; return STUB; }
int strata_hip_concat_rows(const float* a, const float* b, int e, int rows, float* out, void* stream) { (void)a; (void)b; (void)e; (void)rows; (void)out; (void)stream; return STUB; }
int strata_hip_mmq128(int ty, const void* weights, const float* x, void* scratch, float* y, int n_in, int n_out, int ntok, void* stream) { (void)ty; (void)weights; (void)x; (void)scratch; (void)y; (void)n_in; (void)n_out; (void)ntok; (void)stream; return STUB; }
int strata_hip_gdn_delta_rows_x4(float* state, const float* conv, int q_off, int k_off, int v_off, int stride, const float* g, const float* beta, float* out, int n_v, int n_k, int rows, float* snap, void* stream) { (void)state; (void)conv; (void)q_off; (void)k_off; (void)v_off; (void)stride; (void)g; (void)beta; (void)out; (void)n_v; (void)n_k; (void)rows; (void)snap; (void)stream; return STUB; }
int strata_hip_gdn_delta_rows_chunk(float* state, const float* conv, int q_off, int k_off, int v_off, int stride, const float* g, const float* beta, float* out, int n_v, int n_k, int rows, void* stream) { (void)state; (void)conv; (void)q_off; (void)k_off; (void)v_off; (void)stride; (void)g; (void)beta; (void)out; (void)n_v; (void)n_k; (void)rows; (void)stream; return STUB; }
int strata_hip_mmq128_pre(int ty, const void* weights, const void* x_q128, float* y, int n_in, int n_out, int ntok, float* partial, int split_max, void* stream) { (void)ty; (void)weights; (void)x_q128; (void)y; (void)n_in; (void)n_out; (void)ntok; (void)partial; (void)split_max; (void)stream; return STUB; }
int strata_hip_rms_norm_rows(const float* x, const float* w, int n, float eps, float* out, int rows, void* stream) { (void)x; (void)w; (void)n; (void)eps; (void)out; (void)rows; (void)stream; return STUB; }
int strata_hip_qk_norm_rope_rows(const float* x, const float* gain, int n_head, int hd, int n_rot, float eps, int pos0, int pos_step, float theta_scale, const int* sections, float* out, int rows, const void* rc, void* stream) { (void)rc; (void)x; (void)gain; (void)n_head; (void)hd; (void)n_rot; (void)eps; (void)pos0; (void)pos_step; (void)theta_scale; (void)sections; (void)out; (void)rows; (void)stream; return STUB; }
int strata_hip_kv_append_rows(const float* k, const float* v, float* kc, float* vc, float* ks, float* vs, int nkv, int hd, int pos0, int rows, int kfmt, int vfmt, void* stream) { (void)ks; (void)vs; (void)kfmt; (void)vfmt; (void)k; (void)v; (void)kc; (void)vc; (void)nkv; (void)hd; (void)pos0; (void)rows; (void)stream; return STUB; }
int strata_hip_router_rows(const float* logits, int n, int k, int norm, float* probs, int32_t* ids, float* wts, int rows, void* stream) { (void)logits; (void)n; (void)k; (void)norm; (void)probs; (void)ids; (void)wts; (void)rows; (void)stream; return STUB; }
int strata_hip_count_routes(const int32_t* ids, int rows, int k, int n_expert, uint32_t* counts, int layer_off, void* stream) { (void)ids; (void)rows; (void)k; (void)n_expert; (void)counts; (void)layer_off; (void)stream; return STUB; }
int strata_hip_axpy_weight_dev(float* out, const float* tmp, const float* wts, int slot, int wts_stride, int n, int rows, void* stream) { (void)out; (void)tmp; (void)wts; (void)slot; (void)wts_stride; (void)n; (void)rows; (void)stream; return STUB; }
int strata_hip_bucket_build(const int32_t* ids, int np, int n_exp, int32_t* tile_expert, int32_t* tile_pairs, int32_t* ntiles, void* stream) { (void)ids; (void)np; (void)n_exp; (void)tile_expert; (void)tile_pairs; (void)ntiles; (void)stream; return STUB; }
int strata_hip_bucket_matvec(int ty, const uint8_t* w_base, size_t per_expert, const uint8_t* const* eptrs, const float* xd, const int8_t* xq, float* y, int n_in, int n_out, int pair_div, int np, const int32_t* tile_expert, const int32_t* tile_pairs, const int32_t* ntiles, void* stream) { (void)ty; (void)w_base; (void)per_expert; (void)eptrs; (void)xd; (void)xq; (void)y; (void)n_in; (void)n_out; (void)pair_div; (void)np; (void)tile_expert; (void)tile_pairs; (void)ntiles; (void)stream; return STUB; }
int strata_hip_combine_pairs(float* out, const float* tmp, const float* wts, int used, int e, int n, void* stream) { (void)out; (void)tmp; (void)wts; (void)used; (void)e; (void)n; (void)stream; return STUB; }
int strata_hip_rope_rows(const float* x, int n_head, int hd, int n_rot, int pos0, float theta_scale, int interleaved, float* out, int rows, const void* rc, void* stream) { (void)rc; (void)x; (void)n_head; (void)hd; (void)n_rot; (void)pos0; (void)theta_scale; (void)interleaved; (void)out; (void)rows; (void)stream; return STUB; }
int strata_hip_add_bias_rows(float* a, const float* b, int n, int rows, void* stream) { (void)a; (void)b; (void)n; (void)rows; (void)stream; return STUB; }
int strata_hip_axpy_silu_gate(float* out, const float* tmp, const float* z, int n, int rows, void* stream) { (void)out; (void)tmp; (void)z; (void)n; (void)rows; (void)stream; return STUB; }
int strata_hip_host_alloc(void** p, size_t bytes, int coherent) { (void)p; (void)bytes; (void)coherent; return STUB; }
int strata_hip_host_free(void* p) { (void)p; return STUB; }
int strata_hip_kv_append_rows_win(const float* k, const float* v, float* kring, float* vring, float* khost, float* vhost, int nkv, int hd, int pos0, int rows, int ring, int kfmt, int vfmt, void* stream) { (void)kfmt; (void)vfmt; (void)k; (void)v; (void)kring; (void)vring; (void)khost; (void)vhost; (void)nkv; (void)hd; (void)pos0; (void)rows; (void)ring; (void)stream; return STUB; }
int strata_hip_matvec_q80act_rows(int ty, const uint8_t* w, const uint16_t* xd, const int8_t* xq, float* y, int n_in, int n_out, const RowSel* sel, void* stream) { (void)ty; (void)w; (void)xd; (void)xq; (void)y; (void)n_in; (void)n_out; (void)sel; (void)stream; return STUB; }
int strata_hip_matvec_mxfp4_group(const uint8_t* w, size_t per_expert, const uint16_t* xd, const int8_t* xq, float* y, int n_in, int n_out, const int32_t* groups, int n_groups, void* stream) { (void)w; (void)per_expert; (void)xd; (void)xq; (void)y; (void)n_in; (void)n_out; (void)groups; (void)n_groups; (void)stream; return STUB; }
int strata_hip_gdn_conv_rows(float* state, const float* qkv, const float* w, float* out, int channels, int kernel, int rows, void* stream) { (void)state; (void)qkv; (void)w; (void)out; (void)channels; (void)kernel; (void)rows; (void)stream; return STUB; }
int strata_hip_gdn_l2_rows(float* x, int heads, int cols, float eps, int stride, int rows, void* stream) { (void)x; (void)heads; (void)cols; (void)eps; (void)stride; (void)rows; (void)stream; return STUB; }
int strata_hip_gdn_scale_rows(float* x, int n, float scale, int stride, int rows, void* stream) { (void)x; (void)n; (void)scale; (void)stride; (void)rows; (void)stream; return STUB; }
int strata_hip_gdn_delta_rows(float* state, const float* conv, int q_off, int k_off, int v_off, int stride, const float* g, const float* beta, float* out, int n_v, int n_k, int hd, int rows, void* stream) { (void)state; (void)conv; (void)q_off; (void)k_off; (void)v_off; (void)stride; (void)g; (void)beta; (void)out; (void)n_v; (void)n_k; (void)hd; (void)rows; (void)stream; return STUB; }
int strata_hip_gdn_norm_gate_rows(const float* o, const float* z, const float* norm, float eps, int n_v, int hd, int sigmoid_gate, float* out, int rows, void* stream) { (void)o; (void)z; (void)norm; (void)eps; (void)n_v; (void)hd; (void)sigmoid_gate; (void)out; (void)rows; (void)stream; return STUB; }
int strata_hip_split_qgate_rows(const float* qfull, float* q, float* gate, int n_head, int hd, int rows, void* stream) { (void)qfull; (void)q; (void)gate; (void)n_head; (void)hd; (void)rows; (void)stream; return STUB; }
int strata_hip_repeat_rows(const float* x, int n, int times, float* out, int rows, void* stream) { (void)x; (void)n; (void)times; (void)out; (void)rows; (void)stream; return STUB; }
int strata_hip_hc_norm_rows(const float* res, const float* norm, int e, int h, float eps, float* xn, int rows, void* stream) { (void)res; (void)norm; (void)e; (void)h; (void)eps; (void)xn; (void)rows; (void)stream; return STUB; }
int strata_hip_expf_check(unsigned lo, unsigned stride, unsigned long long count, unsigned long long* out, void* stream) { (void)lo; (void)stride; (void)count; (void)out; (void)stream; return STUB; }
int strata_hip_hc_sum_rows(const float* xn, const float* gate, int e, int h, float* out, int rows, void* stream) { (void)xn; (void)gate; (void)e; (void)h; (void)out; (void)rows; (void)stream; return STUB; }
int strata_hip_hc_combine_rows(float* res, const float* block_out, const float* inject, int e, int h, int rows, void* stream) { (void)res; (void)block_out; (void)inject; (void)e; (void)h; (void)rows; (void)stream; return STUB; }
int strata_hip_ple_gates_rows(const float* key, const float* query, int e, int h, float scale, float* gates, int rows, void* stream) { (void)key; (void)query; (void)e; (void)h; (void)scale; (void)gates; (void)rows; (void)stream; return STUB; }
int strata_hip_ple_gated_rows(const float* value, const float* gates, int e, int h, float* gated, int rows, void* stream) { (void)value; (void)gates; (void)e; (void)h; (void)gated; (void)rows; (void)stream; return STUB; }
int strata_hip_ple_conv_rows(float* hist, const float* normalized, const float* w, float* out, int dh, int kern, int dil, int rows, void* stream) { (void)hist; (void)normalized; (void)w; (void)out; (void)dh; (void)kern; (void)dil; (void)rows; (void)stream; return STUB; }
int strata_hip_indexer_append_rows(float* raw, const float* k, int pos0, int dim, int rows, void* stream) { (void)raw; (void)k; (void)pos0; (void)dim; (void)rows; (void)stream; return STUB; }

int strata_hip_rms_norm_fast_rows(const float* x, const float* w, int n, float eps, float* out, int rows, void* stream) { (void)x; (void)w; (void)n; (void)eps; (void)out; (void)rows; (void)stream; return STUB; }
int strata_hip_router_fast_rows(const float* logits, int n, int k, int norm, float* probs, int* ids, float* wts, int rows, void* stream) { (void)logits; (void)n; (void)k; (void)norm; (void)probs; (void)ids; (void)wts; (void)rows; (void)stream; return STUB; }
int strata_hip_matvec_f32_fast_rows(const float* w, const float* x, float* y, int n_in, int n_out, int rows, void* stream) { (void)w; (void)x; (void)y; (void)n_in; (void)n_out; (void)rows; (void)stream; return STUB; }

int strata_hip_dequant_supported(int kind) { (void)kind; return 0; }
int strata_hip_dequant_f16(int kind, const void* w, void* out, size_t total, void* stream) { (void)kind; (void)w; (void)out; (void)total; (void)stream; return STUB; }
int strata_hip_f32_to_f16(const float* x, void* out, size_t n, void* stream) { (void)x; (void)out; (void)n; (void)stream; return STUB; }

int strata_hip_blas_create(void** out, void* stream) { (void)out; (void)stream; return STUB; }
void strata_hip_blas_destroy(void* h) { (void)h; }
int strata_hip_gemm_f16(void* h, int m, int n, int k, const void* a, const void* b, void* c) { (void)h; (void)m; (void)n; (void)k; (void)a; (void)b; (void)c; return STUB; }
int strata_hip_up_mask(float* gate, const float* up, int n, float tau, void* stream) { (void)gate; (void)up; (void)n; (void)tau; (void)stream; return STUB; }
int strata_hip_up_mask_counts(unsigned long long* out, int reset) { (void)out; (void)reset; return STUB; }

int strata_hip_indexer_scores_rows(const float* qn, const float* pooled, int cells0, int ratio, int rows, int n_head, int dim, float* scores, int stride, void* stream) { (void)qn; (void)pooled; (void)cells0; (void)ratio; (void)rows; (void)n_head; (void)dim; (void)scores; (void)stride; (void)stream; return STUB; }
int strata_hip_qsa_select_rows(const float* scores, int* cells, int cells0, int ratio, int width, int rows, int stride, void* stream) { (void)scores; (void)cells; (void)cells0; (void)ratio; (void)width; (void)rows; (void)stride; (void)stream; return STUB; }
int strata_hip_attention_cell_rows(const float* q, const float* kc, const float* vc, const float* gate, const int* cells, int width, int n_head, int nkv, int hd, float* scores, float* out, int rows, int kmode, int vmode, const float* kscale, const float* vscale, void* stream) { (void)q; (void)kc; (void)vc; (void)gate; (void)cells; (void)width; (void)n_head; (void)nkv; (void)hd; (void)scores; (void)out; (void)rows; (void)kmode; (void)vmode; (void)kscale; (void)vscale; (void)stream; return STUB; }
int strata_hip_set_small_k_rows(int on) { (void)on; return 0; }
int strata_hip_hc_up_silu_q80(const float* x, int rank, float scale, const void* w, float* y, int n_out, void* stream) {
    (void)x; (void)rank; (void)scale; (void)w; (void)y; (void)n_out; (void)stream;
    return -1;
}
