# Spec coverage after the HIP/wgpu retirement (2026-12-31)

The deleted test suites left 163 requirements without a test. 48 were HIP/wgpu-only and are marked retired in the specs
(as is S05-R014, device top-K, whose code was removed). The rest still apply. A Haiku sub-agent classified them; its
retired verdicts were reviewed by their reasons, **its "tested by" verdicts were not verified**, so no `covers` tags were added.

## A Vulkan or server test may already cover these (unverified)

| ID | Candidate test |
|---|---|
| S19-R003 | `crates/strata-vulkan/tests/q8k_rust.rs::quant_q8_0_matches_cpu` |
| S19-R005 | `crates/strata-vulkan/tests/kernels.rs::rmsnorm_matches_the_cpu` |
| S19-R006 | `crates/strata-vulkan/tests/kernels_mixer.rs::rope_split_and_gate_match_the_cpu` |
| S19-R007 | `crates/strata-vulkan/tests/qwen4_attention_rust.rs::attention_decode_matches_cpu_dense_and_masked` |
| S19-R008 | `crates/strata-vulkan/tests/kernels.rs::add_and_silu_mul_match_the_cpu` |
| S19-R012 | `crates/strata-server/tests/offload_auto.rs::the_cpu_serves_when_no_backend_loads` |
| S19-R014 | `crates/strata-vulkan/tests/qwen4_moe_rust.rs::route_matches_cpu` |
| S19-R017 | `crates/strata-vulkan/tests/qwen4_moe_rust.rs::moe_combine_matches_cpu` |
| S19-R019 | `crates/strata-vulkan/tests/qwen4_moe_rust.rs::route_fast_matches_cpu` |
| S19-R022 | `crates/strata-vulkan/tests/q8k_rust.rs::quant_q8_k_matches_cpu` |
| S19-R023 | `crates/strata-vulkan/tests/kquant_matvec.rs::kquant_matvec_matches_the_cpu` |
| S19-R026 | `crates/strata-vulkan/tests/kquant_matvec.rs::kquant_matvec_matches_the_cpu` |
| S19-R027 | `crates/strata-vulkan/tests/kquant_matvec.rs::kquant_matvec_matches_the_cpu` |
| S19-R028 | `crates/strata-vulkan/tests/q8k_rust.rs::swiglu_quant_k_matches_cpu_silu_and_quant_q8_k` |
| S19-R029 | `crates/strata-vulkan/src/weights.rs::qwen35_role_policy_accepts_the_supported_types_and_refuses_the_rest` |
| S19-R033 | `crates/strata-vulkan/tests/kquant_matvec.rs::kquant_matvec_matches_the_cpu` |
| S19-R040 | `crates/strata-vulkan/tests/vram_accounting.rs::a_load_counts_the_output_buffer` |
| S19-R047 | `crates/strata-server/tests/device_select.rs::vulkan_refuses_other_architectures_by_name` |
| S19-R048 | `crates/strata-vulkan/src/weights.rs::synthetic_qwen35_bad_geometry_and_types_are_refused` |
| S19-R051 | `crates/strata-vulkan/src/qwen3.rs::synthetic_qwen3moe_tied_output_matches_cpu` |
| S19-R056 | `crates/strata-vulkan/src/qwen3.rs::synthetic_qwen3moe_decode_f32_and_q8_matches_cpu` |
| S19-R071 | `crates/strata-server/src/offload_device.rs::the_load_bound_keeps_the_reserve_and_the_budget_cap` |
| S19-R074 | `crates/strata-config/tests/config.rs::device_kind_defaults_to_unset_and_takes_every_name_of_the_option` |
| S19-R090 | `crates/strata-vulkan/tests/kernels_mixer.rs::the_delta_net_kernels_match_the_cpu_engine_over_a_chunk` |
| S19-R091 | `crates/strata-vulkan/tests/qwen4_rust_kernels.rs::hc_norm_silu_gate_combine_match_cpu` |
| S19-R092 | `crates/strata-vulkan/src/qwen35.rs::synthetic_qwen35_moe_layer_matches_cpu` |
| S19-R093 | `crates/strata-vulkan/tests/qwen4_synthetic.rs::qwen4_synthetic_decode_matches_cpu` |
| S19-R094 | `crates/strata-vulkan/tests/qwen4_synthetic.rs::qwen4_synthetic_decode_matches_cpu` |
| S19-R096 | `crates/strata-server/tests/vulkan_qwen4.rs::qwen4exp_vulkan_engine_matches_the_cpu_engine_tokens` |
| S19-R097 | `crates/strata-vulkan/tests/qwen4_rust_kernels.rs::ple_gate_conv_match_cpu` |
| S19-R098 | `crates/strata-vulkan/src/qwen35.rs::synthetic_qwen35_moe_layer_matches_cpu` |
| S19-R104 | `crates/strata-vulkan/tests/qwen4_slot.rs::qwen4_vulkan_slot_round_trip_and_prefix_continue` |
| S19-R106 | `crates/strata-vulkan/tests/qwen4_prefill.rs::qwen4_prefill_matches_token_steps` |
| S19-R107 | `crates/strata-vulkan/tests/q8_gemm.rs::q8_gemm_matches_scalar_for_partial_tiles` |
| S19-R108 | `crates/strata-vulkan/tests/qwen4_prefill.rs::qwen4_prefill_matches_token_steps` |
| S19-R110 | `crates/strata-vulkan/tests/qwen4_qsa_rust.rs::qsa_key_matches_cpu` |
| S19-R111 | `crates/strata-vulkan/tests/qsa_select_rust.rs::selection_matches_at_long_contexts` |
| S19-R112 | `crates/strata-vulkan/tests/qsa_attn_cells_coop.rs::sparse_coop_attention_matches_scalar_rows` |
| S19-R113 | `crates/strata-vulkan/tests/qwen4_qsa_rust.rs::qsa_score_matches_cpu` |
| S19-R114 | `crates/strata-vulkan/tests/bonsai_real.rs::a_window_returns_the_logits_of_every_row` |
| S19-R143 | `crates/strata-vulkan/tests/qwen4_decode_fusions.rs::delta_head_gate_q8_matches_base_then_quant` |
| S19-R147 | `crates/strata-vulkan/tests/qwen4_decode_fusions.rs::up_gate_matvec_matches_silu_up_then_hc_gate_q8` |
| S19-R158 | `crates/strata-server/tests/offload_guard.rs::a_tick_does_nothing_to_the_store_inside_a_request` |
| S19-R159 | `crates/strata-server/tests/offload_guard.rs::a_prompt_gives_the_store_back_between_two_passes` |
| S19-R168 | `crates/strata-vulkan/tests/qsa_select_rust.rs::selection_matches_at_long_contexts` |
| S19-R171 | `crates/strata-vulkan/src/qwen4_host_cache.rs::the_lru_evicts_the_coldest_entry_and_keeps_kept_ones` |
| S24-R007 | `crates/strata-server/tests/vulkan_gptoss.rs::gptoss_vulkan_engine_matches_the_cpu_engine_tokens` |
| S24-R011 | `crates/strata-vulkan/src/gptoss.rs::synthetic_gptoss_multi_chunk_prefill_matches_cpu` |
| S24-R012 | `crates/strata-vulkan/src/deepseek2.rs::synthetic_deepseek2_prefill_and_slots_match_cpu` |
| S24-R013 | `crates/strata-vulkan/src/gptoss.rs::synthetic_gptoss_prefill_and_slots_match_cpu` |
| S24-R014 | `crates/strata-vulkan/src/deepseek2.rs::synthetic_deepseek2_device_mla_f32_matches_cpu` |
| S24-R015 | `crates/strata-vulkan/src/gptoss.rs::synthetic_gptoss_mxfp4_multi_chunk_prefill_matches_cpu` |
| S24-R016 | `crates/strata-vulkan/src/deepseek2.rs::synthetic_deepseek2_long_prompt_matches_cpu` |
| S24-R017 | `crates/strata-server/tests/vulkan_lfm2.rs::lfm2moe_vulkan_engine_matches_the_cpu_engine_tokens` |
| S24-R018 | `crates/strata-server/tests/vulkan_granite.rs::granitehybrid_vulkan_engine_matches_the_cpu_engine_tokens` |
| S24-R019 | `crates/strata-server/tests/vulkan_bailing.rs::bailingmoe3_vulkan_engine_matches_the_cpu_engine_tokens` |
| S24-R020 | `crates/strata-server/tests/vulkan_nemotron.rs::nemotron_h_moe_vulkan_engine_matches_the_cpu_engine_tokens` |
| S24-R021 | `crates/strata-server/tests/vulkan_gemma4.rs::gemma4_vulkan_engine_matches_the_cpu_engine_tokens` |
| S24-R023 | `crates/strata-vulkan/tests/attention_merge_part.rs::attention_merge_part_matches_rust_merge` |
| S24-R026 | `crates/strata-vulkan/src/deepseek2.rs::synthetic_deepseek32_sparse_selection_and_slots_match_cpu` |
| S27-R007 | `crates/strata-vulkan/tests/nemochonk_offload.rs::offloaded_logits_equal_the_cpu_engine_bit_for_bit` |
| S27-R017 | `crates/strata-vulkan/tests/qwen4_decode_fusions.rs::up_gate_matvec_matches_silu_up_then_hc_gate_q8` |

## No test found

| ID | Note (unverified) |
|---|---|
| S19-R001 | one submission per token; recorder.rs tests resubmission of a recorded buffer, not one submission per token; partial: crates/strata-vulkan/tests/recorder.rs::a_recorded_command_buffer_can_be_resubmitted_with_new_host_input |
| S19-R004 | Q8_0 x Q8_0 matvec on device; matvec_q8_splitk/matvec_q8_pair compare kernels to each other, not to the CPU dot; no CPU-referenced Q8_0 matvec test found |
| S19-R009 | dense SwiGLU layer order of qwen3moe attention; only whole-model dense parity found: crates/strata-vulkan/src/qwen3.rs::synthetic_qwen3_dense_decode_matches_cpu (dense qwen3, not the qwen3moe dense-FFN layer) |
| S19-R010 | tolerance-not-identity policy (three checks); Vulkan tests use tolerances but none implements or asserts this three-check policy |
| S19-R011 | weight residency and f32 KV byte formula; only partial: crates/strata-vulkan/tests/vram_accounting.rs::a_load_counts_the_output_buffer and qwen4_kv halving check for f16 KV |
| S19-R013 | F32 router matvec in CPU summation order; route tests start from given logits, so the router matvec is not checked against CPU order |
| S19-R015 | grouped indexed expert matvec for Q8_0 stacks; indexed kernels are tested only for K-quant kinds (crates/strata-vulkan/tests/kquant_ids_fast.rs::fast_device_id_kquant_matches_reference_bit_for_bit, crates/strata-vulkan/tests/qwen4_bit_exact.rs::device_id_kquant_cpu_shader_matches_cpu_vecdot) |
| S19-R016 | silu(gate)*up quantised per 32 values for the down input; Vulkan swiglu quant tests are Q8_K (q8k_rust.rs swiglu_quant_k_*) or Hadamard variants (kernels.rs) |
| S19-R018 | MoE layer as one graph with one readback; whole-layer parity exists (crates/strata-vulkan/src/qwen3.rs::synthetic_qwen3moe_decode_f32_and_q8_matches_cpu) but no test of single submission or readback |
| S19-R020 | expert stack resident-bytes formula 3*E*rows*row_bytes; offload_device budget tests do not check the formula |
| S19-R025 | IQ2_S kernel; kquant_matvec_matches_the_cpu covers Q4_K..IQ3_XXS only, IQ2_S appears only in src/weights.rs and src/qwen35.rs without a kernel test |
| S19-R030 | four-part numerics contract; parts 1 and 3 are approximated by kquant_matvec.rs and q8k_rust.rs quant_q8_k_matches_cpu, but the one-block-row and layer-chain parts and the listed row shapes are not asserted |
| S19-R031 | bytes-per-weight memory table; kquant_matvec.rs layout() is a test helper and does not check the table |
| S19-R034 | flip-token sweep for quant-flip tolerance; only the deleted wgpu sweep (ignored) existed, no Vulkan equivalent |
| S19-R035 | typed errors with no host-path panics for caller-caused failures; partial: crates/strata-vulkan/tests/recorder.rs::a_dispatch_refuses_a_range_outside_its_buffer and crates/strata-vulkan/src/bailing.rs::bailing_engine_refuses_bad_tokens_and_context |
| S19-R037 | host pre-check of buffer sizes against device limits before creation; recorder.rs checks ranges only, no size-limit pre-check test found |
| S19-R038 | device loss returns a typed error and bounded waits; only text recognition is tested: crates/strata-server/src/vulkan.rs::a_lost_device_is_recognised_in_the_runtime_error_text (no forced loss, no bounded-wait assertion) |
| S19-R039 | per-token intermediates in one shared activation arena; no test of the arena |
| S19-R041 | stack of dense or MoE layers with one attention shape; only indirect whole-model parity tests exist |
| S19-R042 | device greedy argmax with lowest-index tie rule; crates/strata-vulkan/tests/rust_shaders.rs::rust_argmax_matches_glsl compares to GLSL, no tie test found |
| S19-R043 | stack token as one compute pass and one submission with one readback; no test asserts it |
| S19-R044 | layer-by-layer comparison rule (CPU runs each layer on the device's input); no Vulkan test uses this method |
| S19-R045 | per-token timing report (wall, GPU timestamps, CPU chain); Vulkan timing tests (queue_latency.rs, matvec_rows_bench.rs) are ignored and print only |
| S19-R049 | F32 projections summed in the eight-lane dot_f32_scalar order; kernels_mixer.rs::the_four_row_f32_matvec_equals_the_one_row_kernel compares kernels only, not the CPU order |
| S19-R050 | token embedding gathered on device and dequantised; crates/strata-vulkan/tests/rows_rust.rs::gather_and_scatter_rows copies f32 rows and does not test dequantisation |
| S19-R052 | per-layer architecture flags (RoPE style, QK-norm presence); only indirect whole-model parity (mixtral, qwen3moe synthetic tests) |
| S19-R053 | device byte plan computed before upload; offload_device.rs bound tests cover the store bound, not the full plan |
| S19-R054 | token as one graph (gather, layers, head, argmax) in one submission; no test asserts it |
| S19-R055 | GpuEngine API (new, step, step_logits, reset) and typed errors; Vulkan API differs, only partial coverage through qwen4_slot.rs mark and rollback test |
| S19-R057 | mutation checks that fail the parity test (gather off by one, shared-expert gate removed); no Vulkan mutation test found |
| S19-R059 | synthetic corpus parity over at least six prompts and 16 steps for three families; Vulkan synthetic tests use single prompts |
| S19-R065 | device loss with token-history replay on CPU; the replay belonged to the deleted hybrid; partial Vulkan coverage: strata-server/src/vulkan.rs::a_lost_device_is_recognised_in_the_runtime_error_text and offload_auto.rs fallback tests |
| S19-R075 | K-quant table gathers bit-exact vs dequantize_row (wgpu gather.wgsl); no Vulkan K-quant gather test found |
| S19-R076 | tied K-quant head matvec (Q2_K..Q6_K); no Vulkan test of a tied K-quant head found |
| S19-R077 | tied-head kind mapping (EmbedKind::head_kind) and refusal of a tied head with no matvec; no Vulkan test found |
| S19-R078 | synthetic qwen3moe model with a K-quant embedding table and parity; no Vulkan test found |
| S19-R079 | real-file qwen3moe parity over six raw prompts; the wgpu real_qwen3moe_corpus is deleted and no Vulkan real-file test for qwen3moe was found |
| S19-R080 | decode timing protocol (bench_qwen3moe_decode, 16-token prompt, 32 tokens); no Vulkan equivalent asserting it |
| S19-R082 | 12800 MiB device budget for real-file loads; the cap has moved to 13.5 GB (CLAUDE.md) and no test asserts a cap value |
| S19-R089 | dense BF16/F16 matvec with host-dequantised f32 rows; wgpu matvec_dense16 is deleted and no Vulkan BF16/F16 matvec test found |
| S19-R100 | IQ and Q2_0 gathers bit-exact vs row_into (wgpu gather.wgsl); no Vulkan gather test for these kinds |
| S19-R102 | mixed shared-expert kinds (sh_gate, sh_up, sh_down) in one MoE kind set; qwen35 refusal test covers unsupported expert kinds only |
| S19-R109 | chunk path bit-for-bit equal to token path; qwen4_prefill.rs asserts within 1e-4, not bit-for-bit |
| S19-R126 | packed KV cache kept as stored in slot state; packed-format kernels are tested (kv_packed.rs) and qwen4_kv.rs::qwen4_quant_kv_formats_match_cpu_and_round_trip exists, but no test asserts packed rows and scales inside slot state |
| S19-R142 | free pinned host-cache slots reserved at load; qwen4_host_cache.rs has reserve logic and qwen4_adapt.rs::host_cache_preloads_nonresident_experts_once_and_keeps_decode_working preloads, neither asserts reservation at load |
| S19-R151 | grow adds the global prefix in planner order (expert_place::plan_grow, HIP); Vulkan adaptive-pass tests (qwen4_adapt.rs::adaptive_pass_swaps_up_to_max_per_layer) do not check grow order |
| S19-R153 | governed load warms the device with one prompt piece before settling; no Vulkan test of the warm-up found in strata-server/tests/vram.rs or offload tests |
| S19-R155 | device allocations after load counted and flagged (Hip::seal); the Vulkan accounting tests cover load allocations, not allocations after load |
| S19-R162 | swap pass stages demoted experts from device memory, not the file (HIP host cache); no Vulkan test asserts the staging source |
| S24-R001 | exact Q8_0-activation matvecs for Q4_0, Q5_0 and MXFP4 weights (HIP k_matvec_q80act_exact); Vulkan MXFP4 is tested end to end (crates/strata-vulkan/src/gptoss.rs::synthetic_gptoss_mxfp4_matches_cpu) but no kernel-level Q4_0/Q5_0 test against CPU was found |
| S24-R003 | real DeepSeek-Coder-V2-Lite Q4_K_M run with Q4_K and Q5_0/Q8_0 experts; the HIP real-file test is deleted and no Vulkan real-file deepseek2 test was found |
| S24-R022 | legacy attn_kv_b split at load with key half requantised to Q8_0; deepseek2.rs mentions attn_kv_b but no test asserts the split |
| S27-R023 | exact Q8_0 product (packed dot, word reads) on HIP; Vulkan has an exact Q8_0 matvec shader that matvec_q8_splitk.rs compares within rounding, but no CPU-referenced exactness test |

## Untested before the retirement, not reviewed

S03-R015, S04-R074, S09-R007, S19-R002, S19-R046, S19-R058, S19-R067, S19-R081, S19-R084, S19-R085, S19-R086, S19-R088, S19-R134, S19-R141, S19-R145, S19-R152, S19-R161, S19-R163, S19-R170, S27-R005
