# qwen4exp findings (from the Swift 1.5 IQ2_XS GGUF header, read)

Source: first shard of `swift-IQ2_XS` (342 of 1224 tensors; shard 2 not inspected), parsed with a throwaway script
(scratchpad, not committed). Everything here is metadata fact; semantics are `[UNVERIFIED]` until S04 reads the kernels.

**Hyperparameters:** `general.architecture=qwen4exp`; 48 blocks; d_model 2560; context 262144; 24 q-heads / 2 kv-heads,
head dim 256 (key and value); RoPE base 1e7, rope dim 64, mrope sections [11,11,10,0]; RMS eps 1e-6.
**MoE:** 512 experts, 10 used, expert FFN dim 640, shared expert dim 640 (with a scalar gate `ffn_gate_inp_shexp`).
**Layer mix:** `full_attention_interval=4` -> pattern R,R,R,A repeated (36 recurrent, 12 attention); recurrent layers carry
`ssm_*` tensors (conv kernel 4, state 128, groups 16, time-step rank 48, inner 6144) i.e. a gated-DeltaNet-like mixer.
**Novel pieces not in mainline llama.cpp as far as known:**
- *Hyper-connections*: 4 residual streams (`hyper_connection.count=4`, low-rank 320); per-layer `hc_attn_*` / `hc_ffn_*`
  down/up/inject/norm tensors (BF16) and an `output_hc_*` set. Looks like mHC-style multi-stream residuals.
- *Attention indexer / sparse attention*: indexer heads 4, key len 128, top_k 2048, `compress_ratios` = 4 on attention layers
  (`blk.N.indexer.*` tensors on the 12 attention layers).
- *PLE (per-layer embeddings)*: 16 hashed n-gram heads (ngram 3) with ~20M-row vocab each (`per_layer_token_embd` is
  [160, 320001536], IQ4_NL, enormous), conv kernel 4, only on layer index 1 (`ple.layers=[1]`).
- Tensor type mix in shard 1: F32(0), F16(1), Q8_0(8), Q6_K(14), IQ2_XXS(16), IQ4_NL(20), IQ3_S(21), IQ2_S(22), IQ4_XS(23),
  IQ1_M(29), BF16(30), Q2_0(42, custom in Strata's ggml). Type ids from `third_party/llama.cpp/ggml/include/ggml.h` for 23/30/40/41/42;
  confirmed against ggml.h in S01. Note: the pack named IQ2_XS has no IQ2_XS tensors (see S01).
- Expert tensors are fused 3-D (`ffn_*_exps` [in, out, 512]); experts of a layer mix quant types across layers.
- Tokenizer: `gpt2` BPE, pre-tokenizer `qwen35`, 248,320 tokens, 247,587 merges; chat template embedded in GGUF.
- Separate MTP file (`mtp/mtp-q2_0.gguf` and a `mtp/rt` dir), an expert profile (`data/expert-profile.bin`), and a "pack"
  dir (`dense.bin`, `conversions.json`, `native_experts.txt`) - Strata repacks the GGUF into its own layout. S16 must cover this.

**Implication:** unlike a vanilla llama.cpp arch, S04 cannot be derived from public references; it must come from
upstream's kernels/paper, then be validated by differential tests against the running oracle.
