# S20: Rope scaling (`none` / `linear` / `yarn`) for context extension

## Purpose
llama.cpp's opt-in context extension: rescale the rope rotation angles so that positions past the trained context stay
usable, with llama.cpp's three types and flag names. Upstream's docs call it "experimental, off unless you pick it":
without the flags (and without scaling keys in the file) a run computes the trained rotation (S20-R005).

Sources (MIT, upstream Strata): `rope_scaling.hpp` (the math, "ggml's, transcribed"; the numerical contract),
`rope_parity.cpp`, `rope-docs.md` and the flag handling in `generate.cpp`. The types and math are in
`strata-reference/src/rope.rs`, the file keys and flag resolution in `strata-engine/src/rope.rs`.

## Requirements

- **S20-R001 Three types, one run.** `none` (the default) is the trained rotation; `linear` is position
  interpolation (every angle shrunk by the factor's reciprocal); `yarn` (YaRN) keeps the high-frequency pair
  angles, interpolates the low-frequency ones, blends the pairs between, and applies a magnitude correction. The
  configuration resolves once, before the first token; there is no per-request form, because the KV cache stores
  keys after rotation (S20-R004). A scaled run applies the rescaled angles (and, for `yarn`, the magnitude
  correction) at **every** position, not only past `orig_ctx`.

- **S20-R002 Resolution, precedence and defaults.** Precedence: explicit flag > config file key > the model file's
  keys > the defaults. The model-file keys (llama.cpp's names under the architecture prefix) are
  `<arch>.rope.scaling.type` (`none`/`linear`/`yarn`; anything else is refused as `Unsupported`),
  `rope.scaling.factor` (default 1), `rope.scaling.original_context_length` (default 262144),
  `rope.scaling.yarn_ext_factor` (absent = auto: 1 for `yarn`, 0 otherwise), `rope.scaling.yarn_attn_factor`
  (default 1), `rope.scaling.yarn_beta_fast` (32), `rope.scaling.yarn_beta_slow` (1); the legacy
  `rope.scale_linear` is read as the factor and, when no type key is present, implies `linear` (llama.cpp's old
  name). `<arch>.rope.freq_base` is the rotation base and can be overridden by `--rope-freq-base` /
  `model.rope_freq_base`. The derived values: `freq_scale = 1/factor` unless the raw `--rope-freq-scale` is
  positive; an explicit `--rope-scale` must be >= 1 (a factor of exactly 1 is kept: the trained angles,
  explicitly). A `none` type resets the scaling knobs and keeps the base, so they are inert there. The factor is
  taken as given: the engine never derives it from the served context (upstream's setup script does that, outside
  the engine). The model loader stores the file-resolved configuration; the server resolves the run configuration
  over it at load (`RopeScalingArgs::resolve`), before any token. Only an unknown type name in the file is an error
  (this amends S17b-R003 and the R003 of S17c and S17d).

- **S20-R003 The math (ggml's, transcribed).** The unscaled angle of pair `i` stays `pos * theta_scale^i` with
  `theta_scale = freq_base^(-2/n_rot)` accumulated by repeated f32 multiplication. `linear` and `yarn`
  then apply ggml's `rope_yarn` to that accumulated angle: `angle = freq_scale * theta_extrap`; if
  `ext_factor != 0`, `ramp_mix = rope_yarn_ramp(corr_low, corr_high, pair) * ext_factor`, `angle = angle * (1 -
  ramp_mix) + theta_extrap * ramp_mix`, and `mscale *= 1 + 0.1*ln(1/freq_scale)`; finally
  `cos = cos(angle) * mscale`, `sin = sin(angle) * mscale` with `mscale = attn_factor` (when `ext_factor == 0`).
  The correction window comes from `corr_dims`: `start = max(floor(n_dims*ln(orig_ctx/(beta_fast*2π))/(2 ln
  base)), 0)`, `end = min(ceil(n_dims*ln(orig_ctx/(beta_slow*2π))/(2 ln base)), n_rot - 1)`, in **pair** indices
  (upstream's deviation from ggml, which passes the even dim index). The ramp is
  `1 - clamp((pair - low)/max(0.001, high - low), 0, 1)`. `ext_factor` is a raw knob: setting it on `linear`
  applies the same correction. All scaling constants are computed in f64 and cast once to f32; the angle
  arithmetic is f32, as ggml's analytic kernels are.

- **S20-R004 Interactions and invariants.** (a) *imrope sections*: a pair on the extra track keeps angle 0; with
  scaling its `(cos, sin)` is `(mscale, 0)` like any other pair at angle 0, as upstream's check that "at
  position 0 ... cos_tab[0] == mscale" implies. This is our decision: upstream's imrope table behaviour was not
  compared. (b) *NORM pairing* (`llama`, Mixtral): unchanged semantics; the scaled NORM rotation is the scaled NEOX
  rotation of the de-interleaved layout. (c) *qwen4exp's indexer keys*: the indexer's pooled keys and queries rotate
  under the **same** scaling as the main attention (they run through the same `norm_rope_heads`); llama.cpp rotates
  indexer keys at the block's first position on all tracks, so no extra-track rule applies to keys. (d) The MTP
  draft layer follows the main model's scaling. (e) *Fixed for the whole run*: the KV cache holds keys after
  rotation, so the scaling cannot change mid-run; `RopeScalingArgs` is resolved once per load, and nothing in the
  request path can touch it. (f) Chunk invariance (S09-R001) is preserved: the rotation is per token and position,
  unchanged in shape.

- **S20-R005 `none` is bit-identical to the unscaled engine.** For every base, `n_rot`, position, both pairings
  and every sections layout, `RopeScaling::none()`/`unscaled(base)` produces angles and rotated values whose
  bits equal the plain rotation's (transcribed in the test as the reference). A model file with no scaling keys
  loads with `none` (the training-time rotation).

- **S20-R006 Config keys** (S13's field table; the same `[model]` table that holds `model.threads`):
  `model.rope_scaling` (`none|linear|yarn`), `model.rope_scale` (>= 1), `model.rope_freq_base` (> 1),
  `model.rope_freq_scale` (>= 0; 0 = `1/rope_scale`), `model.yarn_orig_ctx` (>= 1),
  `model.yarn_ext_factor` (>= 0), `model.yarn_attn_factor` (> 0), `model.yarn_beta_fast` (> 0),
  `model.yarn_beta_slow` (> 0). They are file-only: not in the settings view (`GET/POST /config`), not editable.
  An out-of-range value is a startup error naming the key (S13-R003).

- **S20-R007 CLI flags** on `strata serve` and `strata generate` (llama.cpp's names): `--rope-scaling
  none|linear|yarn`, `--rope-scale F`, `--rope-freq-base N`, `--rope-freq-scale F`, `--yarn-orig-ctx N`,
  `--yarn-ext-factor F` (< 0 = auto, >= 0 explicit), `--yarn-attn-factor F`, `--yarn-beta-fast F`,
  `--yarn-beta-slow F`. The flag overrides the config key; no flag means "no override" (the config, then the
  model file, then the defaults decide). An unknown `--rope-scaling` spelling or an out-of-range value is a usage
  error (exit 2) **before any model work**. `strata launch` has no rope flags: pass the config keys (it forwards
  its config to `serve`). `--rope-scaling none` and an explicit `--rope-scale 1` are the opt-outs, kept as given.

- **S20-R008 Validation errors.** One rule shared by the flags, the config and the file load
  (`RopeScaling::invalid`), upstream's: every value is checked with `is_finite` first (a NaN passes every range
  comparison); then `freq_base > 1` always; for `linear`/`yarn` also `factor >= 1`, `freq_scale >= 0` and > 0
  after the reciprocal, `orig_ctx >= 1`, `ext_factor >= 0`, `attn_factor > 0`, the betas > 0, and the resolved
  `mscale > 0`. `none` passes with any knob values (they are inert). The message names the rule; the file load
  wraps it with `rope scaling:`. Flag/config values are rejected at startup (S20-R007); file values fail the load
  (lazily, at engine load, if the engine is lazy).

- **S20-R009 The device path refuses scaled models.** A Vulkan engine does not run a scaled configuration with the
  unscaled rotation. Explicit rope settings (flags or `model.rope_*`/`model.yarn_*` config keys) are refused at the
  engine choice (`strata_server::device::Refusal::RopeScaling`, checked before any adapter is probed):
  `--device vulkan` fails with that reason, `--device auto` falls back to the CPU engine and prints it. Untested: that
  the explicit rope flags and config keys reach that refusal. For scaling keys in the model file (no flag or config
  key): `qwen2moe`, `qwen3`/`qwen3moe` and `mixtral` refuse the file (as do `qwen35`/`qwen35moe` and `qwen4exp`, below); `gptoss`, `deepseek2`/`deepseek32`,
  `granitehybrid`, `lfm2moe`, `nemotron_h_moe` and `bailingmoe3` build their rope tables with the file's scaling, and
  `deepseek4`/`deepseek41` run attention in the CPU engine (all untested with scaled files).
  `qwen4exp` and `qwen35`/`qwen35moe` (dense Hadamard-folded included) refuse the file on Vulkan
  (`strata-vulkan/tests/rope_refused.rs`, and `engine_contract.rs` for the folded engine); the CPU engine applies the scaling.
  `gemma4` reads no scaling keys on either engine and refuses a non-default override on the CPU engine.

## Limits
- No real file carrying `rope.scaling.*` keys has been loaded; all evidence is synthetic.
- Upstream's measured NLL gain (yarn factor 2 lowers NLL by 0.18 nats at 293K tokens) is quoted from its docs, not
  reproduced here. No real run used the raw `--rope-freq-scale` and `--yarn-*` knobs.
- Image positions are out of scope (S18). Angles are computed per token; no rope table memory cost as upstream's docs
  describe.
- `model.rope_*` is file-only because the scaling is fixed for the run and the settings view is for
  request-affecting settings.

## Tests
- `crates/strata-engine/tests/rope_scaling.rs`: R005 bitwise `none`; R003 `linear` against the f64 hand formula and
  `yarn` against an independent f64 transcription; R004; R002 file keys and precedence; R008; an end-to-end
  tiny-model run.
- `crates/strata-engine/src/rope.rs` unit tests (type spellings, validity rule, correction window),
  `crates/strata-server/tests/rope_scaling.rs` (file keys reach the CPU engine; invalid override fails the load),
  `crates/strata-cli/tests/rope_flags.rs` (exit 2 before the model opens), `crates/strata-config/tests/config.rs`,
  `crates/strata-server/tests/device_select.rs::rope_scaling_is_refused_on_the_device_and_auto_falls_back` (the
  refusal and the `auto` fallback; the flag and config plumbing into it is untested).
