# S20: Rope scaling (`none` / `linear` / `yarn`) for context extension

Status: **implemented and tested on synthetic models; reviewed**. The three types, the model-file keys, the
config keys and the CLI flags exist; `none` is bit-identical to the pre-S20 rotation (the regression gate passes
over many bases, widths, positions, both pairings and imrope sections); `linear` and `yarn` match independent
f64 references. Not verified: any real file that carries `rope.scaling.*` keys, and upstream's own measured losses
(they are quoted, not reproduced). The device path (`strata-gpu`) refuses a file with scaling configured
(S20-R009). Tests: `crates/strata-engine/tests/rope_scaling.rs` (11), the `rope` module tests in
`crates/strata-engine/src/rope.rs` (11, 3 new), `crates/strata-server/tests/rope_scaling.rs` (2),
`crates/strata-cli/tests/rope_flags.rs` (2), `crates/strata-config/tests/config.rs` (1),
`crates/strata-gpu/tests/hybrid_model.rs::a_scaled_rope_file_is_refused_on_the_device` (1),
`crates/strata-server/tests/device_select.rs::rope_scaling_is_refused_on_the_device_and_auto_falls_back` (1).

## Purpose
Teach the engine llama.cpp's opt-in context extension: rescale the rope rotation angles so that positions past
the trained context stay usable, with llama.cpp's three types and flag names. Upstream's docs call it
"experimental, off unless you pick it": **without the flags an unscaled run computes exactly what it computed
before, bit for bit** (S20-R005). Upstream's measured loss improvement (yarn factor 2 at 293K tokens) is quoted in
upstream's `rope-docs.md` (a local copy, not in this repository); we have not reproduced it.

## Sources studied
- `.claude/delegate/upstream/rope_scaling.hpp`: the struct, `freq_scale`, `mscale`, `corr_dims`, the ramp and
  `rope_scaled_angle` ("the math is ggml's, transcribed"; the numerical contract).
- `.claude/delegate/upstream/rope_parity.cpp`: the parity checks (none bit-identical to the unscaled builder;
  linear as position interpolation; yarn against a float64 transcription of `rope_yarn`; the structural checks).
- `.claude/delegate/upstream/rope-docs.md`: the user-facing behaviour (flag names, defaults, precedence,
  "fixed for the whole run", "within the trained range the scaled angles still apply").
- `.claude/delegate/upstream/generate.cpp` lines 343-356, 705-715, 1596-1604, 2210-2248 and 2415-2520: the flags,
  their ranges, and the resolution (explicit flag > model file's rope keys > struct defaults; `none` resets the
  knobs and keeps the base).
- The engine's own rope code before this spec: `crates/strata-engine/src/rope.rs` (pair indexing, f32-accumulated
  angles), its callers (`blocks.rs`, `qsa.rs`, `model.rs`, `model4.rs`, `qwen3moe.rs`, `qwen2moe.rs`,
  `mixtral.rs`, `mtp.rs`) and `S04-R021` (imrope), `S17b-R003` (which this spec amends).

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
  over it at load (`RopeScalingArgs::resolve`), before any token. This reads the keys the loaders formerly refused
  and amends S17b-R003 (and the R003 of S17c and S17d): only an unknown type name is still an error.

- **S20-R003 The math (ggml's, transcribed).** The unscaled angle of pair `i` stays `pos * theta_scale^i` with
  `theta_scale = freq_base^(-2/n_rot)` accumulated by repeated f32 multiplication (unchanged). `linear` and `yarn`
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
  scaling its `(cos, sin)` is `(mscale, 0)` like any other pair at angle 0, exactly as upstream's check that "at
  position 0 ... cos_tab[0] == mscale" implies. **Decision, not read from upstream**: upstream's imrope table
  behaviour is not in the checkout; marked U2. (b) *NORM pairing* (`llama`, Mixtral): unchanged semantics; the
  scaled NORM rotation is the scaled NEOX rotation of the de-interleaved layout. (c) *qwen4exp's indexer keys*:
  the indexer's pooled keys and queries rotate under the **same** scaling as the main attention (they run through
  the same `norm_rope_heads`); llama.cpp rotates indexer keys at the block's first position on all tracks (S04's
  status), so no extra-track rule applies to keys and the scaling applies to both. (d) The MTP draft layer follows
  the main model's scaling. (e) *Fixed for the whole run*: the KV cache holds keys after rotation, so the scaling
  cannot change mid-run; `RopeScalingArgs` is resolved once per load, and nothing in the request path can touch
  it. (f) Chunk invariance (S09-R001) is preserved: the rotation is per token and position, unchanged in shape.

- **S20-R005 `none` is bit-identical to the pre-S20 engine.** For every base, `n_rot`, position, both pairings
  and every sections layout, `RopeScaling::none()`/`unscaled(base)` produces angles and rotated values whose
  bits equal the pre-S20 code's (transcribed in the test as the reference). A model file with no scaling keys
  loads with `none` (the training-time rotation), so existing files are unaffected.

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
  error (exit 2) **before any model work**. `strata launch` has no new flags: pass the config keys (it forwards
  its config to `serve`). `--rope-scaling none` and an explicit `--rope-scale 1` are the opt-outs, kept as given.

- **S20-R008 Validation errors.** One rule shared by the flags, the config and the file load
  (`RopeScaling::invalid`), upstream's: every value is checked with `is_finite` first (a NaN passes every range
  comparison); then `freq_base > 1` always; for `linear`/`yarn` also `factor >= 1`, `freq_scale >= 0` and > 0
  after the reciprocal, `orig_ctx >= 1`, `ext_factor >= 0`, `attn_factor > 0`, the betas > 0, and the resolved
  `mscale > 0`. `none` passes with any knob values (they are inert). The message names the rule; the file load
  wraps it with `rope scaling:`. Flag/config values are rejected at startup (S20-R007); file values fail the load
  (lazily, at engine load, if the engine is lazy).

- **S20-R009 The device path refuses scaled models.** `strata-gpu`'s loader (`Spec::from_set`) returns
  `Unsupported` for a file whose rope scaling is configured (the device has no scaled-rope kernels; its rope
  takes only a base). The engine choice also refuses explicit rope settings (flags or `model.rope_*`/`model.yarn_*`
  config keys) on the device
  (`strata_server::device::Refusal::RopeScaling`, checked before any adapter is probed): `--device gpu` fails
  with that reason, `--device auto` falls back to the CPU engine and prints it. The CPU engine is the only
  implementation of S20.
  **Coverage (2026-12-31; HIP wording above is historical):** A RoPE-scaled request is refused on Vulkan and `auto` falls back with that reason. Untested: the explicit rope flags and config keys.

## Unverified items (honest list)
- **U1** No real file carrying `rope.scaling.*` keys has been loaded; all evidence is synthetic.
- **U2** The imrope extra-track magnitude under scaling (S20-R004 a) is our reading of upstream's position-0
  check ("cos_tab[0] == mscale"), not a comparison with upstream's imrope table.
- **U3** Upstream's measured NLL gains (docs: yarn factor 2 lowers NLL by 0.18 nats at 293K tokens) are quoted,
  not reproduced on this engine.
- **U4** The `--rope-freq-scale` and `--yarn-*` raw knobs are tested for their formulas (the references implement
  them) but no real run used them.
- **U5** Pictures (image positions) are out of scope (S18); the docs' "pictures read the same scaled table" is
  untested here.
- **U6** The memory note of upstream's docs (rope tables, ~13 KB + 0.26 KB/token) does not apply to this engine:
  angles are computed per token, no table is stored.

## Test plan
- `crates/strata-engine/tests/rope_scaling.rs`: S20-R005 bitwise none (angles and both pairings, many bases,
  widths, positions 0..999999, sections layouts); S20-R003 linear against the f64 hand formula, yarn against an
  independent f64 transcription of corr dims/ramp/mscale up to position 1M, plus the structural checks (every pair
  at position 0 has `cos == mscale`; the first pair extrapolates and the last interpolates far out); S20-R004 the
  extra-track rule and the scaled NORM/NEOX equivalence; S20-R002 file keys read (full yarn set, auto ext, none
  reset, legacy `rope.scale_linear`) and flag/config precedence; S20-R008 invalid file values and flag values;
  S20-R005+R003 an end-to-end tiny-model run where `none` equals the unscaled logits bit for bit and a scaled run
  moves them.
- `crates/strata-engine/src/rope.rs` unit tests: type spellings, the validity rule (including NaN), the correction
  window bounds.
- `crates/strata-server/tests/rope_scaling.rs`: the file's keys reach the engine (greedy tokens change; an
  explicit `none` equals the plain file; the flag override equals the file's keys), and an invalid override fails
  the load with a message.
- `crates/strata-cli/tests/rope_flags.rs`: invalid flags exit 2 before the model opens, on `serve` and
  `generate`; a yarn `generate` run changes the greedy text and an explicit `none` does not.
- `crates/strata-config/tests/config.rs`: the keys parse, range-check and stay out of the settings view.
- `crates/strata-gpu/tests/hybrid_model.rs`: a scaled file is refused as `Unsupported` for all three device
  families; `none` loads. `crates/strata-server/tests/device_select.rs`: explicit rope flags refuse on the device
  and `auto` falls back with the reason (no adapter needed).

## Open questions
- Q1 Real fine-tunes that ship `rope.scaling.*`: none available here (U1); the loader's key names are from
  llama.cpp, its default values from upstream's generate.cpp.
- Q2 Should `model.rope_*` be editable through the settings view? Today the scaling is fixed for the run and the
  view is for request-affecting settings; leave file-only until a use appears.
- Q3 `strata launch` flag forwarding (`--rope-*`): deferred; the config keys work and `launch --config` is the
  supported path.
