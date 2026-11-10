use crate::CliError;

/// The rope-scaling flags (spec S20), flattened into `serve` and `generate`. The contextual-extension knobs
/// follow llama.cpp's names; the model file's `rope.scaling.*` keys are the defaults they override.
#[derive(clap::Args)]
pub(crate) struct RopeFlags {
    /// Extend the context past the trained one: none, linear (position interpolation) or yarn. Also config
    /// model.rope_scaling.
    #[arg(long, value_name = "none|linear|yarn")]
    rope_scaling: Option<String>,
    /// The extension factor for linear/yarn (>= 1; default: the model file's factor, else 1 = off). Also config
    /// model.rope_scale.
    #[arg(long, value_name = "F")]
    rope_scale: Option<f64>,
    /// The raw frequency base (> 1; default: the model's rope.freq_base). Also config model.rope_freq_base.
    #[arg(long, value_name = "N")]
    rope_freq_base: Option<f64>,
    /// The raw angle shrink (0 = 1/--rope-scale). Also config model.rope_freq_scale.
    #[arg(long, value_name = "F")]
    rope_freq_scale: Option<f64>,
    /// The trained context the YaRN correction targets (default: the model file's, else 262144). Also config
    /// model.yarn_orig_ctx.
    #[arg(long, value_name = "N")]
    yarn_orig_ctx: Option<f64>,
    /// YaRN's correction depth (0 = interpolation only; absent = auto: 1 for yarn, 0 otherwise). Also config
    /// model.yarn_ext_factor.
    #[arg(long, value_name = "F")]
    yarn_ext_factor: Option<f64>,
    /// YaRN's extra magnitude scale (default 1). Also config model.yarn_attn_factor.
    #[arg(long, value_name = "F")]
    yarn_attn_factor: Option<f64>,
    /// YaRN's beta-fast (default 32). Also config model.yarn_beta_fast.
    #[arg(long, value_name = "F")]
    yarn_beta_fast: Option<f64>,
    /// YaRN's beta-slow (default 1). Also config model.yarn_beta_slow.
    #[arg(long, value_name = "F")]
    yarn_beta_slow: Option<f64>,
}

impl RopeFlags {
    /// The scaling the flags ask for, with the config file's `model.rope_*` keys as the fallback (flag > config).
    /// Nothing given means "no override": the model file's keys decide.
    ///
    /// # Errors
    /// [`CliError::Usage`] for an unknown type name or a value out of range.
    pub(super) fn args(
        &self,
        cfg: Option<&strata_config::Config>,
    ) -> Result<strata_engine::rope::RopeScalingArgs, CliError> {
        use strata_engine::rope::{RopeScalingArgs, RopeScalingType};
        let m = cfg.map(|c| &c.model);
        let pick = |flag: Option<f64>, from_config: Option<f64>| flag.or(from_config);
        let kind = self
            .rope_scaling
            .as_deref()
            .or_else(|| m.and_then(|m| m.rope_scaling.as_deref()))
            .map(|s| {
                RopeScalingType::parse(s)
                    .map_err(|e| CliError::Usage(format!("--rope-scaling: {e}")))
            })
            .transpose()?;
        let args = RopeScalingArgs {
            kind,
            factor: pick(self.rope_scale, m.and_then(|m| m.rope_scale)),
            freq_base: pick(self.rope_freq_base, m.and_then(|m| m.rope_freq_base)),
            freq_scale: pick(self.rope_freq_scale, m.and_then(|m| m.rope_freq_scale)),
            orig_ctx: pick(self.yarn_orig_ctx, m.and_then(|m| m.yarn_orig_ctx)),
            ext_factor: pick(self.yarn_ext_factor, m.and_then(|m| m.yarn_ext_factor)),
            attn_factor: pick(self.yarn_attn_factor, m.and_then(|m| m.yarn_attn_factor)),
            beta_fast: pick(self.yarn_beta_fast, m.and_then(|m| m.yarn_beta_fast)),
            beta_slow: pick(self.yarn_beta_slow, m.and_then(|m| m.yarn_beta_slow)),
        };
        args.check()
            .map_err(|why| CliError::Usage(format!("rope scaling: {why}")))?;
        Ok(args)
    }
}
