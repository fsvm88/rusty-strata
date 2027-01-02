//! Choosing the engine at start: `--device cpu|vulkan|auto` and config `device.kind` (spec S19-R068..R071;
//! ADR 0047, ADR 0061). This module holds the policy and the typed refusals without any GPU code, so they are tested
//! on every build. The device engine itself is `vulkan.rs`, behind the `vulkan` feature (ADR 0047, ADR 0061).

use std::path::Path;
use std::sync::Arc;

use strata_engine::arch::Arch;
use strata_engine::attention::KvFormat;
use strata_gguf::GgufSet;

use crate::engine::Engine;

/// Whether the Vulkan engine of `arch` keeps its routed experts in a resizable pool (ADR 0063, S19-R172).
pub(crate) fn has_expert_pool(arch: Arch) -> bool {
    matches!(
        arch,
        Arch::Qwen3Moe
            | Arch::Qwen2Moe
            | Arch::Mixtral
            | Arch::Qwen35Moe
            | Arch::NemotronHMoe
            | Arch::Lfm2Moe
            | Arch::Granitehybrid
            | Arch::Gemma4
            | Arch::Bailingmoe3
            | Arch::Deepseek2
            | Arch::Deepseek32
            | Arch::GptOss
    )
}

/// Whether the Vulkan engine of `arch` keeps a resident KV window (S07-R005, S19-R195, ADR 0068).
pub(crate) fn has_kv_window(arch: Arch) -> bool {
    matches!(
        arch,
        Arch::Qwen3 | Arch::Qwen3Moe | Arch::Qwen2Moe | Arch::Mixtral
    )
}

/// What the user asked for (spec S19-R068).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DeviceKind {
    /// The CPU engine; the GPU is never probed (the default).
    #[default]
    Cpu,
    /// The Vulkan engine when it can run the model, else the CPU engine and the reason (S19-R069).
    Auto,
    /// The native Vulkan engine (ADR 0047, ADR 0061), the sole GPU backend.
    Vulkan,
}

impl DeviceKind {
    /// Parses `cpu`, `auto` or `vulkan`.
    ///
    /// # Errors
    /// A message naming the valid spellings.
    pub fn parse(text: &str) -> Result<Self, String> {
        match text.trim() {
            "cpu" => Ok(Self::Cpu),
            "auto" => Ok(Self::Auto),
            "vulkan" => Ok(Self::Vulkan),
            other => Err(format!(
                "unknown device {other:?}: choose cpu, auto or vulkan"
            )),
        }
    }

    /// The spelling the command line and the config use.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Auto => "auto",
            Self::Vulkan => "vulkan",
        }
    }
}

/// Why the device engine is not used (spec S19-R069..R073). Each variant is one reason; its message is the one the
/// user sees.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum Refusal {
    /// Speculative decoding or a KV format the device engine does not run (S19-R073).
    #[error("{0} is not on the device engine (S19-R073)")]
    Option(String),
    /// Rope scaling is configured (spec S20): the Vulkan engine runs the unscaled rotation only.
    #[error(
        "rope scaling is not on the Vulkan device engine (S20); run --device cpu or drop the --rope-*/--yarn-* flags"
    )]
    RopeScaling,
    /// The architecture has no Vulkan path. The message names it.
    #[error("{0}")]
    Architecture(String),
    /// This binary was built without the `vulkan` feature.
    #[error("this build has no Vulkan support (rebuild strata-cli with --features vulkan)")]
    NotBuiltVulkan,
    /// No Vulkan device visible to the driver.
    #[error("no Vulkan adapter on this machine")]
    NoAdapter,
    /// Free device memory could not be read, so the fit cannot be checked (S19-R071).
    #[error("free VRAM could not be read, so the fit cannot be checked")]
    VramUnknown,
    /// The whole model does not fit the budget (`gpu`, S19-R071).
    #[error(
        "the model needs {need} bytes of device memory and the budget is {budget} bytes (free VRAM minus the reserve)"
    )]
    OverBudget {
        /// Bytes the stack would hold.
        need: u64,
        /// Bytes allowed.
        budget: u64,
    },
    /// No leading layer fits the free memory (`auto`, S19-R071).
    #[error("no layer fits in the free VRAM ({free} bytes free, {reserve} bytes reserved)")]
    NoLayerFits {
        /// Free device memory read.
        free: u64,
        /// The reserve kept free.
        reserve: u64,
    },
    /// The file has a tensor type or shape with no device form (S19-R069).
    #[error("the file cannot run on the device: {0}")]
    Unsupported(String),
    /// Anything else the file or the device reported.
    #[error("device: {0}")]
    Failed(String),
    /// The matvec offload did not load (S27-R011): the backend's own message, which names it.
    #[error("{0}")]
    Offload(String),
}

/// A backend `--device auto` tried and skipped, with its reason (S19-R117).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Skipped {
    /// The backend: `"vulkan"`.
    pub backend: &'static str,
    /// Why it was not used.
    pub reason: Refusal,
}

impl std::fmt::Display for Skipped {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // a backend's own message may start with its name too
        let reason = self.reason.to_string();
        let named = reason
            .strip_prefix(self.backend)
            .and_then(|r| r.strip_prefix(": "));
        write!(f, "{}: {}", self.backend, named.unwrap_or(&reason))
    }
}

/// Whether the GPU is probed (S19-R069). `Absent` stands for a machine with no device, so the no-adapter path can be
/// tested on any machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Probe {
    /// Ask the system for a Vulkan device.
    Real,
    /// Behave as if there is no Vulkan device.
    Absent,
}

/// The smallest `device.expert_segment_mib` (S08-R016): the engine's `MIN_SEGMENT_BYTES`, in MiB.
pub const MIN_EXPERT_SEGMENT_MIB: u64 = 64;

/// The settings the choice depends on.
#[derive(Debug, Clone, Copy)]
pub struct DeviceRequest<'a> {
    /// `--device` or `device.kind`.
    pub kind: DeviceKind,
    /// The GGUF file (first shard).
    pub path: &'a Path,
    /// The model name, for the device engine's reports.
    pub name: &'a str,
    /// The context length in tokens; the device KV holds this many positions.
    pub context: usize,
    /// `device.vram_reserve_mib` in MiB (default 1,024, ADR 0056).
    pub vram_reserve_mib: u64,
    /// `device.vram_budget_mib`: a hard cap on the device bytes, in MiB (`None`: no cap beyond the free memory).
    pub vram_budget_mib: Option<u64>,
    /// The lookup draft length (`--lookup-draft` / `model.lookup_draft`; 0 = off). Allowed on every device architecture
    /// (S19-R115/R116): the attention-only engines verify with `window_logits` and roll back by position, the recurrent
    /// ones by a state snapshot. A staged expert-cache engine keeps plain decoding.
    pub lookup_draft: usize,
    /// The MTP draft file (`--mtp`) for a `qwen4exp` model: the device runs the draft head on the CPU against the same
    /// weights (S19-R116). `None` means no MTP drafting (prompt lookup only).
    pub mtp_path: Option<&'a Path>,
    /// The KV cache format asked for.
    pub kv: KvFormat,
    /// Rope scaling is configured (`--rope-*`/`--yarn-*` or config `model.rope_*`; spec S20): the device engine
    /// has no scaled-rope kernels and refuses.
    pub rope_scaling: bool,
    /// The scaling flags themselves, for the CPU engine's own handling (`strata serve --device cpu`); the Vulkan
    /// engine refuses scaled rope.
    pub rope_args: strata_engine::rope::RopeScalingArgs,
    /// Sampled tokens by Gumbel-max (the CPU engine's `gumbel`, passed to the device engine too).
    pub gumbel: bool,
    /// `device.expert_cache_mib`: the most the `qwen4exp` expert pool may take (ADR 0018), else `None`. For
    /// `nemochonk` the most its expert store may take (S27-R018): `None` is what the free memory allows, 0 no store. The
    /// other engines refuse 0.
    pub expert_cache_mib: Option<u64>,
    /// `device.kv_resident`: the KV residency window in cells (S07-R005), else `None` for the full cache.
    pub kv_resident: Option<usize>,
    /// `device.expert_adapt_every`: device tokens between two adaptive expert-tier passes (S08-R013), else `None`.
    /// Implemented for `qwen4exp` on Vulkan.
    pub expert_adapt_every: Option<u64>,
    /// `device.expert_adapt_max_swaps`: swaps per layer and pass (S08-R013), else the engine's default.
    pub expert_adapt_max_swaps: Option<u64>,
    /// `device.expert_profile_save`: where the learned routing profile is saved on unload or drop (S08-R013).
    pub expert_profile_save: Option<&'a Path>,
    /// `device.expert_profile_save_every`: minutes between periodic saves of the profile (S08-R013), else `None`.
    /// `0` is off, as upstream's (quit only).
    pub expert_profile_save_every: Option<f64>,
    /// `device.expert_profile` (ADR 0021 stage 2, ADR 0061): a learned profile that ranks the Vulkan `qwen4exp`
    /// expert cache, else `None`; only `qwen4exp` on Vulkan accepts it.
    pub expert_profile: Option<&'a Path>,
    /// `device.expert_segment_mib` (S08-R016, ADR 0021 D5): the device segment size of the per-expert placement, in MiB,
    /// else `None` (512 MiB, at most 64 experts a segment). Needs `expert_profile`; at least [`MIN_EXPERT_SEGMENT_MIB`].
    pub expert_segment_mib: Option<u64>,
    /// `device.vram_governor` (ADR 0056, S19-R149): size the `qwen4exp` Vulkan expert cache from the reserve and settle
    /// it after each load, `expert_cache_mib` as the ceiling. `None` (the default) is on whenever the Vulkan engine
    /// places the experts one by one (`expert_profile` or `expert_adapt_every`) and off otherwise; `Some(true)` asks
    /// for it (refused without a per-expert placement, and on engines without the cache); `Some(false)` opts out. For
    /// `nemochonk` it is the guard of S27-R025 instead, on by default; `Some(false)` without an `expert_cache_mib` is
    /// then also no expert store.
    pub vram_governor: Option<bool>,
    /// The MTP draft head's token subset (`--mtp-draft-vocab` / config `mtp.draft_vocab`, S16-R007), else `None`.
    pub mtp_draft_vocab: Option<&'a Path>,
    /// The adaptive MTP draft length (`speculation.adaptive`, S06 Part B): draft-only.
    pub spec_adaptive: bool,
    /// The upstream sampled/MTP tuning switches (S06 Part B): draft-only.
    pub mtp_tuning: strata_engine::mtp::MtpTuning,
    /// The `lifecycle.before_load` program, run before the device is probed (S13-R006), or at the first load when
    /// `lazy` is set.
    pub before_load: &'a [String],
    /// `lifecycle.lazy_load` (S13-R005): build the engine unloaded, so the first request (or `POST /load`) puts the
    /// model on the device. What the load would refuse for is still checked here where the backend can do so without
    /// loading (Vulkan: architecture and options).
    pub lazy: bool,
}

/// What was chosen. `Cpu` carries the reason the device was not used (`auto` only; `None` for `cpu`).
pub enum Choice {
    /// The CPU engine should be built.
    Cpu {
        /// Why the device engine is not used, when `auto` fell back: the last backend's refusal (S19-R069).
        reason: Option<Refusal>,
        /// Every backend `auto` tried, in order, with its reason (S19-R117); empty for `cpu`.
        skipped: Vec<Skipped>,
    },
    /// The device engine, ready to serve (its device stack is loaded), and its one-line summary (the layers on the
    /// device, the free memory read and the reserve; S19-R071).
    Device {
        /// The engine.
        engine: Arc<dyn Engine>,
        /// What the device load chose.
        summary: String,
        /// The backends `auto` tried before this one, in order, with their reasons (S19-R117); empty otherwise.
        skipped: Vec<Skipped>,
    },
}

/// Chooses the engine (spec S19-R069, S19-R117, ADR 0061). `cpu` never probes. `vulkan` returns the native Vulkan
/// engine or the refusal. `auto` tries Vulkan, then falls back to the CPU engine with the refusal as its reason. For a
/// model that the matvec offload serves, `auto` tries that on Vulkan, then the CPU engine (S27-R011).
///
/// # Errors
/// Only for `vulkan`: the [`Refusal`] that keeps the device engine from starting.
pub fn choose(req: &DeviceRequest<'_>, probe: Probe) -> Result<Choice, Refusal> {
    // an architecture served by the matvec offload (S27-R009, S27-R011); callers with their own CPU engine settings ask
    // `offload_device::for_request` and `for_auto` first
    let cpu = || {
        crate::cpu::CpuEngine::open_lazy(req.path, req.name, req.context)
            .map(|e| {
                e.with_before_load(req.before_load.to_vec())
                    .with_kv(req.kv)
                    .with_speculation(req.lookup_draft)
                    .with_rope_scaling(req.rope_args)
                    .with_gumbel(req.gumbel)
            })
            .map_err(|e| Refusal::Failed(e.to_string()))
    };
    let on = |device: &str| {
        format!("the CPU engine with its dense matrices on {device} (matvec offload)")
    };
    if let Some(offload) = crate::offload_device::for_request(req)? {
        let device = offload.device;
        let engine = cpu()?.with_offload(offload);
        if !req.lazy {
            Engine::load(&engine).map_err(|e| Refusal::Failed(e.to_string()))?;
        }
        return Ok(Choice::Device {
            engine: Arc::new(engine),
            summary: on(device),
            skipped: Vec::new(),
        });
    }
    if let Some(mut auto) = crate::offload_device::for_auto(req) {
        if probe == Probe::Absent {
            auto.rule_out(&Refusal::NoAdapter);
        }
        if auto.backends.is_empty() {
            return Ok(on_the_cpu(auto.skipped));
        }
        let engine = cpu()?.with_auto_offload(auto);
        if req.lazy {
            return Ok(Choice::Device {
                engine: Arc::new(engine),
                summary: on("the first device that takes them at the load"),
                skipped: Vec::new(),
            });
        }
        Engine::load(&engine).map_err(|e| Refusal::Failed(e.to_string()))?;
        let skipped = engine.skipped_devices();
        return Ok(match engine.load_info() {
            Some(info) if info.device != "cpu" => Choice::Device {
                engine: Arc::new(engine),
                summary: on(info.device),
                skipped,
            },
            _ => on_the_cpu(skipped),
        });
    }
    match req.kind {
        DeviceKind::Cpu => Ok(Choice::Cpu {
            reason: None,
            skipped: Vec::new(),
        }),
        DeviceKind::Vulkan => {
            let (engine, summary) = vulkan_attempt(req, probe)?;
            Ok(Choice::Device {
                engine,
                summary,
                skipped: Vec::new(),
            })
        }
        DeviceKind::Auto => match vulkan_attempt(req, probe) {
            Ok((engine, summary)) => Ok(Choice::Device {
                engine,
                summary,
                skipped: Vec::new(),
            }),
            Err(reason) => Ok(Choice::Cpu {
                reason: Some(reason.clone()),
                skipped: vec![Skipped {
                    backend: "vulkan",
                    reason,
                }],
            }),
        },
    }
}

/// `auto` ended on the CPU engine: the reason is the last backend's.
fn on_the_cpu(skipped: Vec<Skipped>) -> Choice {
    Choice::Cpu {
        reason: skipped.last().map(|s| s.reason.clone()),
        skipped,
    }
}

/// Whether `STRATA_NEMOCHONK_GRAPH` is `1` (S27-R045).
pub(crate) fn nemochonk_graph_on() -> bool {
    strata_gguf::switch::number::<u8>("STRATA_NEMOCHONK_GRAPH") == Some(1)
}

/// Whether the native graph serves this request: the switch is `on`, the device is an explicit `vulkan` and the file is a
/// `nemochonk` one (S27-R045).
pub(crate) fn graph_takes(on: bool, kind: DeviceKind, path: &Path) -> bool {
    on && kind == DeviceKind::Vulkan
        && GgufSet::open(path).is_ok_and(|s| {
            s.get_str("general.architecture") == Some(strata_engine::nemochonk::ARCH)
        })
}

/// What the graph does not have, refused by name (S27-R045).
fn graph_refusals(req: &DeviceRequest<'_>) -> Result<(), Refusal> {
    if req.kv != KvFormat::F32 {
        return Err(Refusal::Option(format!(
            "a KV format other than f32 ({:?}) for nemochonk with STRATA_NEMOCHONK_GRAPH",
            req.kv
        )));
    }
    if req.rope_scaling {
        return Err(Refusal::RopeScaling);
    }
    for (set, key) in [
        (req.mtp_path.is_some(), "--mtp"),
        (req.mtp_draft_vocab.is_some(), "--mtp-draft-vocab"),
        (req.kv_resident.is_some(), "device.kv_resident"),
        (req.expert_profile.is_some(), "device.expert_profile"),
        (
            req.expert_profile_save.is_some(),
            "device.expert_profile_save",
        ),
        (
            req.expert_profile_save_every.is_some(),
            "device.expert_profile_save_every",
        ),
        (
            req.expert_adapt_every.is_some(),
            "device.expert_adapt_every",
        ),
        (
            req.expert_adapt_max_swaps.is_some(),
            "device.expert_adapt_max_swaps",
        ),
        (
            req.expert_segment_mib.is_some(),
            "device.expert_segment_mib",
        ),
    ] {
        if set {
            return Err(Refusal::Option(format!(
                "{key} for nemochonk with STRATA_NEMOCHONK_GRAPH (the graph does not have it, S27-R045)"
            )));
        }
    }
    if req.vram_governor == Some(true) && req.expert_cache_mib == Some(0) {
        return Err(Refusal::Option(
            "device.vram_governor = true for nemochonk with device.expert_cache_mib = 0 (there is no store to give back)"
                .into(),
        ));
    }
    Ok(())
}

/// 0 is a `nemochonk` expert store switched off (S27-R018). The engines here have none: with it they would run with a cache of
/// nothing.
fn refuse_no_cache(req: &DeviceRequest<'_>) -> Result<(), Refusal> {
    if req.expert_cache_mib == Some(0) {
        return Err(Refusal::Option(
            "device.expert_cache_mib = 0 (only the expert store of nemochonk can be switched off, S27-R018)".into(),
        ));
    }
    Ok(())
}

/// Why `device.expert_profile_save_every` alone is refused (S08-R013).
pub(crate) const SAVE_NEEDS_A_PATH: &str = "device.expert_profile_save_every needs device.expert_profile_save: the periodic \
     save writes the profile file that key names, and without a path there is nowhere to write it (S08-R013)";

/// `device.expert_profile_save_every`, in minutes, as a time (S08-R013). `has_path`: there is a file to save to. Zero is off in the
/// engines.
///
/// # Errors
/// [`Refusal::Option`] without a path, and for minutes a time cannot hold: negative, not finite, or too many.
pub(crate) fn profile_save_interval(
    minutes: Option<f64>,
    has_path: bool,
) -> Result<Option<std::time::Duration>, Refusal> {
    let Some(minutes) = minutes else {
        return Ok(None);
    };
    if !has_path {
        return Err(Refusal::Option(SAVE_NEEDS_A_PATH.into()));
    }
    std::time::Duration::try_from_secs_f64(minutes * 60.0)
        .map(Some)
        .map_err(|_| {
            Refusal::Option(format!(
                "device.expert_profile_save_every must be a finite, non-negative number of minutes, got {minutes}"
            ))
        })
}

/// The Vulkan choice (ADR 0047): the checks that need no device, then the engine.
fn vulkan_attempt(
    req: &DeviceRequest<'_>,
    probe: Probe,
) -> Result<(Arc<dyn Engine>, String), Refusal> {
    // S27-R045: the graph has its own options; the offload path never comes here
    let graph = graph_takes(nemochonk_graph_on(), req.kind, req.path);
    if graph {
        graph_refusals(req)?;
    } else {
        refuse_no_cache(req)?;
    }
    if !matches!(
        req.kv,
        KvFormat::F32 | KvFormat::F16 | KvFormat::Int8 | KvFormat::Q4 | KvFormat::K8V4
    ) {
        return Err(Refusal::Option(format!(
            "a KV format other than f32, f16, int8, q4_0 or k8v4 ({:?}) on the Vulkan engine",
            req.kv
        )));
    }
    if req.rope_scaling {
        return Err(Refusal::RopeScaling);
    }
    let set = GgufSet::open(req.path)
        .map_err(|e| Refusal::Failed(format!("{}: {e}", req.path.display())))?;
    let arch = Arch::from_gguf(&set).map_err(|e| Refusal::Architecture(e.to_string()))?;
    let qwen4 = arch == Arch::Qwen4Exp;
    let qwen35vk = arch == Arch::Qwen35Moe
        || (arch == Arch::Qwen35 && !strata_engine::hadamard::is_folded(&set));
    let qwen3vk = arch == Arch::Qwen3Moe || arch == Arch::Qwen3;
    let qwen2vk = arch == Arch::Qwen2Moe;
    let mixtralvk = arch == Arch::Mixtral;
    let gptossvk = arch == Arch::GptOss;
    let deepseek2vk = matches!(arch, Arch::Deepseek2 | Arch::Deepseek32);
    let deepseek4vk = matches!(arch, Arch::Deepseek4 | Arch::Deepseek41);
    let gemma4vk = arch == Arch::Gemma4;
    let nemotronvk = arch == Arch::NemotronHMoe;
    let lfm2vk = arch == Arch::Lfm2Moe;
    let granitevk = arch == Arch::Granitehybrid;
    let bailingvk = arch == Arch::Bailingmoe3;
    // the engines with an f32 KV cache only
    let f32_only = qwen35vk
        || qwen3vk
        || qwen2vk
        || mixtralvk
        || gptossvk
        || deepseek2vk
        || deepseek4vk
        || gemma4vk
        || nemotronvk
        || lfm2vk
        || granitevk
        || bailingvk;
    const F32_ONLY: &str = "qwen35moe/dense qwen35, qwen3moe/dense qwen3, qwen2moe, mixtral, gpt-oss, deepseek2/deepseek32, deepseek4/deepseek41, gemma4, nemotron_h_moe, lfm2moe, granitehybrid and bailingmoe3 currently have an f32 KV cache only on Vulkan";
    let engine_scope = if qwen4 {
        "qwen4exp on Vulkan supports --kv f32, f16, int8, q4_0 or k8v4, ADR 0061"
    } else if f32_only {
        F32_ONLY
    } else {
        "it runs the whole dense model with an f32, f16, int8, q4_0 or k8v4 KV cache; no --mtp path (the head comes from the main file), ADR 0047"
    };
    let refuse = |key: &str, why: &str| {
        Refusal::Option(format!(
            "{key} on the Vulkan engine ({why}; {engine_scope})"
        ))
    };
    if f32_only && req.kv != KvFormat::F32 {
        return Err(refuse("--kv", F32_ONLY));
    }
    if req.kv_resident.is_some() && !has_kv_window(arch) {
        return Err(refuse(
            "device.kv_resident",
            "the engine has no KV residency window: only qwen3, qwen3moe, qwen2moe and mixtral have one on Vulkan \
             (S07-R005)",
        ));
    }
    if req.kv_resident == Some(0) {
        return Err(refuse(
            "device.kv_resident",
            "a window holds at least one cell",
        ));
    }
    if req.mtp_path.is_some() && !qwen4 {
        return Err(refuse("--mtp", "the MTP head comes from the main file"));
    }
    // the engines whose experts sit in a resizable pool (ADR 0063)
    // the graph's governor follows the offload's rule: on unless set off, and not without a store
    let pooled = has_expert_pool(arch) || (graph && req.expert_cache_mib != Some(0));
    if req.vram_governor == Some(true) && !qwen4 && !pooled {
        return Err(refuse(
            "device.vram_governor",
            "the governor resizes only an expert cache or pool on Vulkan, and this architecture has none (ADR 0063)",
        ));
    }
    // S08-R013 / ADR 0021 / ADR 0056 for qwen4exp on Vulkan, matching the HIP rules: the adaptive pass and the
    // profile need the expert budget (which the governor, on by default with a per-expert placement, stands in for).
    let placed = qwen4 && (req.expert_profile.is_some() || req.expert_adapt_every.is_some());
    let governor = if qwen4 {
        req.vram_governor.unwrap_or(placed)
    } else {
        pooled && req.vram_governor.unwrap_or(true)
    };
    if qwen4 {
        let budgeted = req.expert_cache_mib.is_some() || governor;
        if governor && !placed {
            return Err(Refusal::Option(
                "device.vram_governor needs device.expert_profile or device.expert_adapt_every: the governor resizes \
                 the qwen4exp expert cache, and without either there is no per-expert placement to resize (ADR 0056, \
                 S19-R149)"
                    .into(),
            ));
        }
        if req.expert_adapt_every.is_some() && !budgeted {
            return Err(Refusal::Option(
                "device.expert_adapt_every needs device.expert_cache_mib (or device.vram_governor): the adaptive pass \
                 swaps the experts of an expert budget, and without one every expert of the device layers is already \
                 on the card (S08-R013)"
                    .into(),
            ));
        }
        let wants_profile =
            req.expert_profile_save.is_some() || req.expert_profile_save_every.is_some();
        if wants_profile && !budgeted {
            return Err(Refusal::Option(
                "device.expert_profile_save and device.expert_profile_save_every need device.expert_cache_mib (or \
                 device.vram_governor): the profile ranks the experts of an expert cache, and without a budget every \
                 expert of the device layers is already on the card (S08-R013)"
                    .into(),
            ));
        }
        if req.expert_profile.is_some() && !budgeted {
            return Err(Refusal::Option(
                "device.expert_profile needs device.expert_cache_mib (or device.vram_governor): the profile preloads \
                 the expert cache, and without a budget every expert of the device layers is already on the card \
                 (ADR 0021)"
                    .into(),
            ));
        }
    }
    if !qwen4 {
        if req.expert_profile.is_some() {
            return Err(refuse(
                "device.expert_profile",
                "only qwen4exp preloads an expert profile on Vulkan",
            ));
        }
        if req.expert_cache_mib.is_some() && !pooled && !graph {
            return Err(refuse(
                "device.expert_cache_mib",
                "only qwen4exp has an expert cache on Vulkan",
            ));
        }
    }
    if !qwen4 && req.expert_profile_save.is_some() {
        return Err(refuse(
            "device.expert_profile_save",
            "only qwen4exp keeps a learned routing profile on Vulkan (S08-R013)",
        ));
    }
    if !qwen4 && req.expert_profile_save_every.is_some() {
        return Err(refuse(
            "device.expert_profile_save_every",
            "only qwen4exp saves a learned routing profile on Vulkan (S08-R013)",
        ));
    }
    if !qwen4 && req.expert_adapt_every.is_some() {
        return Err(refuse(
            "device.expert_adapt_every",
            "only qwen4exp has the adaptive expert tier on Vulkan (S08-R013)",
        ));
    }
    if !qwen4 && req.expert_adapt_max_swaps.is_some() {
        return Err(refuse(
            "device.expert_adapt_max_swaps",
            "only qwen4exp has the adaptive expert tier on Vulkan (S08-R013)",
        ));
    }
    if !qwen4 && req.expert_segment_mib.is_some() {
        return Err(refuse(
            "device.expert_segment_mib",
            "only qwen4exp has per-expert segments on Vulkan (ADR 0021, S08-R016)",
        ));
    }
    // S08-R016: the segment size is the per-expert placement's, so it needs the profile or the adaptive tier, and the
    // minimum is enforced here as well as in the engine and the config table.
    if qwen4 && let Some(mib) = req.expert_segment_mib {
        if mib < MIN_EXPERT_SEGMENT_MIB {
            return Err(Refusal::Option(format!(
                "device.expert_segment_mib {mib} is below the minimum of {MIN_EXPERT_SEGMENT_MIB} MiB (S08-R016)"
            )));
        }
        if req.expert_profile.is_none() && req.expert_adapt_every.is_none() {
            return Err(Refusal::Option(
                "device.expert_segment_mib needs device.expert_profile or device.expert_adapt_every: the segments hold the \
                 experts of the per-expert placement, and without either the experts stay one tensor each (ADR 0021)"
                    .into(),
            ));
        }
    }
    if req.mtp_draft_vocab.is_some() && !qwen4 {
        return Err(refuse(
            "--mtp-draft-vocab",
            "the Vulkan engine takes no --mtp path (the head comes from the main file)",
        ));
    }
    if req.vram_budget_mib.is_some() && !qwen4 && !pooled && !graph {
        return Err(refuse(
            "device.vram_budget_mib",
            "only the qwen4exp expert cache honours a device-memory cap on Vulkan",
        ));
    }
    if !graph
        && !matches!(
            arch,
            Arch::Qwen3Moe
                | Arch::Qwen3
                | Arch::Qwen2Moe
                | Arch::Mixtral
                | Arch::GptOss
                | Arch::Deepseek2
                | Arch::Deepseek32
                | Arch::Deepseek4
                | Arch::Deepseek41
                | Arch::Gemma4
                | Arch::NemotronHMoe
                | Arch::Lfm2Moe
                | Arch::Granitehybrid
                | Arch::Bailingmoe3
                | Arch::Qwen35Moe
                | Arch::Qwen35
                | Arch::Qwen4Exp
        )
    {
        return Err(Refusal::Architecture(format!(
            "{} has no Vulkan path; the Vulkan engine runs dense Hadamard-folded qwen35, qwen35moe/dense qwen35, qwen3moe/dense qwen3, qwen2moe, mixtral, gpt-oss, deepseek2/deepseek32, deepseek4/deepseek41, gemma4, nemotron_h_moe, lfm2moe, granitehybrid, bailingmoe3 and qwen4exp (ADR 0047, ADR 0061)",
            arch.name()
        )));
    }
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = probe;
        Err(Refusal::NotBuiltVulkan)
    }
    #[cfg(feature = "vulkan")]
    {
        if probe == Probe::Absent {
            return Err(Refusal::NoAdapter);
        }
        let open = if req.lazy {
            crate::vulkan::VulkanBackedEngine::open_lazy
        } else {
            crate::vulkan::VulkanBackedEngine::open
        };
        let profile_save_every = if qwen4 {
            profile_save_interval(
                req.expert_profile_save_every,
                req.expert_profile_save.is_some(),
            )?
        } else {
            None
        };
        let engine = open(
            req.path,
            req.name,
            req.context,
            crate::vulkan::VulkanOptions {
                gumbel: req.gumbel,
                spec_draft: req.lookup_draft,
                spec_adaptive: req.spec_adaptive,
                mtp_tuning: req.mtp_tuning,
                kv: match req.kv {
                    KvFormat::F16 => strata_vulkan::KvKind::F16,
                    KvFormat::Int8 => strata_vulkan::KvKind::Int8,
                    KvFormat::Q4 => strata_vulkan::KvKind::Q4,
                    KvFormat::K8V4 => strata_vulkan::KvKind::K8V4,
                    _ => strata_vulkan::KvKind::F32,
                },
                expert_cache_mib: req.expert_cache_mib,
                expert_profile: req.expert_profile.map(Path::to_path_buf),
                vram_reserve_mib: req.vram_reserve_mib,
                vram_budget_mib: req.vram_budget_mib,
                vram_governor: governor,
                mtp_path: req.mtp_path.map(Path::to_path_buf),
                mtp_draft_vocab: req.mtp_draft_vocab.map(Path::to_path_buf),
                expert_adapt_every: req.expert_adapt_every,
                expert_adapt_max_swaps: req
                    .expert_adapt_max_swaps
                    .map_or(crate::vulkan::DEFAULT_ADAPT_SWAPS, |n| n as usize),
                expert_profile_save: req.expert_profile_save.map(Path::to_path_buf),
                expert_profile_save_every: profile_save_every,
                expert_segment_mib: req.expert_segment_mib,
                kv_resident: req.kv_resident,
            },
            req.before_load,
        )?;
        let summary = engine.describe();
        Ok((Arc::new(engine), summary))
    }
}

#[cfg(test)]
mod save_interval_tests {
    use super::{Refusal, profile_save_interval};

    // covers S08-R013
    #[test]
    fn the_save_interval_needs_a_path_and_minutes_a_time_can_hold() {
        let secs = |m| {
            profile_save_interval(Some(m), true)
                .unwrap()
                .unwrap()
                .as_secs_f64()
        };
        assert_eq!((secs(10.0), secs(0.5), secs(0.0)), (600.0, 30.0, 0.0));
        assert!(profile_save_interval(None, false).unwrap().is_none());
        for (minutes, path, says) in [
            (10.0, false, "needs device.expert_profile_save"),
            (-1.0, true, "non-negative"),
            (f64::NAN, true, "finite"),
            (f64::INFINITY, true, "finite"),
            (1e300, true, "finite"),
        ] {
            match profile_save_interval(Some(minutes), path) {
                Err(Refusal::Option(e)) => assert!(e.contains(says), "{minutes}: {e}"),
                other => panic!("{minutes}: {other:?}"),
            }
        }
    }
}

#[cfg(test)]
mod graph_selection_tests {
    use super::*;

    // covers S27-R045: only the switch with an explicit vulkan on a nemochonk file
    #[test]
    fn the_graph_is_opt_in_and_explicit() {
        let path =
            std::env::temp_dir().join(format!("strata-graph-select-{}.gguf", std::process::id()));
        std::fs::write(&path, strata_testkit::tiny_nemochonk_mxfp4(5)).unwrap();
        assert!(graph_takes(true, DeviceKind::Vulkan, &path));
        assert!(!graph_takes(false, DeviceKind::Vulkan, &path));
        assert!(!graph_takes(true, DeviceKind::Auto, &path));
        assert!(!graph_takes(true, DeviceKind::Cpu, &path));
        std::fs::remove_file(&path).unwrap();
    }
}
