//! Choosing the engine at start: `--device cpu|gpu|auto` and config `device.kind` (spec S19-R068..R071, S19-R095 for
//! qwen4exp, S19-R099 for qwen35moe). This module
//! holds the policy and the typed refusals without any GPU code, so they are tested on every build. The device engine
//! itself is `gpu.rs`, behind the `gpu` feature (S19-R072).

use std::path::Path;
use std::sync::Arc;

use strata_engine::arch::Arch;
use strata_engine::attention::KvFormat;
use strata_gguf::GgufSet;

use crate::engine::Engine;

/// What the user asked for (spec S19-R068).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DeviceKind {
    /// The CPU engine; the GPU is never probed (the default).
    #[default]
    Cpu,
    /// The device engine, or a refusal to start with one reason (S19-R069).
    Gpu,
    /// The device engine when it can run the model, else the CPU engine and the reason (S19-R069).
    Auto,
    /// The HIP (ROCm) engine (spec S11-R013): a whole `qwen3moe` model on an AMD GPU.
    Hip,
    /// The native Vulkan engine (ADR 0047): the dense Ternary Bonsai family on cooperative matrices.
    Vulkan,
}

impl DeviceKind {
    /// Parses `cpu`, `gpu`, `auto`, `hip` or `vulkan`.
    ///
    /// # Errors
    /// A message naming the valid spellings.
    pub fn parse(text: &str) -> Result<Self, String> {
        match text.trim() {
            "cpu" => Ok(Self::Cpu),
            "gpu" => Ok(Self::Gpu),
            "auto" => Ok(Self::Auto),
            "hip" => Ok(Self::Hip),
            "vulkan" => Ok(Self::Vulkan),
            other => Err(format!(
                "unknown device {other:?}: choose cpu, gpu, auto, hip or vulkan"
            )),
        }
    }

    /// The spelling the command line and the config use.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Gpu => "gpu",
            Self::Auto => "auto",
            Self::Hip => "hip",
            Self::Vulkan => "vulkan",
        }
    }
}

/// The two HIP build failures share a typed refusal, but need different advice.
fn not_built_hip_message() -> &'static str {
    #[cfg(feature = "hip")]
    {
        "this build has no HIP backend (hipcc was not found; install ROCm and rebuild)"
    }
    #[cfg(not(feature = "hip"))]
    {
        "this build has no HIP support (rebuild strata-cli with --features hip)"
    }
}

/// Why the device engine is not used (spec S19-R069..R073). Each variant is one reason; its message is the one the
/// user sees.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum Refusal {
    /// Speculative decoding or a KV format the device engine does not run (S19-R073).
    #[error("{0} is not on the device engine (S19-R073)")]
    Option(String),
    /// Rope scaling is configured (spec S20): the device runs the unscaled rotation only.
    #[error(
        "rope scaling is not on the device engine (S20); run --device cpu or drop the --rope-*/--yarn-* flags"
    )]
    RopeScaling,
    /// The architecture has no device path (S19-R070). The message names it.
    #[error(
        "{0}; the device runs qwen3moe, qwen2moe, mixtral, qwen4exp and qwen35moe (S19-R070, S19-R095, S19-R099)"
    )]
    Architecture(String),
    /// This binary was built without the `gpu` feature (S19-R069).
    #[error("this build has no GPU support (rebuild strata-cli with --features gpu)")]
    NotBuilt,
    /// This binary was built without the `hip` feature or without the `hipcc` backend.
    #[error("{}", not_built_hip_message())]
    NotBuiltHip,
    /// This binary was built without the `vulkan` feature.
    #[error("this build has no Vulkan support (rebuild strata-cli with --features vulkan)")]
    NotBuiltVulkan,
    /// No AMD GPU visible to the ROCm runtime.
    #[error("no AMD GPU visible to the ROCm runtime")]
    NoHipDevice,
    /// No wgpu adapter on this machine (S19-R069).
    #[error("no GPU adapter on this machine")]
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
    /// The backend: `"hip"`, `"vulkan"` or `"gpu"` (the wgpu engine).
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

/// Whether the GPU is probed (S19-R069). `Absent` stands for a machine with no adapter, so the no-adapter path can be
/// tested on any machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Probe {
    /// Ask the system for an adapter (only with the `gpu` feature).
    Real,
    /// Behave as if there is no adapter.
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
    /// The scaling flags themselves, for the engines that implement scaling (the HIP engine; the wgpu engine refuses).
    pub rope_args: strata_engine::rope::RopeScalingArgs,
    /// Sampled tokens by Gumbel-max (the CPU engine's `gumbel`, passed to the device engine too).
    pub gumbel: bool,
    /// `device.expert_cache_mib`: expert bytes the last device layer keeps resident (ADR 0018 slice 4), else `None`. For
    /// `nemochonk` the most its expert store may take (S27-R018): `None` is what the free memory allows, 0 no store. The
    /// other engines refuse 0.
    pub expert_cache_mib: Option<u64>,
    /// `device.kv_resident`: the KV residency window in cells (S07-R005), else `None` for the full cache.
    pub kv_resident: Option<usize>,
    /// `device.expert_adapt_every`: device tokens between two adaptive expert-tier passes (S08-R013), else `None`.
    /// Implemented for HIP and, as a slot-pool pass, for `qwen4exp` on Vulkan.
    pub expert_adapt_every: Option<u64>,
    /// `device.expert_adapt_max_swaps`: swaps per layer and pass (S08-R013), else the engine's default.
    pub expert_adapt_max_swaps: Option<u64>,
    /// `device.expert_profile_save`: where the learned routing profile is saved on unload or drop (S08-R013).
    pub expert_profile_save: Option<&'a Path>,
    /// `device.expert_profile_save_every`: minutes between periodic saves of the profile (S08-R013), else `None`.
    /// `0` is off, as upstream's (quit only).
    pub expert_profile_save_every: Option<f64>,
    /// `device.expert_profile` (ADR 0021 stage 2): a learned profile that places the HIP model's experts one by one,
    /// else `None` (the per-tensor placement). HIP only; the wgpu engine refuses it.
    pub expert_profile: Option<&'a Path>,
    /// `device.expert_segment_mib` (S08-R016, ADR 0021 D5): the device segment size of the per-expert placement, in MiB,
    /// else `None` (512). Needs `expert_profile`; at least [`MIN_EXPERT_SEGMENT_MIB`].
    pub expert_segment_mib: Option<u64>,
    /// `device.vram_governor` (ADR 0056, S19-R149): size the HIP expert cache from the reserve and settle it after each
    /// load, `expert_cache_mib` as the ceiling. `None` (the default) is on whenever the HIP engine places the experts one
    /// by one (`expert_profile` or `expert_adapt_every`) and off otherwise; `Some(true)` asks for it (refused without a
    /// per-expert placement, and on the wgpu and Vulkan engines); `Some(false)` opts out. For `nemochonk` it is the guard of
    /// S27-R025 instead, on by default; `Some(false)` without an `expert_cache_mib` is then also no expert store.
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
    /// loading (HIP: architecture and device; wgpu: adapter and header).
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

/// Chooses the engine (spec S19-R069, S19-R117). `cpu` never probes. `gpu` returns the wgpu engine or the refusal, and
/// `hip` the HIP engine or the refusal. `auto` tries the HIP engine, then the wgpu engine, and returns the first that
/// builds, or the CPU choice with the refusals as its reasons. For a model that the matvec offload serves, `auto` tries that
/// on Vulkan, then the CPU engine (S27-R011; the nemochonk HIP offload was retired in the Vulkan port).
///
/// # Errors
/// Only for `gpu` and `hip`: the [`Refusal`] that keeps the device engine from starting.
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
        DeviceKind::Hip => {
            let (engine, summary) = hip_attempt(req, probe, &std::cell::Cell::new(false))?;
            Ok(Choice::Device {
                engine,
                summary,
                skipped: Vec::new(),
            })
        }
        DeviceKind::Vulkan => {
            let (engine, summary) = vulkan_attempt(req, probe)?;
            Ok(Choice::Device {
                engine,
                summary,
                skipped: Vec::new(),
            })
        }
        DeviceKind::Gpu => {
            let (engine, summary) = attempt(req, probe)?;
            Ok(Choice::Device {
                engine,
                summary,
                skipped: Vec::new(),
            })
        }
        DeviceKind::Auto => {
            let mut skipped = Vec::new();
            // the `lifecycle.before_load` program runs once per start: when the HIP step ran it and then failed, the wgpu step does not
            // run it again
            let hook_ran = std::cell::Cell::new(false);
            match hip_attempt(req, probe, &hook_ran) {
                Ok((engine, summary)) => {
                    return Ok(Choice::Device {
                        engine,
                        summary,
                        skipped,
                    });
                }
                Err(reason) => skipped.push(Skipped {
                    backend: "hip",
                    reason,
                }),
            }
            #[cfg(feature = "vulkan")]
            {
                // the native Vulkan engine runs the dense Ternary Bonsai family faster than the wgpu one (ADR 0047)
                let vulkan_req = DeviceRequest {
                    before_load: if hook_ran.get() { &[] } else { req.before_load },
                    ..*req
                };
                match vulkan_attempt(&vulkan_req, probe) {
                    Ok((engine, summary)) => {
                        return Ok(Choice::Device {
                            engine,
                            summary,
                            skipped,
                        });
                    }
                    Err(reason) => skipped.push(Skipped {
                        backend: "vulkan",
                        reason,
                    }),
                }
            }
            let wgpu_req = DeviceRequest {
                before_load: if hook_ran.get() { &[] } else { req.before_load },
                ..*req
            };
            match attempt(&wgpu_req, probe) {
                Ok((engine, summary)) => Ok(Choice::Device {
                    engine,
                    summary,
                    skipped,
                }),
                Err(reason) => {
                    skipped.push(Skipped {
                        backend: "gpu",
                        reason: reason.clone(),
                    });
                    Ok(Choice::Cpu {
                        reason: Some(reason),
                        skipped,
                    })
                }
            }
        }
    }
}

/// `auto` ended on the CPU engine: the reason is the last backend's.
fn on_the_cpu(skipped: Vec<Skipped>) -> Choice {
    Choice::Cpu {
        reason: skipped.last().map(|s| s.reason.clone()),
        skipped,
    }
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

/// The checks of S19-R069 in order. Refusals come before any device buffer exists.
fn attempt(req: &DeviceRequest<'_>, probe: Probe) -> Result<(Arc<dyn Engine>, String), Refusal> {
    refuse_no_cache(req)?;
    if req.kv != KvFormat::F32 {
        return Err(Refusal::Option(format!(
            "a KV format other than f32 ({:?})",
            req.kv
        )));
    }
    if req.rope_scaling {
        return Err(Refusal::RopeScaling);
    }
    if req.vram_governor == Some(true) {
        // ADR 0056: the governor resizes the HIP per-expert placement in place; refused here rather than ignored
        return Err(Refusal::Option(
            "device.vram_governor applies to the HIP engine only (device.kind = \"hip\"): the wgpu engine has no \
             in-place expert resize (ADR 0056, S19-R149)"
                .into(),
        ));
    }
    if req.expert_profile.is_some() {
        // ADR 0021: the per-expert placement is the HIP engine's; refused here rather than ignored
        return Err(Refusal::Option(
            "device.expert_profile applies to the HIP engine only (device.kind = \"hip\"): the wgpu engine places its \
             experts with its own planner (S08-R011)"
                .into(),
        ));
    }
    let arch = architecture(req.path)?;
    // S07-R005: the KV residency window is the dense attention-only engines' cache; the recurrent engines keep their
    // own KV state and have no window path.
    if req.kv_resident.is_some() && !has_kv_window(arch) {
        return Err(Refusal::Option(format!(
            "a KV residency window on {} (no windowed KV path on the recurrent engines, S07-R005)",
            arch.name()
        )));
    }
    // S19-R116: MTP drafting needs a draft head, which only qwen4exp has (S17-R006); the head runs on the CPU against
    // the device engine's own weights. Refused after the architecture is read and before the KV check, as before.
    if req.mtp_path.is_some() && arch != Arch::Qwen4Exp {
        return Err(Refusal::Option(
            "MTP drafting on the device needs a qwen4exp model (the only architecture with a draft head, S19-R116)"
                .into(),
        ));
    }
    // S19-R116: every device architecture that serves generation verifies lookup drafts. The attention-only engines roll
    // a rejected window back by truncating their KV; the recurrent ones (qwen4exp, qwen35moe) restore a state snapshot
    // taken at the window's start, because their state has nothing to truncate.
    if !matches!(
        arch,
        Arch::Qwen3Moe
            | Arch::Qwen3
            | Arch::Qwen2Moe
            | Arch::Mixtral
            | Arch::Qwen4Exp
            | Arch::Qwen35Moe
            | Arch::Qwen35
    ) {
        return Err(Refusal::Architecture(format!(
            "{} has no device path yet",
            arch.name()
        )));
    }
    #[cfg(not(feature = "gpu"))]
    {
        let _ = probe;
        Err(Refusal::NotBuilt)
    }
    #[cfg(feature = "gpu")]
    {
        if probe == Probe::Absent {
            return Err(Refusal::NoAdapter);
        }
        let split = match req.kind {
            DeviceKind::Auto => strata_gpu::Split::Auto,
            _ => strata_gpu::Split::Refuse,
        };
        let profile_every = profile_save_interval(
            req.expert_profile_save_every,
            req.expert_profile_save.is_some(),
        )?;
        let open = if req.lazy {
            crate::gpu::GpuBackedEngine::open_lazy
        } else {
            crate::gpu::GpuBackedEngine::open
        };
        let engine = open(
            req.path,
            req.name,
            req.context,
            crate::gpu::GpuOptions {
                split,
                reserve_bytes: req.vram_reserve_mib.saturating_mul(1 << 20),
                cap_bytes: req.vram_budget_mib.map(|m| m.saturating_mul(1 << 20)),
                gumbel: req.gumbel,
                spec_draft: req.lookup_draft,
                expert_cache_bytes: req.expert_cache_mib.map(|m| m.saturating_mul(1 << 20)),
                mtp_path: req.mtp_path.map(Path::to_path_buf),
                kv_resident: req.kv_resident,
                mtp_draft_vocab: req.mtp_draft_vocab.map(Path::to_path_buf),
                spec_adaptive: req.spec_adaptive,
                mtp_tuning: req.mtp_tuning,
                expert_adapt_every: req.expert_adapt_every,
                expert_adapt_max_swaps: req
                    .expert_adapt_max_swaps
                    .map_or(crate::gpu::DEFAULT_EXPERT_ADAPT_MAX_SWAPS, |n| n as usize),
                expert_profile_save: req.expert_profile_save.map(Path::to_path_buf),
                expert_profile_save_every: profile_every,
            },
            req.before_load,
        )?;
        let summary = engine.describe();
        Ok((Arc::new(engine), summary))
    }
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
    refuse_no_cache(req)?;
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
    let engine_scope = if qwen4 {
        "qwen4exp on Vulkan supports --kv f32, f16, int8, q4_0 or k8v4, ADR 0061"
    } else if qwen35vk
        || qwen3vk
        || qwen2vk
        || mixtralvk
        || gptossvk
        || deepseek2vk
        || deepseek4vk
        || gemma4vk
    {
        "qwen35moe/dense qwen35, qwen3moe/dense qwen3, qwen2moe, mixtral, gpt-oss, deepseek2/deepseek32, deepseek4/deepseek41 and gemma4 on Vulkan currently support an f32 KV cache only, queue items 3/4/5/6/7/9/10/11/12/17/18"
    } else {
        "it runs the whole dense model with an f32, f16, int8, q4_0 or k8v4 KV cache; no --mtp path (the head comes from the main file), ADR 0047"
    };
    let refuse = |key: &str, why: &str| {
        Refusal::Option(format!(
            "{key} on the Vulkan engine ({why}; {engine_scope})"
        ))
    };
    if (qwen35vk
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
        || bailingvk)
        && req.kv != KvFormat::F32
    {
        return Err(refuse(
            "--kv",
            "qwen35moe/dense qwen35, qwen3moe/dense qwen3, qwen2moe, mixtral, gpt-oss, deepseek2/deepseek32, deepseek4/deepseek41, gemma4, nemotron_h_moe, lfm2moe, granitehybrid and bailingmoe3 currently have an f32 KV cache only on Vulkan",
        ));
    }
    if req.kv_resident.is_some() {
        return Err(refuse(
            "device.kv_resident",
            "the engine has no KV residency window",
        ));
    }
    if req.mtp_path.is_some() && !qwen4 {
        return Err(refuse("--mtp", "the MTP head comes from the main file"));
    }
    if req.vram_governor == Some(true) && !qwen4 {
        return Err(refuse(
            "device.vram_governor",
            "the governor resizes only the qwen4exp expert cache on Vulkan (ADR 0056, S19-R149)",
        ));
    }
    // S08-R013 / ADR 0021 / ADR 0056 for qwen4exp on Vulkan, matching the HIP rules: the adaptive pass and the
    // profile need the expert budget (which the governor, on by default with a per-expert placement, stands in for).
    let placed = qwen4 && (req.expert_profile.is_some() || req.expert_adapt_every.is_some());
    let governor = if qwen4 {
        req.vram_governor.unwrap_or(placed)
    } else {
        false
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
        if req.expert_cache_mib.is_some() {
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
    if req.vram_budget_mib.is_some() && !qwen4 {
        return Err(refuse(
            "device.vram_budget_mib",
            "only the qwen4exp expert cache honours a device-memory cap on Vulkan",
        ));
    }
    if !matches!(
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
    ) {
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
            },
            req.before_load,
        )?;
        let summary = engine.describe();
        Ok((Arc::new(engine), summary))
    }
}

/// The HIP choice: its own checks, because the wgpu options (split, expert cache, speculation) do not apply.
#[cfg(not(feature = "hip"))]
fn hip_attempt(
    _req: &DeviceRequest<'_>,
    _probe: Probe,
    _hook_ran: &std::cell::Cell<bool>,
) -> Result<(Arc<dyn Engine>, String), Refusal> {
    Err(Refusal::NotBuiltHip)
}

/// The HIP choice: its own checks, because the wgpu options (split, expert cache, speculation) do not apply.
#[cfg(feature = "hip")]
fn hip_attempt(
    req: &DeviceRequest<'_>,
    probe: Probe,
    hook_ran: &std::cell::Cell<bool>,
) -> Result<(Arc<dyn Engine>, String), Refusal> {
    refuse_no_cache(req)?;
    // S08-R013 / ADR 0021 stage 4: the adaptive pass swaps the experts of the expert budget, so it needs the budget. Its
    // own refusal, named by key, before any device buffer exists (the engine checks it again at open).
    // ADR 0056: the governor sizes the expert budget from the reserve, so it stands in for `device.expert_cache_mib`
    // on by default wherever there is a per-expert placement to resize (S19-R149)
    let placed = req.expert_profile.is_some() || req.expert_adapt_every.is_some();
    let governor = req.vram_governor.unwrap_or(placed);
    let budgeted = req.expert_cache_mib.is_some() || governor;
    if governor && !placed {
        return Err(Refusal::Option(
            "device.vram_governor needs device.expert_profile or device.expert_adapt_every: the governor resizes the \
             per-expert placement in place, and without either the experts stay one tensor each (ADR 0056, S19-R149)"
                .into(),
        ));
    }
    if req.expert_adapt_every.is_some() && !budgeted {
        return Err(Refusal::Option(
            "device.expert_adapt_every needs device.expert_cache_mib (or device.vram_governor): the adaptive pass swaps the experts of an expert \
             budget, and without one every expert of the device layers is already on the card (S08-R013)"
                .into(),
        ));
    }
    let wants_profile =
        req.expert_profile_save.is_some() || req.expert_profile_save_every.is_some();
    if wants_profile && !budgeted {
        // without a budget every expert of the device layers is on the card: the profile would rank a placement that
        // does not exist, and the counters would cost a launch per routed layer for nothing (S08-R013)
        return Err(Refusal::Option(
            "device.expert_profile_save and device.expert_profile_save_every need device.expert_cache_mib (or \
             device.vram_governor): the profile \
             ranks the experts of an expert cache, and without a budget every expert of the device layers is already on \
             the card (S08-R013)"
                .into(),
        ));
    }
    let profile_every = profile_save_interval(
        req.expert_profile_save_every,
        req.expert_profile_save.is_some(),
    )?;
    // S08-R016: the segment size is the per-expert placement's, so it needs the profile, and the minimum is enforced here
    // as well as in the engine (`Hip::set_expert_segment_mib`) and the config table
    if let Some(mib) = req.expert_segment_mib {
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
    // ADR 0021 stage 2: the per-expert placement needs the expert budget, and the profile is read here, so a missing or
    // malformed file is refused before any device buffer exists (the dimensions are checked at load, against the model)
    if req.expert_profile.is_some() && !budgeted {
        return Err(Refusal::Option(
            "device.expert_profile needs device.expert_cache_mib (or device.vram_governor): the per-expert placement fills the expert budget, and \
             without one every expert of the device layers is already on the card (ADR 0021)"
                .into(),
        ));
    }
    let profile = match req.expert_profile {
        None => None,
        Some(path) => {
            let bytes = std::fs::read(path).map_err(|e| {
                Refusal::Failed(format!("device.expert_profile {}: {e}", path.display()))
            })?;
            let profile = strata_engine::expert_plan::Profile::from_bytes(&bytes).map_err(|e| {
                Refusal::Option(format!("device.expert_profile {}: {e}", path.display()))
            })?;
            Some(Arc::new(profile))
        }
    };
    let tier = crate::hip::HipTier {
        profile_save: req.expert_profile_save.map(Path::to_path_buf),
        profile_save_every: profile_every,
        profile,
        segment_mib: req.expert_segment_mib,
        adapt_every: req.expert_adapt_every,
        // without `device.expert_adapt_every` the swaps are never read: ignored, as the wgpu engine ignores it
        adapt_max_swaps: req.expert_adapt_max_swaps.map(|n| n as usize),
        // ADR 0029: the fast native kernels unless the exact ones are asked for
        fast: !strata_gguf::switch::given("STRATA_HIP_EXACT"),
        // `open` marks the cold-start ranking it makes for the adaptive tier
        cold_start: false,
        vram_governor: governor,
    };
    // Option and profile validation keeps its established priority over a missing backend.
    if !strata_hip::Hip::is_built() {
        return Err(Refusal::NotBuiltHip);
    }
    // `Absent` stands for a machine with no device, as it does for the wgpu engine (S19-R117)
    if probe == Probe::Absent {
        return Err(Refusal::NoHipDevice);
    }
    // a family with no HIP engine is refused from the header, before the configured program runs; a header that cannot be
    // read is reported by the load below
    if let Ok(arch) = architecture(req.path) {
        crate::hip::check_arch(arch).map_err(Refusal::Architecture)?;
    }
    // S13-R006: the configured program runs before the device is probed (as on the wgpu path)
    if !req.before_load.is_empty() && !req.lazy {
        crate::hook::before_load(req.before_load).map_err(Refusal::Failed)?;
        hook_ran.set(true);
    }
    let open = if req.lazy {
        crate::hip::HipEngine::open_tiered_lazy
    } else {
        crate::hip::HipEngine::open_tiered
    };
    let engine = open(
        req.path,
        req.name,
        req.context,
        req.vram_reserve_mib.saturating_mul(1 << 20),
        req.vram_budget_mib.map(|m| m.saturating_mul(1 << 20)),
        req.expert_cache_mib.map(|m| m.saturating_mul(1 << 20)),
        req.kv_resident,
        req.kv,
        req.rope_scaling.then_some(req.rope_args),
        tier,
    )
    .map(|e| {
        e.with_before_load(req.before_load.to_vec())
            .with_options(crate::hip::HipOptions {
                gumbel: req.gumbel,
                spec_draft: req.lookup_draft,
                spec_adaptive: req.spec_adaptive,
                mtp_tuning: req.mtp_tuning,
                mtp_path: req.mtp_path.map(Path::to_path_buf),
                mtp_draft_vocab: req.mtp_draft_vocab.map(Path::to_path_buf),
                no_device_topk: !strata_gguf::switch::default_on("STRATA_DEVICE_TOPK"),
            })
    })
    .map_err(|e| {
        use crate::hip::HipLoadError;
        match e {
            HipLoadError::NotBuilt => Refusal::NotBuiltHip,
            HipLoadError::NoDevice => Refusal::NoHipDevice,
            HipLoadError::Architecture(m) => Refusal::Architecture(m),
            HipLoadError::Unsupported(m) => Refusal::Unsupported(m),
            HipLoadError::Failed(m) => Refusal::Failed(m),
        }
    })?;
    let summary = engine.describe();
    Ok((Arc::new(engine), summary))
}

/// The architectures whose engines keep only a window of the KV cache on the device (`device.kv_resident`, S07-R005): the
/// attention-only ones with a cache of plain key and value rows.
#[cfg_attr(not(any(feature = "gpu", feature = "hip")), allow(dead_code))]
pub(crate) fn has_kv_window(arch: Arch) -> bool {
    matches!(
        arch,
        Arch::Qwen3Moe | Arch::Qwen3 | Arch::Qwen2Moe | Arch::Mixtral
    )
}

/// The architecture of the file, or the refusal that says why there is none (S19-R070). Reads only the header.
fn architecture(path: &Path) -> Result<Arch, Refusal> {
    let set =
        GgufSet::open(path).map_err(|e| Refusal::Failed(format!("{}: {e}", path.display())))?;
    Arch::from_gguf(&set).map_err(|e| Refusal::Architecture(e.to_string()))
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
