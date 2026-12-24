//! `--device hip|vulkan` for an architecture whose device path is a matvec offload under the CPU engine (spec S27-R009, ADR 0058
//! "Interim stage I1"): today `nemochonk` only. The server runs the CPU engine's request path; the device holds the dense matrices.

use std::sync::Arc;

use strata_engine::offload::MatvecOffload;
use strata_gguf::GgufSet;

use crate::device::{DeviceKind, DeviceRequest, Refusal};

/// Puts a loaded model's matrices on the device: the offload to register and the one-line report.
pub type OffloadFactory =
    Arc<dyn Fn(&'static GgufSet) -> Result<(Arc<dyn MatvecOffload>, String), String> + Send + Sync>;

/// The offload a request asks for.
pub struct Offload {
    /// `hip` or `vulkan`.
    pub device: &'static str,
    /// Run at every load of the model.
    pub factory: OffloadFactory,
}

/// Would `--device kind` serve the file at `path` as the CPU engine with a matvec offload? An unreadable file is left to the
/// normal path, which reports it.
#[must_use]
pub fn offloads(kind: DeviceKind, path: &std::path::Path) -> bool {
    matches!(kind, DeviceKind::Hip | DeviceKind::Vulkan)
        && GgufSet::open(path).is_ok_and(|s| {
            s.get_str("general.architecture") == Some(strata_engine::nemochonk::ARCH)
        })
}

/// `Some` when `req` asks for a device that serves its architecture through the matvec offload; `None` for every other request,
/// which [`crate::device::choose`] handles as before.
///
/// # Errors
/// An option the offload path does not have, or a build without that device.
pub fn for_request(req: &DeviceRequest<'_>) -> Result<Option<Offload>, Refusal> {
    if !offloads(req.kind, req.path) {
        return Ok(None);
    }
    for (set, key) in [
        (req.expert_profile.is_some(), "device.expert_profile"),
        (req.vram_governor == Some(true), "device.vram_governor"),
        (req.kv_resident.is_some(), "device.kv_resident"),
        (
            req.expert_adapt_every.is_some(),
            "device.expert_adapt_every",
        ),
        (req.mtp_path.is_some(), "--mtp"),
    ] {
        if set {
            return Err(Refusal::Option(format!(
                "{key} for nemochonk on a device (the experts, the KV cache and the recurrent state stay on the CPU, ADR 0058 I1)"
            )));
        }
    }
    let cap = req.vram_budget_mib.map(|m| m.saturating_mul(1 << 20));
    let experts = req
        .expert_cache_mib
        .map_or(0, |m| m.saturating_mul(1 << 20));
    let offload = match req.kind {
        DeviceKind::Hip => hip(req.vram_reserve_mib.saturating_mul(1 << 20), cap, experts)?,
        _ => vulkan(cap, experts)?,
    };
    Ok(Some(offload))
}

#[cfg(feature = "hip")]
fn hip(reserve: u64, cap: Option<u64>, experts: u64) -> Result<Offload, Refusal> {
    let factory: OffloadFactory = Arc::new(move |set| {
        let hip = strata_hip::Hip::open().map_err(|e| format!("HIP: {e}"))?;
        let info = hip.info();
        let free = info.free_bytes as u64;
        let budget = free.saturating_sub(reserve).min(cap.unwrap_or(u64::MAX));
        let off = strata_hip::offload::HipOffload::load_tensors(hip, set, &tensors(set), budget)
            .map_err(|e| format!("HIP: {e}"))?;
        // never more than what is free beside the reserve once the matrices are up, nor past the budget cap
        let room = strata_hip::Hip::open()
            .map_err(|e| format!("HIP: {e}"))?
            .info()
            .free_bytes as u64;
        let store = experts
            .min(room.saturating_sub(reserve))
            .min(cap.unwrap_or(u64::MAX).saturating_sub(off.bytes()));
        let off = off
            .with_expert_store(store)
            .map_err(|e| format!("HIP: {e}"))?;
        let mut summary = summary("HIP", off.matrices(), off.bytes());
        if store > 0 {
            use std::fmt::Write as _;
            let _ = write!(
                summary,
                "; up to {} MiB of routed experts on the card",
                store >> 20
            );
        }
        Ok((Arc::new(off) as Arc<dyn MatvecOffload>, summary))
    });
    Ok(Offload {
        device: "hip",
        factory,
    })
}

#[cfg(not(feature = "hip"))]
fn hip(_reserve: u64, _cap: Option<u64>, _experts: u64) -> Result<Offload, Refusal> {
    Err(Refusal::NotBuiltHip)
}

#[cfg(feature = "vulkan")]
fn vulkan(cap: Option<u64>, experts: u64) -> Result<Offload, Refusal> {
    let factory: OffloadFactory = Arc::new(move |set| {
        let off = strata_vulkan::VkOffload::load(set, &tensors(set), cap.unwrap_or(u64::MAX))
            .map_err(|e| format!("Vulkan: {e}"))?;
        // there is no free-memory query here: only the budget cap bounds the store
        let store = experts.min(cap.unwrap_or(u64::MAX).saturating_sub(off.bytes()));
        let off = off
            .with_expert_store(store)
            .map_err(|e| format!("Vulkan: {e}"))?;
        let mut summary = summary(
            &format!("Vulkan ({})", off.device_name()),
            off.matrices(),
            off.bytes(),
        );
        if store > 0 {
            use std::fmt::Write as _;
            let _ = write!(
                summary,
                "; up to {} MiB of routed experts on the card",
                store >> 20
            );
        }
        Ok((Arc::new(off) as Arc<dyn MatvecOffload>, summary))
    });
    Ok(Offload {
        device: "vulkan",
        factory,
    })
}

#[cfg(not(feature = "vulkan"))]
fn vulkan(_cap: Option<u64>, _experts: u64) -> Result<Offload, Refusal> {
    Err(Refusal::NotBuiltVulkan)
}

#[cfg(any(feature = "hip", feature = "vulkan"))]
fn tensors(set: &GgufSet) -> Vec<(String, usize, usize)> {
    strata_engine::nemochonk::dense_tensors(set)
        .into_iter()
        .map(|d| (d.name, d.rows, d.cols))
        .collect()
}

#[cfg(any(feature = "hip", feature = "vulkan"))]
fn summary(device: &str, matrices: usize, bytes: u64) -> String {
    format!(
        "nemochonk on {device}: matvec offload of {matrices} dense matrices ({} MiB); experts, KV, recurrent state and attention \
         stay on the CPU (ADR 0058 I1)",
        bytes >> 20
    )
}
