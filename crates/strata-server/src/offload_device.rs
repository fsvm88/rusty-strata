//! `--device hip|vulkan` for an architecture whose device path is a matvec offload under the CPU engine (spec S27-R009, ADR 0058
//! "Interim stage I1"): today `nemochonk` only. The server runs the CPU engine's request path; the device holds the dense matrices.

use std::sync::Arc;

use strata_engine::nemochonk::expert_total;
use strata_engine::offload::MatvecOffload;
#[cfg(any(feature = "hip", feature = "vulkan"))]
use strata_gguf::GgmlType;
use strata_gguf::GgufSet;

use crate::device::{DeviceKind, DeviceRequest, Refusal, Skipped};
use crate::offload_profile::{PreparedProfile, ProfileFile, ProfileOptions, SaveProfile, prepare};
use crate::vram_governor::{Policy, StoreGuard};

/// Puts a loaded model's matrices on the device: the offload to register and the one-line report.
pub type OffloadFactory =
    Arc<dyn Fn(&'static GgufSet) -> Result<(Arc<dyn MatvecOffload>, String), String> + Send + Sync>;

/// The offload a request asks for.
pub struct Offload {
    /// `hip` or `vulkan`.
    pub device: &'static str,
    /// Run at every load of the model.
    pub factory: OffloadFactory,
    /// Keeps the card's reserve between requests (S27-R025); `None` without a store and with `device.vram_governor = false`.
    pub guard: Option<StoreGuard>,
}

/// Is the file at `path` of the architecture that the matvec offload serves? An unreadable file is left to the normal path,
/// which reports it.
fn takes(path: &std::path::Path) -> bool {
    GgufSet::open(path)
        .is_ok_and(|s| s.get_str("general.architecture") == Some(strata_engine::nemochonk::ARCH))
}

/// `Some` when `req` names a device that serves its architecture through the matvec offload; `None` for every other request:
/// [`for_auto`] has those of `auto`, [`crate::device::choose`] the rest.
///
/// # Errors
/// An option the offload path does not have, a bad profile, or a build without that device.
pub fn for_request(req: &DeviceRequest<'_>) -> Result<Option<Offload>, Refusal> {
    if !matches!(req.kind, DeviceKind::Hip | DeviceKind::Vulkan) {
        // Preserve the old no-probe path for CPU/GPU/auto unless a profile key needs a named refusal.
        if req.kind != DeviceKind::Auto && profile_requested(req) && takes(req.path) {
            return Err(Refusal::Option(
                "device.expert_profile, device.expert_profile_save and device.expert_profile_save_every need --device hip or --device vulkan for nemochonk"
                    .into(),
            ));
        }
        return Ok(None);
    }
    if !takes(req.path) {
        return Ok(None);
    }
    backend(req).map(Some)
}

/// Whether any of the three profile keys was supplied.
fn profile_requested(req: &DeviceRequest<'_>) -> bool {
    req.expert_profile.is_some()
        || req.expert_profile_save.is_some()
        || req.expert_profile_save_every.is_some()
}

/// The expert store that `device.expert_cache_mib` and `device.vram_governor` ask for (S27-R018).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StoreAsk {
    /// None.
    Off,
    /// As much as the free memory allows: the size is not set.
    Auto,
    /// At most this many bytes, more than 0.
    AtMost(u64),
}

/// The bytes asked for; 0 is none.
impl From<u64> for StoreAsk {
    fn from(bytes: u64) -> Self {
        if bytes == 0 {
            Self::Off
        } else {
            Self::AtMost(bytes)
        }
    }
}

impl StoreAsk {
    fn of(req: &DeviceRequest<'_>) -> Self {
        match req.expert_cache_mib {
            Some(mib) => mib.saturating_mul(1 << 20).into(),
            // nothing would give the memory back
            None if req.vram_governor == Some(false) => Self::Off,
            None => Self::Auto,
        }
    }

    /// The most bytes it may take.
    fn bytes(self) -> u64 {
        match self {
            Self::Off => 0,
            Self::Auto => u64::MAX,
            Self::AtMost(bytes) => bytes,
        }
    }
}

/// Reads and validates the profile options before a backend is constructed.
fn profile_options(req: &DeviceRequest<'_>, ask: StoreAsk) -> Result<ProfileOptions, Refusal> {
    if !profile_requested(req) {
        return Ok(ProfileOptions::default());
    }
    if req.expert_profile_save_every.is_some() && req.expert_profile_save.is_none() {
        return Err(Refusal::Option(
            "device.expert_profile_save_every needs device.expert_profile_save: the periodic save writes the profile file that key names"
                .into(),
        ));
    }
    let every = match req.expert_profile_save_every {
        None => None,
        Some(minutes) => Some(
            std::time::Duration::try_from_secs_f64(minutes * 60.0).map_err(|_| {
                Refusal::Option(format!(
                    "device.expert_profile_save_every must be a finite, non-negative number of minutes, got {minutes}"
                ))
            })?,
        ),
    };
    if ask == StoreAsk::Off {
        let key = if req.expert_profile.is_some() {
            "device.expert_profile"
        } else {
            "device.expert_profile_save"
        };
        let why = if req.expert_cache_mib.is_some() {
            "device.expert_cache_mib = 0 turns it off"
        } else {
            "with device.vram_governor = false there is one only for a device.expert_cache_mib"
        };
        return Err(Refusal::Option(format!(
            "{key} for nemochonk needs the expert store, whose experts the profile ranks: {why}"
        )));
    }
    let load = req
        .expert_profile
        .map(|path| {
            let bytes = std::fs::read(path).map_err(|e| {
                Refusal::Failed(format!("device.expert_profile {}: {e}", path.display()))
            })?;
            strata_engine::expert_plan::Profile::from_bytes(&bytes).map_err(|e| {
                Refusal::Option(format!("device.expert_profile {}: {e}", path.display()))
            })?;
            Ok(ProfileFile {
                path: path.to_owned(),
            })
        })
        .transpose()?;
    let save = req.expert_profile_save.map(|path| SaveProfile {
        path: path.to_owned(),
        every,
    });
    Ok(ProfileOptions { load, save })
}

/// Prepares a profile with the stack kinds of the selected backend, when that backend is in the build.
fn prepare_request<'a>(
    set: &'a GgufSet,
    kind: DeviceKind,
    options: &ProfileOptions,
) -> Result<PreparedProfile<'a>, String> {
    match kind {
        DeviceKind::Hip => prepare_hip(set, options),
        DeviceKind::Vulkan => prepare_vulkan(set, options),
        _ => prepare(set, options),
    }
}

#[cfg(feature = "hip")]
fn prepare_hip<'a>(
    set: &'a GgufSet,
    options: &ProfileOptions,
) -> Result<PreparedProfile<'a>, String> {
    crate::offload_profile::prepare_for_backend(set, options, &strata_hip::offload::EXPERT_KINDS)
}

#[cfg(not(feature = "hip"))]
fn prepare_hip<'a>(
    set: &'a GgufSet,
    options: &ProfileOptions,
) -> Result<PreparedProfile<'a>, String> {
    prepare(set, options)
}

#[cfg(feature = "vulkan")]
fn prepare_vulkan<'a>(
    set: &'a GgufSet,
    options: &ProfileOptions,
) -> Result<PreparedProfile<'a>, String> {
    crate::offload_profile::prepare_for_backend(set, options, &strata_vulkan::EXPERT_KINDS)
}

#[cfg(not(feature = "vulkan"))]
fn prepare_vulkan<'a>(
    set: &'a GgufSet,
    options: &ProfileOptions,
) -> Result<PreparedProfile<'a>, String> {
    prepare(set, options)
}

/// Checks the profile against the file before any device is opened or allocated. A store that nobody asked for and that does not
/// take the file's experts is no error: what is left of the options is then without the warm start.
fn validate_profile(
    req: &DeviceRequest<'_>,
    options: ProfileOptions,
    ask: StoreAsk,
) -> Result<ProfileOptions, Refusal> {
    if !options.active() {
        return Ok(options);
    }
    let set = GgufSet::open(req.path).map_err(|e| {
        Refusal::Failed(format!("device.expert_profile {}: {e}", req.path.display()))
    })?;
    set.check_complete().map_err(|e| {
        Refusal::Failed(format!("device.expert_profile {}: {e}", req.path.display()))
    })?;
    let Err(e) = prepare_request(&set, req.kind, &options) else {
        return Ok(options);
    };
    // `prepare` checks the same but for the kinds that the backend takes
    if ask == StoreAsk::Auto && prepare(&set, &options).is_ok() {
        no_warm_start(req.kind.name(), &e);
        return Ok(ProfileOptions {
            load: None,
            ..options
        });
    }
    Err(Refusal::Option(e))
}

/// The option was set, so it is worth a warning; `why` names it.
fn no_warm_start(device: &str, why: &str) {
    tracing::warn!(target: "strata::device", "{device}: {why}; the model loads without the warm start");
}

#[cfg(any(feature = "hip", feature = "vulkan"))]
const NO_STORE: &str = "no expert store could be allocated for the warm start";

/// The warm start of a load failed for `why`: an error when the size of the store was asked for.
#[cfg(any(feature = "hip", feature = "vulkan"))]
fn cold_start(device: &str, ask: StoreAsk, why: impl std::fmt::Display) -> Result<(), String> {
    let why = format!("device.expert_profile: {why}");
    if ask != StoreAsk::Auto {
        return Err(why);
    }
    no_warm_start(device, &why);
    Ok(())
}

/// The stored bytes of all experts of the file: a dropped store waits for no more room than that.
fn expert_bytes(path: &std::path::Path) -> u64 {
    GgufSet::open(path).map_or(u64::MAX, |set| expert_total(&set).1)
}

/// The offload on the device that `req` names.
fn backend(req: &DeviceRequest<'_>) -> Result<Offload, Refusal> {
    for (set, key) in [
        (req.kv_resident.is_some(), "device.kv_resident"),
        (
            req.expert_adapt_every.is_some(),
            "device.expert_adapt_every",
        ),
        (req.mtp_path.is_some(), "--mtp"),
    ] {
        if set {
            return Err(Refusal::Option(format!(
                "{key} for nemochonk on a device (only the dense matrices and an expert store go on it, ADR 0058 I1)"
            )));
        }
    }
    let cap = req.vram_budget_mib.map(|m| m.saturating_mul(1 << 20));
    let ask = StoreAsk::of(req);
    let reserve = req.vram_reserve_mib.saturating_mul(1 << 20);
    if req.vram_governor == Some(true) && ask == StoreAsk::Off {
        return Err(Refusal::Option(
            "device.vram_governor = true for nemochonk with device.expert_cache_mib = 0 (it gives the expert store's memory back, \
             S27-R025)"
                .into(),
        ));
    }
    let profile = validate_profile(req, profile_options(req, ask)?, ask)?;
    let guard = (ask != StoreAsk::Off && req.vram_governor != Some(false)).then(|| {
        let most = ask.bytes().min(expert_bytes(req.path));
        StoreGuard::new(Policy::default(), reserve, most)
    });
    match req.kind {
        DeviceKind::Hip => hip(reserve, cap, ask, guard, profile),
        _ => vulkan(reserve, cap, ask, guard, profile),
    }
}

/// The backends of `auto` in the order they are tried (the user's decision, S27-R011).
const AUTO: [DeviceKind; 2] = [DeviceKind::Hip, DeviceKind::Vulkan];

/// What `--device auto` tries at each load of a model that a matvec offload can serve (S27-R011).
pub struct AutoOffload {
    /// The backends to try, in order; the first that loads serves.
    pub backends: Vec<Offload>,
    /// The backends that are ruled out before any load, with their reasons, in the same order.
    pub skipped: Vec<Skipped>,
}

/// The place of a backend in the order of `auto`.
fn place(backend: &str) -> Option<usize> {
    AUTO.iter().position(|k| k.name() == backend)
}

impl AutoOffload {
    /// Both lists as one, in the order of `auto`.
    pub(crate) fn into_order(self) -> Vec<Result<Offload, Skipped>> {
        let ruled_out = self.skipped.into_iter().map(Err);
        let mut all: Vec<_> = self.backends.into_iter().map(Ok).chain(ruled_out).collect();
        all.sort_by_key(|b| place(b.as_ref().map_or_else(|s| s.backend, |o| o.device)));
        all
    }

    /// Leaves no backend to try, for one more `reason`.
    pub(crate) fn rule_out(&mut self, reason: &Refusal) {
        self.skipped
            .extend(self.backends.drain(..).map(|b| Skipped {
                backend: b.device,
                reason: reason.clone(),
            }));
        self.skipped.sort_by_key(|s| place(s.backend));
    }
}

/// `Some` when `req` asks for `auto` and its file is of an architecture served by the matvec offload (S27-R011). What rules a
/// backend out is in `skipped`: `auto` refuses nothing.
#[must_use]
pub fn for_auto(req: &DeviceRequest<'_>) -> Option<AutoOffload> {
    if req.kind != DeviceKind::Auto || !takes(req.path) {
        return None;
    }
    let mut auto = AutoOffload {
        backends: Vec::new(),
        skipped: Vec::new(),
    };
    for kind in AUTO {
        match backend(&DeviceRequest { kind, ..*req }) {
            #[cfg(feature = "hip")]
            Ok(offload) if kind == DeviceKind::Hip => {
                let reserve = req.vram_reserve_mib.saturating_mul(1 << 20);
                auto.backends.push(hip_if_room(offload, reserve));
            }
            Ok(offload) => auto.backends.push(offload),
            Err(reason) => auto.skipped.push(Skipped {
                backend: kind.name(),
                reason,
            }),
        }
    }
    Some(auto)
}

/// What the store is allocated by: the memory it leaves free, and the free memory that bounds it already at the load. With a
/// guard that is none: the load may come at a time of pressure, and the store outlives it.
#[cfg(any(feature = "hip", feature = "vulkan"))]
fn store_room(guard: Option<&StoreGuard>, reserve: u64, free: Option<u64>) -> (u64, Option<u64>) {
    guard.map_or((reserve, free), |g| (g.store_reserve(), None))
}

/// `ask`, but no store when its size is to come from the free memory and nothing says what the other programs hold (`seen`: the
/// free memory by a figure that counts them).
#[cfg(any(feature = "hip", feature = "vulkan"))]
fn store_by_figure(ask: StoreAsk, seen: Option<u64>) -> StoreAsk {
    if ask == StoreAsk::Auto && seen.is_none() {
        StoreAsk::Off
    } else {
        ask
    }
}

/// The store that `ask` comes to for this file on this card, and one line when it is none for a reason of theirs.
#[cfg(any(feature = "hip", feature = "vulkan"))]
fn store_here(
    device: &str,
    ask: StoreAsk,
    seen: Option<u64>,
    set: &GgufSet,
    takes: &[GgmlType],
) -> StoreAsk {
    let here = store_by_figure(ask, seen);
    if here != ask {
        tracing::info!(target: "strata::device",
            "{device}: no expert store on the card: the driver does not say what other programs hold of it, so only \
             device.expert_cache_mib can give the size");
    }
    if store_for_kinds(device, here, set, takes) == 0 {
        return StoreAsk::Off;
    }
    here
}

/// The bound of the expert store at the load: what `ask` says at most, what is `free` now (`None`: no bound) beside the reserve,
/// and what the budget `cap` leaves after the matrices. The store looks at the free memory again when it allocates.
#[cfg(any(feature = "hip", feature = "vulkan"))]
fn store_bound(
    device: &str,
    ask: StoreAsk,
    free: Option<u64>,
    reserve: u64,
    cap: Option<u64>,
    matrices: u64,
) -> u64 {
    let room = free.map_or(u64::MAX, |f| f.saturating_sub(reserve));
    let left = cap.map_or(u64::MAX, |c| c.saturating_sub(matrices));
    let store = ask.bytes().min(room).min(left);
    if store == 0 && ask != StoreAsk::Off {
        // without a figure the free memory was no bound
        let free = free.map_or(String::new(), |f| {
            format!(
                "{} MiB free with the matrices on the card, reserve {} MiB, ",
                f >> 20,
                reserve >> 20
            )
        });
        let cap = cap.map_or("unset".into(), |c| format!("{} MiB", c >> 20));
        let why = format!(
            "{free}budget {cap} (matrices {} MiB); the CPU computes the routed experts",
            matrices >> 20
        );
        match ask {
            StoreAsk::AtMost(bytes) => tracing::warn!(target: "strata::device",
                "{device}: no room for device.expert_cache_mib = {}: {why}", bytes >> 20),
            _ => tracing::info!(target: "strata::device",
                "{device}: no room for an expert store: {why}"),
        }
    }
    store
}

/// One warning when the matrices ended with less than the reserve free: another program took memory during the load, or the load
/// took more than it counted. What is loaded stays.
#[cfg(any(feature = "hip", feature = "vulkan"))]
fn warn_below_reserve(device: &str, free: Option<u64>, reserve: u64) {
    if let Some(free) = free.filter(|&f| f < reserve) {
        tracing::warn!(target: "strata::device",
            "{device}: {} MiB free with the matrices on the card, less than device.vram_reserve_mib (reserve {} MiB)",
            free >> 20, reserve >> 20);
    }
}

/// The most bytes `ask` allows, when a store can take the file's expert stacks: they have one kind in all blocks (a
/// store's slots have one shape) and `takes` has it. Else 0, and one line in the log: a warning when a size was asked for.
#[cfg(any(feature = "hip", feature = "vulkan"))]
fn store_for_kinds(device: &str, ask: StoreAsk, set: &GgufSet, takes: &[GgmlType]) -> u64 {
    if ask == StoreAsk::Off {
        return 0;
    }
    let kinds = strata_engine::nemochonk::expert_kinds(set);
    if let [(up, down)] = kinds[..]
        && takes.contains(&up)
        && takes.contains(&down)
    {
        return ask.bytes();
    }
    let why = if kinds.is_empty() {
        "the file has no routed experts".into()
    } else {
        let found: Vec<String> = kinds
            .iter()
            .map(|(up, down)| format!("{} up and {} down", up.name(), down.name()))
            .collect();
        let takes: Vec<&str> = takes.iter().map(|t| t.name()).collect();
        format!(
            "the file's expert stacks are {}; the store takes {}, the same in every block; the CPU computes the routed experts",
            found.join(", then "),
            takes.join(", ")
        )
    };
    match ask {
        StoreAsk::AtMost(bytes) => tracing::warn!(target: "strata::device",
            "{device}: no expert store on the card for device.expert_cache_mib = {}: {why}", bytes >> 20),
        _ => {
            tracing::info!(target: "strata::device", "{device}: no expert store on the card: {why}")
        }
    }
    0
}

#[cfg(feature = "hip")]
fn hip(
    reserve: u64,
    cap: Option<u64>,
    ask: StoreAsk,
    guard: Option<StoreGuard>,
    profile: ProfileOptions,
) -> Result<Offload, Refusal> {
    if !strata_hip::Hip::is_built() {
        return Err(Refusal::NotBuiltHip);
    }
    hip_with(open_hip, reserve, cap, ask, guard, profile)
}

/// What the HIP runtime takes of the card at a process's first open and keeps to its end (198 MiB measured, S27-R011).
#[cfg(feature = "hip")]
const HIP_RUNTIME: u64 = 200 << 20;

/// `offload`, on HIP, for `auto`: not tried when by the kernel's counters no card has room for the matrices beside the reserve
/// and, before this process's first open, [`HIP_RUNTIME`]: the runtime would keep that also when nothing is loaded. Not
/// for a device asked for by its name: HIP can offer more memory than the counters show (an APU).
#[cfg(feature = "hip")]
fn hip_if_room(offload: Offload, reserve: u64) -> Offload {
    let load = offload.factory;
    let factory: OffloadFactory = Arc::new(move |set| {
        if let Some(free) = strata_hip::most_card_free() {
            let runtime = if strata_hip::runtime_opened() {
                0
            } else {
                HIP_RUNTIME
            };
            let budget = (free as u64)
                .saturating_sub(reserve)
                .saturating_sub(runtime);
            strata_hip::offload::HipOffload::check_fit(set, &tensors(set)?, budget).map_err(
                |e| match runtime {
                    0 => e.to_string(),
                    _ => format!("{e} beside the {} MiB of HIP's runtime", runtime >> 20),
                },
            )?;
        }
        load(set)
    });
    Offload { factory, ..offload }
}

/// The HIP device and the free memory of the card.
#[cfg(feature = "hip")]
fn open_hip() -> Result<(strata_hip::Hip, u64), strata_hip::HipError> {
    let hip = strata_hip::Hip::open()?;
    let free = hip.info().free_bytes as u64;
    Ok((hip, free))
}

/// [`hip`] on the device `open` gives.
#[cfg(feature = "hip")]
fn hip_with(
    open: fn() -> Result<(strata_hip::Hip, u64), strata_hip::HipError>,
    reserve: u64,
    cap: Option<u64>,
    ask: StoreAsk,
    guard: Option<StoreGuard>,
    profile: ProfileOptions,
) -> Result<Offload, Refusal> {
    let guarded = guard.clone();
    let factory: OffloadFactory = Arc::new(move |set| {
        // Profile parsing, dimensions and stack geometry are checked before the open/allocation.
        let prepared = prepare_request(set, DeviceKind::Hip, &profile)?;
        let warming = profile.load.is_some();
        let tensors = tensors(set)?;
        let cap_bytes = cap.unwrap_or(u64::MAX);
        // before the open, which takes memory of its own (`hip_if_room`)
        strata_hip::offload::HipOffload::check_fit(set, &tensors, cap_bytes)
            .map_err(|e| e.to_string())?;
        let (hip, free) = open().map_err(|e| e.to_string())?;
        let budget = free.saturating_sub(reserve).min(cap_bytes);
        let off = strata_hip::offload::HipOffload::load_tensors(hip, set, &tensors, budget)
            .map_err(|e| e.to_string())?;
        // the matrices are on the card: without the figure only the store is at stake
        let free = match off.hip().free_bytes_now() {
            Ok(free) => Some(free as u64),
            Err(e) => {
                tracing::warn!(target: "strata::device", "HIP: the free memory of the card is not known: {e}");
                None
            }
        };
        warn_below_reserve("HIP", free, reserve);
        let seen = free.filter(|_| off.hip().sees_other_programs());
        let here = store_here("HIP", ask, seen, set, &strata_hip::offload::EXPERT_KINDS);
        let (leave, free) = store_room(guarded.as_ref(), reserve, free);
        let store = store_bound("HIP", here, free, reserve, cap, off.bytes());
        let mut off = off
            .with_expert_store(store, leave)
            .map_err(|e| e.to_string())?
            .with_expert_limit(expert_total(set).0, here == StoreAsk::Auto);
        if warming && store == 0 {
            cold_start("HIP", ask, NO_STORE)?;
        } else if warming && let Err(e) = off.load_expert_profile(&prepared.uploads) {
            cold_start("HIP", ask, e)?;
        }
        let summary = summary("HIP", off.matrices(), off.bytes(), ask, store);
        let device = crate::offload_profile::wrap(
            Arc::new(off) as Arc<dyn MatvecOffload>,
            prepared.recorder,
        );
        Ok((device, summary))
    });
    Ok(Offload {
        device: "hip",
        factory,
        guard,
    })
}

#[cfg(not(feature = "hip"))]
fn hip(
    _reserve: u64,
    _cap: Option<u64>,
    _ask: StoreAsk,
    _guard: Option<StoreGuard>,
    _profile: ProfileOptions,
) -> Result<Offload, Refusal> {
    Err(Refusal::NotBuiltHip)
}

#[cfg(feature = "vulkan")]
fn vulkan(
    reserve: u64,
    cap: Option<u64>,
    ask: StoreAsk,
    guard: Option<StoreGuard>,
    profile: ProfileOptions,
) -> Result<Offload, Refusal> {
    vulkan_with(
        strata_vulkan::Vulkan::new,
        reserve,
        cap,
        ask,
        guard,
        profile,
    )
}

/// [`vulkan`] on the devices `open` gives: one to ask for the free memory, one for the matrices.
#[cfg(feature = "vulkan")]
fn vulkan_with(
    open: fn() -> Result<strata_vulkan::Vulkan, strata_vulkan::VkError>,
    reserve: u64,
    cap: Option<u64>,
    ask: StoreAsk,
    guard: Option<StoreGuard>,
    profile: ProfileOptions,
) -> Result<Offload, Refusal> {
    let guarded = guard.clone();
    let factory: OffloadFactory = Arc::new(move |set| {
        // Profile parsing, dimensions and stack geometry are checked before the open/allocation.
        let prepared = prepare_request(set, DeviceKind::Vulkan, &profile)?;
        let warming = profile.load.is_some();
        let tensors = tensors(set)?;
        let card = open().map_err(|e| e.to_string())?;
        let free = card.free_bytes_now();
        if free.is_none() {
            tracing::warn!(target: "strata::device",
                "Vulkan: the driver has no VK_EXT_memory_budget, so device.vram_reserve_mib = {} cannot be checked; only \
                 device.vram_budget_mib and device.expert_cache_mib bound what goes on the card",
                reserve >> 20);
        }
        let budget = free
            .map_or(u64::MAX, |f| f.saturating_sub(reserve))
            .min(cap.unwrap_or(u64::MAX));
        let mut off = open()
            .and_then(|vk| strata_vulkan::VkOffload::load_on(vk, set, &tensors, budget))
            .map_err(|e| e.to_string())?;
        let free = card.free_bytes_now();
        warn_below_reserve("Vulkan", free, reserve);
        let here = store_here("Vulkan", ask, free, set, &strata_vulkan::EXPERT_KINDS);
        let (leave, free) = store_room(guarded.as_ref(), reserve, free);
        let mut store = store_bound("Vulkan", here, free, reserve, cap, off.bytes());
        // the matrices are what the request asked for; the store only makes it faster (S27-R019)
        let added = off.add_expert_store(store, leave);
        if let Err(e) = &added {
            store = 0;
            let why = format!(
                "Vulkan: no expert store on the card ({e}); the CPU computes the routed experts"
            );
            if ask == StoreAsk::Auto && (e.out_of_memory() || !card.float64()) {
                tracing::info!(target: "strata::device", "{why}");
            } else {
                tracing::warn!(target: "strata::device", "{why}");
            }
        }
        off.limit_expert_store(expert_total(set).0, here == StoreAsk::Auto);
        if warming {
            let warm = match added {
                Err(e) => Err(e.to_string()),
                Ok(()) if store == 0 => Err(NO_STORE.into()),
                Ok(()) => off
                    .with_expert_profile(&prepared.uploads)
                    .map_err(|e| e.to_string()),
            };
            if let Err(e) = warm {
                cold_start("Vulkan", ask, e)?;
            }
        }
        let device = format!("Vulkan ({})", off.device_name());
        let summary = summary(&device, off.matrices(), off.bytes(), ask, store);
        let device = crate::offload_profile::wrap(
            Arc::new(off) as Arc<dyn MatvecOffload>,
            prepared.recorder,
        );
        Ok((device, summary))
    });
    Ok(Offload {
        device: "vulkan",
        factory,
        guard,
    })
}

#[cfg(not(feature = "vulkan"))]
fn vulkan(
    _reserve: u64,
    _cap: Option<u64>,
    _ask: StoreAsk,
    _guard: Option<StoreGuard>,
    _profile: ProfileOptions,
) -> Result<Offload, Refusal> {
    Err(Refusal::NotBuiltVulkan)
}

#[cfg(any(feature = "hip", feature = "vulkan"))]
fn tensors(set: &GgufSet) -> Result<Vec<(String, usize, usize)>, String> {
    use strata_engine::nemochonk::{dense_kinds, dense_tensors};
    let tensors: Vec<_> = dense_tensors(set)
        .into_iter()
        .map(|d| (d.name, d.rows, d.cols))
        .collect();
    if tensors.is_empty() {
        return Err(format!(
            "no matrix of this file can go on the device: the nemochonk offload takes Q8_0, the dense matrices here are {}",
            dense_kinds(set).join(", ")
        ));
    }
    Ok(tensors)
}

/// The load's line; `store` is the bound of the expert store, 0 without one, and `asked` what was asked for.
#[cfg(any(feature = "hip", feature = "vulkan"))]
fn summary(device: &str, matrices: usize, bytes: u64, asked: StoreAsk, store: u64) -> String {
    let (store, experts) = match asked {
        StoreAsk::Off => (String::new(), "experts"),
        _ if store == 0 => (" and no expert store".into(), "experts"),
        // the size itself is in the line of the allocation, at the first token
        StoreAsk::Auto => (
            " and routed experts on the card (automatic size)".into(),
            "the other experts",
        ),
        StoreAsk::AtMost(_) => (
            format!(
                " and up to {} MiB of routed experts on the card",
                store >> 20
            ),
            "the other experts",
        ),
    };
    format!(
        "nemochonk on {device}: matvec offload of {matrices} dense matrices ({} MiB){store}; {experts}, KV, recurrent state and \
         attention stay on the CPU (ADR 0058 I1)",
        bytes >> 20
    )
}

#[cfg(test)]
#[cfg(any(feature = "hip", feature = "vulkan"))]
mod tests {
    use super::*;
    use strata_engine::attention::KvFormat;
    use strata_engine::nemochonk::NemoChonk;
    use strata_testkit as common;
    use strata_testkit::require;
    use strata_testkit::vram::{Holder, MIB, hold_when_asked, holders, wait_for_free};

    // covers S27-R026
    #[test]
    fn a_hidden_card_fails_these_tests_when_it_is_required() {
        let built = [
            ("hip", cfg!(feature = "hip")),
            ("vulkan", cfg!(feature = "vulkan")),
        ];
        let built: Vec<_> = built.iter().filter(|b| b.1).map(|b| b.0).collect();
        require::check_hidden_card("offload_device::tests::", &built);
    }

    fn request(kind: DeviceKind, path: &std::path::Path, reserve_mib: u64) -> DeviceRequest<'_> {
        DeviceRequest {
            kind,
            path,
            name: "m",
            context: 256,
            vram_reserve_mib: reserve_mib,
            vram_budget_mib: None,
            lookup_draft: 0,
            mtp_path: None,
            kv: KvFormat::F32,
            rope_scaling: false,
            rope_args: Default::default(),
            gumbel: false,
            expert_cache_mib: Some(6000),
            kv_resident: None,
            mtp_draft_vocab: None,
            spec_adaptive: false,
            expert_adapt_every: None,
            expert_adapt_max_swaps: None,
            expert_profile_save: None,
            expert_profile_save_every: None,
            expert_profile: None,
            expert_segment_mib: None,
            // the store as it is without the guard of S27-R025, whose tests are in `tests/offload_guard.rs`
            vram_governor: Some(false),
            mtp_tuning: Default::default(),
            before_load: &[],
            lazy: false,
        }
    }

    /// What was logged, for the subscriber of one test.
    #[derive(Clone, Default)]
    struct Sink(Arc<std::sync::Mutex<Vec<u8>>>);

    impl std::io::Write for Sink {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(b);
            Ok(b.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    impl Sink {
        fn subscriber(&self) -> impl tracing::Subscriber + Send + Sync + use<> {
            let writer = self.clone();
            tracing_subscriber::fmt()
                .with_ansi(false)
                .with_writer(move || writer.clone())
                .finish()
        }

        /// The lines so far; the next call starts after them.
        fn take(&self) -> Vec<String> {
            let text = String::from_utf8(std::mem::take(&mut *self.0.lock().unwrap())).unwrap();
            text.lines().map(str::to_owned).collect()
        }

        /// The whole process's log: the engine runs the experts on its pool threads.
        fn process() -> &'static Self {
            static LOG: std::sync::OnceLock<Sink> = std::sync::OnceLock::new();
            LOG.get_or_init(|| {
                let sink = Self::default();
                tracing::subscriber::set_global_default(sink.subscriber()).unwrap();
                sink
            })
        }
    }

    // covers S27-R018, S27-R019
    #[test]
    fn a_size_nobody_gave_needs_a_figure_that_counts_the_other_programs() {
        let asked = StoreAsk::AtMost(MIB);
        for (ask, seen, want) in [
            (StoreAsk::Auto, Some(0), StoreAsk::Auto),
            (StoreAsk::Auto, None, StoreAsk::Off),
            (asked, None, asked),
            (StoreAsk::Off, Some(MIB), StoreAsk::Off),
        ] {
            assert_eq!(store_by_figure(ask, seen), want, "{ask:?} {seen:?}");
        }
    }

    // covers S27-R018, S27-R019: the bound at the load, and its one warning
    #[test]
    fn the_load_bound_keeps_the_reserve_and_the_budget_cap() {
        let bound = |experts: u64, free, reserve, cap, matrices| {
            let log = Sink::default();
            let got = tracing::subscriber::with_default(log.subscriber(), || {
                store_bound("X", experts.into(), free, reserve, cap, matrices)
            });
            (got, log.take())
        };
        let (g, m) = (1u64 << 30, MIB);
        // the setting, the free memory beside the reserve, the cap less the matrices: the smallest
        assert_eq!(bound(6 * g, Some(9 * g), g, None, g).0, 6 * g);
        assert_eq!(bound(6 * g, Some(4 * g), g, None, g).0, 3 * g);
        assert_eq!(bound(6 * g, Some(9 * g), g, Some(3 * g), g).0, 2 * g);
        assert_eq!(bound(6 * g, None, g, None, g).0, 6 * g);
        assert_eq!(bound(u64::MAX, None, u64::MAX, None, 0).0, u64::MAX);
        // nothing left: one warning with the figures; the option unset says nothing
        let (got, log) = bound(6000 * m, Some(700 * m), 1024 * m, None, 50 * m);
        assert_eq!((got, log.len()), (0, 1), "{log:?}");
        for figure in ["6000", "700 MiB", "1024 MiB", "50 MiB"] {
            assert!(log[0].contains(figure), "{figure}: {log:?}");
        }
        assert_eq!(bound(6000 * m, None, 0, Some(5 * m), 50 * m).0, 0);
        assert_eq!(bound(0, Some(700 * m), 1024 * m, None, 50 * m), (0, vec![]));
    }

    #[cfg(feature = "hip")]
    #[test]
    fn hold_hip_memory_for_another_process() {
        hold_when_asked(|bytes| {
            let hip = strata_hip::Hip::open().unwrap();
            (hip.alloc(usize::try_from(bytes).unwrap()).unwrap(), hip)
        });
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn hold_vulkan_memory_for_another_process() {
        hold_when_asked(|bytes| {
            let vk = strata_vulkan::Vulkan::new().unwrap();
            (vk.buffer(bytes).unwrap(), vk)
        });
    }

    /// Another process that takes `mib` MiB of the card in all, through HIP or Vulkan.
    fn other_process(kind: DeviceKind, mib: u64) -> Holder {
        // a process with an open HIP device holds 199 MiB besides its buffers
        let (test, own) = match kind {
            DeviceKind::Hip => ("hold_hip_memory_for_another_process", 199),
            _ => ("hold_vulkan_memory_for_another_process", 0),
        };
        Holder::start(&format!("offload_device::tests::{test}"), (mib - own) * MIB)
    }

    /// [`check_room`] with enough left for a store after the pressure, and with nothing left; the pressure is another process on
    /// each of the backends built.
    fn check(kind: DeviceKind, free: impl Fn() -> u64) {
        let before = free();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nemochonk.gguf");
        // more than there is room for: the file's experts bound the store too
        let experts = (700 * MIB).div_ceil(3 * common::LARGE_EXPERT);
        let bytes = common::tiny_nemochonk_many_experts(5, &[], experts);
        std::fs::write(&path, bytes).unwrap();
        for (by, built) in [
            (DeviceKind::Hip, cfg!(feature = "hip")),
            (DeviceKind::Vulkan, cfg!(feature = "vulkan")),
        ] {
            if !built {
                continue;
            }
            for room in [512, 192] {
                wait_for_free(&free, before - 64 * MIB);
                check_room(kind, &path, room, &free, &|| other_process(by, 384));
            }
        }
    }

    /// The request path with a reserve of all but `room` MiB of the `free` ones: the bound found at the load, then, after
    /// `press` took 384 MiB more, what the first token left free and what the log said over three tokens.
    fn check_room<T>(
        kind: DeviceKind,
        path: &std::path::Path,
        room: u64,
        free: &impl Fn() -> u64,
        press: &impl Fn() -> T,
    ) {
        // 1.5 GiB stay for the desktop
        if free() < 2560 * MIB {
            eprintln!("SKIP: only {} MiB free", free() >> 20);
            return;
        }
        let reserve = free() / MIB - room;
        let offload = for_request(&request(kind, path, reserve)).unwrap().unwrap();
        let set: &'static GgufSet = Box::leak(Box::new(GgufSet::open(path).unwrap()));
        let (off, summary) = (offload.factory)(set).unwrap();
        let bound: u64 = summary
            .split_once("up to ")
            .and_then(|(_, s)| s.split_once(" MiB of routed experts"))
            .map(|(n, _)| n.parse().unwrap())
            .unwrap_or_else(|| panic!("no store: {summary}"));
        assert!((1..=room + 128).contains(&bound), "{summary}");
        // covers S27-R009: the line does not also say that the experts stay on the CPU
        assert!(!summary.contains("; experts,"), "{summary}");

        let pressure = press();
        let m = NemoChonk::load(set).unwrap();
        let reg = strata_engine::offload::register(off);
        let mut st = m.new_state_with(KvFormat::F32);
        Sink::process().take();
        for t in [5, 17, 3] {
            m.forward(&mut st, t).unwrap();
        }
        let mut log = Sink::process().take();
        log.retain(|l| l.contains("expert"));
        let left = free() / MIB;
        drop(reg);
        drop(pressure);
        if room > 384 {
            assert!(left + 128 >= reserve, "{left} MiB left of {reserve}");
            assert_eq!(log.len(), 1, "{log:?}");
            for part in ["INFO", "routed experts on the card", "MiB were free before"] {
                assert!(log[0].contains(part), "{part}: {log:?}");
            }
        } else {
            // the pressure alone broke the reserve; the store takes nothing more
            assert!(left + 384 + 128 >= reserve + room, "{left} of {reserve}");
            assert_eq!(log.len(), 1, "{log:?}");
            let bytes = format!("reserve {} bytes", reserve * MIB);
            for part in ["WARN", "no expert store on the card", &bytes] {
                assert!(log[0].contains(part), "{part}: {log:?}");
            }
        }
    }

    /// Three tokens' logits.
    fn logits(m: &NemoChonk<'_>) -> Vec<Vec<u32>> {
        let mut st = m.new_state_with(KvFormat::F32);
        [5, 17, 3]
            .map(|t| {
                let l = m.forward(&mut st, t).unwrap();
                l.iter().map(|v| v.to_bits()).collect()
            })
            .to_vec()
    }

    /// Whether the latest [`serve`] logged something about `device.expert_profile`, at any level.
    static WARM_START_NAMED: std::sync::atomic::AtomicBool =
        std::sync::atomic::AtomicBool::new(false);

    fn warm_start_named() -> bool {
        WARM_START_NAMED.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Loads `bytes` with the factory of `offload`, runs three tokens with the CPU's bits, and gives the load's line, the
    /// warnings of the load and the tokens, and the counters.
    fn serve(
        bytes: &[u8],
        offload: impl Fn(&std::path::Path) -> Offload,
    ) -> (String, Vec<String>, strata_engine::offload::OffloadStats) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nemochonk.gguf");
        std::fs::write(&path, bytes).unwrap();
        let set: &'static GgufSet = Box::leak(Box::new(GgufSet::open(&path).unwrap()));
        let m = NemoChonk::load(set).unwrap();
        let want = logits(&m);
        Sink::process().take();
        let (off, summary) =
            (offload(&path).factory)(set).unwrap_or_else(|e| panic!("{e}; {}", holders()));
        let reg = strata_engine::offload::register(off.clone());
        let got = logits(&m);
        drop(reg);
        assert!(got == want, "other bits: {summary}");
        let mut log = Sink::process().take();
        let named = log.iter().any(|l| l.contains("device.expert_profile"));
        WARM_START_NAMED.store(named, std::sync::atomic::Ordering::Relaxed);
        log.retain(|l| l.contains("WARN") && l.contains("strata::device"));
        let stats = off.stats();
        assert!(stats.products > 0, "no matrix on the device: {summary}");
        assert_eq!(stats.failed_calls, 0, "{summary}: {}", holders());
        (summary, log, stats)
    }

    /// The store was asked for and is off: one warning with `parts`, and neither the load's line nor the counters show one.
    fn assert_store_off(
        (summary, log, stats): (String, Vec<String>, strata_engine::offload::OffloadStats),
        parts: &[&str],
    ) {
        assert_eq!(log.len(), 1, "{log:?}");
        for part in parts {
            assert!(log[0].contains(part), "{part}: {log:?}");
        }
        assert!(!summary.contains("up to"), "{summary}");
        assert!(summary.contains("no expert store"), "{summary}");
        assert!(summary.contains("; experts,"), "{summary}");
        let counted = (stats.expert_hits, stats.expert_misses, stats.admissions);
        assert_eq!((counted, stats.experts_resident), ((0, 0, 0), 0));
    }

    /// The offload of a request with 64 MiB for the experts, or without a store.
    fn small(kind: DeviceKind, path: &std::path::Path, store: bool) -> Offload {
        let mut req = request(kind, path, 0);
        req.expert_cache_mib = Some(if store { 64 } else { 0 });
        for_request(&req).unwrap().unwrap()
    }

    /// The kind of an expert stack by its name.
    type KindOf<'a> = &'a dyn Fn(&str) -> GgmlType;

    /// The stores by the kinds of the file's expert stacks: `good` are taken, `bad` are not and are named with `takes`.
    fn check_kinds(kind: DeviceKind, good: &[KindOf], bad: &[(KindOf, &str)], takes: &[&str]) {
        for g in good {
            let bytes = common::tiny_nemochonk_experts(5, g);
            let (summary, log, stats) = serve(&bytes, |p| small(kind, p, true));
            assert!(summary.contains("routed experts on the card"), "{summary}");
            assert!(!summary.contains("no expert store"), "{summary}");
            assert_eq!(log, [""; 0]);
            assert!(stats.expert_hits > 0, "{summary}: {stats:?}");
        }
        for (b, name) in bad {
            let bytes = common::tiny_nemochonk_experts(5, b);
            let parts = [&[*name], takes].concat();
            assert_store_off(serve(&bytes, |p| small(kind, p, true)), &parts);
        }
        // not asked for: nothing to say
        let bytes = common::tiny_nemochonk_experts(5, bad[0].0);
        let (summary, log, _) = serve(&bytes, |p| small(kind, p, false));
        assert_eq!(log, [""; 0]);
        assert!(!summary.contains("no expert store"), "{summary}");
        // unset it is not asked for either, and no reason to warn
        let (_, log, stats) = serve(&bytes, |p| for_request(&unset(kind, p)).unwrap().unwrap());
        assert_eq!(log, [""; 0]);
        assert_eq!((stats.expert_hits, stats.admissions), (0, 0));
    }

    /// A request with the option unset and the guard, which on no account takes much of the card.
    fn unset(kind: DeviceKind, path: &std::path::Path) -> DeviceRequest<'_> {
        DeviceRequest {
            expert_cache_mib: None,
            vram_governor: None,
            vram_budget_mib: Some(256),
            ..request(kind, path, 0)
        }
    }

    /// The matrices take all of the budget (S27-R018, S27-R019, S27-R027): a store that nobody asked for is not there, and not
    /// worth a warning about an option that is not set; a warm start is left out, which the log says. The same where the store does
    /// not take the file's experts (`bad`). With a size that was asked for, a warm start that cannot be is an error, as it was.
    fn check_no_room(kind: DeviceKind, bad: KindOf) {
        let dir = tempfile::tempdir().unwrap();
        let profile = dir.path().join("warm.strp");
        // the blocks with experts: a profile that ranks others is not of this file, which stays an error
        let mut counts = vec![0; 6 * 8];
        counts[2 * 8..5 * 8].fill(1);
        let ranked = strata_engine::expert_plan::Profile::from_counts(6, 8, 24, &counts);
        std::fs::write(&profile, ranked.to_bytes()).unwrap();
        std::fs::write(
            dir.path().join("warm.strp.counts"),
            strata_engine::expert_plan::counts_to_bytes(6, 8, &counts),
        )
        .unwrap();
        // the scratch buffers of these experts take more than the MiB that a budget of whole ones may leave
        let large = common::tiny_nemochonk_many_experts(5, &[], 8);
        let (summary, _, _) = serve(&large, |p| small(kind, p, false));
        let matrices: u64 = summary
            .split_once("dense matrices (")
            .and_then(|(_, s)| s.split_once(" MiB)"))
            .map(|(n, _)| n.parse().unwrap())
            .unwrap_or_else(|| panic!("no size: {summary}"));
        let refused = common::tiny_nemochonk_experts(5, bad);
        for (bytes, budget) in [(&large, matrices + 1), (&refused, 256)] {
            for profile in [None, Some(profile.as_path())] {
                let at = format!("budget {budget} MiB, {profile:?}");
                let (_, log, stats) = serve(bytes, |p| {
                    let mut req = unset(kind, p);
                    req.vram_budget_mib = Some(budget);
                    req.expert_profile = profile;
                    for_request(&req)
                        .unwrap_or_else(|e| panic!("{at}: {e}"))
                        .unwrap()
                });
                assert_eq!((stats.expert_hits, stats.admissions), (0, 0), "{at}");
                // one line for the warm start, if it is a warning; none for the store
                let store: Vec<_> = log
                    .iter()
                    .filter(|l| !l.contains("expert_profile"))
                    .collect();
                assert_eq!(store, [""; 0], "{at}");
                assert_eq!(profile.is_some(), warm_start_named(), "{at}");
            }
            let path = dir.path().join("asked.gguf");
            std::fs::write(&path, bytes).unwrap();
            let req = DeviceRequest {
                expert_cache_mib: Some(64),
                vram_budget_mib: Some(budget),
                expert_profile: Some(&profile),
                ..unset(kind, &path)
            };
            let set: &'static GgufSet = Box::leak(Box::new(GgufSet::open(&path).unwrap()));
            let e = match for_request(&req) {
                Ok(offload) => (offload.unwrap().factory)(set).err(),
                Err(e) => Some(e.to_string()),
            };
            let e = e.expect("a warm start without a store");
            assert!(e.contains("device.expert_profile"), "{e}");
        }
    }

    // covers S27-R018, S27-R027
    #[cfg(feature = "hip")]
    #[test]
    fn hip_without_room_for_a_store_nobody_asked_for_loads() {
        if warm_hip().is_some() {
            check_no_room(DeviceKind::Hip, &|_| GgmlType::F16);
        }
    }

    // covers S27-R019, S27-R027
    #[cfg(feature = "vulkan")]
    #[test]
    fn vulkan_without_room_for_a_store_nobody_asked_for_loads() {
        if vulkan_store_here() {
            check_no_room(DeviceKind::Vulkan, &|_| GgmlType::Q8_0);
        }
    }

    // covers S27-R018
    #[cfg(feature = "hip")]
    #[test]
    fn the_hip_store_is_off_for_expert_kinds_it_does_not_take() {
        use strata_gguf::GgmlType::{F16, F32, Mxfp4, Q4_0, Q8_0};
        if strata_hip::Hip::open().is_err() {
            require::missing("hip", "no HIP device");
            return;
        }
        let taken = |n: &str| if n.contains("down") { Q8_0 } else { Mxfp4 };
        let one_side = |n: &str| if n.contains("down") { F16 } else { Mxfp4 };
        // both kinds are taken, but not in one store
        let one_block = |n: &str| if n.starts_with("blk.4.") { Q8_0 } else { Mxfp4 };
        check_kinds(
            DeviceKind::Hip,
            &[&|_| Mxfp4, &|_| F32, &|_| Q8_0, &|_| Q4_0, &taken],
            &[
                (&|_| F16, "F16"),
                (&one_side, "F16"),
                (&one_block, "same in every block"),
            ],
            &["F32", "Q8_0", "Q4_0", "MXFP4"],
        );
    }

    // covers S27-R018, S27-R019: experts are optional; the warning then has no kinds to name
    #[test]
    fn a_store_asked_for_a_file_without_experts_says_so() {
        let meta = [(
            "nemochonk.block_count".to_owned(),
            strata_gguf::Value::U32(2),
        )];
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("dense.gguf");
        std::fs::write(&path, strata_gguf::writer::write_gguf(&meta, &[], 32)).unwrap();
        let set = GgufSet::open(&path).unwrap();
        let log = Sink::default();
        let store = tracing::subscriber::with_default(log.subscriber(), || {
            store_for_kinds("X", MIB.into(), &set, &[GgmlType::Mxfp4])
        });
        let log = log.take();
        assert_eq!((store, log.len()), (0, 1), "{log:?}");
        assert!(log[0].contains("no routed experts"), "{log:?}");
        assert!(!log[0].contains("MXFP4"), "{log:?}");
    }

    // covers S27-R019
    #[cfg(feature = "vulkan")]
    #[test]
    fn the_vulkan_store_is_off_for_expert_kinds_it_does_not_take() {
        use strata_gguf::GgmlType::{F32, Mxfp4, Q8_0};
        if !vulkan_store_here() {
            return;
        }
        let one_block = |n: &str| if n.starts_with("blk.4.") { F32 } else { Mxfp4 };
        check_kinds(
            DeviceKind::Vulkan,
            &[&|_| Mxfp4],
            &[(&|_| Q8_0, "Q8_0"), (&|_| F32, "F32"), (&one_block, "F32")],
            &["MXFP4"],
        );
    }

    fn check_profile_options(kind: DeviceKind) {
        let dir = tempfile::tempdir().unwrap();
        let profile_path = dir.path().join("warm.strp");
        let save_path = dir.path().join("learned.strp");
        let mut counts = vec![0; 6 * 8];
        counts[2 * 8 + 4] = 40;
        counts[4 * 8 + 3] = 30;
        counts[3 * 8 + 2] = 20;
        counts[2 * 8 + 1] = 10;
        let profile = strata_engine::expert_plan::Profile::from_counts(6, 8, 24, &counts);
        std::fs::write(&profile_path, profile.to_bytes()).unwrap();
        std::fs::write(
            dir.path().join("warm.strp.counts"),
            strata_engine::expert_plan::counts_to_bytes(6, 8, &counts),
        )
        .unwrap();
        // the same with the size left to the server
        let (_, log, stats) = serve(&common::tiny_nemochonk_mxfp4(5), |model| {
            let mut req = unset(kind, model);
            req.expert_profile = Some(&profile_path);
            for_request(&req).unwrap().unwrap()
        });
        assert!(log.is_empty(), "{log:?}");
        assert!(stats.admissions >= 4, "{stats:?}");
        let (summary, log, stats) = serve(&common::tiny_nemochonk_mxfp4(5), |model| {
            let mut req = request(kind, model, 0);
            req.expert_cache_mib = Some(64);
            req.expert_profile = Some(&profile_path);
            req.expert_profile_save = Some(&save_path);
            for_request(&req).unwrap().unwrap()
        });
        assert!(!summary.contains("no expert store"), "{summary}");
        assert!(log.is_empty(), "{log:?}");
        assert!(stats.admissions >= 4, "{stats:?}");
        assert_eq!(stats.failed_calls, 0, "{stats:?}");
        let learned = strata_engine::expert_plan::Profile::from_bytes(
            &std::fs::read(&save_path).expect("the final profile save"),
        )
        .unwrap();
        assert!(!learned.ranked.is_empty());
        assert!(
            std::fs::metadata(dir.path().join("learned.strp.counts")).is_ok_and(|m| m.len() > 16)
        );
    }

    // covers S27-R027
    #[cfg(feature = "hip")]
    #[test]
    fn hip_profile_options_preload_and_save() {
        if warm_hip().is_none() {
            return;
        }
        check_profile_options(DeviceKind::Hip);
    }

    // covers S27-R027
    #[cfg(feature = "vulkan")]
    #[test]
    fn vulkan_profile_options_preload_and_save() {
        if !vulkan_store_here() {
            return;
        }
        check_profile_options(DeviceKind::Vulkan);
    }

    /// Whether this machine can run the Vulkan store: a device with double precision, and the shaders.
    #[cfg(feature = "vulkan")]
    fn vulkan_store_here() -> bool {
        let able = strata_vulkan::Vulkan::new().is_ok_and(|vk| vk.float64())
            && strata_vulkan::shader("expert_mxfp4").is_some();
        if !able {
            require::missing(
                "vulkan",
                "no Vulkan device with double precision or no shaders",
            );
        }
        able
    }

    // covers S27-R019: the matrices are served, the store is not, and the log says why
    #[cfg(feature = "vulkan")]
    #[test]
    fn a_vulkan_device_without_double_precision_serves_without_the_store() {
        let open = strata_vulkan::Vulkan::new_without_float64;
        if open().is_err() || strata_vulkan::shader("matvec_q8_0_exact").is_none() {
            require::missing("vulkan", "no Vulkan device or no shaders");
            return;
        }
        let bytes = common::tiny_nemochonk_mxfp4(5);
        let with = |experts: u64| {
            vulkan_with(
                open,
                0,
                None,
                experts.into(),
                None,
                ProfileOptions::default(),
            )
            .unwrap()
        };
        assert_store_off(serve(&bytes, |_| with(64 * MIB)), &["double precision"]);
        let (_, log, _) = serve(&bytes, |_| with(0));
        assert_eq!(log, [""; 0]);
    }

    // covers S27-R009: nothing to put on the device is a refusal that says so, not a model served by the CPU alone
    #[test]
    fn a_file_without_a_matrix_the_device_takes_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nemochonk.gguf");
        std::fs::write(&path, common::tiny_nemochonk_with(3, &[])).unwrap();
        let set: &'static GgufSet = Box::leak(Box::new(GgufSet::open(&path).unwrap()));
        for (kind, built) in [
            (DeviceKind::Hip, cfg!(feature = "hip")),
            (DeviceKind::Vulkan, cfg!(feature = "vulkan")),
        ] {
            if !built {
                continue;
            }
            let Err(e) = (small(kind, &path, true).factory)(set) else {
                panic!("loaded");
            };
            // the file's kind and the one that is needed, also on a machine without the device
            assert!(e.contains("F32") && e.contains("Q8_0"), "{e}");
        }
    }

    /// A HIP device to ask for the free memory. The runtime keeps about 30 MiB for each of the first four streams of a process,
    /// also after they are closed, so they are opened before a test reads what is free at its start.
    #[cfg(feature = "hip")]
    fn warm_hip() -> Option<strata_hip::Hip> {
        for _ in 0..4 {
            if strata_hip::Hip::open().is_err() {
                require::missing("hip", "no HIP device");
                return None;
            }
        }
        Some(strata_hip::Hip::open().unwrap())
    }

    // covers S27-R018
    #[cfg(feature = "hip")]
    #[test]
    fn the_reserve_reaches_the_hip_expert_store() {
        let Some(hip) = warm_hip() else {
            return;
        };
        check(DeviceKind::Hip, || hip.free_bytes_now().unwrap() as u64);
    }

    // covers S27-R019
    #[cfg(feature = "vulkan")]
    #[test]
    fn the_reserve_reaches_the_vulkan_expert_store() {
        if !vulkan_store_here() {
            return;
        }
        let vk = strata_vulkan::Vulkan::new().unwrap();
        let free = || vk.free_bytes_now();
        if free().is_none() && !vk.name().contains("RADV") {
            require::missing("vulkan", "the driver has no memory budget");
            return;
        }
        check(DeviceKind::Vulkan, || {
            free().expect("RADV has VK_EXT_memory_budget")
        });
    }

    /// The process that takes memory during a load.
    static DURING: std::sync::Mutex<Option<Holder>> = std::sync::Mutex::new(None);

    /// A load during which another process takes 512 MiB, where the reserve leaves room for 384 besides the matrices: it is
    /// served, and the log says that the reserve is not kept. The same load alone says nothing.
    fn check_after_load(
        free: impl Fn() -> u64,
        pressed: impl Fn(u64, u64) -> Offload,
        alone: impl Fn(u64, u64) -> Offload,
    ) {
        let before = free();
        if before < 3072 * MIB {
            eprintln!("SKIP: only {} MiB free", before / MIB);
            return;
        }
        let bytes = common::tiny_nemochonk_mxfp4(5);
        let reserve = before / MIB - 384;
        for experts in [0, 64 * MIB] {
            let start = holders();
            let (summary, log, _) = serve(&bytes, |_| pressed(reserve * MIB, experts));
            let left = free() / MIB;
            // a failure of this test was seen once and not explained: every message has the whole picture, taken while the other
            // process still holds its memory
            let card = format!(
                "experts {experts}, {} MiB free at first, {left} left, reserve {reserve}: {summary}\nbefore: {start}\nafter: {}",
                before / MIB,
                holders()
            );
            assert!(DURING.lock().unwrap().take().is_some(), "no pressure");
            assert!(left < reserve, "the reserve is kept: {card}");
            let figure = format!("reserve {reserve} MiB");
            let named = log
                .iter()
                .any(|l| l.contains(&figure) && l.contains(" MiB free"));
            assert!(named, "{log:?}: {card}");
            assert!(log.len() <= 2, "{log:?}: {card}");
            wait_for_free(&free, before - 64 * MIB);
            let start = holders();
            let (summary, log, _) = serve(&bytes, |_| alone(reserve * MIB, experts));
            assert!(
                log.is_empty(),
                "alone, {} MiB free, reserve {reserve}: {summary}: {log:?}\nbefore: {start}\nafter: {}",
                free() / MIB,
                holders()
            );
            wait_for_free(&free, before - 64 * MIB);
        }
    }

    // covers S27-R018: what the card has left is looked at again after the load
    #[cfg(feature = "hip")]
    #[test]
    fn a_hip_load_that_ends_below_the_reserve_says_so() {
        let Some(hip) = warm_hip() else {
            return;
        };
        let open = || {
            let device = open_hip()?;
            *DURING.lock().unwrap() = Some(other_process(DeviceKind::Hip, 512));
            Ok(device)
        };
        check_after_load(
            || hip.free_bytes_now().unwrap() as u64,
            |reserve, experts| {
                hip_with(
                    open,
                    reserve,
                    None,
                    experts.into(),
                    None,
                    ProfileOptions::default(),
                )
                .unwrap()
            },
            |reserve, experts| {
                super::hip(
                    reserve,
                    None,
                    experts.into(),
                    None,
                    ProfileOptions::default(),
                )
                .unwrap()
            },
        );
    }

    // covers S27-R019: the same on Vulkan
    #[cfg(feature = "vulkan")]
    #[test]
    fn a_vulkan_load_that_ends_below_the_reserve_says_so() {
        static OPENED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        if !vulkan_store_here() {
            return;
        }
        let vk = strata_vulkan::Vulkan::new().unwrap();
        if vk.free_bytes_now().is_none() {
            require::missing("vulkan", "the driver has no memory budget");
            return;
        }
        // the first device is asked for the free memory, the second takes the matrices
        let open = || {
            if OPENED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 2 == 1 {
                *DURING.lock().unwrap() = Some(other_process(DeviceKind::Vulkan, 512));
            }
            strata_vulkan::Vulkan::new()
        };
        check_after_load(
            || vk.free_bytes_now().unwrap(),
            |reserve, experts| {
                vulkan_with(
                    open,
                    reserve,
                    None,
                    experts.into(),
                    None,
                    ProfileOptions::default(),
                )
                .unwrap()
            },
            |reserve, experts| {
                super::vulkan(
                    reserve,
                    None,
                    experts.into(),
                    None,
                    ProfileOptions::default(),
                )
                .unwrap()
            },
        );
    }
}
