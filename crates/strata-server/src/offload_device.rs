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
                "{key} for nemochonk on a device (only the dense matrices and the experts of device.expert_cache_mib go on it, ADR 0058 I1)"
            )));
        }
    }
    let cap = req.vram_budget_mib.map(|m| m.saturating_mul(1 << 20));
    let experts = req
        .expert_cache_mib
        .map_or(0, |m| m.saturating_mul(1 << 20));
    let reserve = req.vram_reserve_mib.saturating_mul(1 << 20);
    let offload = match req.kind {
        DeviceKind::Hip => hip(reserve, cap, experts)?,
        _ => vulkan(reserve, cap, experts)?,
    };
    Ok(Some(offload))
}

/// The bound of the expert store at the load: `experts` bytes at most, what is `free` now (`None`: unknown) beside the reserve,
/// and what the budget `cap` leaves after the matrices. The store looks at the free memory again when it allocates.
#[cfg(any(feature = "hip", feature = "vulkan"))]
fn store_bound(
    device: &str,
    experts: u64,
    free: Option<u64>,
    reserve: u64,
    cap: Option<u64>,
    matrices: u64,
) -> u64 {
    let room = free.map_or(u64::MAX, |f| f.saturating_sub(reserve));
    let left = cap.map_or(u64::MAX, |c| c.saturating_sub(matrices));
    let store = experts.min(room).min(left);
    if store == 0 && experts > 0 {
        let mib = |v: Option<u64>| v.map_or("unknown".into(), |v| format!("{} MiB", v >> 20));
        tracing::warn!(target: "strata::device",
            "{device}: no room for device.expert_cache_mib = {}: {} free with the matrices on the card, reserve {} MiB, \
             budget {} (matrices {} MiB); the CPU computes the routed experts",
            experts >> 20, mib(free), reserve >> 20, cap.map_or("unset".into(), |c| mib(Some(c))), matrices >> 20);
    }
    store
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
        let free = off
            .hip()
            .free_bytes_now()
            .map_err(|e| format!("HIP: {e}"))?;
        let store = store_bound("HIP", experts, Some(free as u64), reserve, cap, off.bytes());
        let off = off
            .with_expert_store(store, reserve)
            .map_err(|e| format!("HIP: {e}"))?;
        let summary = summary("HIP", off.matrices(), off.bytes(), store);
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
fn vulkan(reserve: u64, cap: Option<u64>, experts: u64) -> Result<Offload, Refusal> {
    let factory: OffloadFactory = Arc::new(move |set| {
        let card = strata_vulkan::Vulkan::new().map_err(|e| format!("Vulkan: {e}"))?;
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
        let off = strata_vulkan::VkOffload::load(set, &tensors(set), budget)
            .map_err(|e| format!("Vulkan: {e}"))?;
        let free = card.free_bytes_now();
        let store = store_bound("Vulkan", experts, free, reserve, cap, off.bytes());
        let off = off
            .with_expert_store(store, reserve)
            .map_err(|e| format!("Vulkan: {e}"))?;
        let device = format!("Vulkan ({})", off.device_name());
        let summary = summary(&device, off.matrices(), off.bytes(), store);
        Ok((Arc::new(off) as Arc<dyn MatvecOffload>, summary))
    });
    Ok(Offload {
        device: "vulkan",
        factory,
    })
}

#[cfg(not(feature = "vulkan"))]
fn vulkan(_reserve: u64, _cap: Option<u64>, _experts: u64) -> Result<Offload, Refusal> {
    Err(Refusal::NotBuiltVulkan)
}

#[cfg(any(feature = "hip", feature = "vulkan"))]
fn tensors(set: &GgufSet) -> Vec<(String, usize, usize)> {
    strata_engine::nemochonk::dense_tensors(set)
        .into_iter()
        .map(|d| (d.name, d.rows, d.cols))
        .collect()
}

/// The load's line; `store` is the bound of the expert store, 0 without one.
#[cfg(any(feature = "hip", feature = "vulkan"))]
fn summary(device: &str, matrices: usize, bytes: u64, store: u64) -> String {
    let (store, experts) = if store > 0 {
        let store = format!(
            " and up to {} MiB of routed experts on the card",
            store >> 20
        );
        (store, "the other experts")
    } else {
        (String::new(), "experts")
    };
    format!(
        "nemochonk on {device}: matvec offload of {matrices} dense matrices ({} MiB){store}; {experts}, KV, recurrent state and \
         attention stay on the CPU (ADR 0058 I1)",
        bytes >> 20
    )
}

#[cfg(all(test, any(feature = "hip", feature = "vulkan")))]
mod tests {
    use super::*;
    use strata_engine::attention::KvFormat;
    use strata_engine::nemochonk::NemoChonk;
    use strata_testkit as common;

    const MIB: u64 = 1 << 20;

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
            vram_governor: None,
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

    // covers S27-R018, S27-R019: the bound at the load, and its one warning
    #[test]
    fn the_load_bound_keeps_the_reserve_and_the_budget_cap() {
        let bound = |experts, free, reserve, cap, matrices| {
            let log = Sink::default();
            let got = tracing::subscriber::with_default(log.subscriber(), || {
                store_bound("X", experts, free, reserve, cap, matrices)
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

    /// [`check_room`] with enough left for a store after the pressure, and with nothing left.
    fn check<T>(kind: DeviceKind, free: impl Fn() -> u64, press: impl Fn() -> T) {
        let before = free();
        check_room(kind, 512, &free, &press);
        // the driver gives freed memory back a little later
        let start = std::time::Instant::now();
        while free() + 64 * MIB < before {
            assert!(
                start.elapsed().as_secs() < 10,
                "the first store was not freed"
            );
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        check_room(kind, 192, &free, &press);
    }

    /// The request path with a reserve of all but `room` MiB of the `free` ones: the bound found at the load, then, after
    /// `press` took 384 MiB more, what the first token left free and what the log said over three tokens.
    fn check_room<T>(kind: DeviceKind, room: u64, free: &impl Fn() -> u64, press: &impl Fn() -> T) {
        // 1.5 GiB stay for the desktop
        if free() < 2560 * MIB {
            eprintln!("SKIP: only {} MiB free", free() >> 20);
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nemochonk.gguf");
        std::fs::write(&path, common::tiny_nemochonk_mxfp4(5)).unwrap();
        let reserve = free() / MIB - room;
        let offload = for_request(&request(kind, &path, reserve))
            .unwrap()
            .unwrap();
        let set: &'static GgufSet = Box::leak(Box::new(GgufSet::open(&path).unwrap()));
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

    // covers S27-R018
    #[cfg(feature = "hip")]
    #[test]
    fn the_reserve_reaches_the_hip_expert_store() {
        let Ok(hip) = strata_hip::Hip::open() else {
            eprintln!("SKIP: no HIP device");
            return;
        };
        check(
            DeviceKind::Hip,
            || hip.free_bytes_now().unwrap() as u64,
            || hip.alloc((384 * MIB) as usize).unwrap(),
        );
    }

    // covers S27-R019
    #[cfg(feature = "vulkan")]
    #[test]
    fn the_reserve_reaches_the_vulkan_expert_store() {
        let Ok(vk) = strata_vulkan::Vulkan::new() else {
            eprintln!("SKIP: no Vulkan device");
            return;
        };
        if strata_vulkan::shader("expert_mxfp4").is_none() {
            eprintln!("SKIP: no shaders");
            return;
        }
        let free = || vk.free_bytes_now();
        if free().is_none() && !vk.name().contains("RADV") {
            eprintln!("SKIP: the driver has no memory budget");
            return;
        }
        check(
            DeviceKind::Vulkan,
            || free().expect("RADV has VK_EXT_memory_budget"),
            || vk.buffer(384 * MIB).unwrap(),
        );
    }
}
