//! Hand-run: how many experts the real Swift pack's device tier holds at a budget and what the profile covers
//! (ignored; set STRATA_REAL_SWIFT and optionally STRATA_REAL_PROFILE and STRATA_REAL_EXPERT_MIB).

#![allow(missing_docs)]

use strata_engine::expert_plan::Profile;
use strata_gguf::GgufSet;
use strata_hip::Hip;
use strata_hip::model4::HipQwen4;

#[test]
#[ignore = "hand-run on the real pack"]
fn real_pack_placement_count() {
    let Ok(path) = std::env::var("STRATA_REAL_SWIFT") else {
        eprintln!("SKIP: STRATA_REAL_SWIFT unset");
        return;
    };
    if !Hip::is_available() {
        return;
    }
    let set = GgufSet::open(std::path::Path::new(&path)).expect("open");
    let mib: u64 = std::env::var("STRATA_REAL_EXPERT_MIB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8192);
    let hip = Hip::open().expect("hip");
    hip.set_expert_vram_budget(mib << 20);
    if let Ok(p) = std::env::var("STRATA_REAL_PROFILE") {
        let bytes = std::fs::read(&p).expect("profile");
        hip.set_expert_profile(Some(Profile::from_bytes(&bytes).expect("parse")));
    }
    hip.set_host_mem_available_bytes(Some(u64::MAX / 4));
    hip.set_host_expert_cache_from_env();
    let mask = vec![true; 48];
    let m = HipQwen4::load_split(hip, &set, 1024, &mask).expect("load");
    let r = m.hip().expert_placement_report();
    println!(
        "budget {mib} MiB: {} resident experts, {} MB charged, {} MB offloaded, replans {}",
        r.resident.len(),
        r.resident_bytes / 1_000_000,
        r.offloaded_bytes / 1_000_000,
        r.replans
    );
}
