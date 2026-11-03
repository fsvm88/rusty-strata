//! S16-R007: the shipped expert-profile asset (`data/expert-profile.bin`) is a valid S08 profile — the format the
//! adaptive tier writes with `expert_profile_save`. This pins the asset the release ships and the format's reader.

use std::path::Path;

use strata_engine::expert_plan::Profile;

fn shipped() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("data/expert-profile.bin")
}

// covers S16-R007
#[test]
fn the_shipped_expert_profile_reads_back() {
    let bytes = std::fs::read(shipped()).expect("data/expert-profile.bin is in the repository");
    let p = Profile::from_bytes(&bytes).expect("the S08 profile format");
    // generated from Qwen3.6-35B-A3B: 40 layers, 256 experts each
    assert_eq!((p.n_layers, p.n_expert), (40, 256));
    assert_eq!(p.ranked.len(), 40 * 256, "every pair is ranked");
    // the shipped skeleton ranks in index order; the adaptive tier reorders it from its own counts
    let expected: Vec<(u16, u16)> = (0..40u16)
        .flat_map(|l| (0..256u16).map(move |e| (l, e)))
        .collect();
    assert_eq!(p.ranked, expected);
    // and the writer reproduces the file
    assert_eq!(p.to_bytes(), bytes, "the asset round trips");
}

// covers S16-R007
#[test]
fn the_coder_expert_profile_is_a_valid_48_by_256_ranking() {
    // upstream's coder ranking (copied, MIT): a routing trace of the GSQ-RCO Coder model, which is not on this machine, so
    // only its format and its ranking are checked here, not its meaning for any model
    let bytes = std::fs::read(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join("data/expert-profile-coder.bin"),
    )
    .expect("data/expert-profile-coder.bin is in the repository");
    let p = Profile::from_bytes(&bytes).expect("the S08 profile format");
    assert_eq!((p.n_layers, p.n_expert), (48, 256));
    assert_eq!(p.ranked.len(), 48 * 256, "every pair is ranked");
    let mut seen = vec![false; 48 * 256];
    for &(l, e) in &p.ranked {
        let k = usize::from(l) * 256 + usize::from(e);
        assert!(!seen[k], "pair ({l}, {e}) ranked twice");
        seen[k] = true;
    }
    assert_eq!(p.to_bytes(), bytes, "the asset round trips");
}
