//! S08-R001 (profile file) and S08-R011 (placement plan).
#![allow(missing_docs)]

use strata_engine::expert_plan::{Profile, ProfileError, plan};

fn tiny() -> Profile {
    Profile {
        n_layers: 3,
        n_expert: 4,
        slots: 5,
        ranked: vec![(2, 1), (0, 3), (1, 0), (0, 0), (2, 2)],
    }
}

// covers S08-R001
#[test]
fn profiles_round_trip_and_match_the_shipped_files() {
    let p = tiny();
    let b = p.to_bytes();
    assert_eq!(b.len(), 24 + 5 * 4 + 3 * 4 * 4);
    assert_eq!(Profile::from_bytes(&b).unwrap(), p);
    // upstream's own files (when this machine has them): exact sizes, every expert ranked once
    for (name, layers, experts) in [
        ("expert-profile.bin", 48, 512),
        ("expert-profile-coder.bin", 48, 256),
    ] {
        let Ok(bytes) = std::fs::read(format!("/var/lib/strata/strata/data/{name}")) else {
            continue;
        };
        let p = Profile::from_bytes(&bytes).unwrap();
        assert_eq!((p.n_layers, p.n_expert), (layers, experts));
        assert_eq!(p.ranked.len(), (layers * experts) as usize);
        assert_eq!(bytes.len(), 24 + (layers * experts) as usize * 8);
        assert_eq!(
            p.to_bytes(),
            bytes,
            "writing reproduces the shipped file byte for byte"
        );
    }
}

// covers S08-R001
#[test]
fn damaged_profiles_are_refused_precisely() {
    let good = tiny().to_bytes();
    let with = |f: &dyn Fn(&mut Vec<u8>)| {
        let mut b = good.clone();
        f(&mut b);
        Profile::from_bytes(&b)
    };
    assert_eq!(Profile::from_bytes(b"xx").unwrap_err(), ProfileError::Magic);
    assert_eq!(with(&|b| b[0] = b'X').unwrap_err(), ProfileError::Magic);
    assert_eq!(with(&|b| b[4] = 2).unwrap_err(), ProfileError::Version(2));
    assert!(matches!(
        with(&|b| b.truncate(b.len() - 4)).unwrap_err(),
        ProfileError::Length { .. }
    ));
    assert!(matches!(
        with(&|b| b.push(0)).unwrap_err(),
        ProfileError::Length { .. }
    ));
    assert!(matches!(
        with(&|b| b[8..12].copy_from_slice(&0u32.to_le_bytes())).unwrap_err(),
        ProfileError::Dims(_)
    ));
    assert!(matches!(
        with(&|b| b[20..24].copy_from_slice(&99u32.to_le_bytes())).unwrap_err(),
        ProfileError::Dims(_)
    ));
    // first entry names layer 7 of 3
    assert!(matches!(
        with(&|b| b[24..26].copy_from_slice(&7u16.to_le_bytes())).unwrap_err(),
        ProfileError::Entry {
            index: 0,
            why: "outside the model"
        }
    ));
    // second entry repeats the first
    assert!(matches!(
        with(&|b| {
            let first = b[24..28].to_vec();
            b[28..32].copy_from_slice(&first);
        })
        .unwrap_err(),
        ProfileError::Entry {
            index: 1,
            why: "listed twice"
        }
    ));
    // a rank table that lies
    let n = good.len();
    assert!(matches!(
        with(&|b| b[n - 4..].copy_from_slice(&9i32.to_le_bytes())).unwrap_err(),
        ProfileError::Table { .. }
    ));
}

// covers S08-R001
#[test]
fn rankings_come_from_counts_deterministically() {
    // 2 layers x 3 experts; ties go to the lower layer then the lower expert; never-routed experts are left out
    let counts = [5, 0, 9, 5, 9, 0];
    let p = Profile::from_counts(2, 3, 4, &counts);
    assert_eq!(p.ranked, [(0, 2), (1, 1), (0, 0), (1, 0)]);
    assert_eq!(p, Profile::from_counts(2, 3, 4, &counts));
    assert_eq!(Profile::from_bytes(&p.to_bytes()).unwrap(), p);
}

fn sizes(l: u16) -> u64 {
    100 + 50 * u64::from(l) // experts differ in size per layer, as in the Swift pack
}

// covers S08-R011
#[test]
fn the_plan_fills_the_ranking_in_order_and_never_exceeds_the_budget() {
    let p = tiny();
    let counts = [10, 0, 0, 30, 5, 0, 0, 0, 0, 0, 40, 15]; // (0,0)=10 (0,3)=30 (1,0)=5 (2,2)=40 (2,3)=15
    let none = plan(0, u64::MAX, &p, &sizes, Some(&counts));
    assert!(
        none.resident.is_empty() && none.resident_bytes == 0 && none.expected_hit_rate == Some(0.0)
    );
    // (2,1) costs 200, (0,3) 100, (1,0) 150, (0,0) 100, (2,2) 200
    let a = plan(450, u64::MAX, &p, &sizes, Some(&counts));
    assert_eq!(a.resident, [(2, 1), (0, 3), (1, 0)]);
    assert_eq!(a.resident_bytes, 450);
    let hit = 35.0 / 100.0; // (2,1) never routed, (0,3) 30, (1,0) 5 of 100
    assert!((a.expected_hit_rate.unwrap() - hit).abs() < 1e-12);
    // one byte short of the next expert stops the prefix there, even though a later, smaller one would fit
    let b = plan(449, u64::MAX, &p, &sizes, None);
    assert_eq!(b.resident, [(2, 1), (0, 3)]);
    assert_eq!(b.expected_hit_rate, None);
    // everything
    let all = plan(u64::MAX, u64::MAX, &p, &sizes, None);
    assert_eq!(all.resident.len(), 5);
    // host bytes: every expert of every layer, regardless of the ranking
    assert_eq!(a.host_bytes, 4 * (100 + 150 + 200));
    assert!(a.fits_host);
    assert!(!plan(10, 100, &p, &sizes, None).fits_host);
}

// covers S08-R011
#[test]
fn a_bigger_budget_keeps_a_superset_and_the_plan_is_deterministic() {
    let counts: Vec<u64> = (0..48 * 16).map(|i| (i * 2_654_435_761u64) % 97).collect();
    let p = Profile::from_counts(48, 16, 0, &counts);
    let mut prev: Option<strata_engine::expert_plan::Placement> = None;
    for budget in (0..60_000u64).step_by(997) {
        let a = plan(budget, u64::MAX, &p, &sizes, Some(&counts));
        assert_eq!(a, plan(budget, u64::MAX, &p, &sizes, Some(&counts)));
        assert!(a.resident_bytes <= budget);
        if let Some(q) = &prev {
            assert!(
                a.resident.starts_with(&q.resident),
                "nested as the budget grows"
            );
            assert!(a.expected_hit_rate >= q.expected_hit_rate);
        }
        prev = Some(a);
    }
}
