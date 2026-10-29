//! S08-R012 (residency table: whole-map snapshots) and S08-R015 (replan after a fast-memory allocation failure, the
//! pure part). No GPU: the table is plain std, the replan is a pure function of a profile and sizes.
#![allow(missing_docs)]

use std::sync::Arc;

use strata_engine::expert_plan::{
    NOT_RESIDENT, Placement, Profile, ProfileError, ResidencyMap, ResidencyTable,
    replan_after_alloc_failure,
};

/// 4 layers x 8 experts, all 32 ranked, in a fixed permuted order (hottest first). 13 is coprime to 32.
fn ranked_profile() -> Profile {
    let ranked = (0..32usize)
        .map(|i| {
            let j = (i * 13) % 32;
            ((j / 8) as u16, (j % 8) as u16)
        })
        .collect();
    Profile {
        n_layers: 4,
        n_expert: 8,
        slots: 0,
        ranked,
    }
}

// covers S08-R012
#[test]
fn a_snapshot_taken_before_a_publish_never_changes() {
    let p = ranked_profile();
    let a = ResidencyMap::from_resident(4, 8, &p.ranked[..8]).unwrap();
    let b = ResidencyMap::from_resident(4, 8, &p.ranked[8..16]).unwrap();
    let table = ResidencyTable::new(a.clone());
    let before = table.snapshot();
    assert_eq!(*before, a);
    let previous = table.publish(b.clone());
    assert_eq!(*previous, a, "publish hands back the map it replaced");
    assert_eq!(
        *before, a,
        "a snapshot taken before the publish is unchanged"
    );
    let after = table.snapshot();
    assert_eq!(*after, b);
    assert!(!Arc::ptr_eq(&before, &after));
    let (l, e) = p.ranked[8];
    assert_eq!(after.slot(l, e), 0, "slot = position in the resident list");
    assert_eq!(before.slot(l, e), NOT_RESIDENT);
    // out-of-range experts are simply not resident
    assert_eq!(after.slot(99, 0), NOT_RESIDENT);
    assert_eq!(after.slot(0, 99), NOT_RESIDENT);
}

// covers S08-R012
#[test]
fn residency_maps_are_built_whole_and_refuse_bad_entries() {
    let m = ResidencyMap::from_resident(2, 3, &[(1, 2), (0, 0)]).unwrap();
    assert_eq!(
        (m.slot(1, 2), m.slot(0, 0), m.slot(0, 1)),
        (0, 1, NOT_RESIDENT)
    );
    assert_eq!(ResidencyMap::new(2, 3).slot(1, 2), NOT_RESIDENT);
    assert!(matches!(
        ResidencyMap::from_resident(2, 3, &[(2, 0)]),
        Err(ProfileError::Entry {
            index: 0,
            why: "outside the model"
        })
    ));
    assert!(matches!(
        ResidencyMap::from_resident(2, 3, &[(0, 1), (0, 1)]),
        Err(ProfileError::Entry {
            index: 1,
            why: "listed twice"
        })
    ));
}

// covers S08-R012
#[test]
fn readers_during_concurrent_publishes_only_ever_see_one_whole_map() {
    let p = ranked_profile();
    let a = ResidencyMap::from_resident(4, 8, &p.ranked[..8]).unwrap();
    let b = ResidencyMap::from_resident(4, 8, &p.ranked[8..16]).unwrap();
    let table = ResidencyTable::new(a.clone());
    const WRITES: usize = 4_000;
    const READS: usize = 20_000;
    // all six threads start together so the loops overlap
    let start = std::sync::Barrier::new(6);
    std::thread::scope(|s| {
        for _ in 0..2 {
            s.spawn(|| {
                start.wait();
                for i in 0..WRITES {
                    let next = if i % 2 == 0 { a.clone() } else { b.clone() };
                    table.publish(next);
                }
            });
        }
        for _ in 0..4 {
            s.spawn(|| {
                start.wait();
                let held = table.snapshot();
                let held_value = (*held).clone();
                for i in 0..READS {
                    let snap = table.snapshot();
                    assert!(
                        *snap == a || *snap == b,
                        "read {i} saw a mix of two residency maps"
                    );
                }
                assert_eq!(*held, held_value, "a held snapshot never changes");
            });
        }
    });
}

// covers S08-R015
#[test]
fn replanning_after_allocation_failures_halves_the_slots_down_to_all_host() {
    let p = ranked_profile();
    let sizes = |l: u16| 100 + 50 * u64::from(l); // sizes differ per layer, as in the Swift pack
    let counts: Vec<u64> = (0..32u64).map(|i| 1 + (i * 7) % 11).collect();
    let mut failed = 9usize; // a request that failed; the ranking has 32 experts
    let mut seen = Vec::new();
    let mut prev_rate = f64::INFINITY;
    loop {
        let r: Placement = replan_after_alloc_failure(&p, failed, u64::MAX, &sizes, Some(&counts));
        assert_eq!(r.resident.len(), failed / 2, "strictly fewer slots");
        assert_eq!(
            r.resident,
            p.ranked[..r.resident.len()],
            "still a ranking prefix"
        );
        let bytes: u64 = r.resident.iter().map(|&(l, _)| sizes(l)).sum();
        assert_eq!(r.resident_bytes, bytes, "bytes recomputed for the new set");
        let rate = r.expected_hit_rate.expect("counts were given");
        assert!(rate <= prev_rate, "fewer slots never raise the hit rate");
        prev_rate = rate;
        seen.push(r.resident.len());
        if r.resident.is_empty() {
            break;
        }
        failed = r.resident.len();
    }
    assert_eq!(seen, [4, 2, 1, 0]);

    // no slots at all: all-host; without routing counts there is no hit rate to report
    let host = replan_after_alloc_failure(&p, 0, 0, &sizes, None);
    assert!(host.resident.is_empty());
    assert_eq!(host.resident_bytes, 0);
    assert_eq!(host.expected_hit_rate, None);
    assert!(!host.fits_host, "host bytes exceed a zero host budget");
    // a single slot failing also lands on all-host
    assert!(
        replan_after_alloc_failure(&p, 1, u64::MAX, &sizes, None)
            .resident
            .is_empty()
    );
    // an absurd request is capped at the ranking, not a panic
    let huge = replan_after_alloc_failure(&p, usize::MAX, u64::MAX, &sizes, None);
    assert_eq!(huge.resident.len(), 32);
}
