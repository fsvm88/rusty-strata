//! `--cpu-set` placement (spec S13-R010, S14-R024): topology grouping, the named sets and the tune layouts.

use strata_cli::cpuset::{
    Domain, apply, default_layouts, domains_from, parse_cpu_list, placement, resolve,
};

/// 16 logical CPUs, 8 cores (cpu n and n+8 are siblings), two L3 domains of 4 cores: cores 0-3 and 4-7.
fn two_ccds() -> Vec<(String, String)> {
    (0..16usize)
        .map(|cpu| {
            let core = cpu % 8;
            let l3 = if core < 4 { "0-3,8-11" } else { "4-7,12-15" };
            (l3.to_owned(), format!("{core},{}", core + 8))
        })
        .collect()
}

// covers S14-R024
#[test]
fn cpu_lists_parse_and_bad_ones_are_refused() {
    assert_eq!(
        parse_cpu_list("0-3,8,10-11\n").unwrap(),
        vec![0, 1, 2, 3, 8, 10, 11]
    );
    assert_eq!(parse_cpu_list("").unwrap(), Vec::<usize>::new());
    for bad in ["3-1", "a", "1-", "0-99999"] {
        assert!(parse_cpu_list(bad).is_err(), "{bad}");
    }
}

// covers S14-R024
#[test]
fn domains_group_by_l3_with_one_cpu_per_core() {
    let d = domains_from(&two_ccds());
    assert_eq!(d.len(), 2);
    assert_eq!(d[0].cpus, vec![0, 1, 2, 3, 8, 9, 10, 11]);
    assert_eq!(d[0].cores, vec![0, 1, 2, 3]);
    assert_eq!(d[1].cores, vec![4, 5, 6, 7]);
    assert_eq!(resolve("ccd", &d).unwrap(), vec![0, 1, 2, 3]);
    assert_eq!(resolve("ccd-smt", &d).unwrap().len(), 8);
    assert!(resolve("nope", &d).unwrap_err().contains("ccd"));
    assert!(resolve("ccd", &[]).unwrap_err().contains("cache domains"));
}

// covers S14-R024
#[test]
fn tune_layouts_are_the_four_asked_for_and_degrade_without_domains() {
    let d = domains_from(&two_ccds());
    assert_eq!(
        default_layouts(&d, 16, Some(8)),
        vec![
            (4, Some("ccd".to_owned())),
            (8, Some("ccd-smt".to_owned())),
            (8, None),
            (16, None)
        ]
    );
    // one domain: its cores pinned against every thread unpinned
    assert_eq!(
        default_layouts(&d[..1], 16, Some(8)),
        vec![(4, Some("ccd".to_owned())), (16, None)]
    );
    // no topology
    assert_eq!(default_layouts(&[], 8, Some(4)), vec![(4, None), (8, None)]);
    assert_eq!(default_layouts(&[], 8, Some(8)), vec![(8, None)]);
    assert_eq!(default_layouts(&[], 8, None), vec![(8, None)]);
}

// covers S14-R024
#[test]
fn no_cpu_set_leaves_the_thread_count_alone() {
    assert_eq!(apply(Some("none"), Some(5)).unwrap(), Some(5));
    assert_eq!(apply(Some("none"), None).unwrap(), None);
    assert!(apply(Some("bogus"), None).is_err());
}

// covers S27-R015
#[test]
fn a_device_offload_defaults_to_three_quarters_of_the_cores_unpinned() {
    let domain = |first: usize, n: usize| strata_cli::cpuset::Domain {
        cpus: (first..first + n).collect(),
        cores: (first..first + n).collect(),
    };
    let two = [domain(0, 8), domain(8, 8)];
    assert_eq!(
        strata_cli::cpuset::offload_defaults(&two, None, None),
        (Some("none".into()), Some(12))
    );
    // covers S27-R024: with that default the side pool keeps the six threads it was measured with
    assert_eq!(strata_engine::threads::side_threads(12), 6);
    // any explicit choice is kept as it is
    assert_eq!(
        strata_cli::cpuset::offload_defaults(&two, Some("ccd"), None),
        (Some("ccd".into()), None)
    );
    assert_eq!(
        strata_cli::cpuset::offload_defaults(&two, None, Some(5)),
        (None, Some(5))
    );
    // too few cores to hold any back, or no topology: the usual default
    assert_eq!(
        strata_cli::cpuset::offload_defaults(&[domain(0, 2)], None, None),
        (None, None)
    );
    assert_eq!(
        strata_cli::cpuset::offload_defaults(&[], None, None),
        (None, None)
    );
}

// covers S13-R010
#[test]
fn nothing_is_pinned_unless_a_set_is_named() {
    let dom = |a: usize, b: usize| Domain {
        cpus: (a..b).collect(),
        cores: (a..b).collect(),
    };
    for domains in [vec![], vec![dom(0, 8)], vec![dom(0, 8), dom(8, 16)]] {
        for threads in [None, Some(4), Some(64)] {
            assert_eq!(placement(None, threads, &domains), Ok((None, threads)));
            assert_eq!(
                placement(Some("none"), threads, &domains),
                Ok((None, threads))
            );
        }
    }
    let two = [dom(0, 8), dom(8, 16)];
    assert_eq!(
        placement(Some("ccd"), None, &two),
        Ok((Some((0..8).collect()), Some(8)))
    );
    assert!(placement(Some("ccd"), Some(9), &two).is_err());
}
