//! The device routed-expert counters (S08-R013, opt-in): the counting kernel's indexing and its exact totals, checked
//! against a host histogram of the router's own ids (downloaded here, so the oracle is not the code under test). The
//! counters are per layer; a layer's counts never land in another layer's slice. Skips without a HIP device.
#![allow(missing_docs)]

use strata_hip::{Hip, RouteCounts};

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// xorshift64*: deterministic logits without a dependency.
fn logits(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            let u = s.wrapping_mul(0x2545_F491_4F6C_DD1D);
            ((u >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0
        })
        .collect()
}

// covers S08-R013
#[test]
fn the_counters_are_off_unless_asked_for_and_allocate_nothing() {
    if !Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let hip = Hip::open().expect("hip");
    assert!(!hip.route_counting(), "counting is off by default");
    assert!(
        RouteCounts::new(&hip, 3, 8).expect("new").is_none(),
        "off: no counters"
    );
    hip.set_route_counting(true);
    assert!(hip.route_counting());
    assert!(RouteCounts::new(&hip, 3, 8).expect("new").is_some());
}

// covers S08-R013
#[test]
fn the_device_counts_are_the_host_histogram_of_the_routed_ids_per_layer() {
    if !Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let hip = Hip::open().expect("hip");
    hip.set_route_counting(true);
    let (layers, n, k, rows) = (3usize, 8usize, 2usize, 5usize);
    let counts = RouteCounts::new(&hip, layers, n).expect("new").expect("on");
    assert_eq!(counts.n_expert(), n);
    // layer 1 takes a token batch of five rows; layer 2 takes one token (the per-token router); layer 0 takes nothing
    let lg = hip
        .buffer(&f32_bytes(&logits(7, rows * n)))
        .expect("logits");
    let probs = hip.alloc(rows * n * 4).expect("probs");
    let ids = hip.alloc(rows * k * 4).expect("ids");
    let wts = hip.alloc(rows * k * 4).expect("wts");
    hip.router_rows(&lg, n, k, true, &probs, &ids, &wts, rows)
        .expect("router rows");
    counts.note(&hip, 1, &ids, rows, k).expect("note rows");
    let host_ids = hip.download_i32(&ids, rows * k).expect("ids back");
    let mut want = vec![0u64; layers * n];
    for &id in &host_ids {
        assert!((0..n as i32).contains(&id), "the router picks in range");
        want[n + id as usize] += 1;
    }
    let lg1 = hip.buffer(&f32_bytes(&logits(9, n))).expect("logits 1");
    let ids1 = hip.alloc(k * 4).expect("ids 1");
    hip.router(&lg1, n, k, true, &probs, &ids1, &wts)
        .expect("router");
    counts.note(&hip, 2, &ids1, 1, k).expect("note one");
    for id in hip.download_i32(&ids1, k).expect("ids 1 back") {
        want[2 * n + id as usize] += 1;
    }
    let got = counts.take(&hip).expect("take");
    assert_eq!(got, want, "per (layer, expert) counts");
    assert_eq!(
        got.iter().sum::<u64>(),
        ((rows + 1) * k) as u64,
        "every routed use counted once"
    );
    assert!(
        got[n..2 * n].iter().filter(|&&c| c > 0).count() >= 2,
        "non-vacuous: more than one expert of layer 1 was routed"
    );
    // taking zeroes the counters: a second take sees nothing new
    assert!(counts.take(&hip).expect("take 2").iter().all(|&c| c == 0));
}
