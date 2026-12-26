//! S10: prefix cache policy and warm-vs-cold exactness.
#![allow(missing_docs)]
use strata_testkit as common;

use strata_engine::model::Qwen35Moe;
use strata_engine::prefix_cache::{PrefixCache, Role, eviction_victim};
use strata_gguf::GgufSet;

type Cache = PrefixCache<Vec<u32>>;

fn put(c: &mut Cache, ids: &[u32], logits: bool) {
    c.insert(
        ids.to_vec(),
        ids.to_vec(),
        logits.then(|| vec![1.0]),
        ids.len() * 4,
    );
}

// covers S10-R002
// covers S10-R003
#[test]
fn longest_matching_prefix_wins_and_equal_needs_logits() {
    let mut c = Cache::new(1 << 20, 8);
    put(&mut c, &[1, 2], false);
    put(&mut c, &[1, 2, 3, 4], false);
    put(&mut c, &[9, 9], true);
    let h = c.lookup(&[1, 2, 3, 4, 5, 6]).unwrap();
    assert_eq!(h.len, 4);
    assert_eq!(h.state, [1, 2, 3, 4]);
    assert!(h.logits.is_none());
    // a prompt equal to a checkpoint without logits falls back to the next shorter one
    assert_eq!(c.lookup(&[1, 2, 3, 4]).unwrap().len, 2);
    // with logits the full match is usable
    assert_eq!(c.lookup(&[9, 9]).unwrap().logits, Some(vec![1.0]));
    // not a prefix: miss (compared by token ids, not by overlap)
    assert!(c.lookup(&[1, 3, 3]).is_none());
    assert!(c.lookup(&[1]).is_none());
    assert!(c.lookup(&[]).is_none());
}

// covers S10-R010
#[test]
fn only_the_most_recent_snapshot_of_a_length_is_pinned() {
    let mut c = Cache::new(1 << 20, 3);
    put(&mut c, &[1, 2], false); // the deepest, protected as the chain's root position
    put(&mut c, &[3, 4, 5], false);
    put(&mut c, &[6, 7, 8], false);
    assert!(c.set_pin(Some(3)), "a snapshot at that length exists");
    // both length-3 snapshots qualify, but the request would mount through the most recently used one
    put(&mut c, &[9, 9, 9, 9], false); // over the cap: the older length-3 snapshot is the victim
    assert!(
        c.lookup(&[6, 7, 8, 9]).is_some(),
        "the pinned prefix survives"
    );
    assert!(
        c.lookup(&[3, 4, 5, 9]).is_none(),
        "the older same-length snapshot is the victim"
    );
    assert!(
        c.lookup(&[9, 9, 9, 9, 1]).is_some(),
        "the new snapshot was kept"
    );
}

// covers S10-R005
#[test]
fn memory_budget_and_entry_cap_evict_least_recently_used() {
    let mut c = Cache::new(100, 3);
    put(&mut c, &[1; 10], false); // 40 bytes
    put(&mut c, &[2; 10], false); // 40
    assert!(c.lookup(&[1; 11]).is_some()); // touch #1: #2 is now the oldest
    put(&mut c, &[3; 10], false); // 120 > 100: evicts #2
    assert_eq!(c.len(), 2);
    assert!(c.lookup(&[2; 11]).is_none());
    assert!(c.lookup(&[1; 11]).is_some() && c.lookup(&[3; 11]).is_some());
    assert!(c.bytes() <= 100);
    // an entry bigger than the whole budget is not stored (and nothing else is evicted for it)
    put(&mut c, &[7; 40], false);
    assert!(c.lookup(&[7; 41]).is_none());
    assert_eq!(c.len(), 2);
    // entry cap
    let mut c = Cache::new(1 << 20, 3);
    for i in 0..5 {
        put(&mut c, &[i, i], false);
    }
    assert_eq!(c.len(), 3);
    // inserting identical ids replaces
    put(&mut c, &[4, 4], true);
    assert_eq!(c.len(), 3);
    assert!(c.lookup(&[4, 4]).unwrap().logits.is_some());
    c.clear();
    assert_eq!((c.len(), c.bytes()), (0, 0));
}

const PROMPT: [u32; 12] = [5, 17, 3, 90, 41, 41, 8, 63, 2, 77, 30, 11];

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

// covers S10-R001
#[test]
fn resuming_from_a_cloned_state_is_bit_identical_to_a_cold_run() {
    for quantised in [false, true] {
        let path = common::tiny_model_file("pc", 11, quantised);
        let set = GgufSet::open(&path).unwrap();
        let m = Qwen35Moe::load(&set).unwrap();
        let mut cold = m.new_state();
        let cold_logits = m.forward_batch(&mut cold, &PROMPT).unwrap();
        for split in [1, 4, 7, 11] {
            let mut st = m.new_state();
            m.forward_batch(&mut st, &PROMPT[..split]).unwrap();
            let mut warm = st.clone(); // the cached checkpoint
            let warm_logits = m.forward_batch(&mut warm, &PROMPT[split..]).unwrap();
            assert_eq!(
                bits(&warm_logits),
                bits(&cold_logits),
                "split {split}, quantised {quantised}"
            );
            // the checkpoint itself is untouched by what ran after the clone
            assert_eq!(st.pos as usize, split);
            // and decoding on from both agrees
            let a = m.forward(&mut warm, 3, None).unwrap();
            let b = m.forward(&mut cold.clone(), 3, None).unwrap();
            assert_eq!(bits(&a), bits(&b));
        }
        assert!(cold.bytes() > 0);
        drop(m);
        drop(set);
        std::fs::remove_file(path).unwrap();
    }
}

// covers S10-R004
#[test]
fn latest_is_the_most_recent_snapshot_that_can_resume() {
    let mut c = Cache::new(1 << 20, 8);
    assert!(c.latest().is_none());
    put(&mut c, &[1, 2], true);
    put(&mut c, &[1, 2, 3], false); // newer, but no logits: cannot be saved as a session
    assert_eq!(c.latest().unwrap().0, [1, 2]);
    put(&mut c, &[9], true);
    assert_eq!(c.latest().unwrap().0, [9]);
}

// covers S10-R010
// The upstream `conv_cache_test.cpp` scenarios, verbatim: checkpoints are a prefix chain, stamps[0] is the root (the
// deepest point every request so far has shared), a stamp advances on creation, on landing on an existing length and
// on a mount. Index 0 is the root positionally in the upstream policy, so the flags never mark it.
#[test]
fn the_upstream_retention_policy_keeps_the_root_and_rotates_the_leaves() {
    // 1. one conversation over its budget: the oldest leaf leaves (the FIFO it was)
    let stamps = [1u64, 2, 3, 4, 5, 6, 7];
    assert_eq!(eviction_victim(&stamps, 6, None, None), 1);
    // 2. chat B mounts through the root long after it was created; its stamp stays ancient
    let stamps = [1u64, 100, 101, 102, 103, 104, 105];
    let v = eviction_victim(&stamps, 6, None, None);
    assert_eq!(v, 1, "the root's stale stamp never makes it the victim");
    assert_ne!(v, 0, "the root - the shared prefix - is never the victim");
    // 3. mounting checkpoint 1 moves its stamp; the rotation then takes the next leaf
    let stamped = [1u64, 8, 3, 4, 5, 6, 7];
    assert_eq!(eviction_victim(&stamped, 6, None, None), 2);
    // 4. a two-slot budget keeps root + newest; a one-slot budget has no pin at all
    let stamps = [1u64, 90, 91, 92];
    assert_eq!(eviction_victim(&stamps, 2, None, None), 1);
    assert_eq!(eviction_victim(&stamps, 1, None, None), 0);
    // 5. the policy is pure: the same stamps, the same victim, and ties go to the earlier index
    let stamps = [7u64, 3, 3, 5];
    assert_eq!(eviction_victim(&stamps, 4, None, None), 1);
    assert_eq!(eviction_victim(&stamps, 4, None, None), 1);
    // 6. --prompt-cache-tail: the tail checkpoint goes first; never the root, never the newest item
    let st = [1u64, 2, 3, 4, 5, 6, 7];
    let t2 = [false, false, false, true, false, false, false];
    assert_eq!(eviction_victim(&st, 6, Some(&t2), None), 3);
    let t3 = [false, false, false, false, false, false, true];
    assert_eq!(eviction_victim(&st, 6, Some(&t3), None), 1);
    let t4 = [true, false, false, false, false, false, false];
    assert_eq!(eviction_victim(&st, 6, Some(&t4), None), 1);
    assert_eq!(eviction_victim(&st, 6, None, None), 1);
    // 7. pin=N: a pinned shared prefix is never the victim, however stale its stamp
    let st = [1u64, 2, 30, 4, 5, 6, 7];
    let pin1 = [false, true, false, false, false, false, false];
    assert_eq!(eviction_victim(&st, 6, None, Some(&pin1)), 3);
    assert_eq!(eviction_victim(&st, 6, None, None), 1);
    let pin2 = [false, true, false, true, false, false, false];
    assert_eq!(eviction_victim(&st, 6, None, Some(&pin2)), 4);
    let tail3 = [false, false, false, true, false, false, false];
    assert_eq!(eviction_victim(&st, 6, Some(&tail3), Some(&pin2)), 4);
    let all = [false, true, true, true];
    let s4 = [1u64, 9, 3, 5];
    assert_eq!(eviction_victim(&s4, 4, None, Some(&all)), 2);
    assert_eq!(eviction_victim(&s4, 1, None, Some(&all)), 0);
    // a short parallel array reads as "not marked", like a short tail (it used to index past the end)
    assert_eq!(
        eviction_victim(&st, 6, None, Some(&[false])),
        eviction_victim(&st, 6, None, None)
    );
    assert_eq!(
        eviction_victim(&st, 6, Some(&[false]), Some(&[false])),
        eviction_victim(&st, 6, Some(&[false]), None)
    );
}

// covers S10-R010
#[test]
fn the_cache_keeps_the_root_and_the_pin_and_sheds_the_stale_tail_first() {
    // the root outlives arbitrarily many newer snapshots (upstream scenario 2 through the cache)
    let mut c = Cache::new(1 << 20, 3);
    c.insert_with(&[1, 2], &vec![1], None, 8, Role::ROOT);
    for i in 0..5u32 {
        c.insert(vec![1, 2, 3, 4, 5, 6 + i], vec![9], None, 8);
    }
    assert_eq!(c.len(), 3, "the entry cap holds");
    assert_eq!(
        c.lookup(&[1, 2, 3]).map(|h| h.len),
        Some(2),
        "the root survives every newer snapshot"
    );
    // a stale tail checkpoint leaves before the oldest plain one
    let mut c = Cache::new(1 << 20, 3);
    c.insert(vec![1, 2], vec![0], None, 8);
    c.insert_with(&[1, 2, 3, 4], &vec![1], None, 8, Role::TAIL);
    c.insert(vec![1, 2, 3, 4, 5, 6], vec![2], None, 8);
    c.insert(vec![7, 7, 7], vec![3], None, 8); // over the cap: the tail must go, not the oldest
    assert_eq!(
        c.lookup(&[1, 2, 3, 4]).map(|h| h.len),
        Some(2),
        "the tail went first"
    );
    assert_eq!(c.lookup(&[1, 2, 3, 4, 5, 6, 7, 8]).map(|h| h.len), Some(6));
    // a pinned prefix is the last to go; set_pin reports whether the length was found
    let mut c = Cache::new(1 << 20, 2);
    c.insert(vec![1, 2], vec![0], None, 8);
    c.insert(vec![1, 2, 3], vec![1], None, 8);
    assert!(!c.set_pin(Some(7)));
    assert!(c.set_pin(Some(2)));
    c.insert(vec![9, 9], vec![2], Some(vec![2.0]), 8);
    assert_eq!(
        c.lookup(&[1, 2, 3, 4]).map(|h| h.len),
        Some(2),
        "the pin survives and the unpinned longer snapshot goes"
    );
    assert!(c.lookup(&[9, 9]).is_some());
    // a mount advances the stamp: the next eviction takes a different leaf
    let mut c = Cache::new(1 << 20, 3);
    c.insert(vec![1], vec![0], None, 8);
    c.insert(vec![1, 2], vec![1], None, 8);
    c.insert(vec![1, 2, 3], vec![2], Some(vec![1.0]), 8);
    assert_eq!(c.lookup(&[1, 2, 3, 4]).map(|h| h.len), Some(3)); // mount: [1, 2, 3] stamp advances
    c.insert(vec![1, 2, 3, 4], vec![3], None, 8);
    assert_eq!(
        c.lookup(&[1, 2, 9]).map(|h| h.len),
        Some(1),
        "the untouched [1, 2] left, not the mounted [1, 2, 3]"
    );
    assert_eq!(c.lookup(&[1, 2, 3]).map(|h| h.len), Some(3));
    // a one-slot cache has no pin at all: the new snapshot replaces everything, root or not
    let mut c = Cache::new(1 << 20, 1);
    c.insert_with(&[1, 2], &vec![0], None, 8, Role::ROOT);
    c.insert(vec![3, 4], vec![1], None, 8);
    assert_eq!(
        c.lookup(&[1, 2, 3]).map(|h| h.len),
        None,
        "one slot keeps only the newest"
    );
    assert_eq!(c.lookup(&[3, 4, 5]).map(|h| h.len), Some(2));
}

/// A state that counts how often it is copied.
struct Counted(std::rc::Rc<std::cell::Cell<u32>>);

impl Clone for Counted {
    fn clone(&self) -> Self {
        self.0.set(self.0.get() + 1);
        Self(self.0.clone())
    }
}

// covers S10-R005: a state can be gigabytes, so a snapshot the cache will not keep is not copied either
#[test]
fn a_refused_snapshot_is_not_copied() {
    let copies = std::rc::Rc::new(std::cell::Cell::new(0));
    let state = Counted(copies.clone());
    let mut c = PrefixCache::new(100, 4);
    c.insert_with(&[1, 2], &state, None, 101, Role::ROOT);
    c.insert_checkpoint(&[1, 2], &state, Some(&[0.5]), 101, Role::PLAIN);
    c.insert_with(&[], &state, None, 1, Role::PLAIN);
    let mut off = PrefixCache::new(100, 0);
    off.insert_with(&[1, 2], &state, Some(&[0.5]), 1, Role::PLAIN);
    assert_eq!((copies.get(), c.len(), off.len()), (0, 0, 0));
    // one that just fits is kept, for one copy
    c.insert_with(&[1, 2], &state, None, 100, Role::ROOT);
    assert_eq!((copies.get(), c.len(), c.bytes()), (1, 1, 100));
}

// covers S10-R010: a refused snapshot takes no role from those in the cache and moves none of them
#[test]
fn a_refused_snapshot_leaves_the_others_as_they_were() {
    let mut c = Cache::new(24, 8);
    c.insert_with(&[1], &vec![1], None, 8, Role::ROOT);
    c.insert_with(&[2], &vec![2], None, 8, Role::PLAIN);
    c.insert_with(&[3], &vec![3], None, 8, Role::PLAIN);
    c.insert_with(&[4], &vec![4], None, 25, Role::ROOT);
    assert_eq!((c.len(), c.bytes()), (3, 24));
    // the root is still the first one, and the next to go is the oldest of the rest
    c.insert_with(&[5], &vec![5], None, 8, Role::PLAIN);
    assert!(c.lookup(&[1, 0]).is_some() && c.lookup(&[2, 0]).is_none());
    assert!(c.lookup(&[3, 0]).is_some() && c.lookup(&[5, 0]).is_some());
}

// covers S10-R003: the logits are for a prompt that ends where the snapshot does
#[test]
fn a_longer_prompt_gets_no_logits() {
    let mut c = Cache::new(1 << 20, 8);
    put(&mut c, &[1, 2], true);
    assert!(c.lookup(&[1, 2, 3]).unwrap().logits.is_none());
    assert_eq!(c.lookup(&[1, 2]).unwrap().logits, Some(vec![1.0]));
}
