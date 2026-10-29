//! S10: prefix cache policy and warm-vs-cold exactness.
#![allow(missing_docs)]
mod common;

use strata_engine::model::Qwen35Moe;
use strata_engine::prefix_cache::PrefixCache;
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
