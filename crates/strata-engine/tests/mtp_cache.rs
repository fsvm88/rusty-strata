//! MTP draft cache: rollback to a position (S06-R017), front-only catch-up (S06-R014), and cell ordering errors.
#![allow(missing_docs)]

use strata_testkit as common;

use common::{MtpFixture, tiny_mtp_file, tiny_qwen4_file};
use strata_engine::model::ModelError;
use strata_engine::model4::Qwen4Exp;
use strata_engine::mtp::MtpDrafter;
use strata_gguf::GgufSet;

fn seq(seed: u64, n: usize) -> Vec<(Vec<f32>, u32)> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    };
    (0..n)
        .map(|_| {
            let r: Vec<f32> = (0..128).map(|_| next() * 1.5).collect();
            let t = ((next() + 1.0) * 47.0) as u32 % 96;
            (r, t)
        })
        .collect()
}

/// Runs `f` with a bound drafter over the tiny fixtures, then removes the temp files.
fn with_drafter<T>(tag: &str, f: impl FnOnce(&mut MtpDrafter<'_, '_>) -> T) -> T {
    let main_path = tiny_qwen4_file(tag, 23);
    let mtp_path = tiny_mtp_file(tag, 23, &MtpFixture::default());
    let main_set = GgufSet::open(&main_path).unwrap();
    let mtp_set = GgufSet::open(&mtp_path).unwrap();
    let main = Qwen4Exp::load(&main_set).unwrap();
    let mut d = MtpDrafter::load(&mtp_set, &main).unwrap();
    let out = f(&mut d);
    let _ = std::fs::remove_file(&main_path);
    let _ = std::fs::remove_file(&mtp_path);
    out
}

// covers S06-R017
#[test]
fn truncate_then_recompute_equals_a_fresh_build_bit_for_bit() {
    let a = seq(1, 6);
    let b = seq(2, 4);
    with_drafter("roll", |rolled| {
        for (pos, (r, t)) in a.iter().enumerate() {
            rolled.cell(pos as u32, r, *t).unwrap();
        }
        // rejected drafts: keep cells 0..3 of `a`, then continue with `b`
        rolled.truncate(3);
        assert_eq!(rolled.cells(), 3);
        let after: Vec<_> = b
            .iter()
            .enumerate()
            .map(|(i, (r, t))| rolled.cell(3 + i as u32, r, *t).unwrap())
            .collect();

        with_drafter("roll-fresh", |fresh| {
            for (pos, (r, t)) in a.iter().take(3).enumerate() {
                fresh.cell(pos as u32, r, *t).unwrap();
            }
            for (i, (r, t)) in b.iter().enumerate() {
                let want = fresh.cell(3 + i as u32, r, *t).unwrap();
                assert_eq!(after[i], want, "cell {} differs from a fresh build", 3 + i);
            }
        });
    });
}

// covers S06-R017
#[test]
fn truncate_to_the_current_count_or_more_is_a_noop() {
    let a = seq(4, 3);
    with_drafter("noop", |d| {
        for (pos, (r, t)) in a.iter().enumerate() {
            d.cell(pos as u32, r, *t).unwrap();
        }
        d.truncate(3);
        d.truncate(10);
        assert_eq!(d.cells(), 3);
    });
}

// covers S06-R014
#[test]
fn front_only_catch_up_leaves_the_same_cache_as_full_cells() {
    let a = seq(6, 5);
    let (r_last, t_last) = seq(7, 1).remove(0);
    with_drafter("front", |front_only| {
        for (pos, (r, t)) in a.iter().take(4).enumerate() {
            front_only.front(pos as u32, r, *t).unwrap();
        }
        assert_eq!(front_only.cells(), 4);
        let got = front_only.cell(4, &r_last, t_last).unwrap();
        with_drafter("front-full", |full| {
            for (pos, (r, t)) in a.iter().take(4).enumerate() {
                full.cell(pos as u32, r, *t).unwrap();
            }
            let want = full.cell(4, &r_last, t_last).unwrap();
            assert_eq!(
                got, want,
                "the cell after a front-only catch-up must equal the full-cell run"
            );
        });
    });
}

// covers S06-R014
#[test]
fn cells_must_be_appended_in_order_and_errors_leave_the_cache_alone() {
    let a = seq(8, 3);
    with_drafter("order", |d| {
        // a cell out of order is an error and does not change the count
        assert!(matches!(
            d.cell(1, &a[0].0, a[0].1),
            Err(ModelError::Mtp(_))
        ));
        assert_eq!(d.cells(), 0);
        d.cell(0, &a[0].0, a[0].1).unwrap();
        // a residual of the wrong size is an error and leaves the cache as it was
        assert!(matches!(
            d.cell(1, &a[1].0[..100], a[1].1),
            Err(ModelError::Mtp(_))
        ));
        assert_eq!(d.cells(), 1);
        // an out-of-vocabulary token is an error
        assert!(matches!(
            d.cell(1, &a[1].0, 96),
            Err(ModelError::BadToken(96))
        ));
        assert_eq!(d.cells(), 1);
        // the good sequence still continues from where it was
        let c1 = d.cell(1, &a[1].0, a[1].1).unwrap();
        assert!(c1.logits.iter().all(|v| v.is_finite()));
        d.cell(2, &a[2].0, a[2].1).unwrap();
        assert_eq!(d.cells(), 3);
    });
}
