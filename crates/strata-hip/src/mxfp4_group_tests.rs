//! S27-R018: the grouped MXFP4 product takes buffers of exactly the size it needs and refuses each of them when it is short. Its
//! values are tested through the expert store (`tests/nemochonk_expert_cache.rs`).
use strata_testkit::require;

use crate::{Hip, HipError};

/// Six rows of three experts: a row alone, then a run of five, which is a group of four and one of one.
const EXPERTS: [usize; 6] = [0, 2, 2, 2, 2, 2];
/// Two blocks a row, three rows an expert.
const SHAPE: (usize, usize) = (64, 3);
const PER_EXPERT: usize = 2 * 17 * 3;
/// Bytes of the weights, the activation scales, the quants, the output and the table.
const SIZES: [usize; 5] = [3 * PER_EXPERT, 6 * 2 * 2, 6 * 64, 6 * 3 * 4, 3 * 12];

fn run(
    hip: &Hip,
    sizes: [usize; 5],
    per_expert: usize,
    shape: (usize, usize),
) -> Result<Vec<u8>, HipError> {
    let [w, xd, xq, y, table] = sizes.map(|n| hip.buffer(&vec![0x5A; n]).unwrap());
    // zero weights: any quants and scales give zeros
    hip.upload(&w, &vec![0; sizes[0]])?;
    let groups = hip.expert_groups(&EXPERTS, &table)?;
    hip.matvec_mxfp4_groups((&w, per_expert), (&xd, &xq), &y, shape, &groups)?;
    hip.download(&y, sizes[3])
}

// covers S27-R018
#[test]
fn a_grouped_product_refuses_a_buffer_that_is_too_short() {
    let Ok(hip) = Hip::open() else {
        require::missing("hip", "no HIP device");
        return;
    };
    // every output row is written, those of the rest of a run too
    assert_eq!(run(&hip, SIZES, PER_EXPERT, SHAPE).unwrap(), [0; 72]);
    let refused = |sizes, per_expert, shape, what: &str| {
        let r = run(&hip, sizes, per_expert, shape);
        assert!(matches!(r, Err(HipError::Invalid(_))), "{what}: {r:?}");
    };
    for (i, what) in ["weights", "scales", "quants", "output", "table"]
        .iter()
        .enumerate()
    {
        let mut sizes = SIZES;
        sizes[i] -= 1;
        refused(sizes, PER_EXPERT, SHAPE, what);
    }
    refused(SIZES, PER_EXPERT - 1, SHAPE, "bytes an expert");
    refused(SIZES, PER_EXPERT, (63, 3), "a row that is no whole blocks");
    refused(SIZES, PER_EXPERT, (usize::MAX - 31, 3), "a huge row");
    let table = hip.alloc(12).unwrap();
    let r = hip.expert_groups(&[], &table).map(|_| ());
    assert!(matches!(r, Err(HipError::Invalid(_))), "no rows: {r:?}");
}
