//! S27-R018: the grouped MXFP4 product takes buffers of exactly the size it needs and refuses each of them when it is short. Its
//! values are tested through the expert store (`tests/nemochonk_expert_cache.rs`).
use strata_testkit::require;

use crate::batch::GROUP_ACTS;
use crate::{Hip, HipError};

/// Six rows of three experts: a row alone, then a run of five, which is a group of four and one of one.
const EXPERTS: [usize; 6] = [0, 2, 2, 2, 2, 2];
/// Two blocks a row, three rows an expert.
const SHAPE: (usize, usize) = (64, 3);
const PER_EXPERT: usize = 2 * 17 * 3;
/// Bytes of the weights, the activation scales, the quants, the output and the table.
const SIZES: [usize; 5] = [3 * PER_EXPERT, 6 * 2 * 2, 6 * 64, 6 * 3 * 4, 3 * 12];
/// The same for a group a row, all of them reading one activation.
const SIZES_ALONE: [usize; 5] = [3 * PER_EXPERT, 2 * 2, 64, 6 * 3 * 4, 6 * 12];

/// The product with groups of up to `acts` rows and the activations `x_stride` values apart.
fn run(
    hip: &Hip,
    sizes: [usize; 5],
    per_expert: usize,
    shape: (usize, usize),
    (acts, x_stride): (usize, usize),
) -> Result<Vec<u8>, HipError> {
    let [w, xd, xq, y, table] = sizes.map(|n| hip.buffer(&vec![0x5A; n]).unwrap());
    // zero weights: any quants and scales give zeros
    hip.upload(&w, &vec![0; sizes[0]])?;
    let groups = hip.expert_groups(&EXPERTS, acts, &table)?;
    hip.matvec_mxfp4_groups((&w, per_expert), (&xd, &xq), &y, shape, &groups, x_stride)?;
    hip.download(&y, sizes[3])
}

// covers S27-R018
#[test]
fn a_grouped_product_refuses_a_buffer_that_is_too_short() {
    let Ok(hip) = Hip::open() else {
        require::missing("hip", "no HIP device");
        return;
    };
    let refused = |sizes, per_expert, shape, form, what: &str| {
        let r = run(&hip, sizes, per_expert, shape, form);
        assert!(
            matches!(r, Err(HipError::Invalid(_))),
            "{what}, {form:?}: {r:?}"
        );
    };
    for (form, exact) in [((GROUP_ACTS, SHAPE.0), SIZES), ((1, 0), SIZES_ALONE)] {
        // every output row is written, those of the rest of a run too
        assert_eq!(run(&hip, exact, PER_EXPERT, SHAPE, form).unwrap(), [0; 72]);
        for (i, what) in ["weights", "scales", "quants", "output", "table"]
            .iter()
            .enumerate()
        {
            let mut sizes = exact;
            sizes[i] -= 1;
            refused(sizes, PER_EXPERT, SHAPE, form, what);
        }
        refused(exact, PER_EXPERT - 1, SHAPE, form, "bytes an expert");
        refused(exact, PER_EXPERT, (63, 3), form, "a row of no whole blocks");
        refused(exact, PER_EXPERT, (usize::MAX - 31, 3), form, "a huge row");
    }
    // a group a row with an activation each, as in `down`
    let own = [SIZES[0], SIZES[1], SIZES[2], SIZES[3], SIZES_ALONE[4]];
    assert_eq!(run(&hip, own, PER_EXPERT, SHAPE, (1, 64)).unwrap(), [0; 72]);
    refused(SIZES_ALONE, PER_EXPERT, SHAPE, (1, 64), "one activation");
    refused(own, PER_EXPERT, SHAPE, (GROUP_ACTS, 0), "groups on one");
    refused(own, PER_EXPERT, SHAPE, (1, 32), "another stride");
    refused(own, PER_EXPERT, SHAPE, (3, 64), "another group size");
    let table = hip.alloc(12).unwrap();
    let r = hip.expert_groups(&[], 1, &table).map(|_| ());
    assert!(matches!(r, Err(HipError::Invalid(_))), "no rows: {r:?}");
}
