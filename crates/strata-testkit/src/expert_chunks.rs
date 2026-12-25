//! The expert store on the launches of a prompt chunk and of a token alone, against the scalar CPU kernel (S27-R016, S27-R018,
//! S27-R019): a kernel that computes several tokens of one expert together has a rest for most numbers of them, and has to put
//! every value back at the place of its item; the experts of a token alone all read one activation.
use std::collections::HashMap;
use std::sync::Arc;

use strata_engine::nemochonk::{RELU_CLAMP, relu_sq_clamped};
use strata_engine::offload::{BATCH_MAX, Experts, MatvecOffload, Stack};
use strata_engine::quant::quantize_q8_0;
use strata_engine::residency::StoreSize;
use strata_gguf::vecdot::vec_dot_q8_0_scalar;
use strata_gguf::{GgmlType, f16_to_f32};

use super::Rng;

/// Experts of a stack.
const N: usize = 40;
/// `(latent, hidden)`: blocks a row 1, 3, 8 and 27, on both sides of and between the multiples of eight, with rows that do not
/// fill a workgroup of 64, and the real shape, 24 and 128.
const SHAPES: [(usize, usize); 4] = [(32, 96), (96, 256), (256, 864), (768, 4096)];

/// `(expert, token)` of a launch, in the order the items have in the job.
type Items = Vec<(usize, usize)>;

/// [`N`] experts of `rows` x `cols` `MXFP4` values, any nibbles. The scale bytes are near 2^-9; some blocks have the denormal
/// scales 0 and 1, and 255, which adds nothing.
fn stack(r: &mut Rng, rows: usize, cols: usize) -> Vec<u8> {
    (0..N * rows * cols / 32)
        .flat_map(|b| {
            let mut block = [0u8; 17];
            block.fill_with(|| ((r.next() + 1.0) * 128.0) as u8);
            block[0] = match b % 31 {
                7 => 0,
                13 => 1,
                22 => 255,
                _ => 116 + block[0] % 6,
            };
            block
        })
        .collect()
}

/// `w` times the activation `x` with the scalar kernel, one row at a time.
fn product(w: &[u8], rows: usize, x: &[f32]) -> Vec<f32> {
    let blocks = quantize_q8_0(x);
    let d: Vec<f32> = blocks.iter().map(|b| f16_to_f32(b.d)).collect();
    let q: Vec<i8> = blocks.iter().flat_map(|b| b.qs).collect();
    w.chunks(w.len() / rows)
        .map(|row| vec_dot_q8_0_scalar(GgmlType::Mxfp4, row, &d, &q).unwrap())
        .collect()
}

/// Expert `first + i` for the `i`th of `counts` tokens. The items are listed by token, as the engine does, the experts of a token
/// in an order of their own.
fn spread(first: usize, counts: impl Iterator<Item = usize>) -> Items {
    let mut items: Items = counts
        .enumerate()
        .flat_map(|(i, k)| (0..k).map(move |j| (first + i, (i * 5 + j * 7) % BATCH_MAX)))
        .collect();
    items.sort_by_key(|&(e, t)| (t, (e * 23 + t * 11) % 41));
    items
}

/// Starts the name of a launch whose job has the activation of token 0 and no other, as in decode: every expert reads that one.
const ALONE: &str = "a token alone";

/// The launches, in turn on one store: later ones find what earlier ones left in the slots and buffers.
fn launches() -> Vec<(&'static str, Items)> {
    let token = |k: usize| (0..k).map(|e| ((e * 9 + 4) % N, 0)).collect::<Items>();
    vec![
        ("a token alone, 10 experts", token(10)),
        ("a token alone, one expert", token(1)),
        ("a token alone, 16 experts", token(16)),
        ("groups of 1 to 16", spread(0, 1..=16)),
        ("groups of 17 to 28", spread(20, 17..=28)),
        ("groups of 29 to 32", spread(2, 29..=32)),
        ("one item", token(1)),
        ("one token's 16", token(16)),
        ("17 experts, a token each", token(17)),
        ("one expert, every token", spread(33, 32..=32)),
        (
            "a full launch, 16 experts a token",
            spread(3, [32; 16].into_iter()),
        ),
        ("groups of 1 to 16 again", spread(0, 1..=16)),
        ("a token alone after a chunk, 7 experts", token(7)),
    ]
}

/// An offload with an expert store, and the store's size once it has slots.
pub type Subject = (Arc<dyn MatvecOffload>, Box<dyn Fn() -> Option<StoreSize>>);

/// The stores of the budgets that `make` is asked for, two for each shape of expert, give the scalar kernel's bits for every
/// item they take.
///
/// # Panics
/// When a value differs, or the device declines or fails a call.
pub fn check(make: &dyn Fn(u64) -> Subject) {
    for (latent, hidden) in SHAPES {
        let mut r = Rng(0x3d_81_55_e7 + latent as u64);
        let (ups, downs) = (stack(&mut r, hidden, latent), stack(&mut r, latent, hidden));
        let per = |w: &[u8]| w.len() / N;
        // one token's activation is so small that its scale is stored as zero, one is zero, one saturates the activation
        let x: Vec<f32> = (0..BATCH_MAX * latent)
            .map(|i| {
                let scale = match i / latent {
                    4 => 1e-9,
                    11 => 0.0,
                    19 => 3e4,
                    _ => 1.0,
                };
                r.next() * scale
            })
            .collect();
        let mut done: HashMap<(usize, usize), Vec<u32>> = HashMap::new();
        let mut want = |e: usize, t: usize| -> Vec<u32> {
            done.entry((e, t))
                .or_insert_with(|| {
                    let up = &ups[e * per(&ups)..][..per(&ups)];
                    let mut h = product(up, hidden, &x[t * latent..][..latent]);
                    relu_sq_clamped(&mut h);
                    let y = product(&downs[e * per(&downs)..][..per(&downs)], latent, &h);
                    assert!(y.iter().all(|v| v.is_finite()));
                    y.iter().map(|v| v.to_bits()).collect()
                })
                .clone()
        };
        // room for all of them, then a store that takes only some of a launch's experts
        let mut budget = 1 << 30;
        for slots in [N as u64, 5] {
            let (off, size) = make(budget);
            let mut hits = 0;
            for (what, items) in launches() {
                let at = format!("{latent} x {hidden}, {slots} slots, {what}");
                let (ids, token): (Vec<usize>, Vec<usize>) = items.iter().copied().unzip();
                let mk = |data, rows, cols| Stack {
                    data,
                    ty: GgmlType::Mxfp4,
                    rows,
                    cols,
                    n: N,
                };
                let tokens = if what.starts_with(ALONE) {
                    1
                } else {
                    BATCH_MAX
                };
                let job = Experts {
                    up: mk(&ups, hidden, latent),
                    down: mk(&downs, latent, hidden),
                    ids: &ids,
                    token: &token,
                    x: &x[..tokens * latent],
                    inv: 1.0 / RELU_CLAMP,
                    clamp: RELU_CLAMP,
                };
                let mut rest = Vec::new();
                let runs = off.experts(&job, &mut |held| rest.push(held.to_vec()));
                let (held, out) = runs.unwrap_or_else(|| panic!("{at}: declined"));
                assert_eq!(rest, std::slice::from_ref(&held), "{at}");
                let taken = held.iter().filter(|h| **h).count();
                assert!(slots < N as u64 || taken == ids.len(), "{at}: {taken} held");
                hits += taken;
                let out = out.unwrap_or_else(|| panic!("{at}: failed"));
                assert_eq!(out.len(), ids.len() * latent, "{at}");
                let bad: Vec<(usize, usize)> = (0..ids.len())
                    .filter(|&i| held[i])
                    .filter(|&i| {
                        let got = out[i * latent..][..latent].iter().map(|v| v.to_bits());
                        !got.eq(want(ids[i], token[i]))
                    })
                    .map(|i| items[i])
                    .collect();
                assert!(
                    bad.is_empty(),
                    "{at}: {} of {taken} items differ, first (expert, token) {:?}",
                    bad.len(),
                    &bad[..bad.len().min(6)]
                );
            }
            assert!(
                hits > 100,
                "{latent} x {hidden}, {slots} slots: {hits} held"
            );
            assert_eq!(off.stats().failed_calls, 0);
            let size = size().unwrap();
            let expected = if slots == 5 { 5..=5 } else { slots..=u64::MAX };
            assert!(expected.contains(&size.slots), "{size:?}");
            budget = size.scratch + 5 * size.per_expert;
        }
    }
}
