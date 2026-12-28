//! S11-R017: `Hip::group_build` sorts a prompt chunk's (token, slot) pairs by expert, stably, and cuts each expert's run
//! into tiles of at most 16 pairs; the pair table and the tiles equal a host reference for even, skewed and sparse
//! routings, ids outside the experts (pairs another device serves) skipped.
#![allow(missing_docs)]
#![allow(unsafe_code)] // tests call the ADR 0060 unsafe boundary APIs with the documented contracts

mod common;
use common::hip_or_skip;
use strata_hip::Hip;

struct Rng(u64);
impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 33) as usize % n
    }
}

/// The host reference: the pairs of expert 0, then 1, ..., each in increasing order, and the tiles of every run.
fn reference(ids: &[i32], experts: usize) -> (Vec<i32>, Vec<[i32; 3]>) {
    let (mut perm, mut tiles) = (Vec::new(), Vec::new());
    for e in 0..experts {
        let run: Vec<i32> = (0..ids.len())
            .filter(|&p| ids[p] == e as i32)
            .map(|p| p as i32)
            .collect();
        for st in (0..run.len()).step_by(16) {
            tiles.push([
                e as i32,
                (perm.len() + st) as i32,
                (run.len() - st).min(16) as i32,
            ]);
        }
        perm.extend(run);
    }
    (perm, tiles)
}

fn i32s(b: &[u8]) -> Vec<i32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| i32::from_le_bytes(*c))
        .collect()
}

// covers S11-R017
#[test]
fn the_pair_table_and_tiles_equal_the_host_reference() {
    let Some(hip) = hip_or_skip() else { return };
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    // (pairs, experts, routing): even over every expert, skewed to a few, sparse, ids past the experts or negative
    for (case, (n_pairs, experts, kind)) in [
        (16384usize, 256usize, 0u8),
        (16376, 256, 1),
        (24, 256, 0),
        (8 * 2051, 512, 2),
        (8 * 1003, 128, 3),
        (1, 8, 0),
    ]
    .into_iter()
    .enumerate()
    {
        let ids: Vec<i32> = (0..n_pairs)
            .map(|p| match kind {
                // a few hot experts take most pairs
                1 if rng.below(4) != 0 => rng.below(5) as i32,
                // every 7th expert only
                2 => (rng.below(experts / 7) * 7) as i32,
                // some pairs routed elsewhere: -1 or an id past the experts
                3 if p % 5 == 0 => -1,
                3 if p % 11 == 0 => experts as i32 + 3,
                _ => rng.below(experts) as i32,
            })
            .collect();
        let max_tiles = Hip::group_max_tiles(n_pairs, experts);
        let bytes: Vec<u8> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
        let dev_ids = hip.buffer(&bytes).expect("ids");
        let perm = hip.alloc(n_pairs * 4).expect("perm");
        let tiles = hip.alloc(Hip::group_tile_bytes(max_tiles)).expect("tiles");
        let n_tiles = hip.alloc(4).expect("n_tiles");
        hip.group_build(&dev_ids, n_pairs, experts, &perm, &tiles, &n_tiles)
            .expect("group_build");
        let (want_perm, want_tiles) = reference(&ids, experts);
        let n = i32s(&hip.download(&n_tiles, 4).expect("n"))[0] as usize;
        let got_tiles: Vec<[i32; 3]> = i32s(&hip.download(&tiles, n * 12).expect("tiles"))
            .chunks(3)
            .map(|c| [c[0], c[1], c[2]])
            .collect();
        let got_perm = i32s(&hip.download(&perm, want_perm.len() * 4).expect("perm"));
        assert_eq!(got_tiles, want_tiles, "case {case}: tiles");
        assert_eq!(got_perm, want_perm, "case {case}: pair table");
    }
}

/// Timing probe, not a check (`--ignored --nocapture`): the grouped Q5_K gate and Q6_K down launches of one 2,048-row chunk
/// at the Qwen4-35B-A3B expert shapes (2,048 x 512 and 512 x 2,048, 256 experts all resident, 8 used), 10 launches each,
/// with a fold of the outputs (the same fold whatever the tile size, as every pair's value is). `PROBE_TOKENS` sets the
/// chunk height; `PROBE_SKEW=1` routes half the pairs to 44 hot experts (the measured skew: the top 17% of the experts take
/// about half the selections), more partial tiles than an even routing.
#[test]
#[ignore = "timing probe"]
fn probe_grouped_matrix_core_time() {
    use common::{Rng as KRng, kquant_rows};
    use strata_gguf::GgmlType;
    use strata_hip::{f32_buffer, f32_buffer_of};
    let Some(hip) = hip_or_skip() else { return };
    let tokens = std::env::var("PROBE_TOKENS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2048usize);
    let skew = std::env::var("PROBE_SKEW").is_ok_and(|v| v == "1");
    let (e, ff, ne, used) = (2048usize, 512usize, 256usize, 8usize);
    let n_pairs = tokens * used;
    let mut rng = Rng(0x7e57_9a1d);
    let ids: Vec<i32> = (0..n_pairs)
        .map(|_| {
            if skew && rng.below(2) == 0 {
                rng.below(44) as i32
            } else {
                rng.below(ne) as i32
            }
        })
        .collect();
    let bytes: Vec<u8> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
    let dev_ids = hip.buffer(&bytes).expect("ids");
    let max_tiles = Hip::group_max_tiles(n_pairs, ne);
    let perm = hip.alloc(n_pairs * 4).expect("perm");
    let tiles = hip.alloc(Hip::group_tile_bytes(max_tiles)).expect("tiles");
    let n_tiles = hip.alloc(4).expect("n_tiles");
    hip.group_build(&dev_ids, n_pairs, ne, &perm, &tiles, &n_tiles)
        .expect("group_build");
    let mut kr = KRng::new(0x51);
    for (kind, cols, rows, x_div) in [(GgmlType::Q5K, e, ff, used), (GgmlType::Q6K, ff, e, 1)] {
        let data = kquant_rows(&mut kr, kind, rows * ne, cols, 0.05);
        let per = data.len() / ne;
        let w = hip.buffer(&data).expect("weights");
        let n_rows = n_pairs.div_ceil(x_div);
        let x: Vec<f32> = (0..n_rows * cols).map(|_| kr.unit() * 2.0).collect();
        let xb = f32_buffer_of(&hip, &x).expect("x");
        let xq = hip.alloc(Hip::q8_1_rows_bytes(cols, n_rows)).expect("xq");
        hip.quantize_q8_1(&xb, &xq, cols, n_rows).expect("q8_1");
        let y = f32_buffer(&hip, n_pairs * rows).expect("y");
        let launch = || {
            // SAFETY: `perm`/`tiles`/`n_tiles` were just written by `group_build` for these ids (out-of-range test
            // ids are skipped by the kernel), `w` holds the experts `per` bytes apart, and the activation/output
            // buffers hold `n_pairs` rows.
            unsafe {
                hip.mmvq_grouped(
                    kind,
                    &w,
                    per,
                    &xq,
                    x_div,
                    &y,
                    (cols, rows),
                    (&perm, &tiles, &n_tiles),
                    max_tiles,
                    None,
                )
                .expect("grouped");
            }
        };
        // a second of launches first: a short run otherwise times the card before its clocks ramp up (1.7x slower)
        let warm = std::time::Instant::now();
        while warm.elapsed().as_secs_f64() < 1.0 {
            launch();
            hip.sync().expect("sync");
        }
        let t0 = std::time::Instant::now();
        for _ in 0..10 {
            launch();
        }
        hip.sync().expect("sync");
        let ms = t0.elapsed().as_secs_f64() * 1e3 / 10.0;
        let o = hip.download_f32(&y, n_pairs * rows).expect("y");
        let h = o
            .iter()
            .fold(0u64, |a, v| a.rotate_left(5) ^ u64::from(v.to_bits()));
        eprintln!(
            "{} {cols}x{rows}, {tokens} tokens{}: {ms:.3} ms a launch; output fold {h:016x}",
            kind.name(),
            if skew { ", skewed" } else { "" }
        );
    }
}
