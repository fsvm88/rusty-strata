//! S19-R122: the QSA indexer blocks a prompt chunk completes are pooled, normed and roped by two launches for the
//! whole chunk (`Hip::indexer_pool_chunk`) instead of four per block; the pooled store is bit-identical to the per-block
//! sequence (`indexer_pool`, `qk_norm_rope` at the block's first cell, `copy_at`), for chunks that complete no block,
//! one block, or many, at several ratios, with the rope table (the engine's `theta_scale`) and without it.
#![allow(missing_docs)]

mod common;
use common::{f32_bytes, hip_or_skip};
use strata_engine::rope::RopeScaling;
use strata_hip::{Buffer, Hip, f32_buffer};

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    fn unit(&mut self) -> f32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let v = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D);
        ((v >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn vec(&mut self, n: usize, amp: f32) -> Vec<f32> {
        (0..n).map(|_| self.unit() * amp).collect()
    }
}

const DIM: usize = 128;
const N_ROT: usize = 64;
const EPS: f32 = 1e-6;
const CELLS: usize = 301;

/// The per-block sequence the chunk path ran before: every completed block of cells `0..CELLS`, one at a time.
fn per_block(hip: &Hip, raw: &Buffer, gain: &Buffer, ratio: usize, theta: f32) -> Vec<u32> {
    let blocks = CELLS / ratio;
    let mean = f32_buffer(hip, DIM).unwrap();
    let one = f32_buffer(hip, DIM).unwrap();
    let pooled = f32_buffer(hip, (blocks + 1) * DIM).unwrap();
    for b in 0..blocks {
        let first = b * ratio;
        hip.indexer_pool(raw, first, ratio, DIM, &mean).unwrap();
        hip.qk_norm_rope(
            &mean,
            gain,
            1,
            DIM,
            N_ROT,
            EPS,
            first as u32,
            theta,
            None,
            &one,
        )
        .unwrap();
        hip.copy_at(&one, &pooled, b * DIM, DIM).unwrap();
    }
    let v = hip.download_f32(&pooled, blocks * DIM).unwrap();
    v.iter().map(|x| x.to_bits()).collect()
}

/// The same cells fed as prompt chunks of the given lengths.
fn chunked(
    hip: &Hip,
    raw: &Buffer,
    gain: &Buffer,
    ratio: usize,
    theta: f32,
    chunks: &[usize],
) -> Vec<u32> {
    let blocks = CELLS / ratio;
    let pooled = f32_buffer(hip, (blocks + 1) * DIM).unwrap();
    let mut pos0 = 0;
    let mut done = 0;
    for &n in chunks {
        done += hip
            .indexer_pool_chunk(raw, &pooled, pos0, n, ratio, DIM, gain, N_ROT, EPS, theta)
            .unwrap();
        pos0 += n;
    }
    assert_eq!(pos0, CELLS);
    assert_eq!(done, blocks, "every completed block pooled once");
    let v = hip.download_f32(&pooled, blocks * DIM).unwrap();
    v.iter().map(|x| x.to_bits()).collect()
}

// covers S19-R122
#[test]
fn chunk_pooling_equals_the_per_block_launches_bit_for_bit() {
    let Some(hip) = hip_or_skip() else {
        return;
    };
    let scaling = hip.resolve_rope(&RopeScaling::none()).unwrap();
    let engine_theta = (scaling.freq_base as f32).powf(-2.0 / N_ROT as f32);
    let mut r = Rng::new(11);
    let raw = hip.buffer(&f32_bytes(&r.vec(CELLS * DIM, 2.0))).unwrap();
    let gain = hip.buffer(&f32_bytes(&r.vec(DIM, 1.5))).unwrap();
    // chunk splits: one token at a time at the start (decode-like), chunks that complete no block, one, or many
    let splits: [&[usize]; 3] = [
        &[1, 1, 1, 1, 1, 2, 130, 1, 163],
        &[301],
        &[3, 64, 5, 200, 29],
    ];
    for ratio in [4, 3, 1] {
        for theta in [engine_theta, 0.93] {
            let want = per_block(&hip, &raw, &gain, ratio, theta);
            for chunks in splits {
                let got = chunked(&hip, &raw, &gain, ratio, theta, chunks);
                let first_diff = got.iter().zip(&want).position(|(a, b)| a != b);
                assert_eq!(
                    first_diff, None,
                    "ratio {ratio} theta {theta} chunks {chunks:?}"
                );
            }
        }
    }
    // a pooled store too short for the chunk's blocks is refused
    let short = f32_buffer(&hip, 4 * DIM).unwrap();
    assert!(
        hip.indexer_pool_chunk(&raw, &short, 0, 40, 4, DIM, &gain, N_ROT, EPS, engine_theta)
            .is_err()
    );
}
