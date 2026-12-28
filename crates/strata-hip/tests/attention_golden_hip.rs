//! Golden hashes of the HIP attention kernel (`k_attention`, decode and token-batched forms) over every variant the engines
//! launch: the head shapes of the real models (GQA groups 1, 4 and 8, head dims 64, 80 and 128), cell counts from 1 to
//! 2053 (1024 and above included), the f32, f16, int8, q4 and mixed KV formats, the sigmoid gate on and off, a cell list
//! (the QSA selection), token-batched rows, and the windowed ring plus host mirror.
//!
//! The outputs are FNV-1a hashed over their f32 bits. The golden value was recorded from the kernel before the
//! thread-parallel rewrite of its score and softmax passes, so a change in any output bit fails this test. It needs a
//! HIP device and is skipped otherwise.
#![allow(missing_docs)]
#![allow(unsafe_code)] // tests call the ADR 0060 unsafe boundary APIs with the documented contracts

mod common;
use common::{FNV_OFFSET, f32_bytes, hip_or_skip};
use strata_hip::{Buffer, Hip, KvSide};

/// The hash of the whole sweep, recorded from the pre-rewrite kernel (the pinned baseline). Re-recorded in hardening
/// pass 8: the softmax's `ggml_v_expf` constants had been transcribed as the shortest decimal literals, which round to
/// a different f32 than ggml's `0x1.715476p+0`/`0x1.573e2ep-5`; correcting them changes the last bit of some lanes.
const GOLDEN: u64 = 0x4d9e_22a0_5dd9_76eb;

const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// (query heads, kv heads, head dim): Qwen3-30B (32/4/128), a group of 4 (8/2/64) and a group of 1 with a head dim that
/// is not a multiple of 32 (4/4/80).
const SHAPES: [(usize, usize, usize); 3] = [(32, 4, 128), (8, 2, 64), (4, 4, 80)];
const CELLS: [usize; 8] = [1, 5, 8, 9, 37, 1024, 1027, 2053];
/// (keys, values) format codes: 0 f32, 1 f16, 2 int8, 3 q4.
const FORMATS: [(i32, i32); 5] = [(0, 0), (1, 1), (2, 2), (3, 3), (2, 3)];
const RING: usize = 100;

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn unit(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    fn floats(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.unit()).collect()
    }
}

fn fnv(h: &mut u64, bytes: &[u8]) {
    for b in bytes {
        *h ^= u64::from(*b);
        *h = h.wrapping_mul(FNV_PRIME);
    }
}

/// A cache of `cells` cells filled by one batched append of random keys and values in the current KV format.
fn filled_cache(hip: &Hip, rng: &mut Rng, cells: usize, nkv: usize, hd: usize) -> (Buffer, Buffer) {
    let kw = nkv * hd;
    let kb = hip
        .buffer(&f32_bytes(&rng.floats(cells * kw)))
        .expect("k rows");
    let vb = hip
        .buffer(&f32_bytes(&rng.floats(cells * kw)))
        .expect("v rows");
    let kc = hip
        .kv_cache_buffer(cells, nkv, hd, KvSide::Keys)
        .expect("k cache");
    let vc = hip
        .kv_cache_buffer(cells, nkv, hd, KvSide::Values)
        .expect("v cache");
    hip.kv_append_rows(&kb, &vb, &kc, &vc, nkv, hd, 0, cells)
        .expect("append");
    (kc, vc)
}

/// Decode attention for one token over `n` cells (or over the cell list `cells` when given).
fn single(
    hip: &Hip,
    rng: &mut Rng,
    shape: (usize, usize, usize),
    n: usize,
    gated: bool,
    listed: bool,
) -> Vec<u8> {
    let (nh, nkv, hd) = shape;
    let total = if listed { 2 * n + 1 } else { n };
    let (kc, vc) = filled_cache(hip, rng, total, nkv, hd);
    let q = hip.buffer(&f32_bytes(&rng.floats(nh * hd))).expect("q");
    let gate = gated.then(|| hip.buffer(&f32_bytes(&rng.floats(nh * hd))).expect("gate"));
    let cells = listed.then(|| {
        let idx: Vec<u8> = (0..n)
            .flat_map(|p| ((2 * p + 1) as i32).to_le_bytes())
            .collect();
        hip.buffer(&idx).expect("cells")
    });
    let sc = hip.alloc(nh * n.max(1) * 4).expect("scores");
    let out = hip.alloc(nh * hd * 4).expect("out");
    // SAFETY: when supplied, `cells` holds the `n` valid indices `2p + 1` into the `2n + 1`-cell caches; the wrapper
    // checks every buffer length.
    unsafe {
        hip.attention(
            &q,
            &kc,
            &vc,
            gate.as_ref(),
            cells.as_ref(),
            n,
            nh,
            nkv,
            hd,
            &sc,
            &out,
        )
        .expect("attention");
    }
    hip.download(&out, nh * hd * 4).expect("download")
}

/// Token-batched causal attention: row `r` attends `n + r` cells.
fn rows(hip: &Hip, rng: &mut Rng, shape: (usize, usize, usize), n: usize, gated: bool) -> Vec<u8> {
    let (nh, nkv, hd) = shape;
    let r = 3;
    let total = n + r;
    let (kc, vc) = filled_cache(hip, rng, total, nkv, hd);
    let q = hip.buffer(&f32_bytes(&rng.floats(r * nh * hd))).expect("q");
    let gate = gated.then(|| {
        hip.buffer(&f32_bytes(&rng.floats(r * nh * hd)))
            .expect("gate")
    });
    let stride = total;
    let sc = hip.alloc(r * nh * stride * 4).expect("scores");
    let out = hip.alloc(r * nh * hd * 4).expect("out");
    match gate.as_ref() {
        Some(g) => hip.attention_rows_gated(&q, &kc, &vc, g, n, nh, nkv, hd, &sc, stride, &out, r),
        None => hip.attention_rows(&q, &kc, &vc, n, nh, nkv, hd, &sc, stride, &out, r),
    }
    .expect("attention rows");
    hip.download(&out, r * nh * hd * 4).expect("download")
}

/// Windowed f32 attention: the newest `RING` cells in the ring, the older ones read from the host mirror.
fn windowed(hip: &Hip, rng: &mut Rng, shape: (usize, usize, usize), n: usize, r: usize) -> Vec<u8> {
    let (nh, nkv, hd) = shape;
    let kw = nkv * hd;
    let total = n + r;
    let k_all = hip
        .buffer(&f32_bytes(&rng.floats(total * kw)))
        .expect("k rows");
    let v_all = hip
        .buffer(&f32_bytes(&rng.floats(total * kw)))
        .expect("v rows");
    let kring = hip.alloc(RING * kw * 4).expect("k ring");
    let vring = hip.alloc(RING * kw * 4).expect("v ring");
    let khost = hip.alloc(total * kw * 4).expect("k host");
    let vhost = hip.alloc(total * kw * 4).expect("v host");
    hip.kv_append_rows_win(
        &k_all,
        &v_all,
        (&kring, &vring),
        (&khost, &vhost),
        nkv,
        hd,
        0,
        total,
        RING,
    )
    .expect("window append");
    let q = hip.buffer(&f32_bytes(&rng.floats(r * nh * hd))).expect("q");
    let stride = total;
    let sc = hip.alloc(r * nh * stride * 4).expect("scores");
    let out = hip.alloc(r * nh * hd * 4).expect("out");
    let win_start = total.saturating_sub(RING);
    hip.attention_rows_win(
        &q,
        &kring,
        &vring,
        (&khost, &vhost),
        RING,
        win_start,
        n,
        nh,
        nkv,
        hd,
        &sc,
        stride,
        &out,
        r,
    )
    .expect("window attention");
    hip.download(&out, r * nh * hd * 4).expect("download")
}

// covers S19-R129 (the two-heads-a-thread score phase keeps every hash)
#[test]
fn the_decode_and_chunk_attention_kernels_match_the_golden_hashes() {
    let Some(hip) = hip_or_skip() else { return };
    let mut rng = Rng(0x5eed_a77e_0000_0001);
    let mut total = FNV_OFFSET;
    let mut cases = 0usize;
    for shape in SHAPES {
        for n in CELLS {
            for (fk, fv) in FORMATS {
                hip.set_kv_format(fk, fv);
                for gated in [false, true] {
                    let mut h = FNV_OFFSET;
                    fnv(&mut h, &single(&hip, &mut rng, shape, n, gated, false));
                    fnv(&mut h, &single(&hip, &mut rng, shape, n, gated, true));
                    fnv(&mut h, &rows(&hip, &mut rng, shape, n, gated));
                    fnv(&mut total, &h.to_le_bytes());
                    cases += 3;
                }
            }
            hip.set_kv_format(0, 0);
            for r in [1, 3] {
                let mut h = FNV_OFFSET;
                fnv(&mut h, &windowed(&hip, &mut rng, shape, n, r));
                fnv(&mut total, &h.to_le_bytes());
                cases += 1;
            }
        }
    }
    eprintln!("attention golden: {cases} cases, total {total:016x}");
    assert_eq!(total, GOLDEN, "attention output bits changed");
}
