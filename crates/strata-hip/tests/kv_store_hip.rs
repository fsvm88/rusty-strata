//! S19-R126: a store in a cache buffer's own packing goes in and comes out as it is (`kv_write_store` /
//! `kv_read_store`), rows and scales bit for bit, including rows that re-packing would change (an int8 or 4-bit row
//! whose largest value is under the format's maximum); a store in another packing is re-packed as `kv_write` does; a
//! packed store whose rows and scales disagree is refused.
#![allow(missing_docs)]

mod common;
use common::hip_or_skip;
use strata_engine::attention::KvStore;
use strata_hip::KvSide;

struct Rng(u64);
impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 33) % n
    }
    fn scale(&mut self) -> f32 {
        0.001 + self.below(1000) as f32 * 1e-4
    }
}

fn bits(s: &KvStore) -> (u8, Vec<u32>) {
    let f = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    match s {
        KvStore::F32(v) => (0, f(v)),
        KvStore::F16(v) => (1, v.iter().map(|&x| u32::from(x)).collect()),
        KvStore::Int8 { q, scales } => (
            2,
            q.iter()
                .map(|&x| u32::from(x as u8))
                .chain(f(scales))
                .collect(),
        ),
        KvStore::Q4 { q, scales, row_len } => (
            3,
            std::iter::once(*row_len as u32)
                .chain(q.iter().map(|&x| u32::from(x)))
                .chain(f(scales))
                .collect(),
        ),
    }
}

// covers S19-R126
#[test]
fn a_store_in_the_buffers_own_packing_round_trips_as_it_is() {
    let Some(hip) = hip_or_skip() else { return };
    let (cells, nkv, hd) = (5usize, 2usize, 16usize);
    let rows = cells * nkv;
    let mut rng = Rng(0x5eed_0126);
    // int8 values within +-100 and 4-bit nibbles within 4..=12: re-packing would rescale both
    let int8 = KvStore::Int8 {
        q: (0..rows * hd)
            .map(|_| (rng.below(201) as i16 - 100) as i8)
            .collect(),
        scales: (0..rows).map(|_| rng.scale()).collect(),
    };
    let q4 = KvStore::Q4 {
        q: (0..rows * hd / 2)
            .map(|_| (4 + rng.below(9) as u8) | ((4 + rng.below(9) as u8) << 4))
            .collect(),
        scales: (0..rows).map(|_| rng.scale()).collect(),
        row_len: hd,
    };
    // f16 bit patterns of ordinary values
    let f16 = KvStore::F16(
        (0..rows * hd)
            .map(|_| 0x3000 + rng.below(0x1000) as u16)
            .collect(),
    );
    for (code, store) in [(1, &f16), (2, &int8), (3, &q4)] {
        hip.set_kv_format(code, code);
        for side in [KvSide::Keys, KvSide::Values] {
            let buf = hip.kv_cache_buffer(cells, nkv, hd, side).expect("cache");
            hip.kv_write_store(&buf, side, store, hd).expect("write");
            let back = hip.kv_read_store(&buf, cells, nkv, hd).expect("read");
            assert!(
                bits(&back) == bits(store),
                "code {code} {side:?}: the store comes back as it went in"
            );
            // re-packing the same values would not have kept int8 and 4-bit rows that stop short of the maximum
            if code >= 2 {
                hip.kv_write(&buf, side, &store.to_f32(), hd)
                    .expect("repack");
                let repacked = hip.kv_read_store(&buf, cells, nkv, hd).expect("read");
                assert!(
                    bits(&repacked) != bits(store),
                    "code {code}: the fixture rows are ones re-packing changes"
                );
            }
        }
    }
    // a store in another packing (f32 values into an int8 cache) is re-packed as `kv_write` packs them
    hip.set_kv_format(2, 2);
    let values = int8.to_f32();
    let a = hip
        .kv_cache_buffer(cells, nkv, hd, KvSide::Keys)
        .expect("cache");
    let b = hip
        .kv_cache_buffer(cells, nkv, hd, KvSide::Keys)
        .expect("cache");
    hip.kv_write_store(&a, KvSide::Keys, &KvStore::F32(values.clone()), hd)
        .expect("write f32");
    hip.kv_write(&b, KvSide::Keys, &values, hd).expect("repack");
    assert!(
        bits(&hip.kv_read_store(&a, cells, nkv, hd).expect("read"))
            == bits(&hip.kv_read_store(&b, cells, nkv, hd).expect("read")),
        "another packing goes through the re-packing"
    );
    // rows and scales that disagree are refused, not uploaded
    let short = KvStore::Int8 {
        q: vec![1; rows * hd],
        scales: vec![1.0; rows - 1],
    };
    assert!(hip.kv_write_store(&a, KvSide::Keys, &short, hd).is_err());
}
