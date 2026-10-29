//! Hostile-input harness (S01-R008, S01-R025; reused by the tokenizer and template tests, S02-R015, S03-R011).
//!
//! A small valid GGUF with every metadata type, an array, a nested array and three tensors (F32, Q8_0, a 3-D F32).
//! Its fields are found again by unique byte markers, so that a mutation can aim at one field. Everything is std only
//! and seeded: a fixed seed gives the same mutations on every machine, and every failure names its seed.
#![allow(dead_code, missing_docs)]

use std::panic::{AssertUnwindSafe, catch_unwind};

use strata_gguf::{GgufError, GgufFile, GgufSet};

use super::{T, V, write};

/// SplitMix64: a small seeded generator.
pub struct Prng(u64);

impl Prng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A value in `0..n` (`n` > 0).
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

/// The tensors of the base file: F32 `[4, 2]`, Q8_0 `[32, 2]` (one block per row), F32 `[2, 2, 2]`.
pub fn tensors() -> Vec<T> {
    vec![
        T {
            name: "t.a",
            dims: vec![4, 2],
            ty: 0,
            data: (0..32u8).collect(),
        },
        T {
            name: "t.b",
            dims: vec![32, 2],
            ty: 8,
            data: (0..68u8).collect(),
        },
        T {
            name: "t.c",
            dims: vec![2, 2, 2],
            ty: 0,
            data: (0..32u8).collect(),
        },
    ]
}

/// The base file (alignment 32). Its `general.alignment` key, marker string and marker array are findable.
pub fn base() -> Vec<u8> {
    let kv = [
        ("general.architecture", V::Str("hostile")),
        ("general.alignment", V::U32(32)),
        ("hostile.marker.string", V::Str("MARKSTR-0123")),
        (
            "hostile.marker.array",
            V::Arr(4, vec![V::U32(0xA1B2_C3D4), V::U32(7), V::U32(8)]),
        ),
        (
            "hostile.nested",
            V::Arr(9, vec![V::Arr(4, vec![V::U32(1)]), V::Arr(4, vec![])]),
        ),
        (
            "hostile.strings",
            V::Arr(8, vec![V::Str("alpha"), V::Str("beta")]),
        ),
        ("hostile.u64", V::U64(0x0123_4567_89AB_CDEF)),
        ("hostile.i64", V::I64(-9)),
        ("hostile.f64", V::F64(2.5)),
        ("hostile.bool", V::Bool(true)),
        ("hostile.u8", V::U8(200)),
        ("hostile.i8", V::I8(-3)),
        ("hostile.u16", V::U16(65000)),
        ("hostile.i16", V::I16(-300)),
        ("hostile.i32", V::I32(-70000)),
        ("hostile.f32", V::F32(1.5)),
    ];
    write(3, &kv, &tensors(), 32)
}

/// Where the fields of [`base`] are. Regions are `(start, end)` byte ranges.
#[derive(Debug, Clone, Copy)]
pub struct Layout {
    pub len: usize,
    pub header: (usize, usize),
    pub kv: (usize, usize),
    pub info: (usize, usize),
    pub data: (usize, usize),
    /// Length prefix of the marker string (u64).
    pub str_len: usize,
    /// Element type of the marker array (u32).
    pub arr_et: usize,
    /// Element count of the marker array (u64).
    pub arr_count: usize,
    /// Value of `general.alignment` (u32).
    pub align: usize,
    /// Dimension count of `t.b` (u32).
    pub t_nd: usize,
    /// First dimension of `t.b` (u64).
    pub t_dim0: usize,
    /// Type id of `t.b` (u32).
    pub t_type: usize,
    /// Offset of `t.b` (u64).
    pub t_offset: usize,
    /// Tensor count in the header (u64).
    pub n_tensors: usize,
    /// Metadata count in the header (u64).
    pub n_kv: usize,
}

fn find_unique(hay: &[u8], needle: &[u8], what: &str) -> usize {
    let hits: Vec<usize> = hay
        .windows(needle.len())
        .enumerate()
        .filter(|(_, w)| *w == needle)
        .map(|(i, _)| i)
        .collect();
    assert_eq!(
        hits.len(),
        1,
        "marker {what} must occur exactly once, found at {hits:?}"
    );
    hits[0]
}

fn lp(key: &str) -> Vec<u8> {
    [&(key.len() as u64).to_le_bytes()[..], key.as_bytes()].concat()
}

/// The field positions of a file built from [`base`] (or a copy of it with bytes changed, not moved).
pub fn layout(b: &[u8]) -> Layout {
    let str_len = find_unique(b, &lp("MARKSTR-0123"), "marker string");
    let arr = find_unique(
        b,
        &[
            &4u32.to_le_bytes()[..],
            &3u64.to_le_bytes()[..],
            &0xA1B2_C3D4u32.to_le_bytes()[..],
        ]
        .concat(),
        "marker array",
    );
    let align = find_unique(b, &lp("general.alignment"), "alignment key") + 8 + 17 + 4;
    let name_a = find_unique(b, &lp("t.a"), "tensor t.a");
    let name_b = find_unique(b, &lp("t.b"), "tensor t.b");
    let name_c = find_unique(b, &lp("t.c"), "tensor t.c");
    let t_nd = name_b + 8 + 3;
    let t_dim0 = t_nd + 4;
    let t_type = t_dim0 + 2 * 8;
    let t_offset = t_type + 4;
    let c_nd = name_c + 8 + 3;
    let c_type = c_nd + 4 + 3 * 8;
    let info_end = c_type + 4 + 8;
    let kv_end = name_a;
    let data_start = info_end.div_ceil(32) * 32;
    Layout {
        len: b.len(),
        header: (0, 24),
        kv: (24, kv_end),
        info: (kv_end, info_end),
        data: (data_start, b.len()),
        str_len,
        arr_et: arr,
        arr_count: arr + 4,
        align,
        t_nd,
        t_dim0,
        t_type,
        t_offset,
        n_tensors: 8,
        n_kv: 16,
    }
}

/// Every accessor the reader offers on `bytes`: the parse, each metadata value, each tensor's sizes, its data and a
/// slice at each end of its outer dimension, and the set-level calls. Returns the parse error when the file is
/// refused. An assertion here is a bug in the reader (for example a data length that differs from `n_bytes`).
pub fn touch(bytes: &[u8]) -> Option<GgufError> {
    let file = match GgufFile::from_bytes(bytes.to_vec()) {
        Ok(f) => f,
        Err(e) => return Some(e),
    };
    for (k, v) in file.metadata() {
        let _ = (k.len(), v.as_u64(), v.as_str());
    }
    for t in file.tensors() {
        let _ = (t.n_elements(), t.row_bytes());
        let nb = t.n_bytes();
        if let Ok(d) = file.tensor_data(t) {
            let nb = nb.expect("tensor_data is Ok only when n_bytes is");
            assert_eq!(d.len() as u64, nb, "tensor {}: data length", t.name);
            if let Some(&count) = t.dims.last()
                && count > 0
            {
                let chunk = nb / count;
                for index in [0, count - 1] {
                    let s = t
                        .slice_outer(d, index)
                        .unwrap_or_else(|e| panic!("tensor {}: slice {index}: {e}", t.name));
                    assert_eq!(s.len() as u64, chunk, "tensor {}: slice length", t.name);
                }
            }
        }
    }
    if let Ok(set) = GgufSet::from_bytes(bytes.to_vec()) {
        let _ = set.check_complete();
        let _ = set.model_id();
        let names: Vec<String> = set.tensor_names().map(str::to_owned).collect();
        for name in names {
            let _ = set.tensor_data(&name);
        }
    }
    None
}

/// Runs [`touch`] and turns a panic into a failure that names the seed, the iteration and the mutation.
pub fn check(seed: u64, iter: usize, what: &str, bytes: &[u8]) -> Option<GgufError> {
    match catch_unwind(AssertUnwindSafe(|| touch(bytes))) {
        Ok(refused) => refused,
        Err(payload) => {
            let msg = payload
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).to_owned()))
                .unwrap_or_default();
            panic!(
                "hostile input panicked: seed {seed:#x}, iteration {iter}, mutation: {what}: {msg}"
            );
        }
    }
}

/// Overwrites `width` little-endian bytes at `at` with `value`.
pub fn put(bytes: &mut [u8], at: usize, value: u64, width: usize) {
    bytes[at..at + width].copy_from_slice(&value.to_le_bytes()[..width]);
}

/// One random mutation inside `region`; returns a description for failure messages.
pub fn mutate_once(rng: &mut Prng, bytes: &mut [u8], region: (usize, usize)) -> String {
    let (start, end) = region;
    if start >= end || end > bytes.len() {
        return "no-op (empty region)".to_owned();
    }
    let at = start + rng.below(end - start);
    let old = bytes[at];
    match rng.below(4) {
        0 => {
            let x = 1 + rng.below(255) as u8;
            bytes[at] ^= x;
            format!("xor {x:#04x} at {at}")
        }
        1 => {
            let v = rng.next_u64() as u8;
            bytes[at] = v;
            format!("set {v:#04x} at {at} (was {old:#04x})")
        }
        2 => {
            bytes[at] = 0xFF;
            format!("set 0xff at {at}")
        }
        _ => {
            let bit = rng.below(8);
            bytes[at] ^= 1 << bit;
            format!("flip bit {bit} at {at}")
        }
    }
}

/// Arbitrary bytes in place of a field, sized and placed by the layout: the list the tests sweep.
pub fn field_values(len: usize) -> Vec<u64> {
    let l = len as u64;
    vec![
        0,
        1,
        2,
        3,
        7,
        8,
        31,
        33,
        1 << 20,
        1 << 32,
        1 << 40,
        1 << 63,
        u64::from(u32::MAX),
        u64::MAX,
        u64::MAX / 2,
        l,
        l + 1,
        l.saturating_sub(1),
        l * 8,
    ]
}
