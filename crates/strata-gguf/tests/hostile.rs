//! Hostile input to the GGUF reader: truncations, seeded damage and hostile counts must give a typed error or a
//! readable file, never a panic (S01-R008), and a count must not reserve memory the file cannot back (S01-R025).
//! Offsets must be aligned (S01-R004). The harness is in `common/hostile.rs`; every failure names its seed.
//!
//! The allocation bound is a construction argument, not a measurement: the reader refuses a count before reserving
//! for it, and reserves exactly only for fixed-size elements. Measuring it would need a counting global allocator,
//! which needs `unsafe` that this crate does not allow in tests.
#![allow(missing_docs)]
mod common;

use common::hostile::{Prng, base, check, field_values, layout, mutate_once, put};
use common::{T, V, write};
use strata_gguf::{GgufError, GgufFile, GgufSet};

/// Fixed seeds: a failure reproduces from the seed named in its message.
const SEEDS: [u64; 4] = [0x5EED_0001, 0x5EED_0002, 0xC0FF_EE00, 0x0BAD_F00D];
const ITERATIONS: usize = 1500;

// covers S01-R008
#[test]
fn truncation_at_every_offset_is_refused_or_read_within_bounds() {
    let good = base();
    let lay = layout(&good);
    assert!(
        check(0, 0, "untruncated", &good).is_none(),
        "the base file is valid"
    );
    for n in 0..good.len() {
        let refused = check(
            0,
            n,
            &format!("truncate to {n} of {}", good.len()),
            &good[..n],
        );
        if n < lay.info.1 {
            assert!(
                refused.is_some(),
                "cut at {n}, inside the directory, must be refused"
            );
        } else {
            // the directory is whole and the data is not (the padding before the data section included): the
            // parser accepts the file and the set-level check (S16-R005) must refuse it
            assert!(refused.is_none(), "cut at {n}, after the directory, parses");
            let set = GgufSet::from_bytes(good[..n].to_vec()).expect("the directory parses");
            assert!(
                set.check_complete().is_err(),
                "cut at {n} must fail check_complete"
            );
        }
    }
}

// covers S01-R008
// covers S01-R025
#[test]
fn random_damage_in_every_region_is_refused_or_read_within_bounds() {
    let good = base();
    let lay = layout(&good);
    let regions = [
        ("header", lay.header),
        ("metadata", lay.kv),
        ("tensor info", lay.info),
        ("data", lay.data),
        ("whole file", (0, lay.len)),
    ];
    for seed in SEEDS {
        let mut rng = Prng::new(seed);
        for iter in 0..ITERATIONS {
            let mut bytes = good.clone();
            let mut what = Vec::new();
            for _ in 0..1 + rng.below(4) {
                let (name, region) = regions[rng.below(regions.len())];
                what.push(format!(
                    "{name}: {}",
                    mutate_once(&mut rng, &mut bytes, region)
                ));
            }
            check(seed, iter, &what.join("; "), &bytes);
        }
    }
}

// covers S01-R008
// covers S01-R025
#[test]
fn every_count_length_and_offset_field_at_hostile_values_is_refused_or_read_within_bounds() {
    let good = base();
    let lay = layout(&good);
    let fields = [
        ("n_tensors", lay.n_tensors, 8),
        ("n_kv", lay.n_kv, 8),
        ("string length", lay.str_len, 8),
        ("array element type", lay.arr_et, 4),
        ("array count", lay.arr_count, 8),
        ("general.alignment", lay.align, 4),
        ("tensor dims count", lay.t_nd, 4),
        ("tensor dims[0]", lay.t_dim0, 8),
        ("tensor type", lay.t_type, 4),
        ("tensor offset", lay.t_offset, 8),
    ];
    let values = field_values(good.len());
    for (name, at, width) in fields {
        for (i, &v) in values.iter().enumerate() {
            let mut bytes = good.clone();
            put(&mut bytes, at, v, width);
            check(0, i, &format!("{name} := {v:#x} ({width} bytes)"), &bytes);
        }
    }
}

// covers S01-R008
// covers S01-R025
#[test]
fn hostile_counts_and_lengths_get_their_typed_errors() {
    let good = base();
    let lay = layout(&good);
    let refused = |at: usize, v: u64, width: usize| {
        let mut b = good.clone();
        put(&mut b, at, v, width);
        check(0, 0, &format!("field at {at} := {v:#x}"), &b)
    };
    assert!(matches!(
        refused(lay.n_tensors, u64::MAX, 8),
        Some(GgufError::BadCount { what: "tensor", .. })
    ));
    assert!(matches!(
        refused(lay.n_kv, u64::MAX, 8),
        Some(GgufError::BadCount {
            what: "metadata key",
            ..
        })
    ));
    assert!(matches!(
        refused(lay.arr_count, u64::MAX, 8),
        Some(GgufError::BadCount {
            what: "array element",
            ..
        })
    ));
    // a u32 array claiming more elements than the rest of the file has bytes for
    assert!(matches!(
        refused(lay.arr_count, good.len() as u64, 8),
        Some(GgufError::BadCount {
            what: "array element",
            ..
        })
    ));
    assert!(matches!(
        refused(lay.str_len, u64::MAX, 8),
        Some(GgufError::Truncated { .. })
    ));
    assert!(matches!(
        refused(lay.t_nd, u64::from(u32::MAX), 4),
        Some(GgufError::BadCount {
            what: "tensor dimension",
            ..
        })
    ));
    assert!(matches!(
        refused(lay.align, 0, 4),
        Some(GgufError::BadAlignment(0))
    ));
    assert!(matches!(
        refused(lay.t_offset, u64::MAX, 8),
        Some(GgufError::MisalignedOffset { .. })
    ));
    assert!(matches!(
        refused(lay.t_offset, 1, 8),
        Some(GgufError::MisalignedOffset { offset: 1, .. })
    ));
    // dims[0] of Q8_0 that is not a whole number of blocks: the directory parses, the tensor is refused
    let mut b = good.clone();
    put(&mut b, lay.t_dim0, u64::MAX, 8);
    let f = GgufFile::from_bytes(b).expect("the directory parses");
    let t = f.tensor("t.b").expect("t.b");
    assert!(t.n_bytes().is_err());
    assert!(f.tensor_data(t).is_err());
    // an aligned offset past the end of the file parses and is refused when read
    let mut b = good.clone();
    put(&mut b, lay.t_offset, 1 << 40, 8);
    let f = GgufFile::from_bytes(b).expect("an aligned offset parses");
    let t = f.tensor("t.b").expect("t.b");
    assert!(matches!(
        f.tensor_data(t),
        Err(GgufError::DataOutOfRange { .. })
    ));
}

// covers S01-R008
#[test]
fn a_tensor_with_no_dimensions_is_an_error_not_a_panic() {
    let bytes = write(
        3,
        &[],
        &[T {
            name: "t.none",
            dims: vec![],
            ty: 0,
            data: vec![],
        }],
        32,
    );
    let f = GgufFile::from_bytes(bytes.clone())
        .expect("a zero dimension count is a valid directory entry");
    let t = f.tensor("t.none").expect("t.none");
    assert!(t.n_bytes().is_err(), "no dims has no size");
    assert!(f.tensor_data(t).is_err());
    assert!(check(0, 0, "no dims", &bytes).is_none());
}

// covers S01-R008
#[test]
fn overflowing_dimensions_are_errors_not_panics() {
    for dims in [
        vec![u64::MAX, 2],
        vec![1 << 32, 1 << 32],
        vec![2, u64::MAX],
        vec![1, 1 << 62, 4],
    ] {
        let bytes = write(
            3,
            &[],
            &[T {
                name: "t.big",
                dims: dims.clone(),
                ty: 0,
                data: vec![],
            }],
            32,
        );
        let f = GgufFile::from_bytes(bytes.clone()).expect("the directory parses");
        let t = f.tensor("t.big").expect("t.big");
        assert!(t.n_bytes().is_err(), "{dims:?}");
        assert!(f.tensor_data(t).is_err(), "{dims:?}");
        assert!(check(0, 0, &format!("dims {dims:?}"), &bytes).is_none());
    }
}

// covers S01-R025
#[test]
fn an_array_count_past_the_cap_is_refused_even_when_the_file_is_large_enough() {
    // a u8 array of one element, then the count patched to 2^24 + 1 and 16 MiB of bytes appended: the file holds
    // the elements, so only the cap (S01-R025) can refuse it
    let mut bytes = write(3, &[("arr", V::Arr(0, vec![V::U8(0x5A)]))], &[], 32);
    let pat = [
        &0u32.to_le_bytes()[..],
        &1u64.to_le_bytes()[..],
        &[0x5A][..],
    ]
    .concat();
    let at = bytes
        .windows(pat.len())
        .position(|w| w == pat.as_slice())
        .expect("the array is in the file")
        + 4;
    put(&mut bytes, at, (1 << 24) + 1, 8);
    bytes.extend(vec![0u8; 1 << 24]);
    assert!(matches!(
        check(0, 0, "array count 2^24 + 1 in a 16 MiB tail", &bytes),
        Some(GgufError::BadCount { what: "array element", count }) if count == (1 << 24) + 1
    ));
}

// covers S01-R025
#[test]
fn an_array_count_the_rest_of_the_file_cannot_back_is_refused_before_reading_elements() {
    // u32 elements: a count of (rest of file) / 4 + 1 cannot be satisfied, whatever the elements hold
    let good = base();
    let lay = layout(&good);
    let rest = (good.len() - lay.arr_et - 4 - 8) as u64;
    let mut bytes = good.clone();
    put(&mut bytes, lay.arr_count, rest / 4 + 1, 8);
    assert!(matches!(
        check(0, 0, "u32 array one past what the file holds", &bytes),
        Some(GgufError::BadCount {
            what: "array element",
            ..
        })
    ));
}

// covers S01-R004
#[test]
fn a_non_integer_alignment_is_an_error_not_the_default() {
    let good = base();
    let lay = layout(&good);
    let mut b = good.clone();
    // the value-type field sits just before the u32 alignment value (key length prefix + key + type)
    put(&mut b, lay.align - 4, 6, 4); // F32
    put(&mut b, lay.align, u64::from(64.0f32.to_bits()), 4);
    assert!(
        matches!(GgufFile::from_bytes(b), Err(GgufError::BadAlignmentKey)),
        "a float alignment must not silently become 32"
    );
}

// covers S01-R004
#[test]
fn a_non_power_of_two_alignment_is_an_error() {
    let good = base();
    let lay = layout(&good);
    let mut b = good.clone();
    put(&mut b, lay.align, 48, 4);
    assert!(matches!(
        GgufFile::from_bytes(b),
        Err(GgufError::BadAlignment(48))
    ));
}

// covers S01-R008
#[test]
fn an_empty_array_with_an_unknown_element_type_is_an_error() {
    let good = base();
    let lay = layout(&good);
    let mut b = good.clone();
    put(&mut b, lay.arr_et, 13, 4);
    put(&mut b, lay.arr_count, 0, 8);
    assert!(matches!(
        GgufFile::from_bytes(b),
        Err(GgufError::UnknownValueType(13))
    ));
}

// covers S01-R008
#[test]
fn a_one_dimensional_quantised_tensor_has_no_outer_slice() {
    let t = strata_gguf::TensorInfo {
        name: "w".into(),
        dims: vec![256],
        ty: strata_gguf::GgmlType::Q8_0,
        offset: 0,
    };
    let data = vec![0u8; 272];
    assert!(matches!(
        t.slice_outer(&data, 3),
        Err(GgufError::BadDims { .. })
    ));
}

/// A metadata-only file whose one key is a `u8` array of `n` elements.
fn one_u8_array(n: u64) -> Vec<u8> {
    let mut out = b"GGUF".to_vec();
    out.extend(3u32.to_le_bytes());
    out.extend(0u64.to_le_bytes()); // no tensors
    out.extend(1u64.to_le_bytes()); // one key
    out.extend(1u64.to_le_bytes());
    out.push(b'x');
    out.extend(9u32.to_le_bytes()); // array
    out.extend(0u32.to_le_bytes()); // element type u8
    out.extend(n.to_le_bytes());
    out.resize(out.len() + n as usize, 0);
    out.resize(out.len() + 32, 0);
    out
}

// covers S01-R025
#[test]
fn an_array_the_file_can_back_but_memory_cannot_is_refused() {
    // 1 Mi values fit the file but would reserve 32 MiB of `Value`s, over the cap: the count must be refused before
    // the allocation, not parsed into 32x the file size
    let n = (32u64 << 20) / std::mem::size_of::<strata_gguf::Value>() as u64 + 1;
    let e = GgufFile::from_bytes(one_u8_array(n)).unwrap_err();
    assert!(
        matches!(
            e,
            GgufError::BadCount {
                what: "array element",
                ..
            }
        ),
        "{e}"
    );
    // a small array in the same shape still parses
    assert!(GgufFile::from_bytes(one_u8_array(8)).is_ok());
}

// covers S01-R025
#[test]
fn duplicate_keys_and_tensor_names_are_refused() {
    let bytes = write(3, &[("a", V::U32(1)), ("a", V::U32(2))], &[], 32);
    assert!(
        matches!(GgufFile::from_bytes(bytes), Err(GgufError::DuplicateKey(k)) if k == "a"),
        "a duplicate metadata key has no unambiguous value"
    );
    let t = || T {
        name: "w",
        dims: vec![4],
        ty: 0,
        data: vec![0; 16],
    };
    let bytes = write(3, &[], &[t(), t()], 32);
    assert!(
        matches!(GgufFile::from_bytes(bytes), Err(GgufError::DuplicateTensor(n)) if n == "w"),
        "a duplicate tensor name has no unambiguous layout"
    );
}
