//! S01 container tests with synthetic GGUF files.
#![allow(missing_docs)]
mod common;

use common::{T, V, write};
use strata_gguf::{GgmlType, GgufError, GgufFile, Value};

fn q8_tensor(name: &'static str, rows: u64, cols: u64) -> T {
    let n = (rows * cols / 32 * 34) as usize;
    T {
        name,
        dims: vec![cols, rows],
        ty: 8,
        data: (0..n).map(|i| (i % 251) as u8).collect(),
    }
}

// covers S01-R001
#[test]
fn header_magic_and_version() {
    let ok = write(3, &[], &[], 32);
    assert_eq!(GgufFile::from_bytes(ok).unwrap().version(), 3);
    assert!(matches!(
        GgufFile::from_bytes(write(2, &[], &[], 32)),
        Err(GgufError::UnsupportedVersion(2))
    ));
    assert!(matches!(
        GgufFile::from_bytes(write(4, &[], &[], 32)),
        Err(GgufError::UnsupportedVersion(4))
    ));
    let mut bad = write(3, &[], &[], 32);
    bad[0] = b'X';
    assert!(matches!(
        GgufFile::from_bytes(bad),
        Err(GgufError::BadMagic)
    ));
    assert!(GgufFile::from_bytes(Vec::new()).is_err());
}

// covers S01-R002
#[test]
fn all_value_types_round_trip() {
    let kv = [
        ("u8", V::U8(200)),
        ("i8", V::I8(-5)),
        ("u16", V::U16(60000)),
        ("i16", V::I16(-3000)),
        ("u32", V::U32(4_000_000_000)),
        ("i32", V::I32(-2_000_000_000)),
        ("f32", V::F32(1.5)),
        ("bool", V::Bool(true)),
        ("str", V::Str("héllo")),
        ("u64", V::U64(u64::MAX)),
        ("i64", V::I64(i64::MIN)),
        ("f64", V::F64(-2.25)),
        ("arr", V::Arr(4, vec![V::U32(1), V::U32(2), V::U32(3)])),
        ("strs", V::Arr(8, vec![V::Str("a"), V::Str("bc")])),
        (
            "nested",
            V::Arr(9, vec![V::Arr(4, vec![V::U32(7)]), V::Arr(4, vec![])]),
        ),
    ];
    let g = GgufFile::from_bytes(write(3, &kv, &[], 32)).unwrap();
    assert_eq!(g.get("u8"), Some(&Value::U8(200)));
    assert_eq!(g.get("i8"), Some(&Value::I8(-5)));
    assert_eq!(g.get("u16"), Some(&Value::U16(60000)));
    assert_eq!(g.get("i16"), Some(&Value::I16(-3000)));
    assert_eq!(g.get("u32"), Some(&Value::U32(4_000_000_000)));
    assert_eq!(g.get("i32"), Some(&Value::I32(-2_000_000_000)));
    assert_eq!(g.get("f32"), Some(&Value::F32(1.5)));
    assert_eq!(g.get("bool"), Some(&Value::Bool(true)));
    assert_eq!(g.get("str"), Some(&Value::Str("héllo".into())));
    assert_eq!(g.get("u64"), Some(&Value::U64(u64::MAX)));
    assert_eq!(g.get("i64"), Some(&Value::I64(i64::MIN)));
    assert_eq!(g.get("f64"), Some(&Value::F64(-2.25)));
    assert_eq!(
        g.get("arr"),
        Some(&Value::Array(vec![
            Value::U32(1),
            Value::U32(2),
            Value::U32(3)
        ]))
    );
    assert_eq!(
        g.get("strs"),
        Some(&Value::Array(vec![
            Value::Str("a".into()),
            Value::Str("bc".into())
        ]))
    );
    assert_eq!(
        g.get("nested"),
        Some(&Value::Array(vec![
            Value::Array(vec![Value::U32(7)]),
            Value::Array(vec![])
        ]))
    );
    assert_eq!(g.get("missing"), None);
    assert_eq!(g.get_u64("u32"), Some(4_000_000_000));
    assert_eq!(g.get_str("str"), Some("héllo"));
}

// covers S01-R002
#[test]
fn invalid_utf8_string_is_lossy_not_a_panic() {
    let mut b = write(3, &[("k", V::Str("abc"))], &[], 32);
    let pos = b.windows(3).position(|w| w == b"abc").unwrap();
    b[pos + 1] = 0xFF;
    let g = GgufFile::from_bytes(b).unwrap();
    assert_eq!(g.get_str("k"), Some("a\u{FFFD}c"));
}

// covers S01-R003
// covers S01-R004
// covers S01-R005
#[test]
fn tensors_dims_alignment_and_sizes() {
    for align in [32u64, 64] {
        let t = [q8_tensor("a", 3, 64), q8_tensor("b.weight", 5, 32)];
        let g = GgufFile::from_bytes(write(3, &[], &t, align)).unwrap();
        assert_eq!(g.alignment(), align);
        assert_eq!(g.tensors().len(), 2);
        let a = g.tensor("a").unwrap();
        assert_eq!(a.dims, vec![64, 3]);
        assert_eq!(a.ty, GgmlType::Q8_0);
        assert_eq!(a.n_elements(), 192);
        assert_eq!(a.row_bytes().unwrap(), 2 * 34);
        assert_eq!(a.n_bytes().unwrap(), 6 * 34);
        assert_eq!(a.offset % align, 0);
        let b = g.tensor("b.weight").unwrap();
        assert_eq!(b.offset % align, 0);
        assert_eq!(g.tensor_data(a).unwrap(), &t[0].data[..]);
        assert_eq!(g.tensor_data(b).unwrap(), &t[1].data[..]);
        assert!(g.tensor("nope").is_none());
    }
}

// covers S01-R026
#[test]
fn a_q2_k_tensor_parses_and_is_located_in_a_file() {
    // type id 10 in a file: accepted by the loader, rows of 84-byte blocks of 256 values
    let data: Vec<u8> = (0..3 * 3 * 84).map(|i| (i % 253) as u8).collect();
    let t = T {
        name: "blk.0.ffn_down.weight",
        dims: vec![768, 3],
        ty: 10,
        data: data.clone(),
    };
    let g = GgufFile::from_bytes(write(3, &[], &[t], 32)).unwrap();
    let info = g.tensor("blk.0.ffn_down.weight").unwrap();
    assert_eq!(info.ty, GgmlType::Q2K);
    assert_eq!((info.ty.id(), info.ty.name()), (10, "Q2_K"));
    assert_eq!(info.row_bytes().unwrap(), 3 * 84);
    assert_eq!(info.n_bytes().unwrap(), 9 * 84);
    assert_eq!(g.tensor_data(info).unwrap(), &data[..]);
}

// covers S01-R027
#[test]
fn a_q3_k_tensor_parses_and_is_located_in_a_file() {
    // type id 11 in a file: accepted by the loader, rows of 110-byte blocks of 256 values
    let data: Vec<u8> = (0..3 * 3 * 110).map(|i| (i % 253) as u8).collect();
    let t = T {
        name: "blk.0.attn_q.weight",
        dims: vec![768, 3],
        ty: 11,
        data: data.clone(),
    };
    let g = GgufFile::from_bytes(write(3, &[], &[t], 32)).unwrap();
    let info = g.tensor("blk.0.attn_q.weight").unwrap();
    assert_eq!(info.ty, GgmlType::Q3K);
    assert_eq!((info.ty.id(), info.ty.name()), (11, "Q3_K"));
    assert_eq!(info.row_bytes().unwrap(), 3 * 110);
    assert_eq!(info.n_bytes().unwrap(), 9 * 110);
    assert_eq!(g.tensor_data(info).unwrap(), &data[..]);
}

// covers S01-R005
#[test]
fn expert_tensor_slices_by_expert() {
    // [in=64, out=2, n_expert=3] Q8_0: expert e starts at e * out * row_bytes
    let data: Vec<u8> = (0..(3 * 2 * 2 * 34) as usize).map(|i| i as u8).collect();
    let t = T {
        name: "blk.0.ffn_up_exps.weight",
        dims: vec![64, 2, 3],
        ty: 8,
        data,
    };
    let g = GgufFile::from_bytes(write(3, &[], &[t], 32)).unwrap();
    let info = g.tensor("blk.0.ffn_up_exps.weight").unwrap();
    let all = g.tensor_data(info).unwrap();
    let e1 = info.slice_outer(all, 1).unwrap();
    assert_eq!(e1.len(), 2 * 2 * 34);
    assert_eq!(e1, &all[2 * 2 * 34..2 * 2 * 2 * 34]);
    assert!(info.slice_outer(all, 3).is_err());
}

// covers S01-R005
// covers S01-R008
#[test]
fn row_not_block_multiple_is_an_error() {
    let t = T {
        name: "w",
        dims: vec![33, 2],
        ty: 8,
        data: vec![0; 128],
    };
    let g = GgufFile::from_bytes(write(3, &[], &[t], 32)).unwrap();
    let info = g.tensor("w").unwrap();
    assert!(matches!(
        info.row_bytes(),
        Err(GgufError::RowNotBlockMultiple { .. })
    ));
    assert!(g.tensor_data(info).is_err());
}

// covers S01-R008
#[test]
fn unknown_type_and_truncation_and_overflow() {
    let t = T {
        name: "w",
        dims: vec![32],
        ty: 9999,
        data: vec![0; 34],
    };
    let err = GgufFile::from_bytes(write(3, &[], &[t], 32)).unwrap_err();
    assert!(
        matches!(err, GgufError::UnknownType { id: 9999, .. }),
        "{err}"
    );
    assert!(
        err.to_string().contains('w'),
        "error names the tensor: {err}"
    );

    let good = write(3, &[("k", V::U32(1))], &[q8_tensor("a", 4, 32)], 32);
    // every prefix that loses tensor bytes is an error, never a panic (the last <32 bytes are only alignment padding)
    for cut in (0..good.len() - 32).step_by(7) {
        let r = GgufFile::from_bytes(good[..cut].to_vec());
        if let Ok(g) = r {
            // header parsed but data is short: reading the tensor must fail
            assert!(
                g.tensor_data(g.tensor("a").unwrap()).is_err(),
                "cut at {cut}"
            );
        }
    }
    // dims product overflows u64
    let t = T {
        name: "big",
        dims: vec![1 << 40, 1 << 40],
        ty: 0,
        data: vec![],
    };
    let g = GgufFile::from_bytes(write(3, &[], &[t], 32)).unwrap();
    assert!(g.tensor("big").unwrap().n_bytes().is_err());
    assert!(g.tensor_data(g.tensor("big").unwrap()).is_err());
    // absurd counts must not allocate/loop forever
    let mut hdr = b"GGUF".to_vec();
    hdr.extend(3u32.to_le_bytes());
    hdr.extend(u64::MAX.to_le_bytes());
    hdr.extend(0u64.to_le_bytes());
    assert!(GgufFile::from_bytes(hdr).is_err());
}

// covers S01-R007
#[test]
fn open_maps_a_file_zero_copy() {
    let dir = std::env::temp_dir().join(format!("strata-gguf-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("m.gguf");
    let t = q8_tensor("a", 2, 32);
    std::fs::write(
        &path,
        write(
            3,
            &[("general.architecture", V::Str("test"))],
            &[t.clone_data()],
            32,
        ),
    )
    .unwrap();
    let g = GgufFile::open(&path).unwrap();
    assert_eq!(g.get_str("general.architecture"), Some("test"));
    assert_eq!(g.tensor_data(g.tensor("a").unwrap()).unwrap(), &t.data[..]);
    std::fs::remove_dir_all(&dir).unwrap();
}

impl T {
    fn clone_data(&self) -> T {
        T {
            name: self.name,
            dims: self.dims.clone(),
            ty: self.ty,
            data: self.data.clone(),
        }
    }
}

// covers S01-R009
#[test]
fn unknown_or_missing_architecture_is_not_the_readers_business() {
    let kv = [
        ("general.architecture", V::Str("no-such-arch-9000")),
        ("no-such-arch-9000.block_count", V::U32(7)),
    ];
    let g = GgufFile::from_bytes(write(3, &kv, &[], 32)).unwrap();
    assert_eq!(g.get_str("general.architecture"), Some("no-such-arch-9000"));
    let bare = GgufFile::from_bytes(write(3, &[], &[], 32)).unwrap();
    assert!(bare.get("general.architecture").is_none());

    // the multi-file reader and the identity take the architecture verbatim, and only as a name
    let d = tempfile::tempdir().unwrap();
    let p = d.path().join("unknown.gguf");
    std::fs::write(&p, write(3, &kv, &[], 32)).unwrap();
    let set = strata_gguf::GgufSet::open(&p).unwrap();
    assert_eq!(set.model_id().arch, "no-such-arch-9000");
    let p = d.path().join("bare.gguf");
    std::fs::write(&p, write(3, &[], &[], 32)).unwrap();
    let set = strata_gguf::GgufSet::open(&p).unwrap();
    assert_eq!(set.model_id().arch, "unknown");
}

#[test]
fn page_cache_advice_is_a_no_op_on_an_owned_set() {
    use strata_gguf::{GgufSet, TensorAdvice};

    let set = GgufSet::from_bytes(write(3, &[], &[q8_tensor("t", 2, 64)], 32)).unwrap();
    set.advise_tensor("t", TensorAdvice::Random).unwrap();
    set.drop_tensor_range("t", 0, 4).unwrap();
    set.will_need_tensor_range("t", 0, 4).unwrap();
    assert!(set.drop_tensor_range("t", 0, 1 << 30).is_err());
    assert!(set.will_need_tensor_range("t", 0, 1 << 30).is_err());
    assert!(set.will_need_tensor_range("missing", 0, 4).is_err());
    assert!(set.advise_tensor("missing", TensorAdvice::Random).is_err());
}

#[test]
fn page_cache_advice_stays_inside_a_file_shorter_than_it_declares() {
    use strata_gguf::TensorAdvice;

    let whole = write(3, &[], &[q8_tensor("t", 64, 4096)], 32);
    let d = tempfile::tempdir().unwrap();
    let p = d.path().join("cut.gguf");
    std::fs::write(&p, &whole[..whole.len() / 2]).unwrap();
    let f = GgufFile::open(&p).unwrap();
    let t = &f.tensors()[0];
    let n = t.n_bytes().unwrap();
    // inside the declared size, past the end of the mapping
    let r = f.advise_tensor_range(t, n - 4096, 4096, TensorAdvice::WillNeed);
    assert!(matches!(r, Err(GgufError::DataOutOfRange { .. })), "{r:?}");

    std::fs::write(&p, &whole).unwrap();
    let f = GgufFile::open(&p).unwrap();
    let t = &f.tensors()[0];
    f.advise_tensor_range(t, n - 4096, 4096, TensorAdvice::WillNeed)
        .unwrap();
    f.advise_tensor_range(t, n, 0, TensorAdvice::WillNeed)
        .unwrap();
    for (offset, len) in [(n - 4095, 4096), (1, u64::MAX), (u64::MAX, 1)] {
        let r = f.advise_tensor_range(t, offset, len, TensorAdvice::WillNeed);
        assert!(
            matches!(r, Err(GgufError::DataOutOfRange { .. })),
            "{offset} {len}"
        );
    }
}

// covers S19-R166
#[test]
fn a_tensor_range_read_is_the_mapped_bytes_on_an_owned_and_a_file_set() {
    use strata_gguf::GgufSet;

    let bytes = write(3, &[], &[q8_tensor("a", 2, 64), q8_tensor("t", 3, 64)], 32);
    let d = tempfile::tempdir().unwrap();
    let p = d.path().join("r.gguf");
    std::fs::write(&p, &bytes).unwrap();
    let owned = GgufSet::from_bytes(bytes).unwrap();
    let file = GgufSet::open(&p).unwrap();
    for set in [&owned, &file] {
        let want = set.tensor_data("t").unwrap().to_vec();
        for (off, len) in [
            (0usize, 34usize),
            (34, 34),
            (17, 51),
            (0, want.len()),
            (want.len() - 1, 1),
            (5, 0),
        ] {
            let mut got = vec![0xa5u8; len];
            set.read_tensor_range("t", off as u64, &mut got).unwrap();
            assert_eq!(got, want[off..off + len], "{off}+{len}");
        }
        // the non-blocking read: the bytes when it reads, false only when they are not in memory (never for an owned set);
        // after a blocking read of the range the pages are cached, so it reads
        for (off, len) in [(0usize, 34usize), (17, 51), (want.len() - 1, 1)] {
            let mut got = vec![0u8; len];
            set.read_tensor_range("t", off as u64, &mut got).unwrap();
            let mut fast = vec![0x5au8; len];
            assert!(
                set.try_read_tensor_range("t", off as u64, &mut fast)
                    .unwrap(),
                "{off}+{len} cached"
            );
            assert_eq!(fast, want[off..off + len], "{off}+{len}");
        }
        let mut past = vec![0u8; 2];
        assert!(
            set.try_read_tensor_range("t", want.len() as u64 - 1, &mut past)
                .is_err()
        );
        assert!(
            set.read_tensor_range("t", want.len() as u64 - 1, &mut past)
                .is_err()
        );
        assert!(set.read_tensor_range("t", u64::MAX, &mut past).is_err());
        assert!(set.read_tensor_range("missing", 0, &mut past).is_err());
    }
}

#[test]
fn page_cache_advice_on_a_mapped_file_checks_the_range() {
    use std::io::Write as _;
    use strata_gguf::{GgufSet, TensorAdvice};

    let bytes = write(3, &[], &[q8_tensor("t", 2, 64)], 32);
    let mut f = tempfile::NamedTempFile::new().unwrap();
    f.write_all(&bytes).unwrap();
    let set = GgufSet::open(f.path()).unwrap();
    set.advise_tensor("t", TensorAdvice::Random).unwrap();
    set.drop_tensor_range("t", 0, 4).unwrap();
    set.will_need_tensor_range("t", 0, 4).unwrap();
    assert!(set.drop_tensor_range("t", 0, 1 << 30).is_err());
    assert!(set.will_need_tensor_range("t", 0, 1 << 30).is_err());
}
