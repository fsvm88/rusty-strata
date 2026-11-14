//! S01-R006 split (multi-shard) sets.
#![allow(missing_docs)]
mod common;

use common::{T, V, write};
use std::path::{Path, PathBuf};
use strata_gguf::{GgufError, GgufSet};

fn tensor(name: &'static str) -> T {
    T {
        name,
        dims: vec![32],
        ty: 8,
        data: (0..34).map(|i| i as u8).collect(),
    }
}

fn shard(dir: &Path, i: u32, n: u32, total: u32, tensors: &[T], extra_kv: bool) -> PathBuf {
    let mut kv: Vec<(&str, V)> = vec![
        ("split.no", V::U16(i as u16)),
        ("split.count", V::U16(n as u16)),
        ("split.tensors.count", V::I32(total as i32)),
    ];
    if extra_kv {
        kv.push(("general.architecture", V::Str("test")));
    }
    let p = dir.join(format!("m-{:05}-of-{:05}.gguf", i + 1, n));
    std::fs::write(&p, write(3, &kv, tensors, 32)).unwrap();
    p
}

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("strata-gguf-split-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

// covers S01-R006
#[test]
fn opens_all_shards_from_the_first() {
    let d = tmp("ok");
    let p0 = shard(&d, 0, 2, 3, &[tensor("a"), tensor("b")], true);
    shard(&d, 1, 2, 3, &[tensor("c")], false);
    let set = GgufSet::open(&p0).unwrap();
    assert_eq!(set.shard_count(), 2);
    assert_eq!(set.get_str("general.architecture"), Some("test"));
    let names: Vec<_> = set.tensor_names().collect();
    assert_eq!(names, vec!["a", "b", "c"]);
    assert_eq!(set.tensor_data("c").unwrap().len(), 34);
    assert!(set.tensor_data("zzz").is_err());
    // opening shard 2 directly finds the same set
    assert_eq!(
        GgufSet::open(&d.join("m-00002-of-00002.gguf"))
            .unwrap()
            .shard_count(),
        2
    );
    std::fs::remove_dir_all(&d).unwrap();
}

// covers S01-R006
#[test]
fn a_swapped_split_number_is_refused() {
    let d = tmp("splitno");
    // the first file's name says shard 1, its metadata says shard 2 (and the second file the reverse)
    let p0 = d.join("m-00001-of-00002.gguf");
    let kv = [
        ("split.no", V::U16(1)),
        ("split.count", V::U16(2)),
        ("split.tensors.count", V::I32(2)),
    ];
    std::fs::write(&p0, write(3, &kv, &[tensor("a")], 32)).unwrap();
    let p1 = d.join("m-00002-of-00002.gguf");
    let kv = [("split.no", V::U16(0)), ("split.count", V::U16(2))];
    std::fs::write(&p1, write(3, &kv, &[tensor("b")], 32)).unwrap();
    assert!(matches!(
        GgufSet::open(&p0),
        Err(GgufError::SplitIndexMismatch {
            expected: 0,
            found: 1,
            ..
        })
    ));
    std::fs::remove_dir_all(&d).unwrap();
}

// covers S01-R006
#[test]
fn missing_duplicate_and_miscounted_shards_are_errors() {
    let d = tmp("missing");
    let p0 = shard(&d, 0, 2, 2, &[tensor("a")], true);
    assert!(matches!(
        GgufSet::open(&p0),
        Err(GgufError::MissingShard { .. })
    ));
    shard(&d, 1, 2, 2, &[tensor("a")], false); // duplicate tensor name
    assert!(matches!(
        GgufSet::open(&p0),
        Err(GgufError::DuplicateTensor(_))
    ));
    std::fs::remove_dir_all(&d).unwrap();

    let d = tmp("count");
    let p0 = shard(&d, 0, 2, 5, &[tensor("a")], true);
    shard(&d, 1, 2, 5, &[tensor("b")], false);
    assert!(matches!(
        GgufSet::open(&p0),
        Err(GgufError::TensorCountMismatch {
            expected: 5,
            found: 2
        })
    ));
    std::fs::remove_dir_all(&d).unwrap();
}

// covers S01-R006
#[test]
fn single_file_is_a_set_of_one() {
    let d = tmp("single");
    let p = d.join("m.gguf");
    std::fs::write(
        &p,
        write(
            3,
            &[("general.architecture", V::Str("x"))],
            &[tensor("a")],
            32,
        ),
    )
    .unwrap();
    let set = GgufSet::open(&p).unwrap();
    assert_eq!(set.shard_count(), 1);
    assert_eq!(set.tensor_data("a").unwrap().len(), 34);
    std::fs::remove_dir_all(&d).unwrap();
}

// covers S01-R006
#[test]
fn the_file_name_count_opens_a_set_without_split_count() {
    let d = tmp("namecount");
    let p0 = d.join("m-00001-of-00002.gguf");
    std::fs::write(&p0, write(3, &[], &[tensor("a")], 32)).unwrap();
    let p1 = d.join("m-00002-of-00002.gguf");
    std::fs::write(&p1, write(3, &[], &[tensor("b")], 32)).unwrap();
    let set = GgufSet::open(&p0).unwrap();
    assert_eq!(set.shard_count(), 2, "the file name says two shards");
    assert_eq!(set.tensor_data("b").unwrap().len(), 34);
    std::fs::remove_dir_all(&d).unwrap();
}

// covers S01-R006
#[test]
fn a_split_count_that_disagrees_with_the_file_name_is_refused() {
    let d = tmp("mismatch");
    let p = d.join("m-00001-of-00002.gguf");
    std::fs::write(
        &p,
        write(3, &[("split.count", V::U16(3))], &[tensor("a")], 32),
    )
    .unwrap();
    assert!(matches!(
        GgufSet::open(&p),
        Err(GgufError::SplitCountMismatch { name: 2, meta: 3 })
    ));
    std::fs::remove_dir_all(&d).unwrap();
}
