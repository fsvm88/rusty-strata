//! S14-R010: `models list`.
#![allow(missing_docs)]

use std::path::{Path, PathBuf};

use strata_cli::models::{list, render_human, search_dirs};
use strata_gguf::writer::{TensorSpec, write_gguf};
use strata_gguf::{GgmlType, Value};

fn gguf(path: &Path, arch: &str, name: &str, split: Option<u32>) {
    let mut meta = vec![
        ("general.architecture".to_owned(), Value::Str(arch.into())),
        ("general.name".to_owned(), Value::Str(name.into())),
    ];
    if let Some(n) = split {
        meta.push(("split.count".to_owned(), Value::U32(n)));
    }
    meta.sort_by(|a, b| a.0.cmp(&b.0));
    let ts = vec![
        TensorSpec {
            name: "a".into(),
            dims: vec![32],
            ty: GgmlType::F32,
            data: vec![0; 128],
        },
        TensorSpec {
            name: "b".into(),
            dims: vec![32],
            ty: GgmlType::Q8_0,
            data: vec![0; 34],
        },
    ];
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, write_gguf(&meta, &ts, 32)).unwrap();
}

// covers S14-R010
#[test]
fn a_symlinked_model_file_is_listed() {
    // `DirEntry::file_type` is `lstat`: a symlink used to be skipped while `launch --model <link>` accepted it
    let d = tempfile::tempdir().unwrap();
    gguf(&d.path().join("real/tiny.gguf"), "qwen35moe", "Tiny", None);
    #[cfg(unix)]
    std::os::unix::fs::symlink(
        d.path().join("real/tiny.gguf"),
        d.path().join("linked.gguf"),
    )
    .unwrap();
    let models = list(&[d.path().to_owned()]);
    assert_eq!(models.len(), 2, "{models:?}");
    assert!(models.iter().any(|m| m["name"] == "Tiny"), "{models:?}");
}

// covers S14-R010
// covers S16-R003
#[test]
fn lists_single_and_split_models_and_flags_missing_shards() {
    let d = tempfile::tempdir().unwrap();
    gguf(&d.path().join("a/small.gguf"), "qwen35moe", "Small", None);
    gguf(
        &d.path().join("b/big-00001-of-00003.gguf"),
        "qwen4exp",
        "Big",
        Some(3),
    );
    gguf(
        &d.path().join("b/big-00003-of-00003.gguf"),
        "qwen4exp",
        "Big",
        Some(3),
    );
    gguf(
        &d.path().join("c/whole-00001-of-00002.gguf"),
        "qwen35moe",
        "Whole",
        Some(2),
    );
    gguf(
        &d.path().join("c/whole-00002-of-00002.gguf"),
        "qwen35moe",
        "Whole",
        Some(2),
    );
    std::fs::write(d.path().join("c/readme.txt"), "x").unwrap();
    std::fs::write(d.path().join("a/broken.gguf"), "not gguf").unwrap();
    gguf(&d.path().join("a/cut.gguf"), "qwen35moe", "Cut", None);
    let full = std::fs::read(d.path().join("a/cut.gguf")).unwrap();
    std::fs::write(d.path().join("a/cut.gguf"), &full[..full.len() - 40]).unwrap();
    let models = list(&[d.path().to_owned()]);
    let by = |n: &str| {
        models
            .iter()
            .find(|m| m["name"] == n)
            .unwrap_or_else(|| panic!("{n}: {models:?}"))
    };
    assert_eq!(models.len(), 5, "{models:?}");
    let small = by("Small");
    assert_eq!(small["architecture"], "qwen35moe");
    assert_eq!(small["complete"], true, "{small}");
    assert_eq!(small["quants"]["F32"], 1);
    assert_eq!(small["quants"]["Q8_0"], 1);
    assert_eq!(small["tensors"], 2);
    let big = by("Big");
    assert_eq!(
        (
            big["shards_found"].as_u64(),
            big["shards_expected"].as_u64(),
            big["complete"].clone()
        ),
        (Some(2), Some(3), false.into())
    );
    assert!(
        big["path"]
            .as_str()
            .unwrap()
            .ends_with("big-00001-of-00003.gguf")
    );
    let whole = by("Whole");
    assert_eq!(whole["complete"], true);
    assert_eq!(whole["shards_found"], 2);
    assert!(whole["size_bytes"].as_u64().unwrap() > small["size_bytes"].as_u64().unwrap());
    let broken = by("broken");
    assert_eq!(broken["complete"], false);
    assert!(broken["error"].as_str().unwrap().contains("broken.gguf"));
    let cut = by("Cut");
    assert_eq!(cut["complete"], false);
    assert!(
        cut["error"].as_str().unwrap().contains("truncated"),
        "{cut}"
    );
    let text = render_human(&models);
    assert!(
        text.contains("INCOMPLETE (2 of 3 files)") && text.contains("[qwen4exp]"),
        "{text}"
    );
}

// covers S14-R010
#[test]
fn an_install_dir_is_searched_exclusively() {
    let none = |_: &str| None;
    let env = |k: &str| match k {
        "HOME" => Some("/home/u".to_owned()),
        "STRATA_INSTALL_DIR" => Some("/opt/strata".to_owned()),
        _ => None,
    };
    let extra = [PathBuf::from("/x")];
    assert_eq!(search_dirs(None, &extra, &none), [PathBuf::from("/x")]);
    assert_eq!(
        search_dirs(None, &extra, &|k| (k == "HOME").then(|| "/home/u".into())),
        [
            PathBuf::from("/home/u/.local/share/strata/models"),
            "/x".into()
        ]
    );
    assert_eq!(
        search_dirs(None, &extra, &|k| (k == "XDG_DATA_HOME")
            .then(|| "/xdg".into())),
        [PathBuf::from("/xdg/strata/models"), "/x".into()]
    );
    assert_eq!(
        search_dirs(None, &extra, &env),
        [PathBuf::from("/opt/strata")]
    );
    assert_eq!(
        search_dirs(Some(Path::new("/flag")), &extra, &env),
        [PathBuf::from("/flag")]
    );
}

// covers S14-R010
#[test]
fn nothing_found_says_what_to_do() {
    assert!(list(&[PathBuf::from("/nonexistent-strata-dir")]).is_empty());
    assert!(render_human(&[]).contains("--dir"));
}
