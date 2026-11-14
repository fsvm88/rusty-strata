//! S14-R007: launch presets.
#![allow(missing_docs)]

use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;

use strata_cli::presets::{Preset, delete, list, load, save, touch};

fn p(name: &str) -> Preset {
    Preset {
        name: name.into(),
        model: Some(PathBuf::from("/m/a.gguf")),
        config: None,
        context: Some(32768),
        access: Some("lan".into()),
        port: Some(8090),
        last_used: None,
    }
}

// covers S14-R007
#[test]
fn save_load_list_delete_round_trip() {
    let d = tempfile::tempdir().unwrap();
    save(d.path(), &p("Fast")).unwrap();
    save(d.path(), &p("big")).unwrap();
    let f = d.path().join("Fast.json");
    assert_eq!(
        std::fs::metadata(&f).unwrap().permissions().mode() & 0o777,
        0o600
    );
    assert_eq!(load(d.path(), "Fast").unwrap(), p("Fast"));
    let names: Vec<String> = list(d.path()).into_iter().map(|x| x.name).collect();
    assert_eq!(names, ["big", "Fast"]); // sorted case-insensitively, case preserved
    assert!(delete(d.path(), "Fast").unwrap());
    assert!(
        !delete(d.path(), "Fast").unwrap(),
        "second delete is a no-op"
    );
    assert!(load(d.path(), "Fast").is_err());
    assert!(list(d.path()).iter().all(|x| x.name != "Fast"));
}

// covers S14-R007
#[test]
fn delete_removes_the_file_it_found_and_a_hostile_name_is_not_a_preset() {
    let d = tempfile::tempdir().unwrap();
    // a renamed/hand-edited file: the content's name differs from the file name
    std::fs::write(d.path().join("renamed.json"), r#"{"name":"Other"}"#).unwrap();
    assert_eq!(load(d.path(), "Other").unwrap().name, "Other");
    assert!(delete(d.path(), "Other").unwrap());
    assert!(!d.path().join("renamed.json").exists());
    // a name with a path component is refused at load/list time, so no join can follow it
    std::fs::write(d.path().join("bad.json"), r#"{"name":"../escape"}"#).unwrap();
    assert!(list(d.path()).is_empty());
    assert!(load(d.path(), "../escape").is_err());
    assert!(!delete(d.path(), "../escape").unwrap());
    assert!(
        d.path().join("bad.json").exists(),
        "nothing outside was touched"
    );
}

// covers S14-R007
#[test]
fn names_are_unique_ignoring_case_and_safe() {
    let d = tempfile::tempdir().unwrap();
    save(d.path(), &p("Fast")).unwrap();
    // saving the same name again replaces it
    let mut again = p("Fast");
    again.port = Some(1234);
    save(d.path(), &again).unwrap();
    assert_eq!(load(d.path(), "Fast").unwrap().port, Some(1234));
    // a different spelling is a clash
    let e = save(d.path(), &p("fast")).unwrap_err().to_string();
    assert!(e.contains("Fast"), "{e}");
    // lookup by another case finds the preset
    assert_eq!(load(d.path(), "FAST").unwrap().name, "Fast");
    for bad in ["", ".hidden", "a/b", "..", "x\0y", &"n".repeat(65)] {
        assert!(save(d.path(), &p(bad)).is_err(), "{bad:?}");
    }
}

// covers S14-R007
#[test]
fn last_used_is_stamped_and_damaged_files_are_skipped() {
    let d = tempfile::tempdir().unwrap();
    save(d.path(), &p("a")).unwrap();
    touch(d.path(), "a", 1_700_000_000).unwrap();
    assert_eq!(load(d.path(), "a").unwrap().last_used, Some(1_700_000_000));
    std::fs::write(d.path().join("broken.json"), "{").unwrap();
    assert_eq!(list(d.path()).len(), 1);
    assert!(
        load(d.path(), "broken")
            .unwrap_err()
            .to_string()
            .contains("broken")
    );
}
