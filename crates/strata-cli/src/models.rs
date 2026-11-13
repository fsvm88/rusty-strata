//! `strata models list`: finds GGUF models on disk and describes them (spec S14-R010).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};
use strata_gguf::GgufFile;

/// Directories to search, in order. An install directory (flag or `STRATA_INSTALL_DIR`) is searched exclusively;
/// otherwise the data directory's `models` folder, then `extra` directories.
#[must_use]
pub fn search_dirs(
    install_dir: Option<&Path>,
    extra: &[PathBuf],
    env: &dyn Fn(&str) -> Option<String>,
) -> Vec<PathBuf> {
    if let Some(d) = install_dir.map(Path::to_path_buf).or_else(|| {
        env("STRATA_INSTALL_DIR")
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
    }) {
        return vec![d];
    }
    let data = env("XDG_DATA_HOME")
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .or_else(|| env("HOME").map(|h| PathBuf::from(h).join(".local/share")));
    let mut dirs: Vec<PathBuf> = data.into_iter().map(|d| d.join("strata/models")).collect();
    dirs.extend(extra.iter().cloned());
    dirs
}

/// `name-00002-of-00005.gguf` -> (`name`, 2, 5).
fn shard_of(file: &str) -> Option<(String, usize, usize)> {
    let stem = file.strip_suffix(".gguf")?;
    let (head, count) = stem.rsplit_once("-of-")?;
    let (name, no) = head.rsplit_once('-')?;
    (no.len() == 5 && count.len() == 5).then_some(())?;
    Some((name.to_owned(), no.parse().ok()?, count.parse().ok()?))
}

fn walk(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<_> = rd.flatten().collect();
    entries.sort_by_key(std::fs::DirEntry::file_name);
    for e in entries {
        let p = e.path();
        let Ok(ft) = e.file_type() else { continue };
        if ft.is_dir() && depth > 0 {
            // a symlinked directory is not followed: that is how a link loop stays harmless
            walk(&p, depth - 1, out);
        } else if p.is_file() && p.extension().is_some_and(|x| x == "gguf") {
            // `file_type` is `lstat`: a symlinked model file is the normal way to keep a large GGUF off $HOME
            out.push(p);
        }
    }
}

/// Describes every model found under `dirs` (a split model is one entry, listed by its first shard).
#[must_use]
pub fn list(dirs: &[PathBuf]) -> Vec<Value> {
    let mut files = Vec::new();
    for d in dirs {
        walk(d, 3, &mut files);
    }
    // group shards by (directory, stem, expected count)
    let mut groups: BTreeMap<(PathBuf, String, usize), BTreeMap<usize, PathBuf>> = BTreeMap::new();
    for f in files {
        let dir = f.parent().map(Path::to_path_buf).unwrap_or_default();
        let fname = f
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        match shard_of(&fname) {
            Some((stem, no, count)) => {
                groups.entry((dir, stem, count)).or_default().insert(no, f);
            }
            None => {
                let stem = fname.trim_end_matches(".gguf").to_owned();
                groups.entry((dir, stem, 1)).or_default().insert(1, f);
            }
        }
    }
    groups
        .into_iter()
        .map(|((_, stem, expected), shards)| describe(&stem, expected, &shards))
        .collect()
}

fn describe(stem: &str, expected: usize, shards: &BTreeMap<usize, PathBuf>) -> Value {
    // a group is built from at least one file; an empty one reports as an empty group
    let Some(first) = shards.values().next() else {
        return serde_json::json!({"model": stem, "error": "no files in this group"});
    };
    let mut size = 0u64;
    let mut quants: BTreeMap<String, u64> = BTreeMap::new();
    let mut tensors = 0u64;
    let mut meta: Option<(Option<String>, Option<String>)> = None;
    let mut error: Option<String> = None;
    for p in shards.values() {
        size += std::fs::metadata(p).map_or(0, |m| m.len());
        match GgufFile::open(p) {
            Ok(g) => {
                if meta.is_none() {
                    meta = Some((
                        g.get_str("general.architecture").map(str::to_owned),
                        g.get_str("general.name").map(str::to_owned),
                    ));
                }
                if let Some(last) = g.tensors().iter().max_by_key(|t| t.offset)
                    && let Err(e) = g.tensor_data(last)
                {
                    error = Some(format!("{}: truncated file ({e})", p.display()));
                }
                for t in g.tensors() {
                    *quants.entry(format!("{:?}", t.ty)).or_default() += 1;
                    tensors += 1;
                }
            }
            Err(e) => error = Some(format!("{}: {e}", p.display())),
        }
    }
    let (arch, name) = meta.unwrap_or_default();
    let complete = shards.len() == expected
        && (1..=expected).all(|i| shards.contains_key(&i))
        && error.is_none();
    let mut v = json!({
        "path": first.display().to_string(),
        "name": name.unwrap_or_else(|| stem.to_owned()),
        "architecture": arch,
        "size_bytes": size,
        "shards_found": shards.len(),
        "shards_expected": expected,
        "complete": complete,
        "tensors": tensors,
        "quants": quants,
    });
    if let Some(e) = error {
        v["error"] = json!(e);
    }
    v
}

/// One line per model for humans.
#[must_use]
pub fn render_human(models: &[Value]) -> String {
    if models.is_empty() {
        return "No models found. Put a .gguf file in the models folder or pass --dir.\n".into();
    }
    let mut out = String::new();
    for m in models {
        let gib = m["size_bytes"].as_u64().unwrap_or(0) as f64 / (1u64 << 30) as f64;
        let quants: Vec<String> = m["quants"]
            .as_object()
            .into_iter()
            .flatten()
            .map(|(k, n)| format!("{k}x{n}"))
            .collect();
        let status = if m["complete"] == true {
            String::new()
        } else {
            format!(
                "  INCOMPLETE ({} of {} files)",
                m["shards_found"], m["shards_expected"]
            )
        };
        out.push_str(&format!(
            "{}  [{}]  {gib:.2} GiB  {}{status}\n    {}\n",
            m["name"].as_str().unwrap_or("?"),
            m["architecture"].as_str().unwrap_or("unknown"),
            quants.join(" "),
            m["path"].as_str().unwrap_or("")
        ));
    }
    out
}
