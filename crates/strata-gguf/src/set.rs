//! Split (multi-shard) model sets (S01-R006).

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::error::{GgufError, Result};
use crate::file::{GgufFile, TensorInfo, Value};

/// All shards of a model opened together; metadata comes from shard 0.
pub struct GgufSet {
    shards: Vec<GgufFile>,
    order: Vec<String>,
    index: HashMap<String, (usize, usize)>,
}

/// Parses `<stem>-NNNNN-of-MMMMM.gguf` into `(stem, no, count)`.
fn split_name(path: &Path) -> Option<(String, usize, usize)> {
    let name = path.file_name()?.to_str()?.strip_suffix(".gguf")?;
    let (head, count) = name.rsplit_once("-of-")?;
    let (stem, no) = head.rsplit_once('-')?;
    (no.len() == 5 && count.len() == 5).then_some(())?;
    Some((stem.to_owned(), no.parse().ok()?, count.parse().ok()?))
}

impl GgufSet {
    /// Opens a single file or every shard of a split set, given any one shard's path.
    ///
    /// # Errors
    /// Missing shards, duplicate tensors, count mismatches and per-file errors.
    pub fn open(path: &Path) -> Result<Self> {
        let first = match split_name(path) {
            Some((stem, _, count)) if count > 1 => {
                let dir = path.parent().unwrap_or_else(|| Path::new("."));
                let p0 = dir.join(format!("{stem}-{:05}-of-{count:05}.gguf", 1));
                if p0.exists() {
                    p0
                } else {
                    return Err(GgufError::MissingShard { path: p0 });
                }
            }
            _ => path.to_path_buf(),
        };
        let shard0 = GgufFile::open(&first)?;
        let count = shard0.get_u64("split.count").unwrap_or(1).max(1) as usize;
        let mut shards = vec![shard0];
        if count > 1 {
            let (stem, _, _) =
                split_name(&first).ok_or_else(|| GgufError::BadShardName(first.clone()))?;
            let dir = first.parent().unwrap_or_else(|| Path::new("."));
            for i in 2..=count {
                let p: PathBuf = dir.join(format!("{stem}-{i:05}-of-{count:05}.gguf"));
                if !p.exists() {
                    return Err(GgufError::MissingShard { path: p });
                }
                shards.push(GgufFile::open(&p)?);
            }
        }
        let mut order = Vec::new();
        let mut index = HashMap::new();
        for (si, s) in shards.iter().enumerate() {
            for (ti, t) in s.tensors().iter().enumerate() {
                if index.insert(t.name.clone(), (si, ti)).is_some() {
                    return Err(GgufError::DuplicateTensor(t.name.clone()));
                }
                order.push(t.name.clone());
            }
        }
        if let Some(expected) = shards[0].get_u64("split.tensors.count")
            && count > 1
            && expected != order.len() as u64
        {
            return Err(GgufError::TensorCountMismatch {
                expected,
                found: order.len() as u64,
            });
        }
        Ok(Self {
            shards,
            order,
            index,
        })
    }

    /// Number of files.
    #[must_use]
    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    /// Metadata lookup (shard 0).
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.shards[0].get(key)
    }

    /// String metadata (shard 0).
    #[must_use]
    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.shards[0].get_str(key)
    }

    /// Integer metadata (shard 0).
    #[must_use]
    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.shards[0].get_u64(key)
    }

    /// Tensor names, shard by shard in file order.
    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.order.iter().map(String::as_str)
    }

    /// Tensor directory entry.
    #[must_use]
    pub fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        let &(s, t) = self.index.get(name)?;
        Some(&self.shards[s].tensors()[t])
    }

    /// Raw tensor bytes.
    ///
    /// # Errors
    /// [`GgufError::NoSuchTensor`] or data errors.
    pub fn tensor_data(&self, name: &str) -> Result<&[u8]> {
        let &(s, t) = self
            .index
            .get(name)
            .ok_or_else(|| GgufError::NoSuchTensor(name.to_owned()))?;
        self.shards[s].tensor_data(&self.shards[s].tensors()[t])
    }
}

impl std::fmt::Debug for GgufSet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GgufSet")
            .field("shards", &self.shards.len())
            .field("tensors", &self.order.len())
            .finish()
    }
}
