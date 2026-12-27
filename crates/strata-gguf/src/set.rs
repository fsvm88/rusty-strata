//! Split (multi-shard) model sets (S01-R006).

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::error::{GgufError, Result};
use crate::file::{GgufFile, TensorAdvice, TensorInfo, Value};

/// All shards of a model opened together; metadata comes from shard 0.
pub struct GgufSet {
    shards: Vec<GgufFile>,
    order: Vec<String>,
    index: HashMap<String, (usize, usize)>,
}

/// The parts of a shard's file name, `<stem>-NNNNN-of-MMMMM.gguf`: the stem, the shard's number and how many there are. `None` for the
/// name of a whole model.
#[must_use]
pub fn shard_name(file: &str) -> Option<(&str, usize, usize)> {
    let number = |s: &str| {
        let digits = s.len() == 5 && s.bytes().all(|b| b.is_ascii_digit());
        digits.then(|| s.parse().ok()).flatten()
    };
    let (head, count) = file.strip_suffix(".gguf")?.rsplit_once("-of-")?;
    let (stem, no) = head.rsplit_once('-')?;
    Some((stem, number(no)?, number(count)?))
}

/// [`shard_name`] of the file at `path`.
fn split_name(path: &Path) -> Option<(&str, usize, usize)> {
    shard_name(path.file_name()?.to_str()?)
}

#[cfg(test)]
mod name_tests {
    use super::shard_name;

    // covers S01-R006
    #[test]
    fn a_shard_is_told_by_five_digits_twice() {
        assert_eq!(shard_name("m-00002-of-00005.gguf"), Some(("m", 2, 5)));
        assert_eq!(
            shard_name("a-of-b-Q4-00001-of-00001.gguf"),
            Some(("a-of-b-Q4", 1, 1))
        );
        for whole in [
            "m.gguf",
            "m-00002-of-00005",
            "m-2-of-5.gguf",
            "m-000002-of-000005.gguf",
            "m-0000a-of-00005.gguf",
            // Rust reads a sign as part of a number
            "m-+0001-of-+0002.gguf",
            "00002-of-00005.gguf",
        ] {
            assert_eq!(shard_name(whole), None, "{whole}");
        }
    }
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
        // the file name carries the shard count; the metadata copy must agree with it, and either one may be the only
        // source (S01-R006: a loader opens all shards named by the file)
        let name_count = split_name(&first).map(|(_, _, c)| c as u64);
        let meta_count = shard0.get_u64("split.count");
        if let (Some(n), Some(m)) = (name_count, meta_count)
            && n != m
        {
            return Err(GgufError::SplitCountMismatch { name: n, meta: m });
        }
        let count = match (name_count, meta_count) {
            (Some(n), _) => n,
            (None, Some(m)) => m,
            (None, None) => 1,
        }
        .max(1)
        .min(usize::MAX as u64) as usize;
        // llama.cpp checks `split.no` on every shard (`llama-model-loader.cpp:636-648`): swapped or mislabeled files
        // used to be assembled by name alone, producing a model with another shard's tensors in place
        let check_shard = |s: &GgufFile, idx: u64, path: &Path| -> Result<()> {
            if let Some(no) = s.get_u64("split.no")
                && no != idx
            {
                return Err(GgufError::SplitIndexMismatch {
                    path: path.to_path_buf(),
                    expected: idx,
                    found: no,
                });
            }
            if let Some(c) = s.get_u64("split.count")
                && c != count as u64
            {
                return Err(GgufError::SplitCountMismatch {
                    name: count as u64,
                    meta: c,
                });
            }
            Ok(())
        };
        check_shard(&shard0, 0, &first)?;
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
                let shard = GgufFile::open(&p)?;
                check_shard(&shard, i as u64 - 1, &p)?;
                shards.push(shard);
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

    /// Opens a single in-memory file as a set (tests and small fixtures). Split metadata is not followed: the set
    /// holds the one file.
    ///
    /// # Errors
    /// As [`GgufFile::from_bytes`].
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        let shard0 = GgufFile::from_bytes(bytes)?;
        let mut order = Vec::new();
        let mut index = HashMap::new();
        for (ti, t) in shard0.tensors().iter().enumerate() {
            if index.insert(t.name.clone(), (0, ti)).is_some() {
                return Err(GgufError::DuplicateTensor(t.name.clone()));
            }
            order.push(t.name.clone());
        }
        Ok(Self {
            shards: vec![shard0],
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

    /// The shard and tensor index of `name`, or the same missing-name error every reader reports.
    #[inline]
    fn located(&self, name: &str) -> Result<(usize, usize)> {
        self.index
            .get(name)
            .copied()
            .ok_or_else(|| GgufError::NoSuchTensor(name.to_owned()))
    }

    /// Raw tensor bytes.
    ///
    /// # Errors
    /// [`GgufError::NoSuchTensor`] or data errors.
    pub fn tensor_data(&self, name: &str) -> Result<&[u8]> {
        let (s, t) = self.located(name)?;
        self.shards[s].tensor_data(&self.shards[s].tensors()[t])
    }

    /// Advises the OS about the whole of tensor `name` (page-cache hints; a no-op for an in-memory set).
    ///
    /// # Errors
    /// [`GgufError::NoSuchTensor`], a data error, or [`GgufError::Advise`].
    pub fn advise_tensor(&self, name: &str, advice: TensorAdvice) -> Result<()> {
        let (s, t) = self.located(name)?;
        self.shards[s].advise_tensor(&self.shards[s].tensors()[t], advice)
    }

    /// Unmaps `len` bytes at `offset` (relative to the tensor's data) of tensor `name` from this process
    /// ([`TensorAdvice::DontNeed`]): they leave the resident set; the page cache may keep them, so a later access is often
    /// a page-cache hit rather than a storage read (S19-R166).
    ///
    /// The caller must have copied whatever it needs. A non-mapped set is a no-op.
    ///
    /// # Errors
    /// [`GgufError::NoSuchTensor`], [`GgufError::DataOutOfRange`] for a range outside the tensor, or
    /// [`GgufError::Advise`].
    pub fn drop_tensor_range(&self, name: &str, offset: u64, len: u64) -> Result<()> {
        self.advise_range(name, offset, len, TensorAdvice::DontNeed)
    }

    /// Copies `out.len()` bytes at `offset` (relative to the tensor's data) of tensor `name` into `out`, bypassing the
    /// mapping (see [`crate::GgufFile::read_tensor_range`]).
    ///
    /// # Errors
    /// [`GgufError::NoSuchTensor`], [`GgufError::DataOutOfRange`] for a range outside the tensor, [`GgufError::Read`].
    pub fn read_tensor_range(&self, name: &str, offset: u64, out: &mut [u8]) -> Result<()> {
        let (s, t) = self.located(name)?;
        self.shards[s].read_tensor_range(&self.shards[s].tensors()[t], offset, out)
    }

    /// [`Self::read_tensor_range`] without waiting for storage: `Ok(false)` when the bytes are not in memory (see
    /// [`crate::GgufFile::try_read_tensor_range`]).
    ///
    /// # Errors
    /// As [`Self::read_tensor_range`].
    pub fn try_read_tensor_range(&self, name: &str, offset: u64, out: &mut [u8]) -> Result<bool> {
        let (s, t) = self.located(name)?;
        self.shards[s].try_read_tensor_range(&self.shards[s].tensors()[t], offset, out)
    }

    /// Asks the kernel to read `len` bytes at `offset` of tensor `name` ahead (`MADV_WILLNEED`), without waiting: a later
    /// copy of the range finds the pages in memory, or at least with the reads already queued. A non-mapped set is a no-op.
    ///
    /// # Errors
    /// As [`Self::drop_tensor_range`].
    pub fn will_need_tensor_range(&self, name: &str, offset: u64, len: u64) -> Result<()> {
        self.advise_range(name, offset, len, TensorAdvice::WillNeed)
    }

    fn advise_range(&self, name: &str, offset: u64, len: u64, advice: TensorAdvice) -> Result<()> {
        let (s, t) = self.located(name)?;
        self.shards[s].advise_tensor_range(&self.shards[s].tensors()[t], offset, len, advice)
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

#[cfg(test)]
mod lookup_tests {
    use super::*;
    use crate::writer::{TensorSpec, write_gguf};

    fn file(name: &str, value: f32) -> GgufFile {
        GgufFile::from_bytes(write_gguf(
            &[],
            &[TensorSpec {
                name: name.into(),
                dims: vec![1],
                ty: crate::GgmlType::F32,
                data: value.to_le_bytes().to_vec(),
            }],
            32,
        ))
        .unwrap()
    }

    fn text<T: std::fmt::Debug>(r: Result<T>) -> String {
        r.unwrap_err().to_string()
    }

    #[test]
    fn one_lookup_preserves_the_shard_and_the_missing_name_error() {
        let set = GgufSet {
            shards: vec![file("a", 1.0), file("b", 2.0)],
            order: vec!["a".into(), "b".into()],
            index: HashMap::from([("a".into(), (0, 0)), ("b".into(), (1, 0))]),
        };
        assert_eq!(set.located("b").unwrap(), (1, 0));
        assert_eq!(set.tensor_data("b").unwrap(), 2.0f32.to_le_bytes());
        let want = "no tensor named `gone`";
        assert_eq!(text(set.located("gone")), want);
        assert_eq!(text(set.tensor_data("gone")), want);
        assert_eq!(
            text(set.advise_tensor("gone", TensorAdvice::DontNeed)),
            want
        );
        assert_eq!(text(set.read_tensor_range("gone", 0, &mut [])), want);
        assert_eq!(text(set.try_read_tensor_range("gone", 0, &mut [])), want);
        assert_eq!(text(set.drop_tensor_range("gone", 0, 1)), want);
        assert_eq!(text(set.will_need_tensor_range("gone", 0, 1)), want);
    }
}

/// What a model is, independent of its file name and layout (spec S16-R002): three digests, each moving only with its
/// own input, so a cache can tell "same weights, new tokenizer" from "different model".
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelId {
    /// `general.architecture`.
    pub arch: String,
    /// Hash of the architecture's hyper-parameters (`<arch>.*` keys).
    pub hparams: String,
    /// Hash of the tokenizer metadata (`tokenizer.*` keys).
    pub tokenizer: String,
    /// Hash of the tensor directory: names, shapes and storage types (not the weights' bytes).
    pub quants: String,
}

impl std::fmt::Display for ModelId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}:{}:{}:{}",
            self.arch, self.hparams, self.tokenizer, self.quants
        )
    }
}

fn digest(parts: impl IntoIterator<Item = String>) -> String {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    for p in parts {
        h.update((p.len() as u64).to_le_bytes());
        h.update(p.as_bytes());
    }
    h.finalize()
        .iter()
        .take(8)
        .map(|b| format!("{b:02x}"))
        .collect()
}

impl GgufSet {
    /// The model identity, computed from metadata and the tensor directory only.
    #[must_use]
    pub fn model_id(&self) -> ModelId {
        let arch = self
            .get_str("general.architecture")
            .unwrap_or("unknown")
            .to_owned();
        let prefix = format!("{arch}.");
        let mut meta: Vec<&(String, Value)> = self.shards[0].metadata().iter().collect();
        meta.sort_by(|a, b| a.0.cmp(&b.0));
        let part = |keep: &dyn Fn(&str) -> bool| {
            digest(
                meta.iter()
                    .filter(|(k, _)| keep(k))
                    .map(|(k, v)| format!("{k}={v:?}")),
            )
        };
        let hparams = part(&|k| k.starts_with(&prefix) || k == "general.architecture");
        let tokenizer = part(&|k| k.starts_with("tokenizer."));
        let mut tensors: Vec<&TensorInfo> = self
            .order
            .iter()
            .filter_map(|n| self.tensor_info(n))
            .collect();
        tensors.sort_by(|a, b| a.name.cmp(&b.name));
        let quants = digest(
            tensors
                .iter()
                .map(|t| format!("{}:{:?}:{:?}", t.name, t.dims, t.ty)),
        );
        ModelId {
            arch,
            hparams,
            tokenizer,
            quants,
        }
    }

    /// Checks that every shard's file holds all the bytes its tensor directory promises (a download cut short, a
    /// damaged copy). Reading such a file through the memory map would end in a crash (SIGBUS), so loaders call this
    /// first (spec S16-R005).
    ///
    /// # Errors
    /// [`GgufError::DataOutOfRange`] naming the first tensor that reaches beyond the file.
    pub fn check_complete(&self) -> Result<()> {
        for s in &self.shards {
            for t in s.tensors() {
                s.tensor_data(t)?;
            }
        }
        Ok(())
    }
}
