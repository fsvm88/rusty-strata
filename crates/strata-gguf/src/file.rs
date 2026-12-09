//! Single-file GGUF v3 reader (S01-R001..R005, R007, R008). Zero-copy: tensor data is borrowed from the mapping.

use std::collections::HashMap;
use std::path::Path;

use crate::error::{GgufError, Result};
use crate::types::GgmlType;

const MAX_DEPTH: u32 = 8;
const DEFAULT_ALIGNMENT: u64 = 32;
/// Most elements one metadata array may claim (S01-R025). Real arrays (token lists, merges, scores) are far below
/// this; the cap bounds the `Vec<Value>` allocation a hostile count can ask for (1 Mi × 32 B = 32 MiB), whatever the
/// file size. 1 Mi still leaves a million-token vocabulary room.
pub(crate) const MAX_ARRAY_LEN: u64 = 1 << 20;
/// Most encoded element data one metadata array may claim (S01-R025): the count times the element type's minimum size.
/// This is independent of the count cap (a 1 Mi u8 array is 1 MiB) and of the file-bytes check, which uses the bytes
/// that actually remain.
pub(crate) const MAX_ARRAY_MEMORY: u64 = 32 << 20;
/// Fewest bytes one key-value entry can occupy (key length 8, value type 4, a 1-byte value) (S01-R025).
const MIN_KV_BYTES: u64 = 13;
/// Most metadata entries a file may hold. Real models have a few hundred keys (the tokenizer lists are arrays, not
/// entries); the cap bounds the per-entry `String`/`Value` overhead a tiny file can ask for.
pub(crate) const MAX_KV_ENTRIES: u64 = 1 << 16;
/// Most tensors a file may declare (`llama.cpp`'s own limit is the same order; the biggest packs have < 100k).
pub(crate) const MAX_TENSORS: u64 = 1 << 18;
/// Fewest bytes one tensor-info entry can occupy (name length 8, dims count 4, type 4, offset 8) (S01-R025).
const MIN_TENSOR_BYTES: u64 = 24;

/// Fewest bytes one element of a metadata array of type `ty` occupies: strings 8 (length), arrays 12 (type and
/// count), a bool or byte 1. Unknown types count as 1; the element then fails to parse.
fn min_elem_bytes(ty: u32) -> u64 {
    match ty {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        8 | 10..=12 => 8,
        9 => 12,
        _ => 1,
    }
}

/// Whether elements of type `ty` have a fixed size (so the count alone fixes the bytes they need).
fn fixed_elem_bytes(ty: u32) -> bool {
    matches!(ty, 0..=7 | 10..=12)
}

/// A metadata value (GGUF value types 0..=12).
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    /// u8
    U8(u8),
    /// i8
    I8(i8),
    /// u16
    U16(u16),
    /// i16
    I16(i16),
    /// u32
    U32(u32),
    /// i32
    I32(i32),
    /// f32
    F32(f32),
    /// bool
    Bool(bool),
    /// UTF-8 string (invalid sequences replaced by U+FFFD)
    Str(String),
    /// array (elements share one type)
    Array(Vec<Value>),
    /// u64
    U64(u64),
    /// i64
    I64(i64),
    /// f64
    F64(f64),
}

impl Value {
    /// Any non-negative integer value as `u64`.
    #[must_use]
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(v) => Some(u64::from(v)),
            Self::U16(v) => Some(u64::from(v)),
            Self::U32(v) => Some(u64::from(v)),
            Self::U64(v) => Some(v),
            Self::I8(v) => u64::try_from(v).ok(),
            Self::I16(v) => u64::try_from(v).ok(),
            Self::I32(v) => u64::try_from(v).ok(),
            Self::I64(v) => u64::try_from(v).ok(),
            _ => None,
        }
    }

    /// Integer value as `i64` (any signed or unsigned integer type that fits).
    #[must_use]
    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            Self::U8(v) => Some(i64::from(v)),
            Self::U16(v) => Some(i64::from(v)),
            Self::U32(v) => Some(i64::from(v)),
            Self::U64(v) => i64::try_from(v).ok(),
            Self::I8(v) => Some(i64::from(v)),
            Self::I16(v) => Some(i64::from(v)),
            Self::I32(v) => Some(i64::from(v)),
            Self::I64(v) => Some(v),
            _ => None,
        }
    }

    /// String value.
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        if let Self::Str(s) = self {
            Some(s)
        } else {
            None
        }
    }
}

/// One entry of the tensor directory.
#[derive(Debug, Clone, PartialEq)]
pub struct TensorInfo {
    /// Tensor name.
    pub name: String,
    /// Dimensions, innermost (contiguous) first.
    pub dims: Vec<u64>,
    /// Storage type.
    pub ty: GgmlType,
    /// Offset relative to the start of the data section.
    pub offset: u64,
}

impl TensorInfo {
    fn bad_dims(&self) -> GgufError {
        GgufError::BadDims {
            tensor: self.name.clone(),
            dims: self.dims.clone(),
        }
    }

    /// Number of elements (saturating at `u64::MAX` on overflow).
    #[must_use]
    pub fn n_elements(&self) -> u64 {
        self.dims
            .iter()
            .try_fold(1u64, |a, &d| a.checked_mul(d))
            .unwrap_or(u64::MAX)
    }

    /// Bytes in one row (`dims[0]` elements).
    ///
    /// # Errors
    /// [`GgufError::RowNotBlockMultiple`] or [`GgufError::BadDims`].
    pub fn row_bytes(&self) -> Result<u64> {
        let ne0 = *self.dims.first().ok_or_else(|| self.bad_dims())?;
        if ne0 == 0 {
            return Err(self.bad_dims());
        }
        let block = self.ty.block_elems() as u64;
        if !ne0.is_multiple_of(block) {
            return Err(GgufError::RowNotBlockMultiple {
                tensor: self.name.clone(),
                ne0,
                block,
                ty: self.ty.name(),
            });
        }
        (ne0 / block)
            .checked_mul(self.ty.block_bytes() as u64)
            .ok_or_else(|| self.bad_dims())
    }

    /// Total bytes of the tensor.
    ///
    /// # Errors
    /// As [`Self::row_bytes`], plus overflow.
    pub fn n_bytes(&self) -> Result<u64> {
        // no dims at all is an error here, not a slice panic (S01-R008); a zero dimension cannot describe a tensor
        let rest = self.dims.get(1..).ok_or_else(|| self.bad_dims())?;
        if rest.contains(&0) {
            return Err(self.bad_dims());
        }
        let rows = rest.iter().try_fold(1u64, |a, &d| a.checked_mul(d));
        rows.and_then(|r| r.checked_mul(self.row_bytes().ok()?))
            .ok_or_else(|| {
                // report the more specific row error when that is the cause
                self.row_bytes().err().unwrap_or_else(|| self.bad_dims())
            })
    }

    /// The `index`-th slice along the last dimension of `data` (the whole tensor): e.g. one expert of
    /// a fused `[in, out, n_expert]` tensor.
    ///
    /// A one-dimensional block-quantised tensor has no finer slice: its elements are packed inside a block, so the
    /// call is refused with [`GgufError::BadDims`] rather than returning a byte from the middle of a block.
    ///
    /// # Errors
    /// [`GgufError::OuterIndex`] when `index` is out of range.
    pub fn slice_outer<'a>(&self, data: &'a [u8], index: u64) -> Result<&'a [u8]> {
        let count = *self.dims.last().ok_or_else(|| self.bad_dims())?;
        if index >= count {
            return Err(GgufError::OuterIndex {
                tensor: self.name.clone(),
                index,
                count,
            });
        }
        if self.dims.len() == 1 && self.ty.block_elems() > 1 {
            return Err(self.bad_dims());
        }
        let chunk = self.n_bytes()? / count;
        let trunc = |at: u64| GgufError::Truncated {
            at,
            need: chunk,
            len: data.len() as u64,
        };
        // `index < count` and `chunk * count <= n_bytes`, so these cannot overflow; checked anyway
        let start = index.checked_mul(chunk).ok_or_else(|| trunc(u64::MAX))?;
        let end = start.checked_add(chunk).ok_or_else(|| trunc(start))?;
        let range = usize::try_from(start).ok().zip(usize::try_from(end).ok());
        range
            .and_then(|(s, e)| data.get(s..e))
            .ok_or_else(|| trunc(start))
    }
}

enum Backing {
    /// The mapping and the file it maps (kept for positioned reads that bypass the mapping, S19-R166).
    Map(memmap2::Mmap, std::fs::File),
    Owned(Vec<u8>),
}

impl Backing {
    fn bytes(&self) -> &[u8] {
        match self {
            Self::Map(m, _) => m,
            Self::Owned(v) => v,
        }
    }
}

/// Page-cache advice for a tensor range (S01-R006 page hints; S04's PLE table).
///
/// The advice is advisory: the bytes are always correct, and a non-mapped [`GgufFile`] (an in-memory test set) treats
/// every advice as a no-op. `DontNeed` drops clean file-backed pages, so the next access reads them from storage again;
/// the caller must not hold a slice across it (the engine drops after copying the row).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TensorAdvice {
    /// Expect random access: disable readahead.
    Random,
    /// Read the pages ahead.
    WillNeed,
    /// Drop the pages from the page cache.
    DontNeed,
}

/// An opened GGUF file.
pub struct GgufFile {
    backing: Backing,
    version: u32,
    metadata: Vec<(String, Value)>,
    meta_index: HashMap<String, usize>,
    tensors: Vec<TensorInfo>,
    tensor_index: HashMap<String, usize>,
    alignment: u64,
    data_start: u64,
}

struct Cursor<'a> {
    b: &'a [u8],
    pos: u64,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: u64) -> Result<&'a [u8]> {
        let len = self.b.len() as u64;
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= len)
            .ok_or(GgufError::Truncated {
                at: self.pos,
                need: n,
                len,
            })?;
        let trunc = || GgufError::Truncated {
            at: self.pos,
            need: n,
            len,
        };
        let (start, stop) = (
            usize::try_from(self.pos).map_err(|_| trunc())?,
            usize::try_from(end).map_err(|_| trunc())?,
        );
        let s = self.b.get(start..stop).ok_or_else(trunc)?;
        self.pos = end;
        Ok(s)
    }
    fn remaining(&self) -> u64 {
        self.b.len() as u64 - self.pos.min(self.b.len() as u64)
    }
    /// The next `N` bytes as an array (`take` returned exactly `N`, so the conversion cannot fail; it is still an
    /// error and not a panic).
    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        let at = self.pos;
        self.take(N as u64)?
            .try_into()
            .map_err(|_| GgufError::Truncated {
                at,
                need: N as u64,
                len: self.b.len() as u64,
            })
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.array()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.array()?))
    }
    fn string(&mut self) -> Result<String> {
        let n = self.u64()?;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }

    fn value(&mut self, ty: u32, depth: u32) -> Result<Value> {
        macro_rules! num {
            ($v:ident, $t:ty, $n:expr) => {
                Value::$v(<$t>::from_le_bytes(self.array::<$n>()?))
            };
        }
        Ok(match ty {
            0 => Value::U8(u8::from_le_bytes(self.array()?)),
            1 => Value::I8(i8::from_le_bytes(self.array()?)),
            2 => num!(U16, u16, 2),
            3 => num!(I16, i16, 2),
            4 => num!(U32, u32, 4),
            5 => num!(I32, i32, 4),
            6 => num!(F32, f32, 4),
            7 => Value::Bool(u8::from_le_bytes(self.array()?) != 0),
            8 => Value::Str(self.string()?),
            9 => {
                if depth >= MAX_DEPTH {
                    return Err(GgufError::TooDeep);
                }
                let et = self.u32()?;
                let n = self.u64()?;
                // the element type is part of the file's shape: an unknown one is refused even when the array is empty
                // (llama.cpp switches on it too)
                if et > 12 {
                    return Err(GgufError::UnknownValueType(et));
                }
                // every element takes at least `min` bytes: reject impossible counts before allocating (S01-R025)
                let min = min_elem_bytes(et);
                let fits = n
                    .checked_mul(min)
                    .is_some_and(|need| need <= self.remaining());
                let fits_memory = n
                    .checked_mul(min)
                    .is_some_and(|need| need <= MAX_ARRAY_MEMORY);
                if n > MAX_ARRAY_LEN || !fits || !fits_memory {
                    return Err(GgufError::BadCount {
                        what: "array element",
                        count: n,
                    });
                }
                // the count is exact only for fixed-size elements; others grow as they parse
                let mut v = if fixed_elem_bytes(et) {
                    Vec::with_capacity(usize::try_from(n).unwrap_or(0))
                } else {
                    Vec::new()
                };
                for _ in 0..n {
                    v.push(self.value(et, depth + 1)?);
                }
                Value::Array(v)
            }
            10 => num!(U64, u64, 8),
            11 => num!(I64, i64, 8),
            12 => num!(F64, f64, 8),
            other => return Err(GgufError::UnknownValueType(other)),
        })
    }
}

impl GgufFile {
    /// Maps and parses the file at `path`.
    ///
    /// # Errors
    /// I/O and format errors; see [`GgufError`].
    #[allow(unsafe_code)] // the memory map; see the SAFETY comment inside
    pub fn open(path: &Path) -> Result<Self> {
        let io = |source| GgufError::Io {
            path: path.to_path_buf(),
            source,
        };
        let f = std::fs::File::open(path).map_err(io)?;
        // SAFETY: the mapping is read-only and private; we never expose mutable access. As with any mmap, another
        // process truncating the file while mapped could fault (SIGBUS); model files are treated as immutable.
        let map = unsafe { memmap2::Mmap::map(&f) }.map_err(io)?;
        Self::parse(Backing::Map(map, f))
    }

    /// Parses an in-memory file (tests, small fixtures).
    ///
    /// # Errors
    /// Format errors; see [`GgufError`].
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        Self::parse(Backing::Owned(bytes))
    }

    fn parse(backing: Backing) -> Result<Self> {
        let (version, metadata, tensors, header_end) = {
            let mut c = Cursor {
                b: backing.bytes(),
                pos: 0,
            };
            if c.take(4).map_err(|_| GgufError::BadMagic)? != b"GGUF" {
                return Err(GgufError::BadMagic);
            }
            let version = c.u32()?;
            if version != 3 {
                return Err(GgufError::UnsupportedVersion(version));
            }
            let n_tensors = c.u64()?;
            let n_kv = c.u64()?;
            // every entry takes at least its minimum size: a count beyond what the rest of the file can hold is
            // rejected before anything is allocated for it (S01-R025). The fixed caps bound the per-entry `String` +
            // `Value` overhead too (a 100 MB file of empty keys would otherwise build ~800 MB of metadata).
            if n_kv > MAX_KV_ENTRIES || n_kv > c.remaining() / MIN_KV_BYTES {
                return Err(GgufError::BadCount {
                    what: "metadata key",
                    count: n_kv,
                });
            }
            let mut metadata = Vec::new();
            for _ in 0..n_kv {
                let key = c.string()?;
                let ty = c.u32()?;
                metadata.push((key, c.value(ty, 0)?));
            }
            if n_tensors > MAX_TENSORS || n_tensors > c.remaining() / MIN_TENSOR_BYTES {
                return Err(GgufError::BadCount {
                    what: "tensor",
                    count: n_tensors,
                });
            }
            let mut tensors = Vec::new();
            for _ in 0..n_tensors {
                let name = c.string()?;
                let nd = c.u32()?;
                if u64::from(nd) * 8 > c.remaining() {
                    return Err(GgufError::BadCount {
                        what: "tensor dimension",
                        count: u64::from(nd),
                    });
                }
                let dims = (0..nd).map(|_| c.u64()).collect::<Result<Vec<_>>>()?;
                let id = c.u32()?;
                let ty = GgmlType::from_id(id).map_err(|_| GgufError::UnknownType {
                    id,
                    tensor: Some(name.clone()),
                })?;
                let offset = c.u64()?;
                tensors.push(TensorInfo {
                    name,
                    dims,
                    ty,
                    offset,
                });
            }
            (version, metadata, tensors, c.pos)
        };
        // A duplicate key has no single meaning (last-wins here, first-wins elsewhere); llama.cpp refuses the file.
        let mut meta_index: HashMap<String, usize> = HashMap::with_capacity(metadata.len());
        for (i, (k, _)) in metadata.iter().enumerate() {
            if meta_index.insert(k.clone(), i).is_some() {
                return Err(GgufError::DuplicateKey(k.clone()));
            }
        }
        let alignment = if let Some(&i) = meta_index.get("general.alignment") {
            let value = metadata
                .get(i)
                .map(|(_, v)| v)
                .ok_or(GgufError::BadAlignmentKey)?;
            // llama.cpp reads a UINT32; a signed or 64-bit spelling above u32 must be a typed error, not a silent
            // data_start far into the file
            let a = value
                .as_u64()
                .filter(|a| *a <= u64::from(u32::MAX))
                .ok_or(GgufError::BadAlignmentKey)?;
            // llama.cpp requires a power of two; a different value would silently move every tensor start
            if a == 0 || !a.is_power_of_two() {
                return Err(GgufError::BadAlignment(a));
            }
            a
        } else {
            DEFAULT_ALIGNMENT
        };
        if let Some(t) = tensors.iter().find(|t| t.offset % alignment != 0) {
            return Err(GgufError::MisalignedOffset {
                tensor: t.name.clone(),
                offset: t.offset,
                alignment,
            });
        }
        let data_start = header_end.div_ceil(alignment).saturating_mul(alignment);
        let mut tensor_index: HashMap<String, usize> = HashMap::with_capacity(tensors.len());
        for (i, t) in tensors.iter().enumerate() {
            if tensor_index.insert(t.name.clone(), i).is_some() {
                return Err(GgufError::DuplicateTensor(t.name.clone()));
            }
        }
        Ok(Self {
            backing,
            version,
            metadata,
            meta_index,
            tensors,
            tensor_index,
            alignment,
            data_start,
        })
    }

    /// GGUF version (always 3).
    #[must_use]
    pub fn version(&self) -> u32 {
        self.version
    }

    /// Data alignment in bytes.
    #[must_use]
    pub fn alignment(&self) -> u64 {
        self.alignment
    }

    /// Metadata in file order.
    #[must_use]
    pub fn metadata(&self) -> &[(String, Value)] {
        &self.metadata
    }

    /// Metadata lookup.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.meta_index
            .get(key)
            .and_then(|&i| self.metadata.get(i))
            .map(|(_, v)| v)
    }

    /// Integer metadata as `u64`.
    #[must_use]
    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.get(key)?.as_u64()
    }

    /// String metadata.
    #[must_use]
    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.get(key)?.as_str()
    }

    /// Tensor directory in file order.
    #[must_use]
    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    /// Tensor lookup by name.
    #[must_use]
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensor_index
            .get(name)
            .and_then(|&i| self.tensors.get(i))
    }

    /// The raw bytes of a tensor, borrowed from the file mapping.
    ///
    /// # Errors
    /// Size errors from [`TensorInfo::n_bytes`] or [`GgufError::DataOutOfRange`] when the file is too short.
    pub fn tensor_data(&self, t: &TensorInfo) -> Result<&[u8]> {
        let n = t.n_bytes()?;
        let all = self.backing.bytes();
        let len = all.len() as u64;
        let range = self
            .data_start
            .checked_add(t.offset)
            .and_then(|s| s.checked_add(n).map(|e| (s, e)))
            .filter(|&(_, e)| e <= len);
        let bytes =
            range.and_then(|(s, e)| all.get(usize::try_from(s).ok()?..usize::try_from(e).ok()?));
        match bytes {
            Some(b) => Ok(b),
            None => Err(GgufError::DataOutOfRange {
                tensor: t.name.clone(),
                start: self.data_start.saturating_add(t.offset),
                end: self.data_start.saturating_add(t.offset).saturating_add(n),
                len,
            }),
        }
    }

    /// Copies `out.len()` bytes at `offset` (relative to the tensor's data) of `t` into `out`: the bytes of
    /// [`Self::tensor_data`] at that range. A mapped file reads them with a positioned read (`pread`) instead of through the
    /// mapping, so the pages never enter this process's page tables: a streamed table needs no `DontNeed` after each row
    /// (that drop zaps the row's page-table entries, a TLB shootdown on every core running the process, ~8 us a row
    /// measured, S19-R166); the pages stay in the shared, reclaimable page cache as they did with the drop.
    ///
    /// # Errors
    /// [`GgufError::DataOutOfRange`] for a range outside the tensor, [`GgufError::Read`] when the read fails.
    pub fn read_tensor_range(&self, t: &TensorInfo, offset: u64, out: &mut [u8]) -> Result<()> {
        let (src, at) = self.tensor_range(t, offset, out.len())?;
        match &self.backing {
            #[cfg(unix)]
            Backing::Map(_, f) => {
                use std::os::unix::fs::FileExt as _;
                f.read_exact_at(out, at)
                    .map_err(|source| GgufError::Read { source })
            }
            _ => {
                out.copy_from_slice(src);
                Ok(())
            }
        }
    }

    /// [`Self::read_tensor_range`] without waiting for storage: `Ok(true)` with the bytes in `out`, `Ok(false)` (and `out`
    /// unspecified) when some of them are not in the page cache, so a read would block. On Linux a mapped file reads with
    /// `preadv2(RWF_NOWAIT)`; a file system without it, another OS, and an in-memory file read as [`Self::read_tensor_range`]
    /// does. A caller serves the cached rows of a small batch inline and sends only the others to a parallel blocking read
    /// (S19-R166).
    ///
    /// # Errors
    /// As [`Self::read_tensor_range`].
    #[allow(unsafe_code)] // preadv2; see the SAFETY comment inside
    pub fn try_read_tensor_range(
        &self,
        t: &TensorInfo,
        offset: u64,
        out: &mut [u8],
    ) -> Result<bool> {
        #[cfg(target_os = "linux")]
        if let Backing::Map(_, f) = &self.backing {
            use std::os::fd::AsRawFd as _;
            let (_, at) = self.tensor_range(t, offset, out.len())?;
            let at = libc::off_t::try_from(at).map_err(|_| GgufError::DataOutOfRange {
                tensor: t.name.clone(),
                start: offset,
                end: offset.saturating_add(out.len() as u64),
                len: at,
            })?;
            let iov = libc::iovec {
                iov_base: out.as_mut_ptr().cast(),
                iov_len: out.len(),
            };
            // SAFETY: `iov` describes `out`, valid for writes of `out.len()` bytes for the whole call; the descriptor is
            // the open file `f` owns; one iovec.
            let n = unsafe { libc::preadv2(f.as_raw_fd(), &iov, 1, at, libc::RWF_NOWAIT) };
            if usize::try_from(n).is_ok_and(|n| n == out.len()) {
                return Ok(true);
            }
            if n >= 0 {
                // a short read: the tail is not cached
                return Ok(false);
            }
            let e = std::io::Error::last_os_error();
            return match e.raw_os_error() {
                Some(libc::EAGAIN | libc::EINTR) => Ok(false),
                // no RWF_NOWAIT here (an old kernel or a file system without it): the blocking read
                Some(libc::EOPNOTSUPP | libc::EINVAL | libc::ENOSYS) => {
                    self.read_tensor_range(t, offset, out).map(|()| true)
                }
                _ => Err(GgufError::Read { source: e }),
            };
        }
        self.read_tensor_range(t, offset, out).map(|()| true)
    }

    /// The `len` bytes at `offset` of `t`'s data as a slice of the backing, and their absolute file position.
    fn tensor_range(&self, t: &TensorInfo, offset: u64, len: usize) -> Result<(&[u8], u64)> {
        let data = self.tensor_data(t)?;
        let len = len as u64;
        let end = offset.checked_add(len).filter(|&e| e <= data.len() as u64);
        let Some(end) = end else {
            return Err(GgufError::DataOutOfRange {
                tensor: t.name.clone(),
                start: offset,
                end: offset.saturating_add(len),
                len: data.len() as u64,
            });
        };
        // usize: `end` is at most `data.len()`; `tensor_data` proved data_start + t.offset + end lies inside the file, so
        // the sum cannot overflow
        Ok((
            &data[offset as usize..end as usize],
            self.data_start + t.offset + offset,
        ))
    }

    /// Advises the OS about `len` bytes at `offset` (relative to the tensor's data) of `t`.
    ///
    /// A non-mapped file (an in-memory test set) treats every advice as a no-op. The range is checked before any
    /// syscall; an out-of-range request is a typed error, never a madvise on unrelated pages.
    ///
    /// # Errors
    /// [`GgufError::DataOutOfRange`] for a range outside the tensor, [`GgufError::Advise`] when the OS refuses the
    /// advice.
    #[cfg(unix)]
    #[allow(unsafe_code)] // madvise(DONTNEED); see the SAFETY comment inside
    pub fn advise_tensor_range(
        &self,
        t: &TensorInfo,
        offset: u64,
        len: u64,
        advice: TensorAdvice,
    ) -> Result<()> {
        let n = t.n_bytes()?;
        let end = offset
            .checked_add(len)
            .ok_or_else(|| GgufError::DataOutOfRange {
                tensor: t.name.clone(),
                start: offset,
                end: u64::MAX,
                len: n,
            })?;
        if end > n {
            return Err(GgufError::DataOutOfRange {
                tensor: t.name.clone(),
                start: offset,
                end,
                len: n,
            });
        }
        let start = self
            .data_start
            .checked_add(t.offset)
            .and_then(|s| s.checked_add(offset))
            .ok_or_else(|| GgufError::DataOutOfRange {
                tensor: t.name.clone(),
                start: offset,
                end,
                len: n,
            })?;
        let (start, len) = match (usize::try_from(start), usize::try_from(len)) {
            (Ok(s), Ok(l)) => (s, l),
            _ => {
                return Err(GgufError::DataOutOfRange {
                    tensor: t.name.clone(),
                    start,
                    end,
                    len: self.backing.bytes().len() as u64,
                });
            }
        };
        match &self.backing {
            Backing::Map(map, _file) => {
                let result = match advice {
                    TensorAdvice::Random => {
                        // the positioned reads of `read_tensor_range` go through the descriptor, not the mapping: without
                        // the hint there a missed row reads ahead (S19-R166). Linux keeps it per open file, not per range.
                        #[cfg(target_os = "linux")]
                        {
                            use std::os::fd::AsRawFd as _;
                            // SAFETY: an advisory call on a descriptor `_file` owns; no memory is passed.
                            let rc = unsafe {
                                libc::posix_fadvise(
                                    _file.as_raw_fd(),
                                    0,
                                    0,
                                    libc::POSIX_FADV_RANDOM,
                                )
                            };
                            if rc != 0 {
                                return Err(GgufError::Advise {
                                    source: std::io::Error::from_raw_os_error(rc),
                                });
                            }
                        }
                        map.advise_range(memmap2::Advice::Random, start, len)
                    }
                    TensorAdvice::WillNeed => {
                        map.advise_range(memmap2::Advice::WillNeed, start, len)
                    }
                    TensorAdvice::DontNeed => {
                        // SAFETY: the mapping is read-only, the caller copied the bytes it needs before this call, and
                        // the kernel repopulates a file-backed page from the file on the next access. No Rust reference
                        // to the range is live here (the caller must not hold one; `drop_tensor_range` documents that).
                        unsafe {
                            map.unchecked_advise_range(
                                memmap2::UncheckedAdvice::DontNeed,
                                start,
                                len,
                            )
                        }
                    }
                };
                result.map_err(|source| GgufError::Advise { source })
            }
            Backing::Owned(_) => Ok(()),
        }
    }

    /// [`Self::advise_tensor_range`] for a non-Unix target: validates the range and does nothing.
    ///
    /// # Errors
    /// [`GgufError::DataOutOfRange`] for a range outside the tensor.
    #[cfg(not(unix))]
    pub fn advise_tensor_range(
        &self,
        t: &TensorInfo,
        offset: u64,
        len: u64,
        _advice: TensorAdvice,
    ) -> Result<()> {
        let n = t.n_bytes()?;
        let end = offset
            .checked_add(len)
            .ok_or_else(|| GgufError::DataOutOfRange {
                tensor: t.name.clone(),
                start: offset,
                end: u64::MAX,
                len: n,
            })?;
        if end > n {
            return Err(GgufError::DataOutOfRange {
                tensor: t.name.clone(),
                start: offset,
                end,
                len: n,
            });
        }
        Ok(())
    }

    /// Advises the OS about the whole tensor range.
    ///
    /// # Errors
    /// As [`Self::advise_tensor_range`].
    pub fn advise_tensor(&self, t: &TensorInfo, advice: TensorAdvice) -> Result<()> {
        let n = t.n_bytes()?;
        self.advise_tensor_range(t, 0, n, advice)
    }
}

impl std::fmt::Debug for GgufFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GgufFile")
            .field("version", &self.version)
            .field("metadata_keys", &self.metadata.len())
            .field("tensors", &self.tensors.len())
            .field("alignment", &self.alignment)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::{GgufFile, MAX_ARRAY_LEN};
    use crate::error::GgufError;

    /// A GGUF with one metadata key `a`, an array of `n` u8 values, and `n` backing bytes.
    fn file_with_u8_array(n: u64) -> Vec<u8> {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(0u64.to_le_bytes()); // tensors
        b.extend(1u64.to_le_bytes()); // metadata entries
        b.extend(1u64.to_le_bytes()); // key length
        b.push(b'a');
        b.extend(9u32.to_le_bytes()); // value type: array
        b.extend(1u32.to_le_bytes()); // element type: u8
        b.extend(n.to_le_bytes());
        b.resize(b.len() + usize::try_from(n).unwrap(), 0);
        b
    }

    #[test]
    fn the_array_count_cap_binds_independently_of_the_byte_budget() {
        // 1 Mi + 1 bytes is far below the 32 MiB element budget and the file backs every element, so only the count
        // cap can refuse this file. Before the cap was lowered to 2^20 it could never bind: the old `Value`-sized
        // memory check always fired first.
        let err = GgufFile::from_bytes(file_with_u8_array(MAX_ARRAY_LEN + 1)).unwrap_err();
        match err {
            GgufError::BadCount { what, count } => {
                assert_eq!(what, "array element");
                assert_eq!(count, MAX_ARRAY_LEN + 1);
            }
            other => panic!("want BadCount, got {other:?}"),
        }
        // exactly at the cap the same shape parses (1 MiB of encoded data)
        let ok = GgufFile::from_bytes(file_with_u8_array(MAX_ARRAY_LEN)).unwrap();
        assert_eq!(ok.metadata().len(), 1);
    }
}
