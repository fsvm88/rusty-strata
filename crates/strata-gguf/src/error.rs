//! Error type for the GGUF crate (S01-R008: typed errors, no panics on bad input).

use std::path::PathBuf;

/// Everything that can go wrong reading a GGUF file or dequantising a tensor.
#[derive(Debug, thiserror::Error)]
pub enum GgufError {
    /// I/O failure opening or mapping a file.
    #[error("{path}: {source}")]
    Io {
        /// File involved.
        path: PathBuf,
        /// Underlying error.
        source: std::io::Error,
    },
    /// The OS refused a page-cache advice for a mapped tensor.
    #[error("page-cache advice failed: {source}")]
    Advise {
        /// Underlying error.
        #[source]
        source: std::io::Error,
    },
    /// A positioned read of a tensor range failed.
    #[error("tensor range read failed: {source}")]
    Read {
        /// Underlying error.
        #[source]
        source: std::io::Error,
    },
    /// The file does not start with `GGUF`.
    #[error("not a GGUF file (bad magic)")]
    BadMagic,
    /// Only version 3 is supported.
    #[error("unsupported GGUF version {0} (only 3 is supported)")]
    UnsupportedVersion(u32),
    /// The data ended before a structure was complete.
    #[error("truncated GGUF data: need {need} bytes at offset {at}, file has {len}")]
    Truncated {
        /// Offset of the failed read.
        at: u64,
        /// Bytes needed.
        need: u64,
        /// Total length.
        len: u64,
    },
    /// A KV value had an unknown type id.
    #[error("unknown metadata value type {0}")]
    UnknownValueType(u32),
    /// Arrays nested deeper than the supported limit.
    #[error("metadata arrays nested too deeply")]
    TooDeep,
    /// A metadata key appears more than once (llama.cpp refuses the file too).
    #[error("duplicate metadata key `{0}`")]
    DuplicateKey(String),
    /// A count or length field is impossible for the remaining data.
    #[error("implausible {what} count {count}")]
    BadCount {
        /// What was being counted.
        what: &'static str,
        /// The claimed count.
        count: u64,
    },
    /// Tensor type id not known or not supported by this crate.
    #[error("unsupported ggml tensor type {id}{}", tensor.as_deref().map(|t| format!(" (tensor `{t}`)")).unwrap_or_default())]
    UnknownType {
        /// The numeric type id.
        id: u32,
        /// Tensor that carried it, when known.
        tensor: Option<String>,
    },
    /// `dims[0]` is not a multiple of the type's block size.
    #[error("tensor `{tensor}`: row length {ne0} is not a multiple of block size {block} ({ty})")]
    RowNotBlockMultiple {
        /// Tensor name.
        tensor: String,
        /// Row length.
        ne0: u64,
        /// Block size.
        block: u64,
        /// Type name.
        ty: &'static str,
    },
    /// Tensor has no dimensions, a zero dimension, or sizes overflow `u64`.
    #[error("tensor `{tensor}`: invalid dimensions {dims:?}")]
    BadDims {
        /// Tensor name.
        tensor: String,
        /// The dimensions.
        dims: Vec<u64>,
    },
    /// Tensor data lies outside the file.
    #[error("tensor `{tensor}`: data at {start}..{end} is outside the file ({len} bytes)")]
    DataOutOfRange {
        /// Tensor name.
        tensor: String,
        /// Absolute start.
        start: u64,
        /// Absolute end.
        end: u64,
        /// File length.
        len: u64,
    },
    /// Alignment key is zero.
    #[error("invalid general.alignment {0}")]
    BadAlignment(u64),
    /// `general.alignment` exists but is not an unsigned integer (llama.cpp requires UINT32).
    #[error("general.alignment is not a non-negative integer")]
    BadAlignmentKey,
    /// A tensor offset is not a multiple of the data alignment (S01-R004): its bytes would be read from the wrong place.
    #[error("tensor `{tensor}`: offset {offset} is not a multiple of the alignment {alignment}")]
    MisalignedOffset {
        /// Tensor name.
        tensor: String,
        /// Offset within the data section.
        offset: u64,
        /// Data alignment.
        alignment: u64,
    },
    /// Outer index out of range.
    #[error("tensor `{tensor}`: outer index {index} out of range ({count})")]
    OuterIndex {
        /// Tensor name.
        tensor: String,
        /// Requested.
        index: u64,
        /// Available.
        count: u64,
    },
    /// Buffer sizes passed to a dequantiser do not match the type geometry.
    #[error(
        "{ty}: source has {src} bytes and destination {dst} floats, which is not a whole number of blocks"
    )]
    BadBuffer {
        /// Type name.
        ty: &'static str,
        /// Source bytes.
        src: usize,
        /// Destination floats.
        dst: usize,
    },
    /// A shard of a split model is missing.
    #[error("missing shard {path}")]
    MissingShard {
        /// Expected path.
        path: PathBuf,
    },
    /// Two shards define the same tensor.
    #[error("tensor `{0}` appears in more than one shard")]
    DuplicateTensor(String),
    /// Sum of shard tensors differs from `split.tensors.count`.
    #[error("split tensor count mismatch: metadata says {expected}, shards hold {found}")]
    TensorCountMismatch {
        /// From metadata.
        expected: u64,
        /// Found.
        found: u64,
    },
    /// A tensor does not have the shape its reader expects.
    #[error("tensor {tensor}: expected dims {want:?}, found {found:?}")]
    Shape {
        /// Tensor name.
        tensor: String,
        /// The expected dimensions.
        want: Vec<u64>,
        /// The dimensions in the file.
        found: Vec<u64>,
    },
    /// A tensor's bytes are not as many as its shape and type need.
    #[error("tensor `{tensor}`: {found} bytes, expected {want}")]
    WrongLength {
        /// Tensor name.
        tensor: String,
        /// The bytes there are.
        found: usize,
        /// The bytes the shape needs.
        want: usize,
    },
    /// Unknown tensor name.
    #[error("no tensor named `{0}`")]
    NoSuchTensor(String),
    /// Shard file name does not follow `<stem>-NNNNN-of-MMMMM.gguf`.
    #[error("{0}: split metadata present but the file name is not `<name>-NNNNN-of-MMMMM.gguf`")]
    BadShardName(PathBuf),
    /// The shard count in the file name and in `split.count` disagree.
    #[error("split count mismatch: the file name says {name}, split.count says {meta}")]
    SplitCountMismatch {
        /// From the file name.
        name: u64,
        /// From `split.count`.
        meta: u64,
    },
    /// A shard's `split.no` does not match its position (llama.cpp refuses this too).
    #[error("{path}: split.no is {found}, expected {expected}")]
    SplitIndexMismatch {
        /// The shard file.
        path: PathBuf,
        /// The position the shard is opened at (0-based).
        expected: u64,
        /// The file's `split.no`.
        found: u64,
    },
}

/// Crate result alias.
pub type Result<T, E = GgufError> = std::result::Result<T, E>;
