//! KV cache storage formats and the packed/unpacked store (spec S07-R004).

/// Storage precision of cached keys and values (spec S07-R004).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KvFormat {
    /// Full precision (4 bytes per value).
    #[default]
    F32,
    /// IEEE half precision, stored as 16 bits (2 bytes per value; llama.cpp's default cache type).
    F16,
    /// Signed 8 bits with one f32 scale per head row (about 1.03 bytes per value at head size 128).
    Int8,
    /// Signed 4 bits (two per byte) with one f32 scale per head row (about 0.53 bytes per value at head size 128).
    Q4,
    /// Keys as [`Self::Int8`], values as [`Self::Q4`]: keys steer which cells matter, so they keep more bits.
    K8V4,
}

impl KvFormat {
    /// Parses a command-line / config spelling.
    ///
    /// # Errors
    /// The list of valid names.
    pub fn parse(name: &str) -> Result<Self, String> {
        match name.to_ascii_lowercase().as_str() {
            "f32" | "fp32" => Ok(Self::F32),
            "f16" | "fp16" => Ok(Self::F16),
            "int8" | "q8_0" | "q8" => Ok(Self::Int8),
            "q4" | "q4_0" => Ok(Self::Q4),
            "k8v4" => Ok(Self::K8V4),
            _ => Err(format!(
                "unknown KV format {name:?}; choose f32, f16, int8, q4_0 or k8v4"
            )),
        }
    }
}

/// Storage of one side (keys or values) of a layer's cache, `[pos][kv_head][head_dim]` flattened.
#[derive(Clone, Debug)]
pub enum KvStore {
    /// 32-bit floats.
    F32(Vec<f32>),
    /// 16-bit floats (bit patterns).
    F16(Vec<u16>),
    /// Quantised values with the scale of each `head_dim` row.
    Int8 {
        /// Quantised values.
        q: Vec<i8>,
        /// One scale per row.
        scales: Vec<f32>,
    },
    /// Quantised 4-bit values (offset binary, two per byte, each row padded to whole bytes), one scale per row.
    Q4 {
        /// Packed values.
        q: Vec<u8>,
        /// One scale per row.
        scales: Vec<f32>,
        /// Values per row (0 until the first push).
        row_len: usize,
    },
}

impl Default for KvStore {
    fn default() -> Self {
        Self::F32(Vec::new())
    }
}

impl KvStore {
    /// An empty store of `format`.
    #[must_use]
    pub fn new(format: KvFormat) -> Self {
        match format {
            KvFormat::F32 => Self::F32(Vec::new()),
            KvFormat::F16 => Self::F16(Vec::new()),
            KvFormat::Int8 | KvFormat::K8V4 => Self::Int8 {
                q: Vec::new(),
                scales: Vec::new(),
            },
            KvFormat::Q4 => Self::Q4 {
                q: Vec::new(),
                scales: Vec::new(),
                row_len: 0,
            },
        }
    }

    /// An empty store for the values side of a cache of `format` (only `K8V4` differs from the keys).
    #[must_use]
    pub fn new_values(format: KvFormat) -> Self {
        match format {
            KvFormat::K8V4 => Self::new(KvFormat::Q4),
            other => Self::new(other),
        }
    }

    /// Values held.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::F32(v) => v.len(),
            Self::F16(v) => v.len(),
            Self::Int8 { q, .. } => q.len(),
            Self::Q4 {
                scales, row_len, ..
            } => scales.len() * row_len,
        }
    }

    /// No values held.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Heap bytes held.
    #[must_use]
    pub fn bytes(&self) -> usize {
        match self {
            Self::F32(v) => v.len() * 4,
            Self::F16(v) => v.len() * 2,
            Self::Int8 { q, scales } => q.len() + scales.len() * 4,
            Self::Q4 { q, scales, .. } => q.len() + scales.len() * 4,
        }
    }

    /// Appends rows of `row_len` values (`x.len()` is a multiple of it). A zero row length appends nothing: the slot
    /// loader refuses quantised stores with a zero row, but `KvStore` is public and `chunks(0)` would panic.
    pub fn push(&mut self, x: &[f32], row_len: usize) {
        if row_len == 0 {
            return;
        }
        match self {
            Self::F32(v) => v.extend_from_slice(x),
            Self::F16(v) => v.extend(x.iter().map(|&f| strata_gguf::f32_to_f16(f))),
            Self::Int8 { q, scales } => {
                for row in x.chunks(row_len) {
                    // A quantised format cannot store NaN or infinity. Poison the row's scale instead of storing a
                    // finite zero: the dequantised row is then NaN and the engine's `ensure_finite` guard still stops
                    // the request. Otherwise int8/q4 caches would silently turn a poisoned model into plausible text
                    // while the same model with an f32 cache errors (S11-R012).
                    let finite = row.iter().all(|f| f.is_finite());
                    let max = row.iter().fold(0f32, |m, &f| m.max(f.abs()));
                    let scale = if finite { max / 127.0 } else { f32::NAN };
                    let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                    scales.push(scale);
                    q.extend(
                        row.iter()
                            .map(|&f| (f * inv).round().clamp(-127.0, 127.0) as i8),
                    );
                }
            }
            Self::Q4 {
                q,
                scales,
                row_len: stored,
            } => {
                *stored = row_len;
                for row in x.chunks(row_len) {
                    // as in the Int8 arm: a non-finite input poisons the row's scale so the guard still fires
                    let finite = row.iter().all(|f| f.is_finite());
                    let max = row.iter().fold(0f32, |m, &f| m.max(f.abs()));
                    let scale = if finite { max / 7.0 } else { f32::NAN };
                    let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                    scales.push(scale);
                    // offset binary: -7..=7 are stored as 1..=15 (8 is zero)
                    let nib = |f: f32| ((f * inv).round().clamp(-7.0, 7.0) as i32 + 8) as u8;
                    for pair in row.chunks(2) {
                        let lo = nib(pair[0]);
                        let hi = pair.get(1).map_or(8, |&f| nib(f));
                        q.push(lo | (hi << 4));
                    }
                }
            }
        }
    }

    /// Drops everything after the first `n` values. A quantised store keeps whole rows only: `n` is rounded down to a
    /// multiple of the row length (callers truncate at cell boundaries, which are whole rows).
    pub fn truncate(&mut self, n: usize) {
        match self {
            Self::F32(v) => v.truncate(n),
            Self::F16(v) => v.truncate(n),
            Self::Int8 { q, scales } => {
                if n == 0 || scales.is_empty() {
                    q.clear();
                    scales.clear();
                } else {
                    let row_len = q.len().div_ceil(scales.len()).max(1);
                    let rows = n / row_len;
                    q.truncate(rows * row_len);
                    scales.truncate(rows);
                }
            }
            Self::Q4 { q, scales, row_len } => {
                if n == 0 || *row_len == 0 {
                    q.clear();
                    scales.clear();
                } else {
                    let rows = n / *row_len;
                    q.truncate(rows * row_len.div_ceil(2));
                    scales.truncate(rows);
                }
            }
        }
    }

    /// Reads values `[start, start + out.len())` as f32; `row_len` is the quantisation row. A zero row length reads
    /// nothing from a quantised store (no scale to use; the divisions below would panic); the dense arms ignore it.
    pub fn read(&self, start: usize, out: &mut [f32], row_len: usize) {
        match self {
            Self::F32(v) => out.copy_from_slice(&v[start..start + out.len()]),
            Self::F16(v) => {
                // same bounds contract as the F32 arm: a read past the end is a caller bug and stops here
                let src = &v[start..start + out.len()];
                for (o, &h) in out.iter_mut().zip(src) {
                    *o = strata_gguf::f16_to_f32(h);
                }
            }
            Self::Int8 { q, scales } => {
                if row_len == 0 {
                    return;
                }
                for (i, o) in out.iter_mut().enumerate() {
                    let at = start + i;
                    *o = f32::from(q[at]) * scales[at / row_len];
                }
            }
            Self::Q4 { q, scales, .. } => {
                if row_len == 0 {
                    return;
                }
                let row_bytes = row_len.div_ceil(2);
                for (i, o) in out.iter_mut().enumerate() {
                    let at = start + i;
                    let (row, col) = (at / row_len, at % row_len);
                    let byte = q[row * row_bytes + col / 2];
                    let nib = if col % 2 == 0 { byte & 15 } else { byte >> 4 };
                    *o = (f32::from(nib) - 8.0) * scales[row];
                }
            }
        }
    }

    /// Everything as f32 (slot files).
    #[must_use]
    pub fn to_f32(&self) -> Vec<f32> {
        let row_len = match self {
            Self::Int8 { q, scales } if !scales.is_empty() => {
                // a short tail (a damaged store) still has a row length: round up so the last scale is not skipped
                q.len().div_ceil(scales.len())
            }
            Self::Q4 { row_len, .. } => (*row_len).max(1),
            _ => 1,
        };
        let mut out = vec![0f32; self.len()];
        self.read(0, &mut out, row_len);
        out
    }

    /// As [`Self::to_f32`], borrowing the values of an f32 store instead of copying them (a session's KV is gigabytes at depth).
    #[must_use]
    pub fn as_f32(&self) -> std::borrow::Cow<'_, [f32]> {
        match self {
            Self::F32(v) => std::borrow::Cow::Borrowed(v),
            _ => std::borrow::Cow::Owned(self.to_f32()),
        }
    }

    /// Builds a store of `format` from f32 values.
    #[must_use]
    pub fn from_f32(format: KvFormat, x: &[f32], row_len: usize) -> Self {
        let mut s = Self::new(format);
        s.push(x, row_len);
        s
    }

    /// As [`Self::from_f32`] for the values side.
    #[must_use]
    pub fn values_from_f32(format: KvFormat, x: &[f32], row_len: usize) -> Self {
        let mut s = Self::new_values(format);
        s.push(x, row_len);
        s
    }
}

#[cfg(test)]
mod as_f32_tests {
    use super::{KvFormat, KvStore};
    use std::borrow::Cow;

    #[test]
    fn as_f32_borrows_an_f32_store_and_converts_the_others() {
        let x: Vec<f32> = (0..64).map(|i| i as f32 * 0.25 - 3.0).collect();
        let f32s = KvStore::from_f32(KvFormat::F32, &x, 8);
        assert!(matches!(f32s.as_f32(), Cow::Borrowed(_)));
        assert_eq!(&*f32s.as_f32(), &x[..]);
        for f in [KvFormat::F16, KvFormat::Int8, KvFormat::Q4] {
            let s = KvStore::from_f32(f, &x, 8);
            let c = s.as_f32();
            assert!(matches!(c, Cow::Owned(_)));
            assert_eq!(&*c, &s.to_f32()[..]);
        }
    }
}
