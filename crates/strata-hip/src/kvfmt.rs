//! Packed KV cache storage on the device (`--kv f16|int8|q4_0|k8v4`): the cache holds the CPU engine's quantised
//! representation (f16 bit patterns, or int8 / 4-bit values with one f32 scale per head row), the append kernels pack a
//! cell as `KvStore::push` does and the attention kernels dequantise on read as `KvStore::read` does, so the numbers are
//! the CPU's and the cache is 2x (f16), about 4x (int8) or 8x (q4) smaller than f32.

use strata_engine::attention::{KvFormat, KvStore};

use crate::{Buffer, Hip, HipError};

/// Which side of the cache a buffer holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvSide {
    /// Keys.
    Keys,
    /// Values.
    Values,
}

fn row_bytes(code: i32, hd: usize) -> usize {
    match code {
        1 => 2 * hd,
        2 => hd,
        _ => hd.div_ceil(2),
    }
}

impl Buffer {
    /// The storage mode the append kernels take for this cache buffer and the format `code` configured for its side:
    /// `10 + code` for a packed buffer, `code` (rounding on append) for a plain f32 one.
    pub(crate) fn store_mode(&self, code: i32) -> i32 {
        if self.packed {
            10 + self.pack_code
        } else {
            code
        }
    }

    /// The mode the attention kernels read this buffer with: `10 + code` when packed, 0 for plain f32.
    pub(crate) fn read_mode(&self) -> i32 {
        if self.packed { 10 + self.pack_code } else { 0 }
    }

    pub(crate) fn scale_ptr(&self) -> *mut f32 {
        self.aux
            .as_ref()
            .map_or(std::ptr::null_mut(), |a| a.ptr.cast())
    }

    /// Bytes one cell of `nkv` heads of `hd` occupies in this buffer.
    pub(crate) fn cell_bytes(&self, nkv: usize, hd: usize) -> usize {
        if self.packed {
            nkv * row_bytes(self.pack_code, hd)
        } else {
            nkv * hd * 4
        }
    }
}

/// Bytes one cell of one side takes in the storage [`Hip::kv_cache_buffer`] gives a cache of format `code` (`0` = f32)
/// with `nkv` heads of `hd` values: the packed rows, plus one f32 scale per head row for int8 and q4 (S23-R018).
#[must_use]
pub(crate) fn cell_side_bytes(code: i32, nkv: usize, hd: usize) -> u64 {
    if code == 0 {
        return (nkv * hd * 4) as u64;
    }
    (nkv * row_bytes(code, hd) + if code >= 2 { nkv * 4 } else { 0 }) as u64
}

impl Hip {
    /// A KV cache buffer for `cells` cells of `nkv` heads of `hd` values on `side`: plain f32 for the f32 format, else
    /// the packed storage of the configured format (with a scale per head row for int8 and q4).
    ///
    /// # Errors
    /// [`HipError::Hip`] when the allocation fails.
    pub fn kv_cache_buffer(
        &self,
        cells: usize,
        nkv: usize,
        hd: usize,
        side: KvSide,
    ) -> Result<Buffer, HipError> {
        let (k, v) = self.kv_format_codes();
        let code = if side == KvSide::Keys { k } else { v };
        if code == 0 {
            return self.alloc(cells * nkv * hd * 4);
        }
        let mut buf = self.alloc(cells * nkv * row_bytes(code, hd))?;
        buf.packed = true;
        buf.pack_code = code;
        if code >= 2 {
            buf.aux = Some(Box::new(self.alloc(cells * nkv * 4)?));
        }
        Ok(buf)
    }

    pub(crate) fn side_format(&self, side: KvSide) -> KvFormat {
        let (k, v) = self.kv_format_codes();
        match (if side == KvSide::Keys { k } else { v }, side) {
            (1, _) => KvFormat::F16,
            (2, _) => KvFormat::Int8,
            (3, _) => KvFormat::Q4,
            _ => KvFormat::F32,
        }
    }

    /// The first `cells` cells of a cache buffer as the f32 values the CPU's `KvStore::read` returns for them.
    ///
    /// # Errors
    /// A device readback error.
    pub fn kv_read(
        &self,
        buf: &Buffer,
        cells: usize,
        nkv: usize,
        hd: usize,
    ) -> Result<Vec<f32>, HipError> {
        if !buf.packed {
            return self.download_f32(buf, cells * nkv * hd);
        }
        let rows = cells * nkv;
        let bytes = self.download(buf, rows * row_bytes(buf.pack_code, hd))?;
        let scales = match &buf.aux {
            Some(a) if rows > 0 => self.download_f32(a, rows)?,
            _ => Vec::new(),
        };
        let store = match buf.pack_code {
            1 => KvStore::F16(
                bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| u16::from_le_bytes(*c))
                    .collect(),
            ),
            2 => KvStore::Int8 {
                q: bytes.iter().map(|&b| b as i8).collect(),
                scales,
            },
            _ => KvStore::Q4 {
                q: bytes,
                scales,
                row_len: hd,
            },
        };
        let mut out = vec![0f32; rows * hd];
        if rows > 0 {
            store.read(0, &mut out, hd);
        }
        Ok(out)
    }

    /// Writes `values` (cells x heads x head_dim f32) into the start of a cache buffer in its own format: packed buffers
    /// store what the CPU's `KvStore::push` stores for them (the same re-packing the CPU engine does on a slot restore).
    ///
    /// # Errors
    /// [`HipError::Invalid`] when the values do not fit; a device error.
    pub fn kv_write(
        &self,
        buf: &Buffer,
        side: KvSide,
        values: &[f32],
        hd: usize,
    ) -> Result<(), HipError> {
        if values.is_empty() {
            return Ok(());
        }
        if !buf.packed {
            let bytes: Vec<u8> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
            return self.upload_at(buf, 0, &bytes);
        }
        let fmt = self.side_format(side);
        let store = KvStore::from_f32(fmt, values, hd);
        let (q, scales): (Vec<u8>, Vec<f32>) = match store {
            KvStore::F16(v) => (v.iter().flat_map(|h| h.to_le_bytes()).collect(), Vec::new()),
            KvStore::Int8 { q, scales } => (q.iter().map(|&b| b as u8).collect(), scales),
            KvStore::Q4 { q, scales, .. } => (q, scales),
            KvStore::F32(_) => (Vec::new(), Vec::new()),
        };
        self.upload_at(buf, 0, &q)?;
        if let Some(a) = &buf.aux {
            let bytes: Vec<u8> = scales.iter().flat_map(|x| x.to_le_bytes()).collect();
            self.upload_at(a, 0, &bytes)?;
        }
        Ok(())
    }
}
