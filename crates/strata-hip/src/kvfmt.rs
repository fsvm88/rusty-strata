//! Packed KV cache storage on the device (`--kv f16|int8|q4_0|k8v4`): the cache holds the CPU engine's quantised
//! representation (f16 bit patterns, or int8 / 4-bit values with one f32 scale per head row), the append kernels pack a
//! cell as `KvStore::push` does and the attention kernels dequantise on read as `KvStore::read` does, so the numbers are
//! the CPU's and the cache is 2x (f16), about 4x (int8) or 8x (q4) smaller than f32.

use std::borrow::Cow;

use strata_engine::attention::{KvFormat, KvStore};
use strata_engine::le_bytes;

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
        1 => hd.saturating_mul(2),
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
            crate::product(&[nkv, row_bytes(self.pack_code, hd)])
        } else {
            crate::product(&[nkv, hd, 4])
        }
    }
}

/// Checks the host-visible range of one KV side for `cells` cells of `nkv` heads of `hd` values: the main rows
/// (`cell_bytes`) and, for packed int8/q4 storage, one f32 scale per cell-head row in `aux` (f16 has no scales).
pub(crate) fn check_kv_cells(
    what: &str,
    buf: &Buffer,
    cells: usize,
    nkv: usize,
    hd: usize,
) -> Result<(), HipError> {
    check_kv_cells_at(what, buf, 0, cells, nkv, hd)
}

/// As [`check_kv_cells`] for the cells `start..start + cells` of one KV side.
pub(crate) fn check_kv_cells_at(
    what: &str,
    buf: &Buffer,
    start: usize,
    cells: usize,
    nkv: usize,
    hd: usize,
) -> Result<(), HipError> {
    let cell = buf.cell_bytes(nkv, hd);
    if !crate::cells_fit(start, cells, cell, buf.bytes) {
        return Err(HipError::Invalid(format!(
            "{what}: cells {start}..+{cells} of {cell} bytes need more than the {} buffer bytes",
            buf.bytes
        )));
    }
    check_kv_aux(what, buf, start, cells, nkv)
}

/// Checks the f32 host-mirror prefix (`cells` cells of `nkv * hd` f32 values) read when `cell < win_start`; a packed
/// cache buffer is rejected because host mirrors are always plain f32.
pub(crate) fn check_kv_host_prefix(
    what: &str,
    buf: &Buffer,
    cells: usize,
    nkv: usize,
    hd: usize,
) -> Result<(), HipError> {
    if buf.packed {
        return Err(HipError::Invalid(format!(
            "{what}: a host mirror must be plain f32, not a packed cache buffer"
        )));
    }
    let cell = crate::product(&[nkv, hd, 4]);
    if !crate::cells_fit(0, cells, cell, buf.bytes) {
        return Err(HipError::Invalid(format!(
            "{what}: host mirror prefix of {cells} f32 cells needs {} bytes, buffer has {}",
            crate::product(&[cells, cell]),
            buf.bytes
        )));
    }
    Ok(())
}

fn check_kv_aux(
    what: &str,
    buf: &Buffer,
    start: usize,
    cells: usize,
    nkv: usize,
) -> Result<(), HipError> {
    if buf.packed && buf.pack_code >= 2 {
        let Some(aux) = &buf.aux else {
            return Err(HipError::Invalid(format!(
                "{what}: packed int8/q4 cache has no auxiliary scale buffer"
            )));
        };
        let Some(offset) = start.checked_mul(nkv) else {
            return Err(HipError::Invalid(format!(
                "{what}: packed cache scale offset overflows"
            )));
        };
        let Some(scales) = cells.checked_mul(nkv) else {
            return Err(HipError::Invalid(format!(
                "{what}: packed cache scale count overflows"
            )));
        };
        if !crate::f32_fits(offset, scales, aux.bytes) {
            return Err(HipError::Invalid(format!(
                "{what}: {scales} cell-head f32 scales from {offset} need more than the {} aux bytes",
                aux.bytes
            )));
        }
    }
    Ok(())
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

/// The `(keys, values)` storage codes of `kv`, as [`Hip::set_kv_format`] takes them.
#[must_use]
pub fn format_codes(kv: KvFormat) -> (i32, i32) {
    match kv {
        KvFormat::F32 => (0, 0),
        KvFormat::F16 => (1, 1),
        KvFormat::Int8 => (2, 2),
        KvFormat::Q4 => (3, 3),
        KvFormat::K8V4 => (2, 3),
    }
}

/// Bytes one cell of both sides takes on the device in `kv`'s format for `nkv` heads of `hd` values.
#[must_use]
pub(crate) fn cell_bytes(kv: KvFormat, nkv: usize, hd: usize) -> u64 {
    let (k, v) = format_codes(kv);
    cell_side_bytes(k, nkv, hd) + cell_side_bytes(v, nkv, hd)
}

/// The device KV allocation a split plan counts (S24-R024): the format the unwindowed caches are packed in, and the
/// residency window, which allocates f32 rings of `min(window, context)` cells instead.
#[derive(Clone, Copy, Debug, Default)]
pub struct KvPlan {
    /// The format the caches are stored in (`--kv`).
    pub format: KvFormat,
    /// The KV residency window (`device.kv_resident`), when one is set.
    pub window: Option<usize>,
}

impl KvPlan {
    /// The plan facts of an open device: the format it stores and the window it has.
    #[must_use]
    pub fn of(hip: &Hip) -> Self {
        Self {
            format: hip.kv_format(),
            window: hip.kv_window(),
        }
    }

    /// Bytes one layer's cache takes for `context` cells of `nkv` heads of `hd` values: two f32 rings when a window
    /// shorter than the context is set (the dense sequence caches allocate f32 for a window), else both packed sides.
    #[must_use]
    pub fn layer_bytes(self, context: usize, nkv: usize, hd: usize) -> u64 {
        match self.window {
            Some(n) if n < context => 2 * n as u64 * (nkv * hd * 4) as u64,
            _ => context as u64 * cell_bytes(self.format, nkv, hd),
        }
    }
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
            return self.alloc(crate::product(&[cells, nkv, hd, 4]));
        }
        let mut buf = self.alloc(crate::product(&[cells, nkv, row_bytes(code, hd)]))?;
        buf.packed = true;
        buf.pack_code = code;
        if code >= 2 {
            buf.aux = Some(Box::new(self.alloc(crate::product(&[cells, nkv, 4]))?));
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
            return self.download_f32(buf, crate::product(&[cells, nkv, hd]));
        }
        let store = self.kv_read_store(buf, cells, nkv, hd)?;
        let mut out = vec![0f32; cells * nkv * hd];
        if !out.is_empty() {
            store.read(0, &mut out, hd);
        }
        Ok(out)
    }

    /// The first `cells` cells of a cache buffer as the store it holds (S19-R126): a packed buffer's rows and scales as
    /// they are (f16, int8 or 4-bit, one scale per head row of `hd`), a plain buffer's f32 values. [`Self::kv_read`] is
    /// this store's `read`; [`Self::kv_write_store`] puts it back bit for bit.
    ///
    /// # Errors
    /// A device readback error.
    pub fn kv_read_store(
        &self,
        buf: &Buffer,
        cells: usize,
        nkv: usize,
        hd: usize,
    ) -> Result<KvStore, HipError> {
        if !buf.packed {
            let values = crate::product(&[cells, nkv, hd]);
            return Ok(KvStore::F32(self.download_f32(buf, values)?));
        }
        let rows = crate::product(&[cells, nkv]);
        let bytes = self.download(buf, crate::product(&[rows, row_bytes(buf.pack_code, hd)]))?;
        let scales = match &buf.aux {
            Some(a) if rows > 0 => self.download_f32(a, rows)?,
            _ => Vec::new(),
        };
        Ok(store_from(buf.pack_code, bytes, scales, hd))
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
            return self.upload_at(buf, 0, &le_bytes::to_vec(values, f32::to_le_bytes));
        }
        if !values.len().is_multiple_of(hd) {
            return Err(HipError::Invalid(format!(
                "{} KV values are not whole rows of {hd}",
                values.len()
            )));
        }
        let fmt = self.side_format(side);
        let store = KvStore::from_f32(fmt, values, hd);
        self.upload_cells(buf, cells_of(&store))
    }

    /// Uploads packed cells and their scales to the start of `buf`.
    fn upload_cells(&self, buf: &Buffer, (q, scales): Cells<'_>) -> Result<(), HipError> {
        self.upload_at(buf, 0, &q)?;
        if let Some(a) = &buf.aux {
            self.upload_at(a, 0, &le_bytes::to_vec(scales, f32::to_le_bytes))?;
        }
        Ok(())
    }

    /// Writes a store into the start of a cache buffer (S19-R126): a store in the buffer's own packing (as
    /// [`Self::kv_read_store`] gives it) is uploaded as it is, rows and scales bit for bit; any other through
    /// [`Self::kv_write`]'s re-packing of its f32 values.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a packed store whose rows and scales do not match, or that does not fit; a device
    /// error.
    pub fn kv_write_store(
        &self,
        buf: &Buffer,
        side: KvSide,
        store: &KvStore,
        hd: usize,
    ) -> Result<(), HipError> {
        let own = match (buf.pack_code, store) {
            (1, KvStore::F16(_)) | (2, KvStore::Int8 { .. }) => true,
            (3, KvStore::Q4 { row_len, .. }) => *row_len == hd,
            _ => false,
        };
        if !buf.packed || !own {
            return self.kv_write(buf, side, &store.to_f32(), hd);
        }
        let (q, scales) = cells_of(store);
        let rows = if hd == 0 {
            0
        } else {
            q.len() / row_bytes(buf.pack_code, hd)
        };
        if hd == 0
            || q.len() != rows * row_bytes(buf.pack_code, hd)
            || (buf.pack_code >= 2 && scales.len() != rows)
        {
            return Err(HipError::Invalid(format!(
                "a packed KV store of {} bytes and {} scales is not whole rows of {hd} values",
                q.len(),
                scales.len()
            )));
        }
        if q.is_empty() {
            return Ok(());
        }
        self.upload_cells(buf, (q, scales))
    }
}

/// The cache format a pair of stores is (S19-R126): both sides in one packing, or int8 keys over 4-bit values; `None`
/// for any other pair.
#[must_use]
pub(crate) fn cache_format(k: &KvStore, v: &KvStore) -> Option<KvFormat> {
    match (k, v) {
        (KvStore::F32(_), KvStore::F32(_)) => Some(KvFormat::F32),
        (KvStore::F16(_), KvStore::F16(_)) => Some(KvFormat::F16),
        (KvStore::Int8 { .. }, KvStore::Int8 { .. }) => Some(KvFormat::Int8),
        (KvStore::Q4 { .. }, KvStore::Q4 { .. }) => Some(KvFormat::Q4),
        (KvStore::Int8 { .. }, KvStore::Q4 { .. }) => Some(KvFormat::K8V4),
        _ => None,
    }
}

/// A packed store as the device keeps it: the cells' bytes and a scale a row (none for f16).
type Cells<'a> = (Cow<'a, [u8]>, &'a [f32]);

/// The device form of a packed store; an f32 one has none.
fn cells_of(store: &KvStore) -> Cells<'_> {
    match store {
        KvStore::F16(v) => (le_bytes::to_vec(v, u16::to_le_bytes).into(), &[]),
        KvStore::Int8 { q, scales } => (q.iter().map(|&b| b as u8).collect(), scales),
        KvStore::Q4 { q, scales, .. } => (Cow::Borrowed(q), scales),
        KvStore::F32(_) => (Cow::Borrowed(&[]), &[]),
    }
}

/// The store of a cache packed as `code` (1 f16, 2 int8, 3 q4) with heads of `hd` values: the inverse of [`cells_of`].
fn store_from(code: i32, bytes: Vec<u8>, scales: Vec<f32>, hd: usize) -> KvStore {
    match code {
        1 => KvStore::F16(le_bytes::read(&bytes, u16::from_le_bytes)),
        2 => KvStore::Int8 {
            q: bytes.iter().map(|&b| b as i8).collect(),
            scales,
        },
        _ => KvStore::Q4 {
            q: bytes,
            scales,
            row_len: hd,
        },
    }
}

#[cfg(test)]
mod cells_tests {
    use super::*;

    // covers S19-R126
    #[test]
    fn packed_cells_come_back_as_they_were() {
        let hd = 8;
        let values: Vec<f32> = (0..3 * hd).map(|i| (i as f32 - 11.0) * 0.37).collect();
        for (code, format) in [(1, KvFormat::F16), (2, KvFormat::Int8), (3, KvFormat::Q4)] {
            let store = KvStore::from_f32(format, &values, hd);
            let (bytes, scales) = cells_of(&store);
            assert_eq!(bytes.len(), 3 * row_bytes(code, hd), "{code}");
            assert_eq!(scales.len(), if code == 1 { 0 } else { 3 }, "{code}");
            let back = store_from(code, bytes.to_vec(), scales.to_vec(), hd);
            let (again, scales_again) = cells_of(&back);
            assert_eq!((again, scales_again), (bytes, scales), "{code}");
            let bits = |s: &KvStore| s.to_f32().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&back), bits(&store), "{code}");
        }
        assert!(cells_of(&KvStore::F32(values)).0.is_empty());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_plan_counts_the_storage_format_of_an_unwindowed_cache() {
        // 2 heads of 8 values, 4 cells: f32 is 4 bytes a value, f16 2, int8 one plus a scale per head row, q4 half a
        // byte a value rounded up plus a scale, and k8v4 one side of each
        let layer = |format| {
            KvPlan {
                format,
                window: None,
            }
            .layer_bytes(4, 2, 8)
        };
        assert_eq!(layer(KvFormat::F32), 4 * 2 * 2 * 8 * 4);
        assert_eq!(layer(KvFormat::F16), 4 * 2 * 2 * 8 * 2);
        assert_eq!(layer(KvFormat::Int8), 4 * 2 * (2 * 8 + 2 * 4));
        assert_eq!(layer(KvFormat::Q4), 4 * 2 * (2 * 4 + 2 * 4));
        assert_eq!(
            layer(KvFormat::K8V4),
            4 * ((2 * 8 + 2 * 4) + (2 * 4 + 2 * 4))
        );
    }

    #[test]
    fn a_host_mirror_prefix_is_plain_f32_and_not_packed() {
        let mirror = |bytes, packed| {
            std::mem::ManuallyDrop::new(crate::Buffer {
                ptr: std::ptr::null_mut(),
                bytes,
                host: true,
                packed,
                pack_code: if packed { 2 } else { 0 },
                aux: None,
                preserve: false,
            })
        };
        let plain = mirror(32, false);
        check_kv_host_prefix("mirror", &plain, 2, 1, 4).expect("two f32 cells fit");
        assert!(matches!(
            check_kv_host_prefix("mirror", &plain, 3, 1, 4),
            Err(HipError::Invalid(_))
        ));
        // enough packed main+aux bytes would satisfy the old helper; a packed buffer is still refused as a mirror
        let packed = mirror(64, true);
        assert!(matches!(
            check_kv_host_prefix("mirror", &packed, 2, 1, 4),
            Err(HipError::Invalid(_))
        ));
    }

    #[test]
    fn a_window_shorter_than_the_context_allocates_f32_rings() {
        // the dense sequence caches allocate two f32 rings of `window` cells whatever the format
        for format in [
            KvFormat::F32,
            KvFormat::F16,
            KvFormat::Int8,
            KvFormat::Q4,
            KvFormat::K8V4,
        ] {
            let plan = KvPlan {
                format,
                window: Some(3),
            };
            assert_eq!(plan.layer_bytes(8, 2, 8), 2 * 3 * (2 * 8 * 4));
            // a window that is not shorter than the context leaves the packed cache in charge
            assert_eq!(
                plan.layer_bytes(3, 2, 8),
                KvPlan {
                    format,
                    window: None,
                }
                .layer_bytes(3, 2, 8)
            );
        }
    }
}
