//! A device holding `Q8_0` matrices of a CPU engine on Vulkan (spec S27-R008): [`strata_engine::offload::MatvecOffload`] with the
//! CPU's bits. The activation is quantised by the CPU's own code; the device does the integer products and the float sums in the
//! CPU's order. All of the set is loaded or none of it.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError};

use strata_engine::offload::MatvecOffload;
use strata_engine::quant::quantize_q8_0;
use strata_gguf::{GgmlType, GgufSet, f16_to_f32};

use crate::{Bind, Buffer, HostBuffer, Pipeline, VkError, Vulkan, shader};

/// Bytes of a stored `Q8_0` block: an f16 scale and 32 int8 values.
const BLOCK: usize = 34;
/// Words of a repacked block: the scale as f32 bits and the 32 int8 values.
const PACKED_WORDS: usize = 9;
/// Rows per workgroup of `matvec_q8_0_exact`.
const LOCAL: usize = 64;

struct Held {
    start: usize,
    len: usize,
    rows: usize,
    cols: usize,
    weights: Buffer,
}

/// The per-product buffers. Field order: every buffer goes before the device.
struct Device {
    pipeline: Pipeline,
    held: Vec<Held>,
    x_host: HostBuffer,
    x_dev: Buffer,
    d_dev: Buffer,
    y_dev: Buffer,
    y_host: HostBuffer,
    vk: Vulkan,
}

// SAFETY: the Vulkan handles are only reached through the `Mutex` around this struct, so one thread at a time uses the device,
// queue and command pool (the external synchronisation Vulkan asks for), and nothing hands a handle out.
#[allow(unsafe_code)]
unsafe impl Send for Device {}

/// The dense `Q8_0` matrices of a CPU engine, on the device.
pub struct VkOffload {
    device: Mutex<Device>,
    name: String,
    matrices: usize,
    bytes: u64,
    calls: AtomicU64,
    failed: AtomicU64,
}

/// The stored blocks of a matrix as the shader reads them.
fn repack(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() / BLOCK * PACKED_WORDS * 4);
    for block in data.as_chunks::<BLOCK>().0 {
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        out.extend_from_slice(&d.to_le_bytes());
        out.extend_from_slice(&block[2..]);
    }
    out
}

impl VkOffload {
    /// Loads the named matrices `(tensor, rows, cols)` onto the device.
    ///
    /// # Errors
    /// [`VkError`] for an empty set, a tensor that is not a whole `Q8_0` matrix of that shape, a set over `budget` bytes, or any
    /// device failure (also a build without `glslc`, which has no shaders).
    pub fn load(
        set: &GgufSet,
        tensors: &[(String, usize, usize)],
        budget: u64,
    ) -> Result<Self, VkError> {
        if tensors.is_empty() {
            return Err(VkError("no matrices to offload".into()));
        }
        let mut found = Vec::with_capacity(tensors.len());
        let mut need = 64u64 << 20;
        for (name, rows, cols) in tensors {
            let data = set
                .tensor_data(name)
                .map_err(|e| VkError(format!("{name}: {e}")))?;
            let q8 = set
                .tensor_info(name)
                .is_some_and(|i| i.ty == GgmlType::Q8_0);
            let blocks = rows.checked_mul(cols / 32);
            if !q8
                || *rows == 0
                || *cols == 0
                || cols % 32 != 0
                || blocks.and_then(|b| b.checked_mul(BLOCK)) != Some(data.len())
            {
                return Err(VkError(format!(
                    "{name}: not a {rows} x {cols} Q8_0 matrix"
                )));
            }
            need += (data.len() / BLOCK * PACKED_WORDS * 4) as u64;
            found.push((name, *rows, *cols, data));
        }
        if need > budget {
            return Err(VkError(format!(
                "the dense matrices need {need} bytes of device memory and {budget} are available"
            )));
        }
        let code = shader("matvec_q8_0_exact")
            .ok_or_else(|| VkError("built without shaders (no glslc)".into()))?;
        let vk = Vulkan::new()?;
        let name = vk.name();
        let pipeline = vk.pipeline(code, 4, 8, None)?;
        let (mut max_rows, mut max_cols) = (1, 32);
        let mut held = Vec::with_capacity(found.len());
        for (tensor, rows, cols, data) in found {
            let packed = repack(data);
            let weights = vk.buffer(packed.len() as u64)?;
            vk.upload(&weights, &packed)
                .map_err(|e| VkError(format!("{tensor}: {e}")))?;
            held.push(Held {
                start: data.as_ptr() as usize,
                len: data.len(),
                rows,
                cols,
                weights,
            });
            max_rows = max_rows.max(rows);
            max_cols = max_cols.max(cols);
        }
        held.sort_by_key(|h| h.start);
        let matrices = held.len();
        let x_bytes = max_cols as u64;
        let d_bytes = (max_cols / 32 * 4) as u64;
        let device = Device {
            x_host: vk.host_buffer_mapped(x_bytes + d_bytes)?,
            x_dev: vk.buffer(x_bytes)?,
            d_dev: vk.buffer(d_bytes)?,
            y_dev: vk.buffer((max_rows * 4) as u64)?,
            y_host: vk.host_readback_mapped((max_rows * 4) as u64)?,
            pipeline,
            held,
            vk,
        };
        Ok(Self {
            device: Mutex::new(device),
            name,
            matrices,
            bytes: need,
            calls: AtomicU64::new(0),
            failed: AtomicU64::new(0),
        })
    }

    /// The device's name.
    #[must_use]
    pub fn device_name(&self) -> &str {
        &self.name
    }

    /// Matrices held.
    #[must_use]
    pub fn matrices(&self) -> usize {
        self.matrices
    }

    /// Device bytes of the weights (with the fixed allowance for the scratch buffers).
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Products the device has computed.
    #[must_use]
    pub fn calls(&self) -> u64 {
        self.calls.load(Ordering::Relaxed)
    }

    /// Products the device could not compute (the CPU ran them).
    #[must_use]
    pub fn failed_calls(&self) -> u64 {
        self.failed.load(Ordering::Relaxed)
    }
}

impl Device {
    fn run(&mut self, i: usize, x: &[f32], out: &mut [f32]) -> Result<(), VkError> {
        let blocks = quantize_q8_0(x);
        let qs: Vec<u8> = blocks
            .iter()
            .flat_map(|b| b.qs.iter().map(|&q| q.to_le_bytes()[0]))
            .collect();
        let ds: Vec<u8> = blocks
            .iter()
            .flat_map(|b| f16_to_f32(b.d).to_le_bytes())
            .collect();
        self.x_host.write(0, &qs)?;
        self.x_host.write(qs.len(), &ds)?;
        let h = &self.held[i];
        let vk = &self.vk;
        let mut rec = vk.record()?;
        vk.copy_range(
            &mut rec,
            Bind::range(self.x_host.buffer(), 0, qs.len() as u64),
            Bind::all(&self.x_dev),
            qs.len() as u64,
        );
        vk.copy_range(
            &mut rec,
            Bind::range(self.x_host.buffer(), qs.len() as u64, ds.len() as u64),
            Bind::all(&self.d_dev),
            ds.len() as u64,
        );
        vk.barrier(&mut rec);
        let mut push = [0u8; 8];
        push[..4].copy_from_slice(&u32::try_from(h.rows).unwrap_or(0).to_le_bytes());
        push[4..].copy_from_slice(&u32::try_from(h.cols / 32).unwrap_or(0).to_le_bytes());
        let groups = u32::try_from(h.rows.div_ceil(LOCAL)).unwrap_or(0);
        vk.dispatch(
            &mut rec,
            &self.pipeline,
            &[
                Bind::all(&h.weights),
                Bind::all(&self.x_dev),
                Bind::all(&self.d_dev),
                Bind::all(&self.y_dev),
            ],
            &push,
            [groups, 1, 1],
        )?;
        vk.barrier(&mut rec);
        let bytes = (h.rows * 4) as u64;
        vk.copy_range(
            &mut rec,
            Bind::range(&self.y_dev, 0, bytes),
            Bind::range(self.y_host.buffer(), 0, bytes),
            bytes,
        );
        vk.barrier(&mut rec);
        let done = vk.finish(&rec).and_then(|()| vk.submit(&rec));
        vk.free_recorder(rec);
        done?;
        let raw = self.y_host.read(0, h.rows * 4)?;
        for (o, b) in out.iter_mut().zip(raw.as_chunks::<4>().0) {
            *o = f32::from_le_bytes(*b);
        }
        Ok(())
    }
}

impl MatvecOffload for VkOffload {
    fn matvec(
        &self,
        data: &[u8],
        ty: GgmlType,
        rows: usize,
        cols: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> bool {
        if ty != GgmlType::Q8_0 || x.len() != cols || out.len() != rows {
            return false;
        }
        let mut device = self.device.lock().unwrap_or_else(PoisonError::into_inner);
        let addr = data.as_ptr() as usize;
        let at = device.held.partition_point(|h| h.start < addr);
        let found = device.held.get(at).is_some_and(|h| {
            h.start == addr && h.len == data.len() && (h.rows, h.cols) == (rows, cols)
        });
        if !found {
            return false;
        }
        match device.run(at, x, out) {
            Ok(()) => {
                self.calls.fetch_add(1, Ordering::Relaxed);
                true
            }
            // the CPU computes the product instead (same bits); said once, counted always
            Err(e) => {
                if self.failed.fetch_add(1, Ordering::Relaxed) == 0 {
                    tracing::warn!(target: "strata::device",
                        "a device matvec failed ({e}); the CPU engine computes that product instead");
                }
                false
            }
        }
    }
}
