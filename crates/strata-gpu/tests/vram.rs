//! Diagnostic: does wgpu return freed device memory to this process's VRAM count? (spec S19-R040.) Allocates and drops
//! N x 64 MiB buffers in two cycles and reads the process VRAM counter (`drm-memory-vram`) at each step. Ignored by
//! default (it takes about 1 GiB of VRAM for a moment): `cargo test -p strata-gpu --test vram -- --ignored --nocapture`.

mod common;
#[path = "common/shared.rs"]
mod shared;

use shared::MIB;
use std::time::Duration;

use common::{gpu_or_skip, process_vram_bytes};

const N: usize = 8;
const SIZE: u64 = 64 * MIB;

fn mb(b: u64) -> f64 {
    b as f64 / 1e6
}

// covers S19-R040
#[test]
#[ignore = "diagnostic, run with --ignored --nocapture"]
fn vram_returns_after_drop() {
    let Some(gpu) = gpu_or_skip("vram_returns_after_drop") else {
        return;
    };
    let base = process_vram_bytes();
    let cycle = |label: &str, upload: bool| {
        let bufs: Vec<wgpu::Buffer> = (0..N)
            .map(|_| {
                if upload {
                    // Host data through `Gpu::upload` (chunked write_buffer with a flush per chunk, S19-R020).
                    gpu.upload(&vec![0u8; SIZE as usize])
                } else {
                    gpu.buffer(
                        SIZE,
                        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    )
                    .expect("64 MiB buffer")
                }
            })
            .collect();
        // Commit the allocations: an empty submission after each is not needed for this count, one wait is.
        gpu.wait().expect("wait");
        let alloc = process_vram_bytes();
        drop(bufs);
        let dropped = process_vram_bytes();
        gpu.wait().expect("wait after drop");
        let polled = process_vram_bytes();
        std::thread::sleep(Duration::from_millis(200));
        let slept = process_vram_bytes();
        println!(
            "{label:<12} alloc {:>8.1} MB | dropped (no poll) {:>8.1} MB | after poll {:>8.1} MB | after 200 ms {:>8.1} MB",
            mb(alloc),
            mb(dropped),
            mb(polled),
            mb(slept)
        );
        (alloc, slept)
    };
    println!(
        "process VRAM before: {:.1} MB ({N} x {} MiB per cycle, created bytes {:.1} MB)",
        mb(base),
        SIZE / MIB,
        mb(gpu.created_bytes())
    );
    let (alloc1, after1) = cycle("zeroed 1", false);
    let (alloc2, after2) = cycle("zeroed 2", false);
    let (alloc3, after3) = cycle("upload 1", true);
    let (alloc4, after4) = cycle("upload 2", true);
    println!(
        "summary (MB above base, allocated / after drop): zeroed {:.1}/{:.1}, {:.1}/{:.1}; upload {:.1}/{:.1}, {:.1}/{:.1}; created bytes total {:.1} MB",
        mb(alloc1.saturating_sub(base)),
        mb(after1.saturating_sub(base)),
        mb(alloc2.saturating_sub(base)),
        mb(after2.saturating_sub(base)),
        mb(alloc3.saturating_sub(base)),
        mb(after3.saturating_sub(base)),
        mb(alloc4.saturating_sub(base)),
        mb(after4.saturating_sub(base)),
        mb(gpu.created_bytes())
    );
}
