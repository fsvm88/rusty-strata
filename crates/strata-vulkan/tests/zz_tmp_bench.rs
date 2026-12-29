#![allow(missing_docs)]
use strata_vulkan::{Vulkan, shader};

#[test]
#[ignore = "hand-run"]
fn tmp_q8_bandwidth() {
    let Ok(vk) = Vulkan::new() else { return };
    // coalesced Q8_0 streaming: rows x 2048, aligned layout
    {
        let (rows, cols) = (393216usize, 2048usize);
        let nb = cols / 32;
        let wbytes = (rows * nb * 9 * 4) as u64;
        let w = vk.buffer(wbytes).unwrap();
        let xq = vk.buffer((nb * 8 * 4) as u64).unwrap();
        let xd = vk.buffer((nb * 4) as u64).unwrap();
        let y = vk.buffer((rows * 4) as u64).unwrap();
        let spv = shader("matvec_q8_0_coalesced").unwrap();
        let pipe = vk.pipeline(spv, 4, 8, None).unwrap();
        let push: Vec<u8> = [rows as u32, nb as u32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let groups = [(rows as u32).div_ceil(8), 1, 1];
        let _ = vk
            .time_dispatches(
                &pipe,
                &[&w, &xq, &xd, &y],
                &push,
                groups,
                2,
                Some(0x3f80_0000),
            )
            .unwrap();
        let iters = 10;
        let ns = vk
            .time_dispatches(&pipe, &[&w, &xq, &xd, &y], &push, groups, iters, None)
            .unwrap();
        let us = ns / iters as f64 / 1e3;
        eprintln!(
            "coal rows={rows}: {us:.1} us  {:.1} GB/s",
            wbytes as f64 / (us * 1e-6) / 1e9
        );
        vk.free_pipeline(pipe);
        for b in [w, xq, xd, y] {
            vk.free_buffer(b);
        }
    }
    // splitk Q8_0 streaming: rows x 8192
    {
        let (rows, cols) = (65536usize, 8192usize);
        let nb = cols / 32;
        let wbytes = (rows * nb * 9 * 4) as u64;
        let w = vk.buffer(wbytes).unwrap();
        let xq = vk.buffer((nb * 8 * 4) as u64).unwrap();
        let xd = vk.buffer((nb * 4) as u64).unwrap();
        let y = vk.buffer((rows * 4) as u64).unwrap();
        let spv = shader("matvec_q8_0_splitk").unwrap();
        let pipe = vk.pipeline(spv, 4, 8, Some(32)).unwrap();
        let push: Vec<u8> = [rows as u32, nb as u32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let groups = [rows as u32, 1, 1];
        let _ = vk
            .time_dispatches(
                &pipe,
                &[&w, &xq, &xd, &y],
                &push,
                groups,
                2,
                Some(0x3f80_0000),
            )
            .unwrap();
        let iters = 10;
        let ns = vk
            .time_dispatches(&pipe, &[&w, &xq, &xd, &y], &push, groups, iters, None)
            .unwrap();
        let us = ns / iters as f64 / 1e3;
        eprintln!(
            "split rows={rows}: {us:.1} us  {:.1} GB/s",
            wbytes as f64 / (us * 1e-6) / 1e9
        );
        vk.free_pipeline(pipe);
        for b in [w, xq, xd, y] {
            vk.free_buffer(b);
        }
    }
    // splitk at real shape rows=256 x8192 repeated as one dispatch? grid rows cannot multiply; test single matrix rows=256 timing
    {
        let (rows, cols) = (256usize, 8192usize);
        let nb = cols / 32;
        let wbytes = (rows * nb * 9 * 4) as u64;
        let w = vk.buffer(wbytes).unwrap();
        let xq = vk.buffer((nb * 8 * 4) as u64).unwrap();
        let xd = vk.buffer((nb * 4) as u64).unwrap();
        let y = vk.buffer((rows * 4) as u64).unwrap();
        let spv = shader("matvec_q8_0_splitk").unwrap();
        let pipe = vk.pipeline(spv, 4, 8, Some(32)).unwrap();
        let push: Vec<u8> = [rows as u32, nb as u32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let groups = [rows as u32, 1, 1];
        let _ = vk
            .time_dispatches(
                &pipe,
                &[&w, &xq, &xd, &y],
                &push,
                groups,
                2,
                Some(0x3f80_0000),
            )
            .unwrap();
        let iters = 100;
        let ns = vk
            .time_dispatches(&pipe, &[&w, &xq, &xd, &y], &push, groups, iters, None)
            .unwrap();
        let us = ns / iters as f64 / 1e3;
        eprintln!(
            "split rows=256: {us:.2} us  {:.1} GB/s",
            wbytes as f64 / (us * 1e-6) / 1e9
        );
        vk.free_pipeline(pipe);
        for b in [w, xq, xd, y] {
            vk.free_buffer(b);
        }
    }
}
