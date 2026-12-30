//! The Qwen4 device-id k-quant matvec with the Q5_K vectorised branch (`kquant_matvec_ids_fast`) against the
//! reference device-id kernel: bit-identical results on the production expert shapes and kinds.
#![allow(missing_docs, clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod common;
use common::{Rng, device, pc};
use strata_vulkan::{Bind, shader};

#[test]
fn fast_device_id_kquant_matches_reference_bit_for_bit() {
    let Some(vk) = device() else { return };
    let (Some(po), Some(pf)) = (
        shader("kquant_matvec_ids"),
        shader("kquant_matvec_ids_fast"),
    ) else {
        return;
    };
    let old = vk.pipeline(po, 6, 16, None).unwrap();
    let fast = vk.pipeline(pf, 6, 16, None).unwrap();
    let mut rng = Rng(0x51a7_00fa);
    for (rows, cols, kind, block_bytes) in [
        (512usize, 2048usize, 1u32, 176usize),
        (512, 2048, 2, 210),
        (2048, 512, 2, 210),
    ] {
        let blocks = cols / 256;
        let nbytes = rows * blocks * block_bytes;
        let w: Vec<u8> = (0..nbytes).map(|_| (rng.next() & 0xFF) as u8).collect();
        let bw = vk.buffer(w.len() as u64).unwrap();
        vk.upload(&bw, &w).unwrap();
        // expert table: 8 slots, each three matrices point at the same buffer (only the bytes are compared)
        let mut addr = Vec::new();
        for _ in 0..8 * 3 {
            let a = bw.device_address();
            addr.extend_from_slice(&(a as u32).to_le_bytes());
            addr.extend_from_slice(&((a >> 32) as u32).to_le_bytes());
        }
        let ba = vk.buffer(addr.len() as u64).unwrap();
        vk.upload(&ba, &addr).unwrap();
        let ids: Vec<u8> = (0..8u32).flat_map(|v| v.to_le_bytes()).collect();
        let bi = vk.buffer(ids.len() as u64).unwrap();
        vk.upload(&bi, &ids).unwrap();
        let qa: Vec<u8> = (0..8 * blocks * 64 * 4)
            .map(|_| (rng.next() & 0xFF) as u8)
            .collect();
        let bqa = vk.buffer(qa.len() as u64).unwrap();
        vk.upload(&bqa, &qa).unwrap();
        let da: Vec<f32> = (0..8 * blocks)
            .map(|_| 0.005 + 0.02 * rng.unit().abs())
            .collect();
        let bda = vk.buffer((da.len() * 4) as u64).unwrap();
        vk.upload(
            &bda,
            &da.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
        )
        .unwrap();
        let kv = vk.buffer(4096).unwrap();
        let yo = vk.buffer((8 * rows * 4) as u64).unwrap();
        let yf = vk.buffer((8 * rows * 4) as u64).unwrap();
        let push = pc(&[rows as u32, cols as u32, kind, 0]);
        let grid = [(rows as u32).div_ceil(8), 8, 1];
        let mut rec = vk.record().unwrap();
        vk.dispatch(
            &mut rec,
            &old,
            &[
                Bind::all(&bi),
                Bind::all(&ba),
                Bind::all(&bqa),
                Bind::all(&bda),
                Bind::all(&yo),
                Bind::all(&kv),
            ],
            &push,
            grid,
        )
        .unwrap();
        vk.dispatch(
            &mut rec,
            &fast,
            &[
                Bind::all(&bi),
                Bind::all(&ba),
                Bind::all(&bqa),
                Bind::all(&bda),
                Bind::all(&yf),
                Bind::all(&kv),
            ],
            &push,
            grid,
        )
        .unwrap();
        vk.finish(&rec).unwrap();
        vk.submit(&rec).unwrap();
        vk.free_recorder(rec);
        let n = (8 * rows * 4) as u64;
        assert_eq!(
            vk.download(&yo, n).unwrap(),
            vk.download(&yf, n).unwrap(),
            "rows {rows} cols {cols} kind {kind}"
        );
        for b in [bw, ba, bi, bqa, bda, kv, yo, yf] {
            vk.free_buffer(b);
        }
    }
    vk.free_pipeline(old);
    vk.free_pipeline(fast);
}
