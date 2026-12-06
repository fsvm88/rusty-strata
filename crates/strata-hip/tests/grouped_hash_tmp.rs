#![allow(missing_docs)]
mod common;
use common::hip_or_skip_device_named;
use strata_gguf::GgmlType;
use strata_hip::Hip;

#[test]
fn grouped_hash() {
    use common::{Rng, kquant_rows};
    use strata_hip::{f32_buffer, f32_buffer_of};
    let Some(hip) =
        hip_or_skip_device_named("grouped_hash")
    else {
        return;
    };
    let (cols, rows, ne, tokens, used) = (512usize, 96usize, 12usize, 37usize, 4usize);
    let n_pairs = tokens * used;
    let mut rng = Rng::new(0x6772_6f75);
    // a skewed routing: some experts get many pairs (several tiles), some none
    let ids_host: Vec<i32> = (0..n_pairs)
        .map(|p| {
            let r = rng.below(10) as usize;
            (if r < 5 { p % 3 } else { 3 + (p * 7 + r) % 6 }) as i32
        })
        .collect();
    let ids = hip
        .buffer(
            &ids_host
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        )
        .unwrap();
    let max_tiles = Hip::group_max_tiles(n_pairs, ne);
    let perm = hip.alloc(n_pairs * 4).unwrap();
    let tiles = hip.alloc(Hip::group_tile_bytes(max_tiles)).unwrap();
    let n_tiles = hip.alloc(4).unwrap();
    hip.group_build(&ids, n_pairs, ne, &perm, &tiles, &n_tiles)
        .unwrap();
    let count = i32::from_le_bytes(hip.download(&n_tiles, 4).unwrap().try_into().unwrap());
    assert!(
        count as usize <= max_tiles && count > 0,
        "{count} tiles of at most {max_tiles}"
    );

    let mut h: u64 = 0xcbf29ce484222325;
    for kind in [GgmlType::Q5K, GgmlType::Q6K, GgmlType::Q4K] {
        let data = kquant_rows(&mut rng, kind, rows * ne, cols, 0.05);
        let per = data.len() / ne;
        let w_all = hip.buffer(&data).unwrap();
        for x_div in [used, 1] {
            let n_rows = n_pairs.div_ceil(x_div);
            let x: Vec<f32> = (0..n_rows * cols).map(|_| rng.unit() * 2.0).collect();
            let xb = f32_buffer_of(&hip, &x).unwrap();
            let xq = hip.alloc(Hip::q8_1_rows_bytes(cols, n_rows)).unwrap();
            hip.quantize_q8_1(&xb, &xq, cols, n_rows).unwrap();
            let y = f32_buffer(&hip, n_pairs * rows).unwrap();
            hip.mmvq_grouped(kind, &w_all, per, &xq, x_div, &y, (cols, rows), (&perm, &tiles, &n_tiles), max_tiles, None).unwrap();
            let got = hip.download_f32(&y, n_pairs * rows).unwrap();
            for v in got { h = (h ^ u64::from(v.to_bits())).wrapping_mul(0x100000001b3); }
        }
    }
    eprintln!("GROUPED_HASH {h:016x}");
}
