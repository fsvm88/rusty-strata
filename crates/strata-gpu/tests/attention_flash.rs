//! The cell-split single-token attention (`attention_flash.wgsl`, `Ops::attention_flash`) against the one-workgroup-per-head kernel
//! (`Ops::attention`) it replaces on the dense path: the same scores, softmax and weighted values, a different summation order across
//! 128-cell chunks, so the results agree to float rounding. Lengths around the chunk boundaries, Bonsai 2.5's group of 6 and others.
#![allow(missing_docs)]

mod common;

use common::{Rng, gpu_or_skip, rel_err};
use strata_gpu::{AttnDims, Ops};

// covers S19-R007
#[test]
fn the_cell_split_attention_matches_the_one_workgroup_kernel_across_chunk_boundaries() {
    let Some(gpu) = gpu_or_skip(
        "the_cell_split_attention_matches_the_one_workgroup_kernel_across_chunk_boundaries",
    ) else {
        return;
    };
    let ops = Ops::new(&gpu);
    let mut rng = Rng::new(7400);
    // (query heads, kv heads, head width, cache capacity)
    for (nh, nkv, hd, max_ctx) in [
        (24u32, 4u32, 256u32, 700u32),
        (8, 8, 64, 300),
        (16, 2, 128, 400),
        (6, 1, 256, 260),
    ] {
        let dims = AttnDims {
            n_head: nh,
            n_kv: nkv,
            hd,
            max_ctx,
        };
        let kvw = (nkv * hd) as usize;
        let kc: Vec<f32> = (0..max_ctx as usize * kvw)
            .map(|_| rng.unit() * 0.5)
            .collect();
        let vc: Vec<f32> = (0..max_ctx as usize * kvw).map(|_| rng.unit()).collect();
        let q: Vec<f32> = (0..(nh * hd) as usize).map(|_| rng.unit()).collect();
        let mut worst = 0f64;
        for n in [
            1usize,
            2,
            127,
            128,
            129,
            255,
            256,
            257,
            300,
            max_ctx as usize,
        ] {
            if n > max_ctx as usize {
                continue;
            }
            let want = ops
                .attention_host(&q, &kc, &vc, dims, n)
                .expect("one-workgroup attention");
            let got = ops
                .attention_flash_host(&q, &kc, &vc, dims, n)
                .expect("cell-split attention")
                .expect("the shape takes the cell-split kernel");
            let err = rel_err(&got, &want);
            worst = worst.max(err);
            assert!(
                err < 1e-5,
                "heads {nh}/{nkv} hd {hd} cells {n}: rel err {err:.2e}"
            );
        }
        eprintln!("cell-split attention heads {nh}/{nkv} hd {hd}: worst rel err {worst:.2e}");
    }
}

#[test]
fn a_group_of_more_than_eight_query_heads_takes_the_one_workgroup_kernel() {
    let Some(gpu) =
        gpu_or_skip("a_group_of_more_than_eight_query_heads_takes_the_one_workgroup_kernel")
    else {
        return;
    };
    let ops = Ops::new(&gpu);
    let dims = AttnDims {
        n_head: 18,
        n_kv: 2,
        hd: 64,
        max_ctx: 64,
    };
    let kv = vec![0.1f32; 64 * 2 * 64];
    let q = vec![0.2f32; 18 * 64];
    assert!(
        ops.attention_flash_host(&q, &kv, &kv, dims, 10)
            .expect("host")
            .is_none()
    );
}
