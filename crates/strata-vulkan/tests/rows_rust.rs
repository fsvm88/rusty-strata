//! `rows::gather_scatter` of the Qwen4 chunked MoE: gathers selected rows into an expert's contiguous rows and
//! scatters its results into the token-major rows.
#![allow(missing_docs, clippy::unwrap_used, clippy::expect_used)]

use strata_vulkan::{Bind, Vulkan, shader};

fn dispatch(
    vk: &Vulkan,
    src: &[f32],
    idx: &[u32],
    width: u32,
    n_rows: u32,
    scatter: u32,
) -> Vec<f32> {
    let bs = vk.buffer((src.len() * 4) as u64).unwrap();
    vk.upload(
        &bs,
        &src.iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>(),
    )
    .unwrap();
    let bi = vk.buffer((idx.len() * 4) as u64).unwrap();
    vk.upload(
        &bi,
        &idx.iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>(),
    )
    .unwrap();
    let bd = vk.buffer((src.len() * 4) as u64).unwrap();
    let pipe = vk
        .pipeline(shader("rows::gather_scatter").expect("shader"), 3, 16, None)
        .unwrap();
    let mut push = Vec::new();
    for w in [width, n_rows, scatter, 0] {
        push.extend_from_slice(&w.to_le_bytes());
    }
    let total = width * n_rows;
    let mut rec = vk.record().unwrap();
    vk.dispatch(
        &mut rec,
        &pipe,
        &[Bind::all(&bs), Bind::all(&bi), Bind::all(&bd)],
        &push,
        [total.div_ceil(256).max(1), 1, 1],
    )
    .unwrap();
    vk.finish(&rec).unwrap();
    vk.submit(&rec).unwrap();
    vk.free_recorder(rec);
    let raw = vk.download(&bd, (src.len() * 4) as u64).unwrap();
    let out: Vec<f32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    vk.free_pipeline(pipe);
    for b in [bs, bi, bd] {
        vk.free_buffer(b);
    }
    out
}

#[test]
fn gather_and_scatter_rows() {
    let Ok(vk) = Vulkan::new() else { return };
    if shader("rows::gather_scatter").is_none() {
        return;
    }
    let (width, n_rows) = (4u32, 3u32);
    // Source has 5 rows: [0..4), [4..8), ...
    let src: Vec<f32> = (0..5 * 4).map(|i| (i + 1) as f32).collect();
    let gather_idx = [3u32, 0, 4];
    let gathered = dispatch(&vk, &src, &gather_idx, width, n_rows, 0);
    // Gathered rows are src rows 3, 0, 4.
    let want: Vec<f32> = [
        12.0, 13.0, 14.0, 15.0, 1.0, 2.0, 3.0, 4.0, 17.0, 18.0, 19.0, 20.0,
    ]
    .to_vec();
    assert_eq!(gathered, want);
    // Scatter goes the other way: dst[idx[r]] = src[r].
    let mut dst_src = vec![0f32; 5 * 4];
    dst_src[..12].copy_from_slice(&want);
    let scattered = dispatch(&vk, &dst_src, &gather_idx, width, n_rows, 1);
    let mut expected = vec![0f32; 5 * 4];
    for (r, &d) in gather_idx.iter().enumerate() {
        for c in 0..4 {
            expected[(d as usize) * 4 + c] = dst_src[r * 4 + c];
        }
    }
    assert_eq!(scattered, expected);
}
