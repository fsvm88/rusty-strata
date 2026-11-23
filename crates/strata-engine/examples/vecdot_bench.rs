//! Single-thread throughput of the CPU quantised dot kernels on real rows of a GGUF (the CPU kernel work).
//!
//! `cargo run --release -p strata-engine --example vecdot_bench -- <model.gguf> [more shards...]`
//!
//! For each expert weight type found in the file, takes rows of one `*_exps` tensor of that type and times
//! `vecdot::vec_dot` / `vec_dot_q8_0` against a quantised activation: "hot" repeats 256 KiB of rows (compute bound),
//! "stream" walks 64 MiB (RAM bound, as an expert read once per token is). Set `STRATA_NO_SIMD=1` for the scalar path.
#![allow(
    missing_docs,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::cast_precision_loss
)]

use std::collections::BTreeMap;
use std::time::Instant;
use strata_gguf::vecdot::{has_kernel, has_kernel_q8_0, vec_dot, vec_dot_q8_0};
use strata_gguf::{GgmlType, GgufSet};
use strata_reference::quant::{quantize_q8_0, quantize_q8_k};

fn main() {
    let paths: Vec<std::path::PathBuf> = std::env::args().skip(1).map(Into::into).collect();
    assert!(!paths.is_empty(), "usage: vecdot_bench <model.gguf>");
    let set = GgufSet::open(&paths[0]).expect("open");
    // one tensor per type, the first `*_exps` of that type
    let mut by_type: BTreeMap<&'static str, (GgmlType, String)> = BTreeMap::new();
    for name in set.tensor_names() {
        if !name.contains("_exps") {
            continue;
        }
        let info = set.tensor_info(name).expect("info");
        by_type
            .entry(info.ty.name())
            .or_insert((info.ty, name.to_owned()));
    }
    println!("simd: {}", strata_gguf::vecdot::simd_enabled());
    println!(
        "{:8} {:>6} {:>14} {:>14} {:>12}",
        "type", "cols", "hot GB/s", "stream GB/s", "ns/256 w"
    );
    let only = std::env::var("VECDOT_ONLY").ok();
    for (tname, (ty, name)) in by_type {
        if only.as_deref().is_some_and(|o| o != tname) {
            continue;
        }
        let info = set.tensor_info(&name).expect("info");
        let cols = info.dims[0] as usize;
        let row_bytes = cols / ty.block_elems() * ty.block_bytes();
        let data = set.tensor_data(&name).expect("data");
        let x: Vec<f32> = (0..cols)
            .map(|i| ((i * 7919) % 211) as f32 / 211.0 - 0.5)
            .collect();
        let q8 = has_kernel_q8_0(ty);
        if !q8 && !has_kernel(ty) {
            println!("{tname:8} no kernel");
            continue;
        }
        let (d, qs): (Vec<f32>, Vec<i8>) = if q8 {
            let b = quantize_q8_0(&x);
            (
                b.iter().map(|b| strata_gguf::f16_to_f32(b.d)).collect(),
                b.iter().flat_map(|b| b.qs).collect(),
            )
        } else {
            let b = quantize_q8_k(&x);
            (
                b.iter().map(|b| b.d).collect(),
                b.iter().flat_map(|b| b.qs).collect(),
            )
        };
        let dot = |r: &[u8]| -> f32 {
            if q8 {
                vec_dot_q8_0(ty, r, &d, &qs).unwrap()
            } else {
                vec_dot(ty, r, &d, &qs).unwrap()
            }
        };
        let run = |bytes: usize, reps: usize| -> f64 {
            let rows = (bytes / row_bytes).clamp(1, data.len() / row_bytes);
            let mut s = 0f32;
            // warm the pages and caches once
            for r in 0..rows {
                s += dot(&data[r * row_bytes..(r + 1) * row_bytes]);
            }
            let t = Instant::now();
            for _ in 0..reps {
                for r in 0..rows {
                    s += dot(&data[r * row_bytes..(r + 1) * row_bytes]);
                }
            }
            let secs = t.elapsed().as_secs_f64();
            std::hint::black_box(s);
            (rows * reps * row_bytes) as f64 / secs / 1e9
        };
        if let Some(dir) = std::env::var_os("VECDOT_DUMP") {
            // the hot rows for an external harness (ggml's vec_dot on the same bytes): `<type>.rows`, `<type>.meta`
            let rows = ((256 << 10) / row_bytes).clamp(1, data.len() / row_bytes);
            let dir = std::path::Path::new(&dir);
            std::fs::write(dir.join(format!("{tname}.rows")), &data[..rows * row_bytes])
                .expect("dump");
            std::fs::write(
                dir.join(format!("{tname}.meta")),
                format!("{} {cols} {row_bytes} {rows}\n", ty.id()),
            )
            .expect("dump");
        }
        let hot = run(256 << 10, 400);
        let stream = run(64 << 20, 3);
        let ns = (ty.block_bytes() * 256 / ty.block_elems()) as f64 / hot;
        println!("{tname:8} {cols:6} {hot:14.2} {stream:14.2} {ns:12.1}");
    }
}
