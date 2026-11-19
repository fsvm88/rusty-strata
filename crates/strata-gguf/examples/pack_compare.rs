//! Developer analysis (`ai-docs/research/moe-pruning.md`): are two `qwen4exp` packs in the same weight basis?
//!
//! `cargo run --release -p strata-gguf --example pack_compare -- A_FIRST_SHARD.gguf B_FIRST_SHARD.gguf LAYER[,LAYER..]`
//!
//! For every tensor of the listed layers (the routed experts: three sampled experts, and the same experts shifted by
//! one as a control) prints the type of each side and the relative difference `|a - b|^2 / |a|^2` of the dequantised
//! values. Two quantisations of one source differ by quantisation noise only; a post-trained derivative adds its own
//! delta; a permuted or rotated basis shows as a difference near the control (about 2).

use strata_gguf::{GgufSet, dequantize_row};

fn deq(set: &GgufSet, name: &str, expert: Option<usize>) -> Option<(String, Vec<f32>)> {
    let info = set.tensor_info(name)?;
    let data = set.tensor_data(name).ok()?;
    let cols = info.dims[0] as usize;
    let rows = if info.dims.len() > 1 {
        info.dims[1] as usize
    } else {
        1
    };
    let ne = info.dims.get(2).map_or(1, |&x| x as usize);
    let (e0, n_e) = match expert {
        Some(e) if ne > 1 => (e.min(ne - 1), 1),
        _ => (0, ne),
    };
    let rb = cols / info.ty.block_elems() * info.ty.block_bytes();
    let mut w = vec![0f32; n_e * rows * cols];
    for r in 0..n_e * rows {
        let off = (e0 * rows + r) * rb;
        dequantize_row(
            info.ty,
            data.get(off..off + rb)?,
            &mut w[r * cols..(r + 1) * cols],
        )
        .ok()?;
    }
    Some((info.ty.name().to_string(), w))
}

fn rel(a: &[f32], b: &[f32]) -> f64 {
    let (mut n, mut d) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        n += f64::from((x - y) * (x - y));
        d += f64::from(x * x);
    }
    n / d.max(1e-30)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() != 4 {
        eprintln!("usage: pack_compare A.gguf B.gguf LAYERS");
        std::process::exit(2);
    }
    let sa = GgufSet::open(std::path::Path::new(&a[1])).expect("open a");
    let sb = GgufSet::open(std::path::Path::new(&a[2])).expect("open b");
    if a[3] == "exact" {
        // every tensor stored with the same type in both packs: are the raw bytes identical?
        let (mut same, mut diff, mut skipped) = (0, 0, 0);
        let mut names: Vec<&str> = sa.tensor_names().collect();
        names.sort_unstable();
        for n in names {
            let (Some(ia), Some(ib)) = (sa.tensor_info(n), sb.tensor_info(n)) else {
                skipped += 1;
                continue;
            };
            if ia.ty != ib.ty || ia.dims != ib.dims {
                skipped += 1;
                continue;
            }
            if sa.tensor_data(n).ok() == sb.tensor_data(n).ok() {
                same += 1;
            } else {
                diff += 1;
                println!("DIFFERENT {n} ({})", ia.ty.name());
            }
        }
        println!(
            "same-typed tensors: {same} byte-identical, {diff} different; {skipped} stored differently or missing"
        );
        return;
    }
    for l in a[3].split(',').map(|x| x.parse::<usize>().expect("layer")) {
        let prefix = format!("blk.{l}.");
        let mut names: Vec<String> = sa
            .tensor_names()
            .filter(|n| n.starts_with(&prefix))
            .map(str::to_string)
            .collect();
        names.sort();
        println!("== layer {l}");
        for n in names {
            let Some(ia) = sa.tensor_info(&n) else {
                continue;
            };
            let experts = n.contains("_exps");
            let sample: Vec<Option<usize>> = if experts {
                vec![Some(0), Some(137), Some(401)]
            } else {
                vec![None]
            };
            if !experts && ia.dims.iter().product::<u64>() > 60_000_000 {
                println!(
                    "{n:<40} skipped ({} values)",
                    ia.dims.iter().product::<u64>()
                );
                continue;
            }
            let (mut sum, mut ctl, mut k, mut ta, mut tb) =
                (0f64, 0f64, 0, String::new(), String::new());
            for &e in &sample {
                let (Some((na, wa)), Some((nb, wb))) = (deq(&sa, &n, e), deq(&sb, &n, e)) else {
                    continue;
                };
                if wa.len() != wb.len() {
                    println!("{n:<40} SHAPE {} vs {}", wa.len(), wb.len());
                    continue;
                }
                ta = na;
                tb = nb;
                sum += rel(&wa, &wb);
                if let Some(x) = e
                    && let Some((_, wc)) = deq(&sb, &n, Some(x + 1))
                {
                    ctl += rel(&wa, &wc);
                }
                k += 1;
            }
            if k > 0 {
                let c = if experts {
                    format!("  control(e vs e+1) {:.3}", ctl / k as f64)
                } else {
                    String::new()
                };
                println!(
                    "{n:<40} {ta:<7} vs {tb:<7} rel diff {:.4}{c}",
                    sum / k as f64
                );
            }
        }
    }
}
