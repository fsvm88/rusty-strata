//! Developer analysis (`ai-docs/research/ram-bandwidth.md`): how much of a routed expert's weight energy
//! sits in its smallest weights, against the error of ordinary uniform quantisation at the same effective bits.
//!
//! `cargo run --release -p strata-gguf --example weight_stats -- FIRST_SHARD.gguf LAYER[,LAYER..] EXPERT[,EXPERT..]`
//!
//! For each sampled expert matrix (gate, up, down) of the stored (already quantised) weights it prints the median |w|
//! over the rms, and for drop fractions p the relative energy lost by zeroing the p smallest |w| (a) over the whole
//! matrix and (b) inside each 32-weight block, next to the relative error energy of a plain symmetric b-bit
//! per-32-block quantiser applied to the same weights. All errors are `sum (w - w')^2 / sum w^2`.

use strata_gguf::{GgufSet, dequantize_row};

fn rel_err_uniform(w: &[f32], bits: u32) -> f64 {
    let levels = ((1u32 << (bits - 1)) - 1) as f32; // 2 bits -> {-1,0,1}
    let (mut num, mut den) = (0f64, 0f64);
    for blk in w.chunks(32) {
        let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
        let s = if amax > 0.0 { amax / levels } else { 1.0 };
        for &v in blk {
            let q = (v / s).round().clamp(-levels, levels) * s;
            num += f64::from((v - q) * (v - q));
            den += f64::from(v * v);
        }
    }
    num / den
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() != 4 && a.len() != 5 {
        eprintln!(
            "usage: weight_stats FIRST_SHARD.gguf LAYERS EXPERTS [OTHER_PACK_FIRST_SHARD.gguf]"
        );
        std::process::exit(2);
    }
    let set = GgufSet::open(std::path::Path::new(&a[1])).expect("open");
    // an optional second pack of the same model: its tensors are another quantisation of the same source weights, so
    // `|w - w2|^2 / |w|^2` is a codebook-quantiser yardstick for the drop errors below
    let other = a
        .get(4)
        .map(|p| GgufSet::open(std::path::Path::new(p)).expect("open other"));
    let layers: Vec<usize> = a[2].split(',').map(|x| x.parse().unwrap()).collect();
    let experts: Vec<usize> = a[3].split(',').map(|x| x.parse().unwrap()).collect();
    let ps = [0.10f64, 0.20, 0.30, 0.40, 0.50, 0.60];
    for mat in ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"] {
        // accumulate over the samples of one matrix kind
        let mut med = 0f64;
        let mut n = 0usize;
        let mut glob = vec![0f64; ps.len()];
        let mut blockl = vec![0f64; ps.len()];
        let mut uni = [0f64; 4]; // 2,3,4,5 bits
        let mut pack_diff = 0f64;
        let mut other_kinds = String::new();
        let mut kinds = String::new();
        for &l in &layers {
            let name = format!("blk.{l}.{mat}.weight");
            let Some(info) = set.tensor_info(&name) else {
                continue;
            };
            let (cols, rows, ne) = (
                info.dims[0] as usize,
                info.dims[1] as usize,
                info.dims[2] as usize,
            );
            let kind = info.ty;
            if !kinds.contains(kind.name()) {
                kinds.push_str(kind.name());
                kinds.push(' ');
            }
            let data = set.tensor_data(&name).expect("data");
            let rb = cols / kind.block_elems() * kind.block_bytes();
            for &e in &experts {
                if e >= ne {
                    continue;
                }
                let mut w = vec![0f32; rows * cols];
                for r in 0..rows {
                    let off = (e * rows + r) * rb;
                    dequantize_row(kind, &data[off..off + rb], &mut w[r * cols..(r + 1) * cols])
                        .expect("deq");
                }
                let total: f64 = w.iter().map(|v| f64::from(v * v)).sum();
                let rms = (total / w.len() as f64).sqrt();
                let mut mags: Vec<f32> = w.iter().map(|v| v.abs()).collect();
                mags.sort_by(|x, y| x.total_cmp(y));
                med += f64::from(mags[mags.len() / 2]) / rms;
                // global: zero the p smallest |w|
                for (i, &p) in ps.iter().enumerate() {
                    let k = (p * mags.len() as f64) as usize;
                    let lost: f64 = mags[..k].iter().map(|v| f64::from(v * v)).sum();
                    glob[i] += lost / total;
                    // block-local: the p*32 smallest of each 32-block
                    let kk = (p * 32.0).round() as usize;
                    let mut lb = 0f64;
                    for blk in w.chunks(32) {
                        let mut m: Vec<f32> = blk.iter().map(|v| v * v).collect();
                        m.sort_by(|x, y| x.total_cmp(y));
                        lb += m[..kk].iter().map(|&v| f64::from(v)).sum::<f64>();
                    }
                    blockl[i] += lb / total;
                }
                for (i, b) in (2..=5u32).enumerate() {
                    uni[i] += rel_err_uniform(&w, b);
                }
                if let Some(o) = &other {
                    let oi = o.tensor_info(&name).expect("other tensor");
                    if !other_kinds.contains(oi.ty.name()) {
                        other_kinds.push_str(oi.ty.name());
                        other_kinds.push(' ');
                    }
                    let od = o.tensor_data(&name).expect("other data");
                    let orb = cols / oi.ty.block_elems() * oi.ty.block_bytes();
                    let mut num = 0f64;
                    let mut w2 = vec![0f32; cols];
                    for r in 0..rows {
                        let off = (e * rows + r) * orb;
                        dequantize_row(oi.ty, &od[off..off + orb], &mut w2).expect("deq other");
                        num += w[r * cols..(r + 1) * cols]
                            .iter()
                            .zip(&w2)
                            .map(|(x, y)| f64::from((x - y) * (x - y)))
                            .sum::<f64>();
                    }
                    pack_diff += num / total;
                }
                n += 1;
            }
        }
        if n == 0 {
            continue;
        }
        let nf = n as f64;
        println!(
            "\n{mat}  ({n} samples, stored as {kinds}): median|w|/rms = {:.3}",
            med / nf
        );
        println!("  drop p   energy lost (whole matrix)   energy lost (inside 32-blocks)");
        for (i, p) in ps.iter().enumerate() {
            println!(
                "  {:>5.0}%   {:>10.4}  ({:.1}% rms)         {:>10.4}  ({:.1}% rms)",
                p * 100.0,
                glob[i] / nf,
                100.0 * (glob[i] / nf).sqrt(),
                blockl[i] / nf,
                100.0 * (blockl[i] / nf).sqrt()
            );
        }
        if other.is_some() {
            println!(
                "  the other pack ({other_kinds}) against this one: error energy {:.4} ({:.1}% rms)",
                pack_diff / nf,
                100.0 * (pack_diff / nf).sqrt()
            );
        }
        println!(
            "  uniform per-32 quantiser (error energy, effective bits = b + 0.5 for the f16 scale):"
        );
        for (i, b) in (2..=5u32).enumerate() {
            println!(
                "    {} bit: {:.4} ({:.1}% rms)",
                b,
                uni[i] / nf,
                100.0 * (uni[i] / nf).sqrt()
            );
        }
    }
}
