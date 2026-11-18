//! Developer analysis (`ai-docs/research/vram-reduction.md`): how much next-token probability mass lies
//! outside a trimmed output vocabulary. The output head (`output.weight`, 521 MB Q6_K on the IQ3_S pack) is the largest
//! dense tensor; dropping its rows for rarely used tokens would free video memory.
//!
//! `cargo run --release -p strata-cli --example vocab_mass -- REFERENCE.bin`, a file saved by `strata kld --save`.
//! For N in 16k, 32k, 64k, 96k, 128k it prints the mean probability mass outside the kept set, the share of positions whose
//! argmax is outside it, and the share with more than 1e-3 of mass outside, for three ways to choose the kept set:
//! token ids below N (BPE merge order puts frequent tokens first), the top N by total probability mass on the first half of
//! the documents scored on the second half and the other way round (held out), and the top N by total mass on everything
//! (in-sample, optimistic).

use std::io::{BufReader, Read};

fn u32_of(r: &mut impl Read) -> u32 {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).expect("read");
    u32::from_le_bytes(b)
}

fn main() {
    let path = std::env::args()
        .nth(1)
        .expect("usage: vocab_mass REFERENCE.bin");
    let mut r = BufReader::with_capacity(8 << 20, std::fs::File::open(&path).expect("open"));
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic).expect("magic");
    assert_eq!(&magic, b"STKLD001", "not a strata kld file");
    let n_docs = u32_of(&mut r) as usize;
    let vocab = u32_of(&mut r) as usize;
    let mut lens = Vec::new();
    for _ in 0..n_docs {
        let n = u32_of(&mut r) as usize;
        for _ in 0..n {
            u32_of(&mut r);
        }
        lens.push(n);
    }
    // per position: its probability vector is not kept (4 GB); keep per-doc total mass per token, the argmax and, for
    // every N, the mass outside "ids < N"
    let ns = [16_384usize, 32_768, 65_536, 98_304, 131_072];
    let mut doc_mass: Vec<Vec<f64>> = vec![vec![0f64; vocab]; n_docs];
    let mut ids_out = vec![0f64; ns.len()];
    let mut ids_out_gt = vec![0u64; ns.len()];
    let mut ids_argmax_out = vec![0u64; ns.len()];
    let mut positions = 0u64;
    // the held-out and in-sample cases need the per-position mass of the kept set: keep each position's argmax and its
    // probability vector's mass per token is in `doc_mass`; the "outside" mass of a set is recomputed from per-position
    // rows on a second pass, so remember the file offset
    let mut buf = vec![0u8; vocab * 4];
    let mut row = vec![0f32; vocab];
    let mut argmax_per_pos: Vec<(usize, usize)> = Vec::new(); // (doc, argmax)
    for (d, &n) in lens.iter().enumerate() {
        for _ in 0..n {
            r.read_exact(&mut buf).expect("row");
            for (x, c) in row.iter_mut().zip(buf.as_chunks::<4>().0) {
                *x = f32::from_le_bytes(*c);
            }
            let mut mx = f32::NEG_INFINITY;
            let mut am = 0usize;
            for (i, &x) in row.iter().enumerate() {
                if x > mx {
                    mx = x;
                    am = i;
                }
            }
            let sum: f64 = row.iter().map(|&x| f64::from(x - mx).exp()).sum();
            for (i, &x) in row.iter().enumerate() {
                doc_mass[d][i] += f64::from(x - mx).exp() / sum;
            }
            for (k, &nn) in ns.iter().enumerate() {
                let out: f64 = row[nn.min(vocab)..]
                    .iter()
                    .map(|&x| f64::from(x - mx).exp())
                    .sum::<f64>()
                    / sum;
                ids_out[k] += out;
                if out > 1e-3 {
                    ids_out_gt[k] += 1;
                }
                if am >= nn {
                    ids_argmax_out[k] += 1;
                }
            }
            argmax_per_pos.push((d, am));
            positions += 1;
        }
    }
    let p = positions as f64;
    println!("{positions} positions, {n_docs} documents, vocabulary {vocab}");
    println!("\nkept set = token ids below N");
    println!(
        "  N       mean mass outside   positions with argmax outside   positions with > 1e-3 outside"
    );
    for (k, &nn) in ns.iter().enumerate() {
        println!(
            "  {nn:>6}  {:>16.6}   {:>10.4}%   {:>10.4}%",
            ids_out[k] / p,
            100.0 * ids_out_gt[k] as f64 / p * 0.0 + 100.0 * ids_argmax_out[k] as f64 / p,
            100.0 * ids_out_gt[k] as f64 / p
        );
    }
    // top-N by total mass: in-sample (all docs) and held out (even docs rank, odd docs score, and back)
    let total: Vec<f64> = (0..vocab)
        .map(|i| doc_mass.iter().map(|m| m[i]).sum())
        .collect();
    let all_mass: f64 = total.iter().sum();
    let rank = |m: &[f64]| -> Vec<usize> {
        let mut idx: Vec<usize> = (0..vocab).collect();
        idx.sort_unstable_by(|&a, &b| m[b].total_cmp(&m[a]));
        idx
    };
    println!(
        "\nkept set = top N by total probability mass (distinct tokens that carry any mass: {})",
        total.iter().filter(|&&m| m > 1e-9).count()
    );
    println!(
        "  N       in-sample mass outside   held-out mass outside (rank on half A, score on half B, and back)"
    );
    let even: Vec<f64> = (0..vocab)
        .map(|i| {
            doc_mass
                .iter()
                .enumerate()
                .filter(|(d, _)| d % 2 == 0)
                .map(|(_, m)| m[i])
                .sum()
        })
        .collect();
    let odd: Vec<f64> = (0..vocab)
        .map(|i| {
            doc_mass
                .iter()
                .enumerate()
                .filter(|(d, _)| d % 2 == 1)
                .map(|(_, m)| m[i])
                .sum()
        })
        .collect();
    let (ra, rb, rt) = (rank(&even), rank(&odd), rank(&total));
    let (ea, eb): (f64, f64) = (even.iter().sum(), odd.iter().sum());
    for &nn in &ns {
        let inn = 1.0 - rt.iter().take(nn).map(|&i| total[i]).sum::<f64>() / all_mass;
        let ho_a = 1.0 - ra.iter().take(nn).map(|&i| odd[i]).sum::<f64>() / eb; // rank on even docs, score on odd
        let ho_b = 1.0 - rb.iter().take(nn).map(|&i| even[i]).sum::<f64>() / ea;
        println!("  {nn:>6}  {inn:>20.6}   {:>12.6} / {:>12.6}", ho_a, ho_b);
    }
    let _ = argmax_per_pos;
}
