//! S19-R120: the prompt-row attention launches over an int8 KV cache (the heads of a KV group in one block) equal the
//! one-query launches bit for bit, for QSA cell rows and for dense rows.
#![allow(missing_docs)]
#![allow(unsafe_code)] // tests call the ADR 0060 unsafe boundary APIs with the documented contracts

mod common;
use common::hip_or_skip;
use strata_hip::{KvSide, f32_buffer, f32_buffer_of};

struct Rng(u64);
impl Rng {
    fn bits(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn next(&mut self) -> f32 {
        let v = self.bits() >> 40;
        (v as f32 / (1u64 << 24) as f32) - 0.5
    }
    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.next()).collect()
    }
    fn below(&mut self, n: usize) -> usize {
        (self.bits() >> 33) as usize % n
    }
    /// `width` distinct cells of `0..total`, ascending (a QSA list).
    fn cells(&mut self, total: usize, width: usize) -> Vec<i32> {
        let mut all: Vec<i32> = (0..total as i32).collect();
        for i in 0..width {
            let j = i + self.below(total - i);
            all.swap(i, j);
        }
        let mut pick = all[..width].to_vec();
        pick.sort_unstable();
        pick
    }
}

fn bytes_of(c: &[i32]) -> Vec<u8> {
    c.iter().flat_map(|v| v.to_le_bytes()).collect()
}

// covers S19-R120
// covers S19-R131 (the grouped and one-head softmax sums and the pipelined one-head V phase keep every bit)
#[test]
fn grouped_head_row_attention_equals_the_one_query_launches() {
    let Some(hip) = hip_or_skip() else { return };
    hip.set_kv_format(2, 2);
    let mut rng = Rng(0x0ddb_a11c_e5ee_d123);
    // (n_head, nkv, hd, cached cells, cells a row attends to, rows, gated)
    for (case, (n_head, nkv, hd, total, width, rows, gated)) in [
        // the Qwen4 shape at the widest staged selection: whole 32-cell steps only (8 heads a block: 16 rows give 32 blocks)
        (
            16usize, 2usize, 256usize, 3000usize, 2304usize, 16usize, true,
        ),
        // 8-cell and 32-cell tails
        (16, 2, 256, 2600, 2077, 17, true),
        (16, 2, 256, 2400, 300, 18, false),
        // a group of 4, one 32-cell step and a tail
        (8, 2, 128, 400, 37, 16, true),
        // a group of 2, a tail only
        (4, 2, 64, 300, 20, 16, true),
        // a head width that is not whole 32-element steps: the score phase's 8-element tail (64 + 16)
        (8, 2, 80, 500, 120, 16, true),
        // too few rows to fill the card: one head a block
        (16, 2, 256, 1000, 500, 3, true),
    ]
    .into_iter()
    .enumerate()
    {
        let kc = hip
            .kv_cache_buffer(total, nkv, hd, KvSide::Keys)
            .expect("k cache");
        let vc = hip
            .kv_cache_buffer(total, nkv, hd, KvSide::Values)
            .expect("v cache");
        let k = f32_buffer_of(&hip, &rng.vec(total * nkv * hd)).expect("k");
        let v = f32_buffer_of(&hip, &rng.vec(total * nkv * hd)).expect("v");
        hip.kv_append_rows(&k, &v, &kc, &vc, nkv, hd, 0, total)
            .expect("append");
        let w = n_head * hd;
        let qh: Vec<f32> = rng.vec(rows * w).iter().map(|x| x * 4.0).collect();
        let gh = rng.vec(rows * w);
        let q = f32_buffer_of(&hip, &qh).expect("q");
        let gate = f32_buffer_of(&hip, &gh).expect("gate");
        let g = gated.then_some(&gate);
        let (q1, g1, o1) = (
            f32_buffer(&hip, w).expect("q1"),
            f32_buffer(&hip, w).expect("g1"),
            f32_buffer(&hip, w).expect("o1"),
        );
        let one = |cells: &[i32], r: usize| -> Vec<f32> {
            hip.upload_f32(&q1, &qh[r * w..(r + 1) * w]).expect("q1");
            hip.upload_f32(&g1, &gh[r * w..(r + 1) * w]).expect("g1");
            let c1 = f32_buffer(&hip, cells.len()).expect("c1");
            hip.upload(&c1, &bytes_of(cells)).expect("c1");
            let s1 = f32_buffer(&hip, n_head * cells.len()).expect("s1");
            // SAFETY: the test cell list is an ascending selection inside the `total`-cell caches.
            unsafe {
                hip.attention(
                    &q1,
                    &kc,
                    &vc,
                    gated.then_some(&g1),
                    Some(&c1),
                    cells.len(),
                    n_head,
                    nkv,
                    hd,
                    &s1,
                    &o1,
                )
                .expect("attention one");
            }
            hip.download_f32(&o1, w).expect("o1")
        };

        // QSA rows: each row its own ascending list
        let lists: Vec<Vec<i32>> = (0..rows).map(|_| rng.cells(total, width)).collect();
        let flat: Vec<i32> = lists.iter().flatten().copied().collect();
        let cells = f32_buffer(&hip, rows * width).expect("cells");
        hip.upload(&cells, &bytes_of(&flat)).expect("cells");
        let sc = f32_buffer(&hip, rows * n_head * width).expect("sc");
        let out = f32_buffer(&hip, rows * w).expect("out");
        // SAFETY: `flat` is `rows` lists of `width` cells from `rng.cells(total, width)`, each in `0..total`, and the
        // caches hold `total` cells.
        unsafe {
            hip.attention_cell_rows(
                (&q, &kc, &vc),
                g,
                &cells,
                width,
                (n_head, nkv, hd),
                &sc,
                &out,
                rows,
            )
            .expect("cell rows");
        }
        let got = hip.download_f32(&out, rows * w).expect("out");
        for (r, list) in lists.iter().enumerate() {
            let want = one(list, r);
            let bad = (0..w)
                .filter(|&i| got[r * w + i].to_bits() != want[i].to_bits())
                .count();
            assert_eq!(
                bad, 0,
                "cell rows case {case} row {r}: {bad} of {w} values differ"
            );
        }

        // dense rows (a prompt chunk): row r attends to the first n_pos0 + r cells, the last one to `width`
        if !gated {
            continue;
        }
        let n_pos0 = width + 1 - rows;
        let stride = n_pos0 + rows;
        let sc = f32_buffer(&hip, rows * n_head * stride).expect("sc");
        hip.attention_rows_gated(
            &q, &kc, &vc, &gate, n_pos0, n_head, nkv, hd, &sc, stride, &out, rows,
        )
        .expect("dense rows");
        let got = hip.download_f32(&out, rows * w).expect("out");
        for r in 0..rows {
            let ident: Vec<i32> = (0..(n_pos0 + r) as i32).collect();
            let want = one(&ident, r);
            let bad = (0..w)
                .filter(|&i| got[r * w + i].to_bits() != want[i].to_bits())
                .count();
            assert_eq!(
                bad, 0,
                "dense rows case {case} row {r}: {bad} of {w} values differ"
            );
        }
    }
}

/// Timing probe, not a check (`--ignored --nocapture`): one QSA cell-row launch at the Qwen4-35B-A3B shape (16 heads over 2
/// KV heads of 256, an int8 cache of 7,148 cells, 2,051-cell selections, 512 rows a launch), averaged over 20 launches.
#[test]
#[ignore = "timing probe"]
fn probe_cell_row_attention_time() {
    probe_cell_rows(512, 20);
}

/// Timing probe, not a check: the one-row launch decode makes at the same shape (one head a block, `k_attention`), averaged
/// over 500 launches.
#[test]
#[ignore = "timing probe"]
fn probe_decode_cell_attention_time() {
    probe_cell_rows(1, 500);
}

fn probe_cell_rows(rows: usize, reps: u32) {
    let Some(hip) = hip_or_skip() else { return };
    hip.set_kv_format(2, 2);
    let mut rng = Rng(0x005e_ed0f_7148);
    let (n_head, nkv, hd, total, width) = (16usize, 2usize, 256usize, 7148usize, 2051usize);
    let kc = hip
        .kv_cache_buffer(total, nkv, hd, KvSide::Keys)
        .expect("k cache");
    let vc = hip
        .kv_cache_buffer(total, nkv, hd, KvSide::Values)
        .expect("v cache");
    let k = f32_buffer_of(&hip, &rng.vec(total * nkv * hd)).expect("k");
    let v = f32_buffer_of(&hip, &rng.vec(total * nkv * hd)).expect("v");
    hip.kv_append_rows(&k, &v, &kc, &vc, nkv, hd, 0, total)
        .expect("append");
    let w = n_head * hd;
    let q = f32_buffer_of(&hip, &rng.vec(rows * w)).expect("q");
    let gate = f32_buffer_of(&hip, &rng.vec(rows * w)).expect("gate");
    let flat: Vec<i32> = (0..rows)
        .flat_map(|r| rng.cells(total - rows + r, width))
        .collect();
    let cells = f32_buffer(&hip, rows * width).expect("cells");
    hip.upload(&cells, &bytes_of(&flat)).expect("cells");
    let sc = f32_buffer(&hip, rows * n_head * width).expect("sc");
    let out = f32_buffer(&hip, rows * w).expect("out");
    let launch = || {
        // SAFETY: row `r`'s cells come from `rng.cells(total - rows + r, width)`, all below `total`; the caches hold
        // `total` cells.
        unsafe {
            hip.attention_cell_rows(
                (&q, &kc, &vc),
                Some(&gate),
                &cells,
                width,
                (n_head, nkv, hd),
                &sc,
                &out,
                rows,
            )
            .expect("cell rows");
        }
    };
    // a second of launches first, so the clocks have ramped up before the timed ones
    let warm = std::time::Instant::now();
    while warm.elapsed().as_secs_f64() < 1.0 {
        launch();
        hip.sync().expect("sync");
    }
    let t0 = std::time::Instant::now();
    for _ in 0..reps {
        launch();
    }
    hip.sync().expect("sync");
    let ms = t0.elapsed().as_secs_f64() * 1e3 / f64::from(reps);
    let o = hip.download_f32(&out, rows * w).expect("out");
    let h = o
        .iter()
        .fold(0u64, |a, x| a.rotate_left(5) ^ u64::from(x.to_bits()));
    eprintln!(
        "cell-row attention, {rows} rows x {width} cells: {ms:.3} ms a launch; output fold {h:016x}"
    );
}
