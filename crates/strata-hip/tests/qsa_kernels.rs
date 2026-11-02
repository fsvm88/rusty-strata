//! The QSA indexer kernels against the CPU `IndexCache` on identical inputs: the key/query projections, the block
//! pooling, the norm + rope and the block scores. Both sides see the same activation sequence, so this isolates the
//! kernels from any model-stream drift (spec S11-R013, ADR 0019).
#![allow(missing_docs)]

use strata_engine::linear::Matrix;
use strata_engine::qsa::{IndexCache, IndexHp, IndexWeights, RopeCfg, selection};
use strata_engine::rope::RopeScaling;
use strata_gguf::GgmlType;
use strata_hip::{Buffer, Hip, f32_buffer};

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn unit(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn vec(&mut self, n: usize, amp: f32) -> Vec<f32> {
        (0..n).map(|_| self.unit() * amp).collect()
    }
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

#[test]
fn the_indexer_kernels_match_the_cpu_index_cache() {
    let Some(hip) =
        (if std::env::var("STRATA_TEST_HIP").is_ok_and(|v| v == "0") || !Hip::is_available() {
            eprintln!("SKIP: no HIP device");
            None
        } else {
            Some(Hip::open().expect("hip"))
        })
    else {
        return;
    };
    let (e, heads, dim, n_rot, ratio, top_k, context) =
        (64usize, 2usize, 32usize, 16usize, 4usize, 4usize, 24usize);
    let eps = 1e-6f32;
    let mut r = Rng::new(91);
    let q_proj_f = r.vec(heads * dim * e, 0.05);
    let k_proj_f = r.vec(dim * e, 0.05);
    let q_norm_f = r.vec(dim, 0.5);
    let k_norm_f = r.vec(dim, 0.5);
    let q_bytes = f32_bytes(&q_proj_f);
    let k_bytes = f32_bytes(&k_proj_f);
    let q_norm_bytes = f32_bytes(&q_norm_f);
    let k_norm_bytes = f32_bytes(&k_norm_f);
    // Matrix rows x cols: q_proj is [heads*dim rows][e cols], k_proj [dim rows][e cols].
    let q_proj = Matrix::new(&q_bytes, GgmlType::F32, heads * dim, e).unwrap();
    let k_proj = Matrix::new(&k_bytes, GgmlType::F32, dim, e).unwrap();
    let w = IndexWeights {
        q_proj,
        k_proj,
        q_norm: q_norm_f.clone(),
        k_norm: k_norm_f.clone(),
    };
    let hp = IndexHp {
        n_head: heads,
        dim,
        top_k,
        ratio,
    };
    let rope = RopeCfg {
        n_rot,
        scaling: RopeScaling::none(),
        eps,
    };
    let width = hp.width();
    let blocks = context / ratio + 1;
    let theta_scale = (rope.scaling.freq_base as f32).powf(-2.0 / n_rot as f32);
    let mut cache = IndexCache::default();

    let wq = hip.buffer(&q_bytes).unwrap();
    let wk = hip.buffer(&k_bytes).unwrap();
    let qn_gain = hip.buffer(&q_norm_bytes).unwrap();
    let kn_gain = hip.buffer(&k_norm_bytes).unwrap();
    let cur = f32_buffer(&hip, e).unwrap();
    let q = f32_buffer(&hip, heads * dim).unwrap();
    let qn = f32_buffer(&hip, heads * dim).unwrap();
    let k = f32_buffer(&hip, dim).unwrap();
    let mean = f32_buffer(&hip, dim).unwrap();
    let pooled_one = f32_buffer(&hip, dim).unwrap();
    let raw = f32_buffer(&hip, context * dim).unwrap();
    let pooled = f32_buffer(&hip, blocks * dim).unwrap();
    let scores = f32_buffer(&hip, blocks).unwrap();

    let mut cell_checks = 0usize;
    let mut worst_pooled = 0f32;
    let mut worst_cells = 0usize;
    for pos in 0..context {
        let x = r.vec(e, 1.0);
        let xb: &Buffer = {
            hip.upload_f32(&cur, &x).unwrap();
            &cur
        };
        // CPU reference: append then (past the width) select.
        cache.append(&w, &hp, &rope, &x);
        let want_cells = if pos + 1 > width {
            cache.select(&w, &hp, &rope, &x, pos, &mut |_, _| {})
        } else {
            None
        };
        // Device: the same pipeline.
        hip.matvec_f32(&wk, xb, &k, e, dim).unwrap();
        hip.indexer_append(&raw, &k, pos, dim).unwrap();
        let n_cells = pos + 1;
        if n_cells.is_multiple_of(ratio) {
            let block = n_cells / ratio - 1;
            let first = block * ratio;
            hip.indexer_pool(&raw, first, ratio, dim, &mean).unwrap();
            hip.qk_norm_rope(
                &mean,
                &kn_gain,
                1,
                dim,
                n_rot,
                eps,
                first as u32,
                theta_scale,
                None,
                &pooled_one,
            )
            .unwrap();
            hip.copy_at(&pooled_one, &pooled, block * dim, dim).unwrap();
            // the CPU's pooled store is now one block longer
            let got = hip.download_f32(&pooled, (block + 1) * dim).unwrap();
            let scale = cache
                .pooled
                .iter()
                .fold(0f32, |a, &b| a.max(b.abs()))
                .max(1e-30);
            let worst = got
                .iter()
                .zip(&cache.pooled)
                .map(|(a, b)| (a - b).abs() / scale)
                .fold(0f32, f32::max);
            worst_pooled = worst_pooled.max(worst);
        }
        if pos + 1 > width {
            hip.matvec_f32(&wq, xb, &q, e, heads * dim).unwrap();
            hip.qk_norm_rope(
                &q,
                &qn_gain,
                heads,
                dim,
                n_rot,
                eps,
                pos as u32,
                theta_scale,
                None,
                &qn,
            )
            .unwrap();
            let n_blocks = n_cells / ratio;
            hip.indexer_scores(&qn, &pooled, n_blocks, heads, dim, &scores)
                .unwrap();
            let dev_scores = hip.download_f32(&scores, n_blocks).unwrap();
            let dev_cells = selection(&dev_scores, n_cells, ratio, width);
            cell_checks += 1;
            if Some(dev_cells) != want_cells {
                worst_cells += 1;
            }
        }
    }
    eprintln!(
        "indexer kernels: {cell_checks} selections, {worst_cells} cell mismatches, pooled worst {worst_pooled:e}"
    );
    assert!(cell_checks >= 8);
    assert_eq!(
        worst_cells, 0,
        "the device selection differs from the CPU's"
    );
    assert!(
        worst_pooled < 1e-5,
        "pooled keys differ by {worst_pooled:e}"
    );
}
