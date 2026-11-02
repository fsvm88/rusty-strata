//! Device QSA against the CPU reference (spec S19-R110..R112): the device indexer's raw and pooled keys, its query
//! and block scores against `strata_engine::qsa`, the selection against `qsa::select_with`'s cell list (a difference is
//! allowed only when the blocks involved score within [`QSA_MARGIN`], counted and printed), and the sparse attention
//! kernel against the engine's `attend` with the same selection. Every test skips with no adapter or `STRATA_TEST_GPU=0`.
mod common;

use common::{Rng, gpu_or_skip, rel_err, unit_vec};
use strata_engine::attention::{AttnShape, KvCache, KvFormat, attend_ungated};
use strata_engine::linear::Matrix;
use strata_engine::qsa::{IndexCache, IndexHp, IndexWeights, RopeCfg};
use strata_engine::rope::RopeScaling;
use strata_gguf::GgmlType;
use strata_gpu::{
    AttnBuffers, AttnDims, Graph, Ops, QsaDev, QsaMatrix, QsaSelect, QsaShape, QsaWeights,
    WeightKind,
};

/// Two blocks whose scores are closer than this may swap in a selection without calling the device wrong (the block
/// scores are float sums; the CPU's `dot_f32` and the device's differ by float rounding; S19-R019's style).
const QSA_MARGIN: f32 = 1e-3;

/// F32 weight rows (little-endian), as `GgmlType::F32` holds them.
fn f32_rows(rng: &mut Rng, rows: usize, cols: usize) -> Vec<u8> {
    unit_vec(rng, rows * cols)
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect()
}

fn gains(rng: &mut Rng, n: usize) -> Vec<f32> {
    unit_vec(rng, n)
        .iter()
        .map(|v| 0.5 + 0.5 * v.abs())
        .collect()
}

// covers S19-R110
// covers S19-R111
#[test]
fn the_device_indexer_pools_and_ranks_like_the_cpu() {
    let Some(gpu) = gpu_or_skip("the_device_indexer_pools_and_ranks_like_the_cpu") else {
        return;
    };
    let ops = Ops::new(&gpu);
    let mut rng = Rng::new(9900);
    let shape = QsaShape {
        n_embd: 64,
        n_head: 4,
        dim: 64,
        top_k: 8,
        ratio: 4,
        n_rot: 64,
        eps: 1e-6,
        max_ctx: 128,
        rope_base: 10_000.0,
    };
    let sections: Option<strata_engine::rope::Sections> = None;
    let q_bytes = f32_rows(&mut rng, shape.n_head * shape.dim, shape.n_embd);
    let k_bytes = f32_rows(&mut rng, shape.dim, shape.n_embd);
    let q_norm = gains(&mut rng, shape.dim);
    let k_norm = gains(&mut rng, shape.dim);
    let dev = QsaDev::new(
        &ops,
        shape,
        sections,
        &QsaWeights {
            q_proj: QsaMatrix::Kind {
                bytes: &q_bytes,
                kind: WeightKind::F32,
            },
            k_proj: QsaMatrix::Kind {
                bytes: &k_bytes,
                kind: WeightKind::F32,
            },
            q_norm: &q_norm,
            k_norm: &k_norm,
        },
    )
    .expect("indexer");
    // the CPU reference (`strata_engine::qsa`) on the same weights
    let q_m = Matrix::new(
        &q_bytes,
        GgmlType::F32,
        shape.n_head * shape.dim,
        shape.n_embd,
    )
    .expect("q");
    let k_m = Matrix::new(&k_bytes, GgmlType::F32, shape.dim, shape.n_embd).expect("k");
    let w = IndexWeights {
        q_proj: q_m,
        k_proj: k_m,
        q_norm: q_norm.clone(),
        k_norm: k_norm.clone(),
    };
    let hp = IndexHp {
        n_head: shape.n_head,
        dim: shape.dim,
        top_k: shape.top_k,
        ratio: shape.ratio,
    };
    let rope = RopeCfg {
        n_rot: shape.n_rot,
        // the same base as the device's angle table (the indexer's `rope_base`), unscaled
        scaling: RopeScaling::unscaled(shape.rope_base),
        eps: shape.eps,
    };
    let mut cache = IndexCache::default();
    let (mut worst_raw, mut worst_pooled, mut worst_q, mut worst_scores) = (0f64, 0f64, 0f64, 0f64);
    let (mut flips, mut near_ties, mut sparse_tokens) = (0usize, 0usize, 0usize);
    let mut worst_flip_gap = 0f32;
    for pos in 0..shape.max_ctx {
        let cur = unit_vec(&mut rng, shape.n_embd);
        let input = ops.buf_f32(&cur);
        let mut g = Graph::new();
        let dev_sel = dev.push(&ops, &mut g, &input, pos).expect("push");
        g.execute(&gpu, None).expect("execute");
        // the CPU: append the key, then select (the trace gives the CPU query and scores)
        cache.append(&w, &hp, &rope, &cur);
        let mut cpu_q = Vec::new();
        let mut cpu_scores = Vec::new();
        let cpu_sel = cache.select_with(
            &w,
            &hp,
            &rope,
            &cur,
            pos,
            sections.as_ref(),
            &mut |name, data| match name {
                "indexer_q" => cpu_q = data.to_vec(),
                "indexer_score" => cpu_scores = data.to_vec(),
                _ => {}
            },
        );
        let cells = pos + 1;
        let blocks = cells / shape.ratio;
        // the raw keys of every cell so far
        let raw = dev.raw_host(&ops, cells).expect("raw");
        worst_raw = worst_raw.max(rel_err(&raw, &cache.raw));
        if blocks > 0 {
            let pooled = dev.pooled_host(&ops, blocks).expect("pooled");
            worst_pooled = worst_pooled.max(rel_err(&pooled, &cache.pooled));
        }
        match (dev_sel, cpu_sel) {
            (None, None) => {}
            (Some(sel), Some(cpu_cells)) => {
                sparse_tokens += 1;
                // the device query and scores against the CPU's traces
                let qn = dev.query_host(&ops).expect("query");
                worst_q = worst_q.max(rel_err(&qn, &cpu_q));
                let scores = dev.scores_host(&ops, blocks).expect("scores");
                worst_scores = worst_scores.max(rel_err(&scores, &cpu_scores[..blocks]));
                // the selected set from the device's mask and ranks
                let ranks = dev.rank_host(&ops, blocks).expect("ranks");
                let dev_cells: Vec<usize> = (0..cells)
                    .filter(|&j| {
                        let j = j as u32;
                        if j >= sel.tail_start {
                            return true;
                        }
                        let r = ranks[(j / shape.ratio as u32) as usize];
                        r < sel.whole || (r == sel.whole && (j % shape.ratio as u32) < sel.rest)
                    })
                    .collect();
                if dev_cells != cpu_cells {
                    // a flip is acceptable only between blocks that score within the margin
                    let dev_blocks: Vec<usize> =
                        dev_cells.iter().map(|&c| c / shape.ratio).collect();
                    let cpu_blocks: Vec<usize> =
                        cpu_cells.iter().map(|&c| c / shape.ratio).collect();
                    let mut gap = 0f32;
                    for b in 0..blocks {
                        let (a, c) = (dev_blocks.contains(&b), cpu_blocks.contains(&b));
                        if a != c {
                            // the block's score against the best score of a block on the other side
                            let other = if a {
                                (0..blocks)
                                    .filter(|&x| {
                                        cpu_blocks.contains(&x) && !dev_blocks.contains(&x)
                                    })
                                    .map(|x| scores[x])
                                    .fold(f32::NEG_INFINITY, f32::max)
                            } else {
                                (0..blocks)
                                    .filter(|&x| {
                                        dev_blocks.contains(&x) && !cpu_blocks.contains(&x)
                                    })
                                    .map(|x| scores[x])
                                    .fold(f32::NEG_INFINITY, f32::max)
                            };
                            gap = gap.max((scores[b] - other).abs());
                        }
                    }
                    flips += 1;
                    worst_flip_gap = worst_flip_gap.max(gap);
                    eprintln!(
                        "pos {pos}: a block moved in the selection (dev ranks {ranks:?}, dev scores {scores:?}, cpu scores {cpu_scores:?}); boundary gap {gap:.3e}"
                    );
                    assert!(
                        gap <= QSA_MARGIN,
                        "pos {pos}: selection differs by a block scoring {gap:.3e} from its boundary (margin {QSA_MARGIN:.1e}); whole {} rest {}",
                        sel.whole,
                        sel.rest
                    );
                }
                // the boundary gap of the selection (whether or not a flip happened)
                if sel.whole > 0 && (sel.whole as usize) < blocks {
                    let boundary = scores[sel.whole as usize - 1] - scores[sel.whole as usize];
                    if boundary.abs() <= QSA_MARGIN {
                        near_ties += 1;
                    }
                }
            }
            (a, b) => panic!("pos {pos}: device selection {a:?}, CPU selection {b:?}"),
        }
    }
    eprintln!(
        "indexer: worst raw {worst_raw:.2e}, pooled {worst_pooled:.2e}, query {worst_q:.2e}, scores {worst_scores:.2e}; {sparse_tokens} sparse tokens, {flips} block flips (worst boundary gap {worst_flip_gap:.2e}, margin {QSA_MARGIN:.1e}), {near_ties} near-tie boundaries"
    );
    assert!(worst_raw < 1e-5, "raw keys rel err {worst_raw:.2e}");
    assert!(
        worst_pooled < 1e-5,
        "pooled keys rel err {worst_pooled:.2e}"
    );
    assert!(worst_q < 1e-5, "query rel err {worst_q:.2e}");
    assert!(worst_scores < 1e-4, "scores rel err {worst_scores:.2e}");
}

/// F16 or BF16 weight rows, as the file stores them.
fn half_rows(rng: &mut Rng, rows: usize, cols: usize, bf16: bool) -> Vec<u8> {
    unit_vec(rng, rows * cols)
        .iter()
        .flat_map(|&v| {
            if bf16 {
                strata_gguf::f32_to_bf16(v)
            } else {
                strata_gguf::f32_to_f16(v)
            }
            .to_le_bytes()
        })
        .collect()
}

// covers S19-R113
#[test]
fn the_device_indexer_rounds_16_bit_projections_like_the_cpu() {
    let name = "the_device_indexer_rounds_16_bit_projections_like_the_cpu";
    let Some(gpu) = gpu_or_skip(name) else {
        return;
    };
    let ops = Ops::new(&gpu);
    let mut rng = Rng::new(9971);
    let shape = QsaShape {
        n_embd: 64,
        n_head: 4,
        dim: 64,
        top_k: 4,
        ratio: 4,
        n_rot: 64,
        eps: 1e-6,
        max_ctx: 40,
        rope_base: 10_000.0,
    };
    let hp = IndexHp {
        n_head: shape.n_head,
        dim: shape.dim,
        top_k: shape.top_k,
        ratio: shape.ratio,
    };
    let rope = RopeCfg {
        n_rot: shape.n_rot,
        scaling: RopeScaling::unscaled(shape.rope_base),
        eps: shape.eps,
    };
    for bf16 in [true, false] {
        let ty = if bf16 { GgmlType::Bf16 } else { GgmlType::F16 };
        let q_bytes = half_rows(&mut rng, shape.n_head * shape.dim, shape.n_embd, bf16);
        let k_bytes = half_rows(&mut rng, shape.dim, shape.n_embd, bf16);
        let q_norm = gains(&mut rng, shape.dim);
        let k_norm = gains(&mut rng, shape.dim);
        let mut q_vals = vec![0f32; shape.n_head * shape.dim * shape.n_embd];
        let mut k_vals = vec![0f32; shape.dim * shape.n_embd];
        strata_gguf::dequantize_row(ty, &q_bytes, &mut q_vals).expect("q values");
        strata_gguf::dequantize_row(ty, &k_bytes, &mut k_vals).expect("k values");
        let dev = QsaDev::new(
            &ops,
            shape,
            None,
            &QsaWeights {
                q_proj: QsaMatrix::Dense16 {
                    values: &q_vals,
                    bf16,
                },
                k_proj: QsaMatrix::Dense16 {
                    values: &k_vals,
                    bf16,
                },
                q_norm: &q_norm,
                k_norm: &k_norm,
            },
        )
        .expect("indexer");
        let w = IndexWeights {
            q_proj: Matrix::new(&q_bytes, ty, shape.n_head * shape.dim, shape.n_embd).expect("q"),
            k_proj: Matrix::new(&k_bytes, ty, shape.dim, shape.n_embd).expect("k"),
            q_norm: q_norm.clone(),
            k_norm: k_norm.clone(),
        };
        let mut cache = IndexCache::default();
        let (mut worst_raw, mut worst_q) = (0f64, 0f64);
        let mut sparse = 0usize;
        for pos in 0..shape.max_ctx {
            let cur = unit_vec(&mut rng, shape.n_embd);
            let input = ops.buf_f32(&cur);
            let mut g = Graph::new();
            let sel = dev.push(&ops, &mut g, &input, pos).expect("push");
            g.execute(&gpu, None).expect("execute");
            cache.append(&w, &hp, &rope, &cur);
            let mut cpu_q = Vec::new();
            let cpu_sel = cache.select_with(&w, &hp, &rope, &cur, pos, None, &mut |trace, data| {
                if trace == "indexer_q" {
                    cpu_q = data.to_vec();
                }
            });
            assert_eq!(sel.is_some(), cpu_sel.is_some(), "{ty:?} pos {pos}");
            let raw = dev.raw_host(&ops, pos + 1).expect("raw");
            worst_raw = worst_raw.max(rel_err(&raw, &cache.raw));
            if sel.is_some() {
                sparse += 1;
                let qn = dev.query_host(&ops).expect("query");
                worst_q = worst_q.max(rel_err(&qn, &cpu_q));
            }
        }
        eprintln!(
            "{ty:?} indexer: worst raw {worst_raw:.2e}, query {worst_q:.2e}, {sparse} sparse tokens"
        );
        assert!(worst_raw < 1e-5, "{ty:?} raw keys rel err {worst_raw:.2e}");
        assert!(worst_q < 1e-5, "{ty:?} query rel err {worst_q:.2e}");
        assert!(sparse > 0, "{ty:?}: the context never outgrew the budget");
    }
}

// covers S19-R112
#[test]
fn the_sparse_attention_kernel_matches_the_cpu_over_the_selected_cells() {
    let Some(gpu) =
        gpu_or_skip("the_sparse_attention_kernel_matches_the_cpu_over_the_selected_cells")
    else {
        return;
    };
    let ops = Ops::new(&gpu);
    let mut rng = Rng::new(9950);
    let dims = AttnDims {
        n_head: 4,
        n_kv: 2,
        hd: 64,
        max_ctx: 32,
    };
    let (nh, nkv, hd) = (4usize, 2usize, 64usize);
    let (qdim, kvdim) = (nh * hd, nkv * hd);
    let cells = 16usize;
    let ratio = 4usize;
    let blocks = cells / ratio;
    let kc: Vec<f32> = unit_vec(&mut rng, cells * kvdim);
    let vc: Vec<f32> = unit_vec(&mut rng, cells * kvdim);
    let q = unit_vec(&mut rng, qdim);
    let kcb = ops.buf_f32(&kc);
    let vcb = ops.buf_f32(&vc);
    let qb = ops.buf_f32(&q);
    let sc = ops.buf_zero((nh * dims.max_ctx as usize) as u64 * 4);
    let out = ops.buf_zero((qdim * 4) as u64);
    // a rank order over the four blocks: 2 < 0 < 3 < 1, `whole = 2`, `rest = 2`, so the selected set is
    // {0,1,2,3, 8,9,10,11} (blocks 0 and 2) plus cells 12,13 (the first two of block 3)
    let rank: Vec<u32> = vec![1, 3, 0, 2];
    let rankb = {
        let bytes: Vec<u8> = rank.iter().flat_map(|v| v.to_le_bytes()).collect();
        gpu.upload(&bytes)
    };
    let sel = QsaSelect {
        whole: 2,
        rest: 2,
        tail_start: cells as u32,
        n_cells: cells as u32,
    };
    let mut g = Graph::new();
    g.push(ops.attention_qsa(
        &AttnBuffers {
            q: &qb,
            kc: &kcb,
            vc: &vcb,
            kc_hist: &kcb,
            vc_hist: &vcb,
            slots: dims.max_ctx,
            sc: &sc,
            out: &out,
        },
        dims,
        sel,
        ratio as u32,
        &rankb,
    ));
    g.execute(&gpu, None).expect("execute");
    let got = gpu.download_f32(&out, qdim).expect("download");
    // the CPU: the same cells and query, `attend` over the same selection
    let mut cache = KvCache::new(KvFormat::F32);
    for cell in 0..cells - 1 {
        cache.k.push(&kc[cell * kvdim..(cell + 1) * kvdim], kvdim);
        cache.v.push(&vc[cell * kvdim..(cell + 1) * kvdim], kvdim);
    }
    let select: Vec<usize> = vec![0, 1, 2, 3, 8, 9, 10, 11, 12, 13];
    let mut want = vec![0f32; qdim];
    attend_ungated(
        &AttnShape {
            n_head: nh,
            n_kv_head: nkv,
            head_dim: hd,
        },
        &mut cache,
        &q,
        &kc[(cells - 1) * kvdim..],
        &vc[(cells - 1) * kvdim..],
        Some(&select),
        &mut want,
    );
    let err = rel_err(&got, &want);
    eprintln!(
        "sparse attention: rel err {err:.2e} over {} selected cells",
        select.len()
    );
    assert!(err < 1e-5, "sparse attention rel err {err:.2e}");
    // with every block selected the mask kernel is the dense kernel, bit for bit
    let all = QsaSelect {
        whole: blocks as u32,
        rest: 0,
        tail_start: cells as u32,
        n_cells: cells as u32,
    };
    let mut g = Graph::new();
    let out_all = ops.buf_zero((qdim * 4) as u64);
    g.push(ops.attention_qsa(
        &AttnBuffers {
            q: &qb,
            kc: &kcb,
            vc: &vcb,
            kc_hist: &kcb,
            vc_hist: &vcb,
            slots: dims.max_ctx,
            sc: &sc,
            out: &out_all,
        },
        dims,
        all,
        ratio as u32,
        &rankb,
    ));
    g.execute(&gpu, None).expect("execute");
    let got_all = gpu.download_f32(&out_all, qdim).expect("download");
    // the dense kernel on the same data (its host runner builds the token uniform with the same cell count)
    let got_dense = ops
        .attention_host(&q, &kc, &vc, dims, cells)
        .expect("dense attention");
    for (i, (a, b)) in got_all.iter().zip(&got_dense).enumerate() {
        assert!(
            a.to_bits() == b.to_bits(),
            "all-selected index {i}: sparse {a:?} vs dense {b:?}"
        );
    }
    eprintln!("sparse attention with every block selected is the dense kernel, bit for bit");
}
