//! Chunk op tests (S19-R108): each chunk kernel against its one-token counterpart on seeded random data: the chunk's
//! token `ti` must be bit-for-bit the one-token kernel's on that token (position, table and cache offsets included).
//! The layer and engine tests of the tiled prefill live in `hybrid_prefill.rs`.
mod common;

use common::{Rng, gpu_or_skip, unit_vec};
use strata_gpu::{AttnBuffers, AttnDims, Graph, Ops, RopeStyle};

fn bits_eq(what: &str, ti: usize, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{what} token {ti}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            g.to_bits() == w.to_bits(),
            "{what} token {ti} index {i}: chunk {g:?} ({:08x}), one-token {w:?} ({:08x})",
            g.to_bits(),
            w.to_bits()
        );
    }
}

// covers S19-R108
#[test]
fn the_chunk_rope_matches_the_one_token_rope_per_token() {
    let Some(gpu) = gpu_or_skip("the_chunk_rope_matches_the_one_token_rope_per_token") else {
        return;
    };
    let ops = Ops::new(&gpu);
    let mut rng = Rng::new(8500);
    let (t, rows, hd, base) = (3usize, 4usize, 64usize, 10_000.0f32);
    for (style, run_pos) in [
        (RopeStyle::Neox, 7u32),
        (RopeStyle::Norm, 0),
        (RopeStyle::Neox, 0),
    ] {
        let src = unit_vec(&mut rng, t * rows * hd);
        let tables: Vec<f32> = (0..t)
            .flat_map(|ti| strata_gpu::rope_table(hd, run_pos + ti as u32, base))
            .collect();
        let srcb = ops.buf_f32(&src).expect("buffer");
        let dstb = ops.buf_zero((t * rows * hd * 4) as u64).expect("buffer");
        let csb = ops.buf_f32(&tables).expect("buffer");
        let run = ops.run_pos(run_pos);
        let mut g = Graph::new();
        g.push(ops.rope_style_t(
            &srcb,
            &dstb,
            &csb,
            [rows as u32, hd as u32, 0],
            style,
            &run,
            t as u32,
        ));
        g.execute(&gpu, None).expect("execute");
        let got = gpu.download_f32(&dstb, t * rows * hd).expect("download");
        for ti in 0..t {
            let want = ops
                .rope_style_host(
                    &src[ti * rows * hd..(ti + 1) * rows * hd],
                    rows,
                    hd,
                    run_pos + ti as u32,
                    base,
                    style,
                )
                .expect("one-token rope");
            bits_eq(
                &format!("rope {style:?} run_pos {run_pos}"),
                ti,
                &got[ti * rows * hd..(ti + 1) * rows * hd],
                &want,
            );
        }
    }
    println!("rope_t: bit-identical per token (both styles, run positions 7 and 0)");
}

// covers S19-R108
#[test]
fn the_chunk_kv_rope_matches_the_one_token_kv_write_per_token() {
    let Some(gpu) = gpu_or_skip("the_chunk_kv_rope_matches_the_one_token_kv_write_per_token")
    else {
        return;
    };
    let ops = Ops::new(&gpu);
    let mut rng = Rng::new(8550);
    let (t, rows, hd, mc, run_pos) = (3usize, 2usize, 64usize, 8usize, 3u32);
    let kvdim = rows * hd;
    for style in [RopeStyle::Neox, RopeStyle::Norm] {
        let src = unit_vec(&mut rng, t * rows * hd);
        let tables: Vec<f32> = (0..t)
            .flat_map(|ti| strata_gpu::rope_table(hd, run_pos + ti as u32, 10_000.0))
            .collect();
        let srcb = ops.buf_f32(&src).expect("buffer");
        let kcb = ops.buf_zero((mc * kvdim * 4) as u64).expect("buffer");
        let csb = ops.buf_f32(&tables).expect("buffer");
        let run = ops.run_pos(run_pos);
        let mut g = Graph::new();
        g.push(ops.rope_style_t(
            &srcb,
            &kcb,
            &csb,
            [rows as u32, hd as u32, kvdim as u32],
            style,
            &run,
            t as u32,
        ));
        g.execute(&gpu, None).expect("execute");
        let got = gpu.download_f32(&kcb, mc * kvdim).expect("download");
        for ti in 0..t {
            let want = ops
                .rope_style_host(
                    &src[ti * rows * hd..(ti + 1) * rows * hd],
                    rows,
                    hd,
                    run_pos + ti as u32,
                    10_000.0,
                    style,
                )
                .expect("one-token rope");
            bits_eq(
                &format!("kv rope {style:?}"),
                ti,
                &got[(run_pos as usize + ti) * kvdim..(run_pos as usize + ti + 1) * kvdim],
                &want,
            );
        }
    }
    println!("rope_t (KV mode): bit-identical per token into its own cell");
}

// covers S19-R108
#[test]
fn the_chunk_gather_matches_the_one_token_gather_per_token() {
    let Some(gpu) = gpu_or_skip("the_chunk_gather_matches_the_one_token_gather_per_token") else {
        return;
    };
    let ops = Ops::new(&gpu);
    let mut rng = Rng::new(8700);
    for kind in [
        strata_gpu::EmbedKind::F32,
        strata_gpu::EmbedKind::Q8_0,
        strata_gpu::EmbedKind::Q4K,
        strata_gpu::EmbedKind::Q2K,
        strata_gpu::EmbedKind::Q3K,
        strata_gpu::EmbedKind::Q2_0,
        strata_gpu::EmbedKind::Iq2S,
    ] {
        let (vocab, e, t) = (5usize, 256usize, 3usize);
        let row = kind.row_bytes(e);
        let table: Vec<u8> = (0..vocab * row)
            .map(|i| {
                // finite f16 scales at the kind's scale offsets: reuse the kernel-row generator trick
                let _ = i;
                rng.byte()
            })
            .collect();
        // the random payload bytes are fine for the gather test (it must match the one-token kernel byte for byte,
        // whatever the values are)
        let tableb = gpu.upload(&table);
        let ids: Vec<u32> = (0..t).map(|_| (rng.byte() as u32) % vocab as u32).collect();
        let id_bytes: Vec<u8> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
        let toks = gpu.upload(&id_bytes);
        let out_t = ops.buf_zero((t * e * 4) as u64).expect("buffer");
        let mut g = Graph::new();
        g.push(ops.gather_t(&tableb, kind, &toks, &out_t, e as u32, t as u32));
        g.execute(&gpu, None).expect("execute");
        let got = gpu.download_f32(&out_t, t * e).expect("download");
        for ti in 0..t {
            // the one-token gather: a one-word token buffer and an `e`-value output
            let one = gpu.upload(&ids[ti].to_le_bytes());
            let out = ops.buf_zero((e * 4) as u64).expect("buffer");
            let mut g1 = Graph::new();
            g1.push(ops.gather(&tableb, kind, &one, &out, e as u32));
            g1.execute(&gpu, None).expect("execute");
            let want = gpu.download_f32(&out, e).expect("download");
            bits_eq(
                &format!("gather {kind:?}"),
                ti,
                &got[ti * e..(ti + 1) * e],
                &want,
            );
        }
    }
    println!("gather_t: bit-identical per token over seven kinds");
}

// covers S19-R108
#[test]
fn the_chunk_route_and_combine_match_the_one_token_kernels_per_token() {
    let Some(gpu) =
        gpu_or_skip("the_chunk_route_and_combine_match_the_one_token_kernels_per_token")
    else {
        return;
    };
    let ops = Ops::new(&gpu);
    let mut rng = Rng::new(8800);
    let (t, ne, k, n) = (3usize, 8usize, 2usize, 256usize);
    // routing
    let logits = unit_vec(&mut rng, t * ne);
    let lgb = ops.buf_f32(&logits).expect("buffer");
    let probs = ops.buf_zero((t * ne * 4) as u64).expect("buffer");
    let ids = ops.buf_zero((t * k * 4) as u64).expect("buffer");
    let wts = ops.buf_zero((t * k * 4) as u64).expect("buffer");
    let mut g = Graph::new();
    for norm in [false, true] {
        g.push(ops.route_t(
            &lgb, &probs, &ids, &wts, ne as u32, k as u32, norm, t as u32,
        ));
        g.execute(&gpu, None).expect("execute");
        let p_host = gpu.download_f32(&probs, t * ne).expect("probs");
        let w_host = gpu.download_f32(&wts, t * k).expect("wts");
        let i_host: Vec<u32> = gpu
            .download(&ids, (t * k * 4) as u64)
            .expect("ids")
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        for ti in 0..t {
            let (wp, wi, ww) = ops
                .route_host(&logits[ti * ne..(ti + 1) * ne], k, norm)
                .expect("one-token route");
            for (i, (a, b)) in p_host[ti * ne..(ti + 1) * ne].iter().zip(&wp).enumerate() {
                assert!(
                    a.to_bits() == b.to_bits(),
                    "norm {norm} token {ti} prob {i}"
                );
            }
            assert_eq!(
                &i_host[ti * k..(ti + 1) * k],
                &wi[..],
                "norm {norm} token {ti} ids"
            );
            for (i, (a, b)) in w_host[ti * k..(ti + 1) * k].iter().zip(&ww).enumerate() {
                assert!(a.to_bits() == b.to_bits(), "norm {norm} token {ti} wts {i}");
            }
        }
    }
    // combine
    let x1 = unit_vec(&mut rng, t * n);
    let down = unit_vec(&mut rng, t * k * n);
    let wts = unit_vec(&mut rng, t * k);
    let sh = unit_vec(&mut rng, t * n);
    let sg = unit_vec(&mut rng, t);
    for shared in [false, true] {
        let x1b = ops.buf_f32(&x1).expect("buffer");
        let db = ops.buf_f32(&down).expect("buffer");
        let wb = ops.buf_f32(&wts).expect("buffer");
        let shb = ops.buf_f32(&sh).expect("buffer");
        let sgb = ops.buf_f32(&sg).expect("buffer");
        let out = ops.buf_zero((t * n * 4) as u64).expect("buffer");
        let mut g = Graph::new();
        g.push(ops.combine_t(
            &x1b, &db, &wb, &shb, &sgb, &out, n as u32, k as u32, shared, true, t as u32,
        ));
        g.execute(&gpu, None).expect("execute");
        let got = gpu.download_f32(&out, t * n).expect("download");
        for ti in 0..t {
            let want = ops
                .combine_host(
                    &x1[ti * n..(ti + 1) * n],
                    &down[ti * k * n..(ti + 1) * k * n],
                    &wts[ti * k..(ti + 1) * k],
                    shared.then(|| (&sh[ti * n..(ti + 1) * n], sg[ti])),
                )
                .expect("one-token combine");
            bits_eq(
                &format!("combine shared {shared}"),
                ti,
                &got[ti * n..(ti + 1) * n],
                &want,
            );
        }
    }
    println!("route_t and combine_t: bit-identical per token");
}

// covers S19-R108
#[test]
fn the_chunk_attention_and_v_append_match_the_one_token_kernels() {
    let Some(gpu) = gpu_or_skip("the_chunk_attention_and_v_append_match_the_one_token_kernels")
    else {
        return;
    };
    let ops = Ops::new(&gpu);
    let mut rng = Rng::new(8600);
    // two heads (4 groups of 2), head width 64, a cache of 8 cells, positions 2..5
    let dims = AttnDims {
        n_head: 4,
        n_kv: 2,
        hd: 64,
        max_ctx: 8,
    };
    let (t, run_pos) = (3usize, 2u32);
    let (nh, nkv, hd, mc) = (4usize, 2usize, 64usize, 8usize);
    let (qdim, kvdim) = (nh * hd, nkv * hd);
    // the shared cache: keys and values of 8 cells, random
    let kc = unit_vec(&mut rng, mc * kvdim);
    let vc = unit_vec(&mut rng, mc * kvdim);
    let q = unit_vec(&mut rng, t * qdim);
    let vb = unit_vec(&mut rng, t * kvdim);
    let qb = ops.buf_f32(&q).expect("buffer");
    let vraw = ops.buf_f32(&vb).expect("buffer");
    let kcb = ops.buf_f32(&kc).expect("buffer");
    let vcb = ops.buf_f32(&vc).expect("buffer");
    let sc = ops.buf_zero((t * nh * mc * 4) as u64).expect("buffer");
    let att = ops.buf_zero((t * qdim * 4) as u64).expect("buffer");
    let vout = ops.buf_zero((mc * kvdim * 4) as u64).expect("buffer");
    let run = ops.run_pos(run_pos);
    let mut g = Graph::new();
    g.push(ops.copy_pos_t(&vraw, &vout, kvdim as u32, &run, t as u32));
    g.push(ops.attention_t(
        &AttnBuffers {
            q: &qb,
            kc: &kcb,
            vc: &vcb,
            sc: &sc,
            out: &att,
        },
        dims,
        &run,
        t as u32,
    ));
    g.execute(&gpu, None).expect("execute");
    let att_host = gpu.download_f32(&att, t * qdim).expect("att");
    let vout_host = gpu.download_f32(&vout, mc * kvdim).expect("v");
    for ti in 0..t {
        // the V append: token ti's values are the cache cell run_pos + ti
        bits_eq(
            "copy_pos_t",
            ti,
            &vout_host[(run_pos as usize + ti) * kvdim..(run_pos as usize + ti + 1) * kvdim],
            &vb[ti * kvdim..(ti + 1) * kvdim],
        );
        // the attention: the token attends the shared cache's first `run_pos + ti + 1` cells, as the one-token kernel
        let want = ops
            .attention_host(
                &q[ti * qdim..(ti + 1) * qdim],
                &kc,
                &vc,
                dims,
                run_pos as usize + ti + 1,
            )
            .expect("attention");
        bits_eq(
            "attention_t",
            ti,
            &att_host[ti * qdim..(ti + 1) * qdim],
            &want,
        );
    }
    println!("attention_t and copy_pos_t: bit-identical per token");
}
