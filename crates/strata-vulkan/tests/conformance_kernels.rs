//! Kernel behaviour required by S19 that no other test asserted: router, indexed `Q8_0` experts, the fused SwiGLU
//! quantiser and the device argmax.
#![allow(missing_docs, clippy::unwrap_used, clippy::expect_used)]

mod common;
use common::{Rng, buf, device, floats, pc};
use strata_vulkan::{Bind, Buffer, Pipeline, Vulkan, shader};

fn run(vk: &Vulkan, pipe: &Pipeline, bufs: &[&Buffer], push: &[u8], grid: [u32; 3]) {
    let mut rec = vk.record().unwrap();
    let binds: Vec<Bind<'_>> = bufs.iter().map(|b| Bind::all(b)).collect();
    vk.dispatch(&mut rec, pipe, &binds, push, grid).unwrap();
    vk.finish(&rec).unwrap();
    vk.submit(&rec).unwrap();
    vk.free_recorder(rec);
}

fn words(vk: &Vulkan, v: &[u32]) -> Buffer {
    let b = vk.buffer((v.len() * 4) as u64).unwrap();
    let bytes: Vec<u8> = v.iter().flat_map(|w| w.to_le_bytes()).collect();
    vk.upload(&b, &bytes).unwrap();
    b
}

fn read(vk: &Vulkan, b: &Buffer, n: usize) -> Vec<f32> {
    floats(&vk.download(b, (n * 4) as u64).unwrap())
}

/// Repacked `Q8_0` (the layout of `weights::prep_rows`): per row `nb` f32 scales, then `nb * 8` words of int8.
fn q8_matrix(rng: &mut Rng, rows: usize, nb: usize) -> Vec<u32> {
    let mut w = Vec::new();
    for _ in 0..rows {
        w.extend((0..nb).map(|_| (0.002 + 0.005 * (rng.unit() + 1.0)).to_bits()));
        w.extend((0..nb * 8).map(|_| rng.next() as u32));
    }
    w
}

/// The router kernel picks every row's dot product as the CPU's f32 kernel does, within f32 rounding of the sum of
/// magnitudes, and the gate row that shares its dispatch too.
#[test]
fn the_router_matvec_matches_the_cpu() {
    let Some(vk) = device() else { return };
    let pipe = vk
        .pipeline(shader("matvec_f32_router").unwrap(), 5, 16, None)
        .unwrap();
    let mut rng = Rng(13);
    for (n, k) in [(1usize, 64usize), (65, 256), (512, 2560)] {
        let (w, gate, x) = (rng.vec(n * k, 1.0), rng.vec(k, 1.0), rng.vec(k, 1.0));
        let (y, y2) = (vk.buffer((n * 4) as u64).unwrap(), vk.buffer(4).unwrap());
        run(
            &vk,
            &pipe,
            &[&buf(&vk, &w), &buf(&vk, &gate), &buf(&vk, &x), &y, &y2],
            &pc(&[n as u32, k as u32, 0, 0]),
            [n as u32, 1, 1],
        );
        let close = |got: f32, row: &[f32]| {
            let want = strata_gguf::vecdot::dot_f32_scalar(row, &x);
            let size: f32 = row.iter().zip(&x).map(|(a, b)| (a * b).abs()).sum();
            assert!(
                (got - want).abs() <= 1e-6 * size,
                "n {n} k {k}: {got} {want}"
            );
        };
        for (got, row) in read(&vk, &y, n).into_iter().zip(w.chunks(k)) {
            close(got, row);
        }
        close(read(&vk, &y2, 1)[0], &gate);
    }
}

// covers S19-R015
/// The device-id indexed expert matvec gives each selected expert's product bit for bit as the plain exact kernel
/// does on that expert's matrix, the ids coming from a buffer.
#[test]
fn the_indexed_expert_matvec_matches_the_plain_one_bit_for_bit() {
    let Some(vk) = device() else { return };
    if !vk.buffer_device_address() {
        eprintln!("SKIP: no buffer device address");
        return;
    }
    let ids_pipe = vk
        .pipeline(shader("matvec_q8_0_ids").unwrap(), 5, 16, None)
        .unwrap();
    let plain = vk
        .pipeline(shader("matvec_q8_0_exact").unwrap(), 4, 8, None)
        .unwrap();
    let mut rng = Rng(17);
    let (experts, rows, nb, base) = (6usize, 19usize, 5usize, 3usize);
    let matrices: Vec<Buffer> = (0..experts)
        .map(|_| words(&vk, &q8_matrix(&mut rng, rows, nb)))
        .collect();
    // the table has three matrices per expert after `base` entries of other layers
    let mut addr = vec![0u32; 2 * (base + 3 * experts)];
    for (e, m) in matrices.iter().enumerate() {
        let a = m.device_address();
        addr[2 * (base + 3 * e)] = a as u32;
        addr[2 * (base + 3 * e) + 1] = (a >> 32) as u32;
    }
    let addr = words(&vk, &addr);
    let selected = [4u32, 0, 5];
    let ids = words(&vk, &selected);
    let slots = selected.len();
    for per_slot in [false, true] {
        let blocks = if per_slot { slots * nb } else { nb };
        let q: Vec<u32> = (0..blocks * 8).map(|_| rng.next() as u32).collect();
        let d: Vec<f32> = (0..blocks).map(|_| 0.01 * (rng.unit() + 1.5)).collect();
        let (bq, bd) = (words(&vk, &q), buf(&vk, &d));
        let y = vk.buffer((slots * rows * 4) as u64).unwrap();
        run(
            &vk,
            &ids_pipe,
            &[&ids, &addr, &bq, &bd, &y],
            &pc(&[rows as u32, nb as u32, base as u32, u32::from(per_slot)]),
            [rows.div_ceil(8) as u32, slots as u32, 1],
        );
        let got = read(&vk, &y, slots * rows);
        for (slot, &e) in selected.iter().enumerate() {
            let first = if per_slot { slot * nb } else { 0 };
            let (sq, sd) = (
                words(&vk, &q[first * 8..(first + nb) * 8]),
                buf(&vk, &d[first..first + nb]),
            );
            let one = vk.buffer((rows * 4) as u64).unwrap();
            run(
                &vk,
                &plain,
                &[&matrices[e as usize], &sq, &sd, &one],
                &pc(&[rows as u32, nb as u32]),
                [rows.div_ceil(64) as u32, 1, 1],
            );
            let want = read(&vk, &one, rows);
            for r in 0..rows {
                assert_eq!(
                    got[slot * rows + r].to_bits(),
                    want[r].to_bits(),
                    "per_slot {per_slot} slot {slot} row {r}"
                );
            }
        }
    }
}

// covers S19-R016
/// The fused `silu(gate) * up` writer keeps the f32 activation and quantises it exactly as the activation quantiser
/// (S19-R003) does.
#[test]
fn the_fused_swiglu_quantiser_matches_the_two_steps() {
    let Some(vk) = device() else { return };
    let fused = vk
        .pipeline(shader("silu_mul_q8").unwrap(), 5, 4, Some(32))
        .unwrap();
    let quant = vk
        .pipeline_named(
            "q8k::quant_q8_0",
            strata_vulkan::rust_shader("q8k::quant_q8_0").unwrap(),
            3,
            16,
            None,
        )
        .unwrap();
    let mut rng = Rng(19);
    for n in [32usize, 256, 288, 2048] {
        let (a, b) = (rng.vec(n, 6.0), rng.vec(n, 6.0));
        let nb = n / 32;
        let size = |k: usize| vk.buffer((k * 4) as u64).unwrap();
        let (o, qa, da) = (size(n), size(nb * 8), size(nb));
        run(
            &vk,
            &fused,
            &[&buf(&vk, &a), &buf(&vk, &b), &o, &qa, &da],
            &pc(&[n as u32]),
            [nb.div_ceil(8) as u32, 1, 1],
        );
        let act = read(&vk, &o, n);
        for i in 0..n {
            let want = a[i] / (1.0 + (-a[i]).exp()) * b[i];
            assert!(
                (act[i] - want).abs() <= 1e-5 * want.abs().max(1.0),
                "n {n} act {i}: {} {want}",
                act[i]
            );
        }
        let (qa2, da2) = (size(nb * 8), size(nb));
        run(
            &vk,
            &quant,
            &[&o, &qa2, &da2],
            &pc(&[nb as u32, 0, 0, 0]),
            [nb as u32, 1, 1],
        );
        let bytes = |b: &Buffer, k: usize| vk.download(b, (k * 4) as u64).unwrap();
        assert_eq!(bytes(&qa, nb * 8), bytes(&qa2, nb * 8), "n {n} quants");
        assert_eq!(bytes(&da, nb), bytes(&da2, nb), "n {n} scales");
    }
}

// covers S19-R042
/// The device argmax takes the lowest index among equal maxima, wherever they sit in the vocabulary.
#[test]
fn the_device_argmax_takes_the_lowest_index_on_ties() {
    let Some(vk) = device() else { return };
    let pipe = vk
        .pipeline(shader("argmax_f32").unwrap(), 2, 4, None)
        .unwrap();
    let mut rng = Rng(23);
    for n in [2usize, 1024, 2049, 100_000] {
        for first in [0, n / 3, n - 2] {
            let mut x = rng.vec(n, 1.0);
            x[first] = 5.0;
            x[n - 1] = 5.0;
            x[first + 1] = 5.0;
            let out = vk.buffer(4).unwrap();
            run(
                &vk,
                &pipe,
                &[&buf(&vk, &x), &out],
                &pc(&[n as u32]),
                [1, 1, 1],
            );
            let got = vk.download(&out, 4).unwrap();
            let got = u32::from_le_bytes([got[0], got[1], got[2], got[3]]);
            assert_eq!(got as usize, first, "n {n}");
        }
    }
}
