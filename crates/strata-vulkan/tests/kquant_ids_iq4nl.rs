//! The device-id k-quant matvec (`kquant_matvec_ids`, kind 4 = IQ4_NL) against `strata_gguf::vecdot` over routed slots.
//! IQ4_NL consumes a Q8_0 activation (32-value blocks), so with per-slot activations (`0x100`, the deepseek2 down matrix)
//! slot `g` starts `g * cols / 32` blocks into the activation buffer, not `g * cols / 256`. The non-per-slot case (every
//! slot reads activation 0) is checked alongside as a control.
#![allow(missing_docs, clippy::too_many_arguments, clippy::needless_range_loop)]

mod common;
use common::{Rng, device, floats, pc};
use strata_engine::quant::quantize_q8_0;
use strata_gguf::vecdot::{kvalues_iq4nl, vec_dot_q8_0};
use strata_gguf::{GgmlType, f16_to_f32, f32_to_f16};
use strata_vulkan::{Bind, shader};

/// IQ4_NL block: f16 d and 16 bytes of nibbles for 32 values.
const BLOCK: usize = 18;
const N_EXPERTS: usize = 8;

/// Random IQ4_NL expert matrix of `rows` x `blocks` blocks, with small finite f16 scales.
fn random_expert(rows: usize, blocks: usize, rng: &mut Rng) -> Vec<u8> {
    let mut raw = vec![0u8; rows * blocks * BLOCK];
    for blk in raw.as_chunks_mut::<BLOCK>().0 {
        for x in blk.iter_mut() {
            *x = (rng.next() & 0xFF) as u8;
        }
        blk[0..2].copy_from_slice(&f32_to_f16(0.004 + 0.012 * rng.unit().abs()).to_le_bytes());
    }
    raw
}

/// The 16-entry codebook, one u32 per entry (signed byte in the low 8 bits), as the kernel's `kvt` binding.
fn kvt_bytes() -> Vec<u8> {
    kvalues_iq4nl()
        .iter()
        .flat_map(|&v| u32::from(v as u8).to_le_bytes())
        .collect()
}

/// A Q8_0-quantised activation: the kernel's `qa` words (8 per block), the block scales `da` and the int8 values
/// for the CPU reference.
struct Act {
    qa: Vec<u8>,
    d: Vec<f32>,
    qs: Vec<i8>,
}

fn quantise(x: &[f32]) -> Act {
    let blocks = quantize_q8_0(x);
    let mut qa = Vec::with_capacity(blocks.len() * 32);
    let mut d = Vec::with_capacity(blocks.len());
    let mut qs = Vec::with_capacity(blocks.len() * 32);
    for b in &blocks {
        for w in 0..8 {
            let mut word = [0u8; 4];
            for j in 0..4 {
                word[j] = b.qs[w * 4 + j] as u8;
            }
            qa.extend_from_slice(&word);
        }
        d.push(f16_to_f32(b.d));
        qs.extend_from_slice(&b.qs);
    }
    Act { qa, d, qs }
}

#[test]
fn device_id_iq4_nl_reads_each_slots_own_activation() {
    let Some(vk) = device() else { return };
    let Some(po) = shader("kquant_matvec_ids") else {
        return;
    };
    let pipe = vk.pipeline(po, 6, 16, None).unwrap();

    let mut rng = Rng(0x001b_44e1_5107);
    // 16 blocks per row: with the bug, slot g reads activation block g * 2 (cols / 256) instead of g * 16 (cols / 32).
    let (rows, cols) = (40usize, 512usize);
    let blocks = cols / 32;
    let expert_bytes = rows * blocks * BLOCK;
    // four slots over distinct experts, so a wrong expert id would also show
    let ids: [u32; 4] = [3, 0, 6, 1];
    let k = ids.len();

    let experts: Vec<u8> = (0..N_EXPERTS)
        .flat_map(|_| random_expert(rows, blocks, &mut rng))
        .collect();
    // byte_word can read one word past the last block
    let mut wbuf = experts.clone();
    wbuf.resize(wbuf.len().next_multiple_of(4) + 8, 0);
    let bw = vk.buffer(wbuf.len() as u64).unwrap();
    vk.upload(&bw, &wbuf).unwrap();

    // expert table: three matrices per expert, all at that expert's weights (only the gate/down slot 0 is read)
    let mut addr = Vec::new();
    for e in 0..N_EXPERTS {
        let a = bw.device_address() + (e * expert_bytes) as u64;
        for _ in 0..3 {
            addr.extend_from_slice(&(a as u32).to_le_bytes());
            addr.extend_from_slice(&((a >> 32) as u32).to_le_bytes());
        }
    }
    let ba = vk.buffer(addr.len() as u64).unwrap();
    vk.upload(&ba, &addr).unwrap();

    let ids_bytes: Vec<u8> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
    let bi = vk.buffer(ids_bytes.len() as u64).unwrap();
    vk.upload(&bi, &ids_bytes).unwrap();

    let acts: Vec<Act> = (0..k)
        .map(|_| {
            let x: Vec<f32> = (0..cols).map(|_| rng.unit() * 2.0).collect();
            quantise(&x)
        })
        .collect();
    let qa: Vec<u8> = acts.iter().flat_map(|a| a.qa.clone()).collect();
    let da: Vec<u8> = acts
        .iter()
        .flat_map(|a| a.d.iter().flat_map(|v| v.to_le_bytes()))
        .collect();
    let bqa = vk.buffer(qa.len() as u64).unwrap();
    vk.upload(&bqa, &qa).unwrap();
    let bda = vk.buffer(da.len() as u64).unwrap();
    vk.upload(&bda, &da).unwrap();

    let kvt = kvt_bytes();
    let bkv = vk.buffer(kvt.len() as u64).unwrap();
    vk.upload(&bkv, &kvt).unwrap();

    let out_bytes = (k * rows * 4) as u64;
    let by = vk.buffer(out_bytes).unwrap();

    for per_slot in [false, true] {
        // kind 4 = IQ4_NL; 0x100 = slot g reads activation block g * (cols / 32)
        let kind = 4 | if per_slot { 0x100 } else { 0 };
        let push = pc(&[rows as u32, cols as u32, kind, 0]);
        let grid = [(rows as u32).div_ceil(8), k as u32, 1];

        let mut rec = vk.record().unwrap();
        vk.dispatch(
            &mut rec,
            &pipe,
            &[
                Bind::all(&bi),
                Bind::all(&ba),
                Bind::all(&bqa),
                Bind::all(&bda),
                Bind::all(&by),
                Bind::all(&bkv),
            ],
            &push,
            grid,
        )
        .unwrap();
        vk.finish(&rec).unwrap();
        vk.submit(&rec).unwrap();
        vk.free_recorder(rec);
        let got = floats(&vk.download(&by, out_bytes).unwrap());

        let mut want = vec![0f32; k * rows];
        for g in 0..k {
            // slot g's own activation, or activation 0 for every slot
            let act = &acts[if per_slot { g } else { 0 }];
            let e = ids[g] as usize;
            let expert = &experts[e * expert_bytes..(e + 1) * expert_bytes];
            for r in 0..rows {
                let row = &expert[r * blocks * BLOCK..(r + 1) * blocks * BLOCK];
                want[g * rows + r] = vec_dot_q8_0(GgmlType::Iq4Nl, row, &act.d, &act.qs)
                    .expect("IQ4_NL vec_dot_q8_0");
            }
        }
        let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        let tol = 1e-4 * scale + 1e-6;
        for i in 0..k * rows {
            assert!(
                (got[i] - want[i]).abs() <= tol,
                "per_slot {per_slot}: slot {} row {} got {} want {} (tol {tol})",
                i / rows,
                i % rows,
                got[i],
                want[i]
            );
        }
    }

    for b in [bw, ba, bi, bqa, bda, bkv, by] {
        vk.free_buffer(b);
    }
    vk.free_pipeline(pipe);
}
