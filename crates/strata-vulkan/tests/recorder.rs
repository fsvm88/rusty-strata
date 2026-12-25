//! The recorder (ADR 0047 stage 3): one command buffer with a host-written input copied to the device, a barrier and a GEMM dispatch,
//! submitted twice with different inputs, the way the engine will run a token.
#![allow(missing_docs)]

use strata_gguf::f32_to_f16;
use strata_gguf::pq2x::{PQ2X_BYTES, pack_block, unpack_block};
use strata_vulkan::{Bind, Vulkan, shader};

#[test]
fn a_recorded_command_buffer_can_be_resubmitted_with_new_host_input() {
    let Ok(vk) = Vulkan::new() else {
        eprintln!("SKIP: no Vulkan device with cooperative matrices");
        return;
    };
    let Some(spv) = shader("gemm_pq2x_f16") else {
        eprintln!("SKIP: no glslc at build time");
        return;
    };
    let (m, n, k) = (64usize, 64usize, 128usize);
    // one weight row block per output row, scale 0.5, codes derived from the row
    let mut wdev = Vec::new();
    let mut wf = Vec::new();
    for r in 0..n {
        let mut src = vec![0u8; 34];
        src[..2].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
        for (i, b) in src[2..].iter_mut().enumerate() {
            *b = ((r * 31 + i * 7 + 5) & 0xFF) as u8;
        }
        let mut blk = [0u8; PQ2X_BYTES];
        pack_block(&mut blk, &[(&src, 0)]);
        wf.extend(unpack_block(&blk));
        wdev.extend(blk);
    }
    let bw = vk.buffer(wdev.len() as u64).expect("W");
    vk.upload(&bw, &wdev).expect("upload");
    let bx = vk.buffer((m * k * 2) as u64).expect("X");
    let by = vk.buffer((m * n * 4) as u64).expect("Y");
    let mut hin = vk.host_buffer_mapped((m * k * 2) as u64).expect("host in");
    let hout = vk.host_buffer_mapped((m * n * 4) as u64).expect("host out");
    let pipe = vk.pipeline(spv, 3, 12, Some(32)).expect("pipeline");
    let mut pc = Vec::new();
    for v in [m as u32, n as u32, k as u32] {
        pc.extend(v.to_le_bytes());
    }
    let mut rec = vk.record().expect("record");
    vk.copy_range(
        &mut rec,
        Bind::all(hin.buffer()),
        Bind::all(&bx),
        (m * k * 2) as u64,
    );
    vk.barrier(&mut rec);
    vk.dispatch(
        &mut rec,
        &pipe,
        &[Bind::all(&bw), Bind::all(&bx), Bind::all(&by)],
        &pc,
        [1, 1, 1],
    )
    .expect("dispatch");
    vk.barrier(&mut rec);
    vk.copy_range(
        &mut rec,
        Bind::all(&by),
        Bind::all(hout.buffer()),
        (m * n * 4) as u64,
    );
    vk.barrier(&mut rec);
    vk.finish(&rec).expect("finish");
    assert_eq!(rec.dispatches(), 1);
    for scale in [1.0f32, -0.5] {
        let xf: Vec<f32> = (0..m * k)
            .map(|i| scale * (((i * 13) % 17) as f32 - 8.0) / 8.0)
            .collect();
        let x16: Vec<u16> = xf.iter().map(|&v| f32_to_f16(v)).collect();
        hin.write(
            0,
            &x16.iter()
                .flat_map(|h| h.to_le_bytes())
                .collect::<Vec<u8>>(),
        )
        .expect("write");
        vk.submit(&rec).expect("submit");
        let out = hout.read(0, m * n * 4).expect("read");
        let got: Vec<f32> = out
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        let mut worst = 0f64;
        for t in 0..m {
            for r in 0..n {
                let want: f64 = (0..k)
                    .map(|i| {
                        f64::from(strata_gguf::f16_to_f32(x16[t * k + i]))
                            * f64::from(wf[r * k + i])
                    })
                    .sum();
                worst = worst.max((f64::from(got[t * n + r]) - want).abs());
            }
        }
        eprintln!("scale {scale}: worst abs error {worst:.2e}");
        assert!(worst < 1e-3, "scale {scale}: error {worst}");
    }
    vk.free_recorder(rec);
    vk.free_pipeline(pipe);
    vk.free_host_buffer(hin);
    vk.free_host_buffer(hout);
    vk.free_buffer(bw);
    vk.free_buffer(bx);
    vk.free_buffer(by);
}

// covers S27-R026
#[test]
fn a_hidden_card_fails_the_nemochonk_test_when_it_is_required() {
    strata_testkit::require::check_hidden_card("a_host_buffer_refuses", &["vulkan"]);
}

// covers S27-R021: the offload writes its inputs and reads its outputs through these
#[test]
fn a_host_buffer_refuses_ranges_outside_it() {
    let Ok(vk) = Vulkan::new() else {
        strata_testkit::require::missing("vulkan", "no Vulkan device");
        return;
    };
    let mut b = vk.host_buffer_mapped(64).expect("host buffer");
    b.write(56, &[7; 8]).expect("the last bytes");
    assert_eq!(b.read(56, 8).expect("the last bytes"), [7; 8]);
    b.write(64, &[]).expect("nothing at the end");
    for offset in [57, 64, usize::MAX - 7, usize::MAX] {
        assert!(b.write(offset, &[1; 8]).is_err(), "write at {offset}");
        assert!(b.read(offset, 8).is_err(), "read at {offset}");
    }
    assert!(b.read(8, usize::MAX - 7).is_err());
    vk.free_host_buffer(b);
}
