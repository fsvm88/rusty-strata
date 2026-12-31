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

/// Ranges of a buffer of 1024 bytes: `(offset, size, whether it is inside)`. No device asks for offsets in steps above 256.
const RANGES: [(u64, Option<u64>, bool); 11] = [
    (0, None, true),
    (0, Some(1024), true),
    (768, Some(256), true),
    (768, None, true),
    (0, Some(1025), false),
    (768, Some(257), false),
    (1024, None, false),
    (1024, Some(4), false),
    (1 << 40, Some(4), false),
    // the end wraps to 0 and to 256
    (u64::MAX - 255, Some(256), false),
    (u64::MAX - 255, Some(512), false),
];

fn bind(buffer: &strata_vulkan::Buffer, offset: u64, size: Option<u64>) -> Bind<'_> {
    Bind {
        buffer,
        offset,
        size,
    }
}

/// Finish and then try to submit, turning both results into comparable text. A successful start is always waited for.
fn finish_and_start(
    vk: &Vulkan,
    rec: &strata_vulkan::Recorder,
) -> (Result<(), String>, Result<(), String>) {
    let finish = vk.finish(rec).map_err(|e| e.to_string());
    let start = match vk.start(rec) {
        Ok(pending) => vk.wait(pending).map_err(|e| e.to_string()),
        Err(e) => Err(e.to_string()),
    };
    (finish, start)
}

// covers S11-R011, S19-R035: ADR 0041; nothing refused here is submitted
#[test]
fn a_dispatch_refuses_a_range_outside_its_buffer() {
    let Ok(vk) = Vulkan::new() else {
        eprintln!("SKIP: no Vulkan device");
        return;
    };
    let Some(spv) = shader("add") else {
        eprintln!("SKIP: no glslc at build time");
        return;
    };
    let pipe = vk.pipeline(spv, 3, 4, None).expect("pipeline");
    let (a, b) = (vk.buffer(1024).expect("a"), vk.buffer(1024).expect("b"));
    let mut wrong = Vec::new();
    let mut inside = 0;
    let mut rec = vk.record().expect("record");
    // an offset no storage buffer may have, whatever the device
    let odd = (1, Some(4), false);
    for (offset, size, ok) in RANGES.into_iter().chain([odd]) {
        for first in [true, false] {
            let (range, whole) = (bind(&a, offset, size), Bind::all(&b));
            let binds = if first {
                [range, whole, whole]
            } else {
                [whole, whole, range]
            };
            let r = vk.dispatch(&mut rec, &pipe, &binds, &1u32.to_le_bytes(), [1, 1, 1]);
            inside += u32::from(ok);
            if r.is_ok() != ok {
                wrong.push(format!("{size:?} bytes at {offset}: {r:?}"));
            }
        }
    }
    let recorded = rec.dispatches();
    vk.free_recorder(rec);
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    assert_eq!(recorded, inside, "a refused dispatch is not recorded");
}

// covers S11-R011: ADR 0041; the recorder keeps the refusal until `finish` returns it, so it cannot be submitted
#[test]
fn a_copy_outside_its_buffers_fails_the_recording() {
    let Ok(vk) = Vulkan::new() else {
        eprintln!("SKIP: no Vulkan device");
        return;
    };
    let (a, b) = (vk.buffer(1024).expect("a"), vk.buffer(1024).expect("b"));
    let mut wrong = Vec::new();
    let mut check = |src: Bind<'_>, dst: Bind<'_>, bytes: u64, ok: bool| {
        let mut rec = vk.record().expect("record");
        vk.copy_range(&mut rec, src, dst, bytes);
        // a good copy after it does not hide it
        vk.copy_range(&mut rec, Bind::all(&a), Bind::all(&b), 4);
        let r = vk.finish(&rec);
        vk.free_recorder(rec);
        if r.is_ok() != ok {
            let (from, to) = ((src.offset, src.size), (dst.offset, dst.size));
            wrong.push(format!("{bytes} bytes from {from:?} to {to:?}: {r:?}"));
        }
    };
    for (offset, size, ok) in RANGES {
        // to the end of the buffer, or as many as fit the other one
        let bytes = size.unwrap_or(1024u64.saturating_sub(offset).max(4));
        let range = bind(&a, offset, size);
        check(range, Bind::all(&b), bytes, ok);
        check(Bind::all(&b), range, bytes, ok);
        // the copy's own length counts, not only what was bound
        let open = bind(&a, offset, None);
        check(open, Bind::all(&b), bytes, ok);
        check(Bind::all(&b), open, bytes, ok);
    }
    // more than one of the ranges holds
    let (eight, all) = (Bind::range(&a, 0, 8), Bind::all(&b));
    check(eight, all, 8, true);
    check(eight, all, 12, false);
    check(all, eight, 12, false);
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

// covers S11-R011: a descriptor range of zero bytes is refused before the dispatch is recorded
#[test]
fn a_zero_descriptor_range_is_refused_before_recording() {
    let Ok(vk) = Vulkan::new() else {
        eprintln!("SKIP: no Vulkan device");
        return;
    };
    let Some(spv) = shader("add") else {
        eprintln!("SKIP: no glslc at build time");
        return;
    };
    let pipe = vk.pipeline(spv, 3, 4, None).expect("pipeline");
    let (a, b) = (vk.buffer(1024).expect("a"), vk.buffer(1024).expect("b"));
    let mut rec = vk.record().expect("record");
    let r = vk.dispatch(
        &mut rec,
        &pipe,
        &[Bind::range(&a, 0, 0), Bind::all(&b), Bind::all(&b)],
        &1u32.to_le_bytes(),
        [1, 1, 1],
    );
    let recorded = rec.dispatches();
    vk.free_recorder(rec);
    vk.free_pipeline(pipe);
    vk.free_buffer(a);
    vk.free_buffer(b);
    assert!(r.is_err(), "a zero descriptor range was accepted: {r:?}");
    assert_eq!(recorded, 0, "a refused dispatch was recorded");
}

// covers S11-R011: zero-byte and non-four-byte-aligned copies are refused before submission
#[test]
fn zero_and_unaligned_copies_fail_finish_and_start() {
    let Ok(vk) = Vulkan::new() else {
        eprintln!("SKIP: no Vulkan device");
        return;
    };
    let (a, b) = (vk.buffer(1024).expect("a"), vk.buffer(1024).expect("b"));
    let run = |src: Bind<'_>, dst: Bind<'_>, bytes: u64| {
        let mut rec = vk.record().expect("record");
        vk.copy_range(&mut rec, src, dst, bytes);
        // A later valid copy must not hide the first refusal.
        vk.copy_range(&mut rec, Bind::all(&a), Bind::all(&b), 4);
        let result = finish_and_start(&vk, &rec);
        vk.free_recorder(rec);
        result
    };
    let cases = [
        ("zero bytes", Bind::all(&a), Bind::all(&b), 0),
        ("source offset", Bind::range(&a, 1, 4), Bind::all(&b), 4),
        (
            "destination offset",
            Bind::all(&a),
            Bind::range(&b, 1, 4),
            4,
        ),
        ("copy size", Bind::all(&a), Bind::all(&b), 1),
    ];
    let mut wrong = Vec::new();
    for (name, src, dst, bytes) in cases {
        match run(src, dst, bytes) {
            (Err(finish), Err(start)) if finish == start => {}
            (finish, start) => wrong.push(format!("{name}: finish={finish:?}, start={start:?}")),
        }
    }
    vk.free_buffer(a);
    vk.free_buffer(b);
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

// covers S11-R011: a second bad copy cannot replace the first refusal retained by the recorder
#[test]
fn the_first_copy_refusal_survives_finish_and_start() {
    let Ok(vk) = Vulkan::new() else {
        eprintln!("SKIP: no Vulkan device");
        return;
    };
    let (a, b) = (vk.buffer(1024).expect("a"), vk.buffer(1024).expect("b"));
    let run = |first: bool, second: bool| {
        let mut rec = vk.record().expect("record");
        if first {
            vk.copy_range(&mut rec, Bind::all(&a), Bind::all(&b), 0);
        }
        if second {
            vk.copy_range(&mut rec, Bind::range(&a, 1, 4), Bind::all(&b), 4);
        }
        let result = finish_and_start(&vk, &rec);
        vk.free_recorder(rec);
        result
    };
    let error = |result: (Result<(), String>, Result<(), String>)| {
        let (finish, start) = result;
        let finish = finish.expect_err("the invalid copy was accepted by finish");
        let start = start.expect_err("the invalid copy was accepted by start");
        assert_eq!(finish, start, "finish and start changed the refusal");
        finish
    };
    let first = error(run(true, false));
    let second = error(run(false, true));
    let both = error(run(true, true));
    vk.free_buffer(a);
    vk.free_buffer(b);
    assert_eq!(both, first, "the second refusal replaced the first");
    assert_ne!(first, second, "the two cases need distinct refusals");
}

// a pair submission runs its command buffers in order, with the second's barrier publishing the first's writes,
// and a refused second recorder prevents the first from being submitted
#[test]
fn a_pair_submission_orders_buffers_and_refuses_an_invalid_second() {
    let Ok(vk) = Vulkan::new() else {
        eprintln!("SKIP: no Vulkan device");
        return;
    };
    let Some(spv) = shader("add") else {
        eprintln!("SKIP: no glslc at build time");
        return;
    };
    let pipe = vk.pipeline(spv, 3, 4, None).expect("pipeline");
    let n = 64usize;
    let floats = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let a: Vec<f32> = (0..n).map(|i| i as f32).collect();
    let b: Vec<f32> = (0..n).map(|i| (i * 3) as f32).collect();
    let d: Vec<f32> = (0..n).map(|i| 0.5 * i as f32).collect();
    let ba = vk.buffer((n * 4) as u64).expect("a");
    let bb = vk.buffer((n * 4) as u64).expect("b");
    let bd = vk.buffer((n * 4) as u64).expect("d");
    let bc = vk.buffer((n * 4) as u64).expect("c");
    let bo = vk.buffer((n * 4) as u64).expect("o");
    vk.upload(&ba, &floats(&a)).expect("upload a");
    vk.upload(&bb, &floats(&b)).expect("upload b");
    vk.upload(&bd, &floats(&d)).expect("upload d");
    let push = (n as u32).to_le_bytes();
    let mut rec1 = vk.record().expect("rec1");
    vk.dispatch(
        &mut rec1,
        &pipe,
        &[Bind::all(&ba), Bind::all(&bb), Bind::all(&bc)],
        &push,
        [1, 1, 1],
    )
    .expect("dispatch 1");
    vk.finish(&rec1).expect("finish 1");
    let mut rec2 = vk.record().expect("rec2");
    vk.barrier(&mut rec2);
    vk.dispatch(
        &mut rec2,
        &pipe,
        &[Bind::all(&bc), Bind::all(&bd), Bind::all(&bo)],
        &push,
        [1, 1, 1],
    )
    .expect("dispatch 2");
    vk.finish(&rec2).expect("finish 2");
    let pending = vk.start_pair(&rec1, &rec2).expect("pair");
    vk.wait(pending).expect("wait");
    vk.free_recorder(rec1);
    vk.free_recorder(rec2);
    let out = vk.download(&bo, (n * 4) as u64).expect("download");
    let got: Vec<f32> = out
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    let want: Vec<f32> = (0..n).map(|i| a[i] + b[i] + d[i]).collect();
    assert_eq!(got, want, "second buffer saw the first buffer's output");

    let mut hin = vk.host_buffer_mapped(16).expect("host in");
    let mut hout = vk.host_buffer_mapped(16).expect("host out");
    hin.write(0, &[1u8; 16]).expect("write in");
    hout.write(0, &[0u8; 16]).expect("write out");
    let mut good = vk.record().expect("good");
    vk.copy_range(
        &mut good,
        Bind::all(hin.buffer()),
        Bind::all(hout.buffer()),
        16,
    );
    vk.finish(&good).expect("finish good");
    let mut bad = vk.record().expect("bad");
    vk.copy_range(&mut bad, Bind::range(&ba, 1, 4), Bind::all(&bb), 4);
    assert!(vk.finish(&bad).is_err(), "invalid copy finished");
    let r = vk.start_pair(&good, &bad);
    let refused = r.is_err();
    if let Ok(pending) = r {
        vk.wait(pending).expect("wait refused pair");
    }
    vk.free_recorder(good);
    vk.free_recorder(bad);
    assert!(refused, "an invalid second recorder was submitted");
    assert_eq!(
        hout.read(0, 16).expect("read out"),
        [0u8; 16],
        "the first buffer ran despite the invalid second recorder"
    );
    vk.free_host_buffer(hin);
    vk.free_host_buffer(hout);
    for b in [ba, bb, bd, bc, bo] {
        vk.free_buffer(b);
    }
    vk.free_pipeline(pipe);
}

// covers S27-R021, S19-R035: the offload writes its inputs and reads its outputs through these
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

// covers S19-R037
/// A buffer over the device's largest allocation is refused on the host, naming both sizes.
#[test]
fn a_buffer_over_the_largest_allocation_is_refused_by_name() {
    let Ok(vk) = strata_vulkan::Vulkan::new() else {
        return;
    };
    let size = 1u64 << 48;
    let err = vk
        .buffer(size)
        .err()
        .expect("no card holds 256 TiB")
        .to_string();
    assert!(
        err.contains(&size.to_string()) && err.contains("largest allocation"),
        "{err}"
    );
}
