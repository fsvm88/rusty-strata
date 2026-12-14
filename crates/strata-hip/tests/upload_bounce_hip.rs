//! S19-R173: a large upload from pageable memory (a GGUF mapping) goes through pinned bounce buffers, so the runtime does
//! not pin the source in place. A pinned-in-place mapping stays in the process's page tables: the runtime repopulates the
//! pages after `MADV_DONTNEED` (seen on the real Qwen4 pack: ~10 GiB of the file stayed resident after the release of
//! S19-R172). The uploads must also land the same bytes at every offset and size, chunk boundaries included.
#![allow(missing_docs, clippy::expect_used, clippy::unwrap_used)]

mod common;
use std::io::{Read, Seek, SeekFrom};
use strata_gguf::writer::{TensorSpec, write_gguf};
use strata_gguf::{GgmlType, GgufSet};
use strata_hip::Hip;

const PAGE: usize = 4096;

fn bytes(n: usize, seed: u64) -> Vec<u8> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (s >> 56) as u8
        })
        .collect()
}

/// Present pages wholly inside `data` (`/proc/self/pagemap` bit 63).
fn present(data: &[u8]) -> usize {
    let start = (data.as_ptr() as usize).div_ceil(PAGE) * PAGE;
    let end = (data.as_ptr() as usize + data.len()) / PAGE * PAGE;
    let mut f = std::fs::File::open("/proc/self/pagemap").unwrap();
    let mut n = 0;
    let mut e = [0u8; 8];
    for p in (start..end).step_by(PAGE) {
        f.seek(SeekFrom::Start((p / PAGE * 8) as u64)).unwrap();
        f.read_exact(&mut e).unwrap();
        n += usize::from(u64::from_le_bytes(e) >> 63 == 1);
    }
    n
}

// covers S19-R173
#[test]
fn a_large_upload_from_a_mapping_leaves_the_mapping_releasable() {
    if common::skip() {
        return;
    }
    let hip = Hip::open().expect("hip");
    // one Q5_K expert of Qwen4-35B-A3B (720,896 bytes: the runtime pins a source this small in place too), and 64 MiB
    for n in [720_896, 64 << 20] {
        releasable_after_upload(&hip, n);
    }
}

fn releasable_after_upload(hip: &Hip, n: usize) {
    let data = bytes(n, 7);
    let file = write_gguf(
        &[],
        &[TensorSpec {
            name: "big".into(),
            dims: vec![(n / 4) as u64],
            ty: GgmlType::F32,
            data: data.clone(),
        }],
        32,
    );
    common::with_set("bounce", &file, |set: &GgufSet| {
        let mapped = set.tensor_data("big").unwrap();
        let buf = hip.buffer(mapped).expect("upload");
        hip.sync().expect("sync");
        assert!(present(mapped) > 0, "the upload read the mapping");
        set.drop_tensor_range("big", 0, n as u64).unwrap();
        // a pinned-in-place source is repopulated by the runtime shortly after the advice
        std::thread::sleep(std::time::Duration::from_millis(500));
        assert_eq!(
            present(mapped),
            0,
            "the mapping of {n} bytes left the resident set and stayed out"
        );
        assert!(
            hip.download(&buf, n).unwrap() == data,
            "the device holds the file's bytes"
        );
    });
}

// covers S19-R173
#[test]
fn bounced_uploads_land_the_same_bytes_at_every_size_and_offset() {
    if common::skip() {
        return;
    }
    let hip = Hip::open().expect("hip");
    let chunk = 8 << 20;
    // under the bounce threshold, exactly one and two chunks, a ragged tail, and many chunks
    for (i, &len) in [
        4096,
        (64 << 10) - 1,
        64 << 10,
        1 << 20,
        chunk,
        chunk + 1,
        2 * chunk,
        3 * chunk + 12_345,
    ]
    .iter()
    .enumerate()
    {
        let data = bytes(len, 100 + i as u64);
        let buf = hip.buffer(&data).expect("buffer");
        assert!(
            hip.download(&buf, len).unwrap() == data,
            "buffer of {len} bytes"
        );
        // at an offset into a larger buffer, the bytes around it untouched
        let pad = 4099;
        let dst = hip.buffer(&vec![0xa5u8; len + 2 * pad]).expect("dst");
        hip.upload_at(&dst, pad, &data).expect("upload_at");
        let back = hip.download(&dst, len + 2 * pad).unwrap();
        assert!(
            back[..pad].iter().all(|&b| b == 0xa5),
            "bytes before, {len}"
        );
        assert!(
            back[pad..pad + len] == data[..],
            "bytes at the offset, {len}"
        );
        assert!(
            back[pad + len..].iter().all(|&b| b == 0xa5),
            "bytes after, {len}"
        );
    }
    // back-to-back uploads reuse the bounce buffers while the previous copies may still run
    let a = bytes(3 * chunk, 1);
    let b = bytes(3 * chunk, 2);
    let ba = hip.buffer(&a).expect("a");
    let bb = hip.buffer(&b).expect("b");
    assert!(hip.download(&ba, a.len()).unwrap() == a, "first of two");
    assert!(hip.download(&bb, b.len()).unwrap() == b, "second of two");
}
