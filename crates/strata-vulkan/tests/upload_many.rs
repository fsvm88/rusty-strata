//! `Vulkan::upload_many`: several slices into device buffers through one staging buffer and one submission.
#![allow(missing_docs, clippy::unwrap_used, clippy::expect_used)]

use strata_vulkan::Vulkan;

fn words(raw: &[u8]) -> Vec<u32> {
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect()
}

#[test]
fn upload_many_copies_every_slice() {
    let vk = Vulkan::new().expect("vk");
    let a = vk.buffer(1024).unwrap();
    let b = vk.buffer(512).unwrap();
    let d1: Vec<u32> = (0..100).collect();
    let d2: Vec<u32> = (1000..1128).collect();
    let b1: Vec<u8> = d1.iter().flat_map(|x| x.to_le_bytes()).collect();
    let b2: Vec<u8> = d2.iter().flat_map(|x| x.to_le_bytes()).collect();
    vk.upload_many(&[(&a, 0, &b1), (&b, 0, &b2)]).unwrap();
    let raw = vk.download(&a, b1.len() as u64).unwrap();
    assert_eq!(words(&raw), d1);
    let raw = vk.download(&b, b2.len() as u64).unwrap();
    assert_eq!(words(&raw), d2);
    // A later call reuses the staging buffer and an unaligned-in-data destination offset.
    let c = vk.buffer(2048).unwrap();
    vk.upload_many(&[(&c, 64, &b2)]).unwrap();
    let raw = vk.download(&c, 64 + b2.len() as u64).unwrap();
    assert_eq!(words(&raw[64..]), d2);
    // Padded slices: the source length need not be word multiples; the remainder is zero-filled.
    let d = vk.buffer(128).unwrap();
    vk.upload_many_padded(&[(&d, 0, &[1, 2, 3, 4, 5], 16)])
        .unwrap();
    let raw = vk.download(&d, 16).unwrap();
    assert_eq!(raw, [1, 2, 3, 4, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
}
