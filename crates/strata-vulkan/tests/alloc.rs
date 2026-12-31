//! Device buffers move `device_bytes` and transfer; host buffers do not. Failure cleanup is not dynamically tested (no deliberate OOM or invalid requests); memory selection without a card is `tests::memory_types_follow_the_policy_without_a_card`.
#![allow(missing_docs)]

use strata_vulkan::{Vulkan, device_bytes};
// covers S19-R040
#[test]
fn allocations_count_only_device_buffers_and_transfer() {
    let Ok(vk) = Vulkan::new() else {
        eprintln!("SKIP: no Vulkan device with cooperative matrices");
        return;
    };
    let live0 = device_bytes().0;
    let b = vk.buffer(1 << 20).expect("device buffer");
    let (live1, peak1) = device_bytes();
    assert!(live1 > live0 && peak1 >= live1);
    let h = vk.host_buffer_mapped(4096).expect("host buffer");
    assert_eq!(device_bytes(), (live1, peak1), "host buffers not counted");
    let data: Vec<u8> = (0..8192u32).map(|i| (i * 37 + 11) as u8).collect();
    vk.upload(&b, &data).expect("upload");
    assert_eq!(vk.download(&b, data.len() as u64).expect("download"), data);
    drop(b);
    assert_eq!(device_bytes().0, live0, "drop releases live bytes");
    vk.free_host_buffer(h);
}
