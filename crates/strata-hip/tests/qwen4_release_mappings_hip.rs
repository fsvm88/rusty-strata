//! S19-R172: after a load, the file pages of the tensors the device engine copied off the GGUF mapping are unmapped from
//! the process (`HipQwen4::release_host_mappings`): the device layers' and the head's tensors leave the resident set, the
//! CPU layers' tensors and the token embedding (the host gathers its rows from the mapping) keep theirs, and the logits
//! are the same bits as a run without the release.
#![allow(missing_docs, clippy::expect_used, clippy::unwrap_used)]

use common::device::qwen4;

mod common;
use qwen4::{Cfg4, Kinds4};
use std::io::{Read, Seek, SeekFrom};
use strata_gguf::{GgmlType, GgufSet};
use strata_hip::Hip;
use strata_hip::model4::{HipQwen4, plan_layers};

fn hip_or_skip() -> bool {
    if std::env::var("STRATA_TEST_HIP").is_ok_and(|v| v == "0") || !Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return false;
    }
    true
}

const PAGE: usize = 4096;

/// The pages lying wholly inside `data` that are present in this process's page tables (`/proc/self/pagemap` bit 63),
/// and how many such pages there are. Pages shared with a neighbouring tensor are left out: an advice rounds out to whole
/// pages, so they follow whichever neighbour was advised last.
fn present_interior(data: &[u8]) -> (usize, usize) {
    let start = (data.as_ptr() as usize).div_ceil(PAGE) * PAGE;
    let end = (data.as_ptr() as usize + data.len()) / PAGE * PAGE;
    if end <= start {
        return (0, 0);
    }
    let mut f = std::fs::File::open("/proc/self/pagemap").unwrap();
    let pages = (end - start) / PAGE;
    let mut present = 0;
    let mut entry = [0u8; 8];
    for p in 0..pages {
        f.seek(SeekFrom::Start(((start / PAGE + p) * 8) as u64))
            .unwrap();
        f.read_exact(&mut entry).unwrap();
        if u64::from_le_bytes(entry) >> 63 == 1 {
            present += 1;
        }
    }
    (present, pages)
}

/// Present and total interior pages over the tensors whose names satisfy `pick`.
fn present_where(set: &GgufSet, pick: impl Fn(&str) -> bool) -> (usize, usize) {
    let names: Vec<String> = set.tensor_names().map(str::to_owned).collect();
    let mut sum = (0, 0);
    for name in names.iter().filter(|n| pick(n)) {
        let (p, t) = present_interior(set.tensor_data(name).unwrap());
        sum = (sum.0 + p, sum.1 + t);
    }
    sum
}

/// Logits of `tokens` with layer 0 on the CPU; `release` calls `release_host_mappings` after the first token and returns
/// the presence counts taken around it.
fn run(set: &GgufSet, tokens: &[u32], release: bool) -> (Vec<Vec<f32>>, Option<Counts>) {
    let hip = Hip::open().expect("hip");
    let mut mask = plan_layers(set, 16, u64::MAX / 2).expect("plan");
    mask[0] = false;
    let mut model = HipQwen4::load_split(hip, set, 16, &mask).expect("hip qwen4");
    let mut logits = vec![model.forward(tokens[0]).expect("forward")];
    let mut counts = None;
    if release {
        let device = |n: &str| !n.starts_with("blk.0.") && n.starts_with("blk.");
        let cpu = |n: &str| n.starts_with("blk.0.");
        let tok = |n: &str| n == "token_embd.weight";
        let before = (
            present_where(set, device),
            present_where(set, cpu),
            present_where(set, tok),
        );
        let released = model.release_host_mappings(set);
        let after = (
            present_where(set, device),
            present_where(set, cpu),
            present_where(set, tok),
        );
        counts = Some(Counts {
            released,
            before,
            after,
        });
    }
    for &t in &tokens[1..] {
        logits.push(model.forward(t).expect("forward"));
    }
    (logits, counts)
}

type Pages = (usize, usize);
struct Counts {
    released: u64,
    before: (Pages, Pages, Pages),
    after: (Pages, Pages, Pages),
}

// covers S19-R172
#[test]
fn releasing_the_host_mappings_unmaps_the_device_tensors_only_and_keeps_the_logits() {
    if !hip_or_skip() {
        return;
    }
    // 256 x 256 Q8_0 mixers (~69 KB) and the expert stacks span whole pages
    let cfg = Cfg4::base(81, Kinds4::a(), GgmlType::Bf16);
    let p = std::env::temp_dir().join(format!("strata-qwen4-release-{}.gguf", std::process::id()));
    std::fs::write(&p, qwen4::write(&cfg)).unwrap();
    let set = GgufSet::open(&p).unwrap();
    let tokens = [5u32, 17, 3, 90, 41, 8];

    let (want, _) = run(&set, &tokens, false);
    let (got, counts) = run(&set, &tokens, true);
    let c = counts.expect("counts");
    let ((dev_b, dev_n), (cpu_b, cpu_n), (tok_b, _)) = c.before;
    let ((dev_a, _), (cpu_a, _), (tok_a, _)) = c.after;
    assert!(dev_n > 0 && cpu_n > 0, "the tensors span whole pages");
    assert!(
        dev_b > 0,
        "the load read the device tensors through the mapping"
    );
    assert!(cpu_b > 0, "the CPU layer read its tensors");
    assert!(c.released > 0, "some bytes were released");
    assert_eq!(dev_a, 0, "every device-layer page left the resident set");
    assert_eq!(cpu_a, cpu_b, "the CPU layer keeps its pages");
    assert_eq!(tok_a, tok_b, "the token embedding keeps its pages");
    assert_eq!(want.len(), got.len());
    for (w, g) in want.iter().zip(&got) {
        assert!(
            w.iter().zip(g).all(|(a, b)| a.to_bits() == b.to_bits()),
            "the logits are the same bits"
        );
    }
    drop(set);
    let _ = std::fs::remove_file(&p);
}
