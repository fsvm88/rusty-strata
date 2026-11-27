//! A saved session is a checksummed file written by a possibly different (or damaged) build: every corrupted header,
//! length, tag and format must be a typed `SlotError`, never a panic or a partial state. The round trips are covered by
//! each architecture's own tests; this file mutates the wire format itself, repairing the SHA-256 after each edit so the
//! parser (not the checksum) is what refuses the file.
#![allow(missing_docs)]
use strata_testkit as common;

use sha2::{Digest, Sha256};
use strata_engine::lfm2::Lfm2Moe;
use strata_engine::qwen3moe::Qwen3Moe;
use strata_engine::slotfile::{Slot, SlotError};
use strata_gguf::GgufSet;

/// The length of the trailing SHA-256.
const SUM: usize = 32;
/// The leading magic (`b"STRATASLOT"`).
const MAGIC_LEN: usize = 10;

/// Re-computes the checksum so a mutation reaches the parser.
fn reseal(mut bytes: Vec<u8>) -> Vec<u8> {
    let n = bytes.len() - SUM;
    let sum = Sha256::digest(&bytes[..n]);
    bytes[n..].copy_from_slice(&sum);
    bytes
}

fn set_u32(bytes: &mut [u8], at: usize, v: u32) {
    bytes[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}

/// The offsets of the common header (magic, version, model id, kind, ids, logits) and of the state prefix.
struct Layout {
    kind: usize,
    n_ids: usize,
    n_logits: usize,
    pos: usize,
    layers: usize,
}

fn layout(bytes: &[u8], ids: &[u32], logits: &[f32]) -> Layout {
    let id_len = u32_at(bytes, MAGIC_LEN + 1) as usize;
    let kind = MAGIC_LEN + 1 + 4 + id_len;
    let n_ids = kind + 1;
    let n_logits = n_ids + 4 + 4 * ids.len();
    let pos = n_logits + 4 + 4 * logits.len();
    Layout {
        kind,
        n_ids,
        n_logits,
        pos,
        layers: pos + 4,
    }
}

fn with_file<R>(tag: &str, bytes: &[u8], f: impl FnOnce(&GgufSet) -> R) -> R {
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "strata-slot-corrupt-{tag}-{}-{n}.gguf",
        std::process::id()
    ));
    std::fs::write(&path, bytes).unwrap();
    let set = GgufSet::open(&path).unwrap();
    let r = f(&set);
    drop(set);
    std::fs::remove_file(&path).unwrap();
    r
}

// covers S10-R005/S19-R103 (the slot wire format's refusals)
#[test]
fn every_truncated_prefix_is_refused() {
    let bytes = common::tiny_lfm2moe_q8(5);
    with_file("lfm2", &bytes, |set| {
        let m = Lfm2Moe::load(set).unwrap();
        let ids = [1u32, 2, 3, 4];
        let mut st = m.new_state();
        let logits = m.forward_batch(&mut st, &ids).unwrap();
        let file = Slot::encode_lfm2("m", &ids, &st, &logits);
        let decoded = Slot::decode(&file, "m").unwrap();
        decoded.into_lfm2(&m).unwrap();
        // every strict prefix is a typed error, including the header-only ones (wrong magic/checksum/ends early)
        for n in 0..file.len() {
            assert!(
                Slot::decode(&file[..n], "m").is_err(),
                "a session truncated at {n} of {} bytes was accepted",
                file.len()
            );
        }
        // and the intact file still decodes
        Slot::decode(&file, "m").unwrap().into_lfm2(&m).unwrap();
    });
}

// covers S10-R005: a new file carries the chunked trailer (not the plain SHA-256 of the body), an old file's plain trailer still
// decodes, and a flipped byte in either is refused
#[test]
fn the_chunked_trailer_and_the_legacy_plain_trailer_both_verify() {
    let bytes = common::tiny_lfm2moe_q8(5);
    with_file("lfm2-trailer", &bytes, |set| {
        let m = Lfm2Moe::load(set).unwrap();
        let ids = [1u32, 2, 3, 4];
        let mut st = m.new_state();
        let logits = m.forward_batch(&mut st, &ids).unwrap();
        let file = Slot::encode_lfm2("m", &ids, &st, &logits);
        let n = file.len() - SUM;
        assert_ne!(
            Sha256::digest(&file[..n]).as_slice(),
            &file[n..],
            "a new file does not carry the plain digest"
        );
        Slot::decode(&file, "m").unwrap();
        Slot::decode(&reseal(file.clone()), "m").unwrap();
        for bad in [file.clone(), reseal(file.clone())] {
            let mut bad = bad;
            bad[MAGIC_LEN + 6] ^= 1;
            assert!(matches!(
                Slot::decode(&bad, "m"),
                Err(SlotError::Damaged(_))
            ));
        }
    });
}

// covers S10-R005/S19-R103
#[test]
fn a_damaged_header_length_tag_or_format_is_a_typed_error() {
    let bytes = common::tiny_lfm2moe_q8(5);
    with_file("lfm2-header", &bytes, |set| {
        let m = Lfm2Moe::load(set).unwrap();
        let ids = [1u32, 2, 3, 4];
        let mut st = m.new_state();
        let logits = m.forward_batch(&mut st, &ids).unwrap();
        let file = Slot::encode_lfm2("m", &ids, &st, &logits);
        let l = layout(&file, &ids, &logits);

        // wrong magic: the checksum is not even read
        let mut bad = file.clone();
        bad[0] ^= 0xff;
        assert!(matches!(
            Slot::decode(&bad, "m"),
            Err(SlotError::Damaged(_))
        ));

        // wrong version (after the magic), checksum repaired
        let mut bad = file.clone();
        bad[MAGIC_LEN] = 0xEE;
        assert!(matches!(
            Slot::decode(&reseal(bad), "m"),
            Err(SlotError::Damaged(m)) if m.contains("version")
        ));

        // another model id
        assert!(matches!(
            Slot::decode(&file, "other"),
            Err(SlotError::WrongModel { .. })
        ));

        // an id count that cannot fit the body
        let mut bad = file.clone();
        set_u32(&mut bad, l.n_ids, u32::MAX);
        assert!(matches!(
            Slot::decode(&reseal(bad), "m"),
            Err(SlotError::Damaged(_))
        ));

        // a logits length that cannot fit the body
        let mut bad = file.clone();
        set_u32(&mut bad, l.n_logits, u32::MAX);
        assert!(matches!(
            Slot::decode(&reseal(bad), "m"),
            Err(SlotError::Damaged(_))
        ));

        // a foreign kind decodes but cannot bind
        let mut bad = file.clone();
        bad[l.kind] = 0xFF;
        let slot = Slot::decode(&reseal(bad), "m").unwrap();
        assert!(matches!(slot.into_lfm2(&m), Err(SlotError::Mismatch(_))));

        // a position past the context
        let mut bad = file.clone();
        set_u32(&mut bad, l.pos, u32::MAX);
        assert!(matches!(
            Slot::decode(&reseal(bad), "m").unwrap().into_lfm2(&m),
            Err(SlotError::Mismatch(_))
        ));

        // a layer count of zero
        let mut bad = file.clone();
        set_u32(&mut bad, l.layers, 0);
        assert!(matches!(
            Slot::decode(&reseal(bad), "m").unwrap().into_lfm2(&m),
            Err(SlotError::Mismatch(_))
        ));

        // an unknown layer tag
        let mut bad = file.clone();
        bad[l.layers + 4] = 9;
        assert!(matches!(
            Slot::decode(&reseal(bad), "m").unwrap().into_lfm2(&m),
            Err(SlotError::Damaged(m)) if m.contains("layer tag")
        ));
    });
}

// covers S10-R005/S19-R103
#[test]
fn an_unknown_kv_format_in_an_attention_layer_is_a_typed_error() {
    // qwen3moe is attention-only, so the first layer is an attention layer with a format byte after its tag
    let bytes = common::tiny_qwen3moe_opts(6, &common::Qwen3Opts::default());
    with_file("qwen3", &bytes, |set| {
        let m = Qwen3Moe::load(set).unwrap();
        let ids = [1u32, 2, 3];
        let mut st = m.new_state();
        let logits = m.forward_batch(&mut st, &ids).unwrap();
        let file = Slot::encode_qwen3("m", &ids, &st, &logits);
        let l = layout(&file, &ids, &logits);
        let mut bad = file.clone();
        assert_eq!(
            bad[l.layers + 4],
            2,
            "the first layer is attention (tag 2: the KV in its own format)"
        );
        bad[l.layers + 5] = 9;
        assert!(matches!(
            Slot::decode(&reseal(bad), "m").unwrap().into_qwen3(&m),
            Err(SlotError::Damaged(m)) if m.contains("KV format")
        ));
    });
}
