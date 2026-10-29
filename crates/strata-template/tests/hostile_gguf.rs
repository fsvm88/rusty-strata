//! Hostile chat-template metadata (spec S03-R011): every truncation and every seeded change of a small GGUF with a
//! `tokenizer.chat_template` gives a typed error or a template source, never a panic. Only compilation is exercised
//! here: rendering a hostile template is the sandbox's job (S03-R007), and it is not run on every mutation.
#![allow(missing_docs)]

#[path = "../../strata-gguf/tests/common/mod.rs"]
mod gguf_common;

use gguf_common::hostile::{Prng, mutate_once};
use gguf_common::{V, write};
use strata_gguf::GgufSet;
use strata_template::ChatTemplate;

const SEEDS: [u64; 3] = [0x7E3A_0001, 0x7E3A_0002, 0x7E3A_BEEF];
const ITERATIONS: usize = 1500;
const TEMPLATE: &str = "{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}\n{% endfor %}\
    {% if add_generation_prompt %}<|assistant|>{% endif %}";

fn base() -> Vec<u8> {
    let kv = [
        ("general.architecture", V::Str("hostile")),
        ("tokenizer.chat_template", V::Str(TEMPLATE)),
    ];
    write(3, &kv, &[], 32)
}

/// Compiles the template in the file. Returns the refusal, if any.
fn touch(bytes: &[u8]) -> Option<String> {
    let set = match GgufSet::from_bytes(bytes.to_vec()) {
        Ok(s) => s,
        Err(e) => return Some(e.to_string()),
    };
    match ChatTemplate::from_gguf(&set) {
        Ok(t) => {
            let _ = t.source().len();
            None
        }
        Err(e) => Some(e.to_string()),
    }
}

fn check(seed: u64, iter: usize, what: &str, bytes: &[u8]) -> Option<String> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| touch(bytes))) {
        Ok(refused) => refused,
        Err(payload) => {
            let msg = payload
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).to_owned()))
                .unwrap_or_default();
            panic!(
                "hostile chat template metadata panicked: seed {seed:#x}, iteration {iter}, mutation: {what}: {msg}"
            );
        }
    }
}

// covers S03-R011
#[test]
fn the_base_template_compiles() {
    assert_eq!(touch(&base()), None);
}

// covers S03-R011
#[test]
fn truncation_at_every_offset_is_refused_or_read_within_bounds() {
    let good = base();
    for n in 0..good.len() {
        check(
            0,
            n,
            &format!("truncate to {n} of {}", good.len()),
            &good[..n],
        );
    }
}

// covers S03-R011
#[test]
fn seeded_damage_to_the_template_metadata_never_panics() {
    let good = base();
    let whole = (0, good.len());
    for seed in SEEDS {
        let mut rng = Prng::new(seed);
        for iter in 0..ITERATIONS {
            let mut bytes = good.clone();
            let mut what = Vec::new();
            for _ in 0..1 + rng.below(4) {
                what.push(mutate_once(&mut rng, &mut bytes, whole));
            }
            check(seed, iter, &what.join("; "), &bytes);
        }
    }
}
