//! Helpers shared by the llama.cpp oracle tests (`*_oracle.rs` and `*_synth_oracle.rs`): the layer dumps of `qwen35moe` and
//! `qwen4exp`, the pseudo-random token list of the DeepSeek V4 fixtures, and the fixture-against-engine comparison.

use std::path::Path;
use strata_gguf::GgufSet;

use super::N_VOCAB;
use super::moe_trio::{Fixture, argmax, with_file};

/// The prompt the layer dumps (`tools/oracle/dump_tensors`) were recorded on.
pub const DUMP_PROMPT: [u32; 5] = [760, 6511, 314, 9338, 369];

/// Reads one dump written by `tools/oracle/dump_tensors`: a `TFX1` header, four i32 dimensions, then little-endian f32 data.
/// `None` when the file is absent.
pub fn read_dump(dir: &Path, name: &str) -> Option<(Vec<usize>, Vec<f32>)> {
    let b = std::fs::read(dir.join(format!("{name}.f32"))).ok()?;
    assert_eq!(&b[..4], b"TFX1");
    let ne: Vec<usize> = (0..4)
        .map(|i| i32::from_le_bytes(b[4 + 4 * i..8 + 4 * i].try_into().unwrap()) as usize)
        .collect();
    let data = b[20..]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    Some((ne, data))
}

/// The relative L2 distance of `a` from the reference `b`.
pub fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let (mut num, mut den) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        num += f64::from(x - y).powi(2);
        den += f64::from(*y).powi(2);
    }
    (num / den.max(1e-30)).sqrt()
}

/// One committed oracle input of the DeepSeek V4 fixtures: its name in the fixture file, its generator seed and whether
/// YaRN scaling is on.
#[derive(Clone, Copy)]
pub struct Case {
    /// The case name (the fixture file is `..._{name}_f32.txt`).
    pub name: &'static str,
    /// The seed of the synthetic model.
    pub seed: u64,
    /// Whether the model is built with YaRN rope scaling.
    pub yarn: bool,
}

/// `n` pseudo-random token ids (a 64-bit LCG from seed 12345) below the vocabulary size: the DeepSeek V4 oracle input.
pub fn lcg_tokens(n: usize) -> Vec<u32> {
    let mut s = 12345u64;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) % N_VOCAB as u64) as u32
        })
        .collect()
}

/// Runs an engine on the GGUF `bytes` and compares its logits with the llama.cpp rows of `fx`.
///
/// `bytes` are written to a temp file named `{prefix}-{tag}-...` (see [`with_file`]) and opened; `engine` runs the model on
/// that set and calls `observe(pos, logits)` once per token, in order. The logits at the positions in `want_pos` are
/// compared with the fixture rows, in order: every logit within `tol` (absolute) and the same top-1. The worst absolute
/// difference is printed as `"{label} vs llama.cpp: ..."`, and the first mismatches panic.
#[allow(clippy::too_many_arguments)]
pub fn check_logits_at(
    label: &str,
    prefix: &str,
    tag: &str,
    bytes: &[u8],
    fx: &Fixture,
    want_pos: &[usize],
    tol: f32,
    engine: impl FnOnce(&GgufSet, &mut dyn FnMut(usize, &[f32])),
) {
    let (worst, failures) = with_file(prefix, tag, bytes, |set| {
        let mut worst = 0f32;
        let mut failures = Vec::new();
        let mut next = 0;
        engine(set, &mut |pos: usize, got: &[f32]| {
            if next < want_pos.len() && want_pos[next] == pos {
                let want = &fx.rows[next];
                assert_eq!(got.len(), want.len(), "position {pos}: vocabulary size");
                for (i, (g, w)) in got.iter().zip(want).enumerate() {
                    let err = (g - w).abs();
                    worst = worst.max(err);
                    if err > tol {
                        failures.push(format!(
                            "position {pos}, logit {i}: engine {g}, llama.cpp {w}"
                        ));
                    }
                }
                if argmax(got) != argmax(want) {
                    failures.push(format!(
                        "position {pos}: top-1 engine {} vs llama.cpp {}",
                        argmax(got),
                        argmax(want)
                    ));
                }
                next += 1;
            }
        });
        (worst, failures)
    });
    eprintln!(
        "{label} vs llama.cpp: worst absolute logit difference {worst:e} over {} positions",
        want_pos.len()
    );
    assert!(
        failures.is_empty(),
        "{} mismatches, first: {:?}",
        failures.len(),
        failures.first()
    );
}
