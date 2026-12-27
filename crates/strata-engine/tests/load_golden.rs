//! What every CPU loader makes of a damaged file, recorded (S17-R002, S17-R003): each metadata key left out or written with
//! the wrong type, each tensor left out, stored with other dims or in another type, one change at a time, on the synthetic
//! model of every architecture.
//!
//! The logits hashes and the per-architecture tests show that a valid file still loads the same; they do not show that a
//! fallback, an ignored key or the wording of an error moved. This does. The expected result of a change is one of four
//! (the key or the tensor is named in the error, a padded or retyped tensor loads the same); those are only counted. Every
//! other result is a line of `testdata/golden/load_errors.txt`, so the file also lists the keys a loader ignores and the
//! fallbacks it takes.
//!
//! After an intended change: `STRATA_BLESS=1 cargo test -p strata-engine --test load_golden`, and read the diff.
//! `STRATA_LOAD_GOLDEN_FULL=<path>` also writes every result with a hash of the logits after three tokens, to compare two
//! builds on one machine (the hash depends on the CPU's kernels, so it is not in the committed file).
#![allow(missing_docs)]
use strata_testkit as common;

use std::fmt::Write as _;

use common::{Deepseek2Opts, Deepseek4Opts, Deepseek41Opts, GptOssOpts, MoeOpts, MtpFixture};
use sha2::{Digest, Sha256};
use strata_engine::model::ModelError;
use strata_gguf::writer::{TensorSpec, write_gguf};
use strata_gguf::{GgmlType, GgufFile, GgufSet, Value};

/// What a load gave: the hyperparameters and the logits' hash, or the error's text.
type Outcome = Result<(String, String), String>;

fn hash(logits: &[f32]) -> String {
    let mut h = Sha256::new();
    for x in logits {
        h.update(x.to_bits().to_le_bytes());
    }
    hex::encode(&h.finalize()[..6])
}

macro_rules! loader {
    ($ty:ty) => {
        |set: &GgufSet| -> Result<(String, String), ModelError> {
            let m = <$ty>::load(set)?;
            let shown = format!("{:?}, {:?}", m.hp, m.rope_scaling());
            let mut st = m.new_state();
            let run = match m.forward_batch(&mut st, &[1, 2, 3]) {
                Ok(l) => hash(&l),
                Err(e) => e.to_string(),
            };
            Ok((shown, run))
        }
    };
}

type Loader = fn(&GgufSet) -> Result<(String, String), ModelError>;

fn load_mtp(set: &GgufSet) -> Result<(String, String), ModelError> {
    let main = GgufSet::from_bytes(common::tiny_qwen4_bytes(7)).unwrap();
    let main = strata_engine::model4::Qwen4Exp::load(&main)?;
    strata_engine::mtp::MtpWeights::bind(set, &main.hp)?;
    Ok(("draft".into(), String::new()))
}

fn fixtures() -> Vec<(&'static str, Vec<u8>, Loader)> {
    let moe = MoeOpts::default();
    vec![
        (
            "qwen35moe",
            common::tiny_model_bytes(5, false),
            loader!(strata_engine::model::Qwen35Moe),
        ),
        (
            "qwen35",
            common::tiny_qwen35_dense_bytes(5, false),
            loader!(strata_engine::model::Qwen35Moe),
        ),
        (
            "qwen3moe",
            common::tiny_qwen3moe_opts(5, &moe),
            loader!(strata_engine::qwen3moe::Qwen3Moe),
        ),
        (
            "qwen3",
            common::tiny_qwen3_dense_opts(5, &moe),
            loader!(strata_engine::qwen3moe::Qwen3Moe),
        ),
        (
            "qwen2moe",
            common::tiny_qwen2moe_opts(5, &moe),
            loader!(strata_engine::qwen2moe::Qwen2Moe),
        ),
        (
            "mixtral",
            common::tiny_mixtral_opts(5, &moe),
            loader!(strata_engine::mixtral::Mixtral),
        ),
        (
            "gpt-oss",
            common::tiny_gptoss_opts(5, &GptOssOpts::default()),
            loader!(strata_engine::gptoss::GptOss),
        ),
        (
            "deepseek2",
            common::tiny_deepseek2_opts(
                5,
                &Deepseek2Opts {
                    v3: true,
                    ..Default::default()
                },
            ),
            loader!(strata_engine::deepseek2::Deepseek2),
        ),
        (
            "deepseek2-legacy",
            common::tiny_deepseek2_opts(
                5,
                &Deepseek2Opts {
                    legacy_kv_b: true,
                    ..Default::default()
                },
            ),
            loader!(strata_engine::deepseek2::Deepseek2),
        ),
        (
            "deepseek32",
            common::tiny_deepseek2_opts(
                5,
                &Deepseek2Opts {
                    dsa: true,
                    ..Default::default()
                },
            ),
            loader!(strata_engine::deepseek2::Deepseek2),
        ),
        (
            "deepseek4",
            common::tiny_deepseek4_opts(5, &Deepseek4Opts::default()),
            loader!(strata_engine::deepseek4::Deepseek4),
        ),
        (
            "deepseek41",
            common::tiny_deepseek41_opts(5, &Deepseek41Opts::default()),
            loader!(strata_engine::deepseek41::Deepseek41),
        ),
        (
            "bailingmoe3",
            common::tiny_bailingmoe3_with(5, &[]),
            loader!(strata_engine::bailingmoe3::BailingMoe3),
        ),
        (
            "granitehybrid",
            common::tiny_granitehybrid_with(5, &[]),
            loader!(strata_engine::granitehybrid::GraniteHybrid),
        ),
        (
            "nemotron_h",
            common::tiny_nemotron_h_with(5, &[]),
            loader!(strata_engine::nemotron_h::NemotronH),
        ),
        (
            "lfm2moe",
            common::tiny_lfm2moe_with(5, &[]),
            loader!(strata_engine::lfm2::Lfm2Moe),
        ),
        (
            "gemma4",
            common::tiny_gemma4_with(5, &[]),
            loader!(strata_engine::gemma4::Gemma4),
        ),
        (
            "nemochonk",
            common::tiny_nemochonk_with(5, &[]),
            loader!(strata_engine::nemochonk::NemoChonk),
        ),
        (
            "qwen4exp",
            common::tiny_qwen4_bytes(7),
            loader!(strata_engine::model4::Qwen4Exp),
        ),
        (
            "qwen4exp-ple",
            common::tiny_qwen4_ple_bytes(7),
            loader!(strata_engine::model4::Qwen4Exp),
        ),
        (
            "qwen4exp-qsa",
            common::tiny_qwen4_qsa_bytes(7),
            loader!(strata_engine::model4::Qwen4Exp),
        ),
        (
            "qwen4exp-packed",
            common::tiny_qwen4_packed_bytes(7),
            loader!(strata_engine::model4::Qwen4Exp),
        ),
        (
            "qwen4exp-mtp",
            common::tiny_mtp_bytes(7, &MtpFixture::default()),
            load_mtp,
        ),
    ]
}

/// The fields of `now` that are not in `base` (both `Debug` texts of the same type).
fn changed(base: &str, now: &str) -> String {
    let old: Vec<&str> = base.split(", ").collect();
    let new: Vec<&str> = now.split(", ").collect();
    if old.len() != new.len() {
        return now.to_owned();
    }
    let diff: Vec<&str> = new
        .iter()
        .zip(&old)
        .filter(|(a, b)| a != b)
        .map(|(a, _)| *a)
        .collect();
    diff.join(", ")
}

/// The first layer that has each per-layer tensor: the other layers go through the same code.
fn first_of_each<'a>(names: impl Iterator<Item = &'a str>) -> Vec<bool> {
    let mut seen = std::collections::HashSet::new();
    names
        .map(|n| {
            let key: Vec<&str> = n.split('.').filter(|p| p.parse::<u32>().is_err()).collect();
            seen.insert(key.join("."))
        })
        .collect()
}

struct Recorder {
    load: Loader,
    base: (String, String),
    lines: String,
    full: String,
    counted: [usize; 4],
}

impl Recorder {
    /// Loads the changed file and records the result unless it is `expected` (then it is counted under `kind`).
    fn check(
        &mut self,
        what: &str,
        kind: usize,
        expected: &Result<(), String>,
        (kv, ts): (&[(String, Value)], &[TensorSpec]),
    ) {
        let got: Outcome = GgufSet::from_bytes(write_gguf(kv, ts, 32))
            .map_err(|e| format!("open: {e}"))
            .and_then(|set| (self.load)(&set).map_err(|e| e.to_string()));
        let same = match (&got, expected) {
            (Ok((hp, _)), Ok(())) => *hp == self.base.0,
            (Err(e), Err(want)) => e == want,
            _ => false,
        };
        let shown = match &got {
            Ok((hp, _)) if *hp == self.base.0 => "loads, no change".to_owned(),
            Ok((hp, _)) => format!("loads: {}", changed(&self.base.0, hp)),
            Err(e) => format!("error: {e}"),
        };
        let run = got.as_ref().map_or("", |(_, l)| l.as_str());
        writeln!(self.full, "{what}: {shown} [{run}]").unwrap();
        if same {
            self.counted[kind] += 1;
        } else {
            writeln!(self.lines, "  {what}: {shown}").unwrap();
        }
    }
}

fn record(tag: &str, bytes: Vec<u8>, load: Loader, full: &mut String) -> String {
    let file = GgufFile::from_bytes(bytes.clone()).unwrap();
    let kv = file.metadata().to_vec();
    let ts: Vec<TensorSpec> = file
        .tensors()
        .iter()
        .map(|t| TensorSpec {
            name: t.name.clone(),
            dims: t.dims.clone(),
            ty: t.ty,
            data: file.tensor_data(t).unwrap().to_vec(),
        })
        .collect();
    let base = load(&GgufSet::from_bytes(bytes).unwrap()).unwrap_or_else(|e| panic!("{tag}: {e}"));
    let mut r = Recorder {
        load,
        full: format!("== {tag} {} [{}]\n", base.0, base.1),
        base,
        lines: String::new(),
        counted: [0; 4],
    };

    for i in 0..kv.len() {
        let (key, value) = &kv[i];
        let named = Err(match key.as_str() {
            "general.architecture" => ModelError::Arch(String::new()),
            _ => ModelError::Key(key.clone()),
        }
        .to_string());
        let mut without = kv.clone();
        without.remove(i);
        r.check(&format!("{key} absent"), 0, &named, (&without, &ts));
        let mut retyped = kv.clone();
        retyped[i].1 = match value {
            Value::Str(_) => Value::U32(7),
            _ => Value::Str("x".into()),
        };
        r.check(
            &format!("{key} of another type"),
            0,
            &named,
            (&retyped, &ts),
        );
    }
    let picked = first_of_each(ts.iter().map(|t| t.name.as_str()));
    for i in (0..ts.len()).filter(|&i| picked[i]) {
        let t = &ts[i];
        let name = &t.name;
        let mut one = ts.clone();
        one.remove(i);
        let missing = Err(ModelError::Tensor(name.clone()).to_string());
        r.check(&format!("{name} absent"), 1, &missing, (&kv, &one));

        let mut with =
            |what: &str, kind: usize, changed: TensorSpec, expected: Result<(), String>| {
                let mut all = ts.clone();
                all[i] = changed;
                r.check(&format!("{name} {what}"), kind, &expected, (&kv, &all));
            };
        // one more row (or value) than the metadata says
        let mut longer = t.clone();
        let last = longer.dims.len() - 1;
        let row = t.data.len() / t.dims[last] as usize;
        if last > 0 || t.ty.block_elems() == 1 {
            longer.dims[last] += 1;
            longer.data.extend(vec![0; row]);
            let shape = ModelError::Shape {
                name: name.clone(),
                expected: t.dims.clone(),
                found: longer.dims.clone(),
            };
            with("one longer", 2, longer, Err(shape.to_string()));
        }
        let mut padded = t.clone();
        padded.dims.resize(4, 1);
        with("padded with ones", 3, padded, Ok(()));
        if t.dims.len() > 1 {
            let mut flat = t.clone();
            flat.dims = vec![t.dims[0], t.dims[1..].iter().product()];
            if flat.dims != t.dims {
                with("flat", 3, flat, Ok(()));
            }
            let mut swapped = t.clone();
            swapped.dims.reverse();
            if swapped.dims != t.dims && swapped.dims[0].is_multiple_of(t.ty.block_elems() as u64) {
                let shape = ModelError::Shape {
                    name: name.clone(),
                    expected: t.dims.clone(),
                    found: swapped.dims.clone(),
                };
                with("transposed", 2, swapped, Err(shape.to_string()));
            }
        }
        if t.ty == GgmlType::F32 {
            let mut half = t.clone();
            half.ty = GgmlType::Bf16;
            half.data = t
                .data
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|c| [c[2], c[3]])
                .collect();
            with("as BF16", 3, half, Ok(()));
        }
    }
    full.push_str(&r.full);
    let [keys, tensors, shapes, loads] = r.counted;
    format!(
        "{tag}: as expected {keys} keys, {tensors} absent tensors, {shapes} shapes, {loads} loads\n{}",
        r.lines
    )
}

// covers S17-R002, S17-R003
#[test]
fn every_loader_answers_a_damaged_file_as_recorded() {
    let mut full = String::new();
    let mut got = String::new();
    for (tag, bytes, load) in fixtures() {
        got.push_str(&record(tag, bytes, load, &mut full));
    }
    if let Some(path) = std::env::var_os("STRATA_LOAD_GOLDEN_FULL") {
        std::fs::write(path, full).unwrap();
    }
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../testdata/golden/load_errors.txt"
    );
    if std::env::var_os("STRATA_BLESS").is_some() {
        std::fs::write(path, &got).unwrap();
        return;
    }
    let want = std::fs::read_to_string(path).unwrap();
    let diff: Vec<String> = want
        .lines()
        .filter(|l| !got.lines().any(|g| g == *l))
        .map(|l| format!("- {l}"))
        .chain(
            got.lines()
                .filter(|l| !want.lines().any(|w| w == *l))
                .map(|l| format!("+ {l}")),
        )
        .collect();
    assert!(
        got == want,
        "{} lines differ:\n{}",
        diff.len(),
        diff.join("\n")
    );
}
