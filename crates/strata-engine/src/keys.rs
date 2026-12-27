//! A model file's metadata, read by the names under its architecture's prefix (`<arch>.<name>`).
//!
//! Every loader reads its hyperparameters through [`Keys`]: what a missing key, a key of the wrong type and a per-layer
//! array mean is decided here once, and a loader's own fallbacks can be tested on a file that holds only metadata.

use strata_gguf::{GgufSet, Value};

use crate::model::{ModelError, check_layer_count};
use crate::rope::{RopeScaling, read_rope_scaling};

/// The metadata of a file whose architecture a loader accepted.
#[derive(Clone, Copy)]
pub(crate) struct Keys<'a> {
    /// The file.
    pub set: &'a GgufSet,
    /// `general.architecture`, the prefix of the model's own keys.
    pub arch: &'a str,
}

impl<'a> Keys<'a> {
    /// The keys of `set`, whose architecture must be one of `archs`.
    pub fn of(set: &'a GgufSet, archs: &[&str]) -> Result<Self, ModelError> {
        let arch = set.get_str("general.architecture").unwrap_or_default();
        if archs.contains(&arch) {
            Ok(Self { set, arch })
        } else {
            Err(ModelError::Arch(arch.to_owned()))
        }
    }

    /// The full name of the key `s`.
    pub fn name(&self, s: &str) -> String {
        format!("{}.{s}", self.arch)
    }

    /// The error for the key `s`: missing, or of the wrong type.
    pub fn bad(&self, s: &str) -> ModelError {
        ModelError::Key(self.name(s))
    }

    /// The key's value as it is.
    pub fn get(&self, s: &str) -> Option<&'a Value> {
        self.set.get(&self.name(s))
    }

    /// `read` on the key's value: `None` when the key is absent, an error when it has another type.
    fn opt<T>(
        &self,
        s: &str,
        read: impl Fn(&'a Value) -> Option<T>,
    ) -> Result<Option<T>, ModelError> {
        self.get(s)
            .map(|v| read(v).ok_or_else(|| self.bad(s)))
            .transpose()
    }

    /// An integer, when the file has it.
    pub fn opt_u(&self, s: &str) -> Result<Option<usize>, ModelError> {
        self.opt(s, uint)
    }

    /// An integer the file must have.
    pub fn u(&self, s: &str) -> Result<usize, ModelError> {
        self.opt_u(s)?.ok_or_else(|| self.bad(s))
    }

    /// An integer, or `default` when the file does not have it.
    pub fn u_or(&self, s: &str, default: usize) -> Result<usize, ModelError> {
        Ok(self.opt_u(s)?.unwrap_or(default))
    }

    /// A float the file must have.
    pub fn f(&self, s: &str) -> Result<f32, ModelError> {
        self.opt(s, float)?.ok_or_else(|| self.bad(s))
    }

    /// A float, or `default` when the file does not have it.
    pub fn f_or(&self, s: &str, default: f32) -> Result<f32, ModelError> {
        Ok(self.opt(s, float)?.unwrap_or(default))
    }

    /// A boolean, when the file has it.
    pub fn opt_flag(&self, s: &str) -> Result<Option<bool>, ModelError> {
        self.opt(s, flag)
    }

    /// A boolean the file must have.
    pub fn flag(&self, s: &str) -> Result<bool, ModelError> {
        self.opt_flag(s)?.ok_or_else(|| self.bad(s))
    }

    /// An array of non-negative integers, when the file has it.
    pub fn opt_ints(&self, s: &str) -> Result<Option<Vec<u64>>, ModelError> {
        self.opt(s, |v| list(v, Value::as_u64))
    }

    /// An array of non-negative integers the file must have.
    pub fn ints(&self, s: &str) -> Result<Vec<u64>, ModelError> {
        self.opt_ints(s)?.ok_or_else(|| self.bad(s))
    }

    /// An array of integers, negative ones too, that the file must have.
    pub fn signed_ints(&self, s: &str) -> Result<Vec<i64>, ModelError> {
        self.opt(s, |v| list(v, Value::as_i64))?
            .ok_or_else(|| self.bad(s))
    }

    /// The integers of the first `n` layers from an array with one per layer; `None` when the key is absent or is no array.
    pub fn layer_ints(&self, s: &str, n: usize) -> Result<Option<Vec<usize>>, ModelError> {
        match self.get(s) {
            Some(v @ Value::Array(_)) => first(v, n, uint).ok_or_else(|| self.bad(s)).map(Some),
            _ => Ok(None),
        }
    }

    /// One integer per layer, from an array or from a single integer that holds for all.
    pub fn per_layer(&self, s: &str, n: usize) -> Result<Vec<usize>, ModelError> {
        match self.layer_ints(s, n)? {
            Some(v) => Ok(v),
            None => Ok(vec![self.u(s)?; n]),
        }
    }

    /// One boolean per layer, from an array.
    pub fn layer_flags(&self, s: &str, n: usize) -> Result<Vec<bool>, ModelError> {
        self.get(s)
            .and_then(|v| first(v, n, flag))
            .ok_or_else(|| self.bad(s))
    }

    /// One float per layer, from an array or from a single float that holds for all; `None` when the key is absent.
    pub fn layer_floats(&self, s: &str, n: usize) -> Result<Option<Vec<f32>>, ModelError> {
        match self.get(s) {
            Some(Value::Array(a)) if a.len() < n => Err(ModelError::Hparam(format!(
                "{} has {} entries for {n} layers",
                self.name(s),
                a.len()
            ))),
            Some(v @ Value::Array(_)) => first(v, n, float).ok_or_else(|| self.bad(s)).map(Some),
            _ => Ok(self.opt(s, float)?.map(|x| vec![x; n])),
        }
    }

    /// Refuses a file that has one value per layer where the engine takes one for all.
    pub fn refuse_arrays(&self, names: &[&str]) -> Result<(), ModelError> {
        let array = |s: &&&str| matches!(self.get(s), Some(Value::Array(_)));
        match names.iter().find(array) {
            None => Ok(()),
            Some(s) => Err(ModelError::Unsupported(format!(
                "{} is per-layer (an array); only one value is implemented",
                self.name(s)
            ))),
        }
    }

    /// The number of blocks.
    pub fn blocks(&self) -> Result<usize, ModelError> {
        let n = self.u("block_count")?;
        check_layer_count(n)?;
        Ok(n)
    }

    /// The layers of the trunk: the blocks without those for next-token prediction, when the file has their tensors (as
    /// llama.cpp counts them).
    pub fn trunk_layers(&self) -> Result<usize, ModelError> {
        let all = self.blocks()?;
        let trunk = all.saturating_sub(self.u_or("nextn_predict_layers", 0)?);
        let drafts = trunk > 0 && self.embedded_mtp(trunk);
        Ok(if drafts { trunk } else { all })
    }

    /// The width of a head: `attention.key_length`, else the model's width over the heads.
    pub fn head_dim(&self, n_embd: usize, n_head: usize) -> Result<usize, ModelError> {
        self.u_or(
            "attention.key_length",
            n_embd.checked_div(n_head).unwrap_or(0),
        )
    }

    /// The vocabulary's size: the rows of the embedding table (0 when it is a vector, which `validate` refuses).
    pub fn vocab(&self) -> Result<usize, ModelError> {
        let name = "token_embd.weight";
        let table = self
            .set
            .tensor_info(name)
            .ok_or_else(|| ModelError::Tensor(name.into()))?;
        Ok(table.dims.get(1).copied().unwrap_or(0) as usize)
    }

    /// The rope scaling the file carries (spec S20).
    pub fn rope_scaling(&self, base: f32) -> Result<RopeScaling, ModelError> {
        read_rope_scaling(self.set, &|s| self.name(s), base)
    }

    /// Does the file have the tensor `name`?
    pub fn has(&self, name: &str) -> bool {
        self.set.tensor_info(name).is_some()
    }

    /// Whether the file carries the input projection of an embedded next-token-prediction block at `n_layer`.
    pub fn embedded_mtp(&self, n_layer: usize) -> bool {
        self.has(&format!("blk.{n_layer}.nextn.eh_proj.weight"))
    }

    /// Refuses an embedded next-token-prediction block at `n_layer` with the loader's own `why` text.
    pub fn refuse_embedded_mtp(&self, n_layer: usize, why: &str) -> Result<(), ModelError> {
        if self.embedded_mtp(n_layer) {
            return Err(ModelError::Unsupported(why.into()));
        }
        Ok(())
    }

    /// Refuses a file with one of the per-layer tensors `parts`: they change the arithmetic, and `why` says what the engine
    /// lacks.
    pub fn refuse_tensors(
        &self,
        n_layer: usize,
        parts: &[&str],
        why: &str,
    ) -> Result<(), ModelError> {
        for il in 0..n_layer {
            for part in parts {
                let name = format!("blk.{il}.{part}");
                if self.has(&name) {
                    return Err(ModelError::Unsupported(format!("tensor {name}: {why}")));
                }
            }
        }
        Ok(())
    }
}

fn uint(v: &Value) -> Option<usize> {
    usize::try_from(v.as_u64()?).ok()
}

fn float(v: &Value) -> Option<f32> {
    match v {
        Value::F32(x) => Some(*x),
        Value::F64(x) => Some(*x as f32),
        _ => None,
    }
}

fn flag(v: &Value) -> Option<bool> {
    match v {
        Value::Bool(b) => Some(*b),
        _ => None,
    }
}

/// Every element of an array through `read`; `None` for another value or an element `read` refuses.
fn list<T>(v: &Value, read: impl Fn(&Value) -> Option<T>) -> Option<Vec<T>> {
    match v {
        Value::Array(a) => a.iter().map(read).collect(),
        _ => None,
    }
}

/// As [`list`], the first `n` elements; `None` when there are fewer.
fn first<T: Clone>(v: &Value, n: usize, read: impl Fn(&Value) -> Option<T>) -> Option<Vec<T>> {
    Some(list(v, read)?.get(..n)?.to_vec())
}

/// A file with metadata and an embedding table of 5 rows, for the unit tests of the loaders' metadata rules.
#[cfg(test)]
pub(crate) fn metadata_file(arch: &str, keys: &[(&str, Value)], tensors: &[&str]) -> GgufSet {
    use strata_gguf::GgmlType;
    use strata_gguf::writer::{TensorSpec, write_gguf};
    let mut kv = vec![(
        "general.architecture".to_owned(),
        Value::Str(arch.to_owned()),
    )];
    kv.extend(keys.iter().map(|(k, v)| (format!("{arch}.{k}"), v.clone())));
    let spec = |name: &str, dims: [u64; 2]| TensorSpec {
        name: name.to_owned(),
        dims: dims.to_vec(),
        ty: GgmlType::F32,
        data: vec![0; 4 * (dims[0] * dims[1]) as usize],
    };
    let mut ts = vec![spec("token_embd.weight", [2, 5])];
    ts.extend(tensors.iter().map(|n| spec(n, [1, 1])));
    GgufSet::from_bytes(write_gguf(&kv, &ts, 32)).unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text<T: std::fmt::Debug>(r: Result<T, ModelError>) -> String {
        r.unwrap_err().to_string()
    }

    fn ints(v: &[u32]) -> Value {
        Value::Array(v.iter().map(|&x| Value::U32(x)).collect())
    }

    #[test]
    fn a_file_of_another_architecture_is_refused() {
        let set = metadata_file("llama", &[], &[]);
        assert_eq!(Keys::of(&set, &["qwen3", "llama"]).unwrap().arch, "llama");
        assert!(matches!(Keys::of(&set, &["qwen3"]), Err(ModelError::Arch(a)) if a == "llama"));
    }

    #[test]
    fn absent_and_wrongly_typed_keys_are_told_apart() {
        let set = metadata_file(
            "a",
            &[
                ("n", Value::I32(7)),
                ("neg", Value::I32(-7)),
                ("x", Value::F64(0.5)),
                ("b", Value::Bool(true)),
                ("s", Value::Str("7".into())),
            ],
            &[],
        );
        let k = Keys::of(&set, &["a"]).unwrap();
        assert_eq!((k.u("n").unwrap(), k.u_or("n", 1).unwrap()), (7, 7));
        assert_eq!((k.f("x").unwrap(), k.f_or("x", 1.0).unwrap()), (0.5, 0.5));
        assert!(k.flag("b").unwrap());
        // absent: the default where there is one, else an error with the full name
        assert_eq!(k.opt_u("gone").unwrap(), None);
        assert_eq!(k.u_or("gone", 3).unwrap(), 3);
        assert_eq!(k.f_or("gone", 1.5).unwrap(), 1.5);
        assert_eq!(k.opt_flag("gone").unwrap(), None);
        for e in [
            text(k.u("gone")),
            text(k.f("gone")),
            text(k.flag("gone")),
            text(k.ints("gone")),
        ] {
            assert_eq!(e, "missing or invalid GGUF key a.gone");
        }
        // another type: an error, never the default
        for s in ["neg", "x", "b", "s"] {
            assert_eq!(
                text(k.u_or(s, 3)),
                format!("missing or invalid GGUF key a.{s}")
            );
        }
        for s in ["n", "b", "s"] {
            assert_eq!(
                text(k.f_or(s, 3.0)),
                format!("missing or invalid GGUF key a.{s}")
            );
        }
        assert!(k.opt_flag("n").is_err());
        assert!(k.opt_ints("n").is_err());
    }

    #[test]
    fn a_value_per_layer_comes_from_an_array_or_from_one_value() {
        let set = metadata_file(
            "a",
            &[
                ("one", Value::U32(4)),
                ("many", ints(&[1, 2, 3])),
                ("mixed", Value::Array(vec![Value::Str("x".into())])),
                ("f", Value::F32(0.5)),
                ("fs", Value::Array(vec![Value::F32(1.0), Value::F32(2.0)])),
                (
                    "flags",
                    Value::Array(vec![Value::Bool(true), Value::Bool(false)]),
                ),
                ("signed", Value::Array(vec![Value::I32(-1), Value::I32(2)])),
            ],
            &[],
        );
        let k = Keys::of(&set, &["a"]).unwrap();
        assert_eq!(k.per_layer("one", 3).unwrap(), [4, 4, 4]);
        // a longer array also describes the draft layers behind the trunk
        assert_eq!(k.per_layer("many", 2).unwrap(), [1, 2]);
        assert_eq!(k.layer_ints("one", 3).unwrap(), None);
        assert_eq!(k.layer_ints("gone", 3).unwrap(), None);
        assert_eq!(k.ints("many").unwrap(), [1, 2, 3]);
        for r in [
            k.per_layer("many", 4),
            k.per_layer("mixed", 1),
            k.per_layer("gone", 1),
        ] {
            assert!(matches!(r, Err(ModelError::Key(_))), "{r:?}");
        }
        assert_eq!(k.layer_floats("f", 2).unwrap(), Some(vec![0.5, 0.5]));
        assert_eq!(k.layer_floats("fs", 1).unwrap(), Some(vec![1.0]));
        assert_eq!(k.layer_floats("gone", 1).unwrap(), None);
        assert_eq!(
            text(k.layer_floats("fs", 3)),
            "invalid hyperparameter: a.fs has 2 entries for 3 layers"
        );
        assert!(k.layer_floats("many", 1).is_err() && k.layer_floats("one", 1).is_err());
        assert_eq!(k.layer_flags("flags", 2).unwrap(), [true, false]);
        assert!(k.layer_flags("flags", 3).is_err() && k.layer_flags("many", 1).is_err());
        assert_eq!(k.signed_ints("signed").unwrap(), [-1, 2]);
        assert!(k.opt_ints("signed").is_err());

        assert!(k.refuse_arrays(&["one", "gone"]).is_ok());
        assert_eq!(
            text(k.refuse_arrays(&["one", "many"])),
            "unsupported: a.many is per-layer (an array); only one value is implemented"
        );
    }

    #[test]
    fn draft_blocks_leave_the_trunk_only_when_their_tensors_are_there() {
        let count = |all: u32, drafts: Option<u32>, tensors: &[&str]| {
            let mut keys = vec![("block_count", Value::U32(all))];
            keys.extend(drafts.map(|n| ("nextn_predict_layers", Value::U32(n))));
            let set = metadata_file("a", &keys, tensors);
            Keys::of(&set, &["a"]).unwrap().trunk_layers()
        };
        let head = "blk.3.nextn.eh_proj.weight";
        assert_eq!(count(4, Some(1), &[head]).unwrap(), 3);
        assert_eq!(count(4, Some(1), &[]).unwrap(), 4);
        assert_eq!(count(4, None, &[head]).unwrap(), 4);
        assert_eq!(count(4, Some(2), &[head]).unwrap(), 4);
        // as many drafts as blocks, or more, describe no trunk: the count stays
        assert_eq!(
            count(4, Some(4), &["blk.0.nextn.eh_proj.weight"]).unwrap(),
            4
        );
        assert_eq!(count(4, Some(9), &[]).unwrap(), 4);
        assert!(text(count(10_001, None, &[])).contains("10000-layer limit"));
    }

    #[test]
    fn embedded_mtp_is_refused_at_the_exact_trunk_boundary() {
        let set = metadata_file("a", &[], &["blk.3.nextn.eh_proj.weight"]);
        let k = Keys::of(&set, &["a"]).unwrap();
        assert!(k.embedded_mtp(3));
        assert!(!k.embedded_mtp(2));
        assert!(!k.embedded_mtp(4));
        assert_eq!(
            text(k.refuse_embedded_mtp(3, "no draft")),
            "unsupported: no draft"
        );
        assert!(k.refuse_embedded_mtp(2, "no draft").is_ok());
    }

    #[test]
    fn the_head_width_falls_back_to_the_models_width_over_its_heads() {
        let set = metadata_file("a", &[], &[]);
        let k = Keys::of(&set, &["a"]).unwrap();
        assert_eq!(k.head_dim(64, 4).unwrap(), 16);
        assert_eq!(k.head_dim(64, 0).unwrap(), 0);
        let set = metadata_file("a", &[("attention.key_length", Value::U32(32))], &[]);
        assert_eq!(Keys::of(&set, &["a"]).unwrap().head_dim(64, 4).unwrap(), 32);
    }

    #[test]
    fn a_tensor_the_engine_lacks_is_refused_by_name() {
        let set = metadata_file("a", &[], &["blk.1.attn_q.bias"]);
        let k = Keys::of(&set, &["a"]).unwrap();
        assert_eq!(k.vocab().unwrap(), 5);
        assert!(k.refuse_tensors(1, &["attn_q.bias"], "no biases").is_ok());
        assert!(k.refuse_tensors(2, &["attn_k.bias"], "no biases").is_ok());
        assert_eq!(
            text(k.refuse_tensors(2, &["attn_k.bias", "attn_q.bias"], "no biases")),
            "unsupported: tensor blk.1.attn_q.bias: no biases"
        );
    }
}
