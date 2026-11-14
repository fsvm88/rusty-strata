//! GGUF v3 writer (S01-R024): used for synthetic test models and, later, repacking and exports.

use crate::file::Value;
use crate::types::GgmlType;

/// A tensor to write.
#[derive(Debug, Clone)]
pub struct TensorSpec {
    /// Tensor name.
    pub name: String,
    /// Dimensions, innermost first.
    pub dims: Vec<u64>,
    /// Storage type.
    pub ty: GgmlType,
    /// Raw bytes (already in the type's block layout).
    pub data: Vec<u8>,
}

/// Bytes one tensor's dimensions and type require, checked so a caller cannot write a file whose layout and shape
/// disagree (the reader would take the next tensor's bytes as this one's weights).
fn tensor_bytes(t: &TensorSpec) -> u64 {
    assert!(
        !t.dims.is_empty(),
        "tensor {:?} must have at least one dimension",
        t.name
    );
    // the reader refuses a zero dimension; writing one used to pass the block checks (0 is a multiple of anything)
    assert!(
        t.dims.iter().all(|&d| d > 0),
        "tensor {:?}: every dimension must be positive, got {:?}",
        t.name,
        t.dims
    );
    let elems = t.dims.iter().try_fold(1u64, |a, &d| a.checked_mul(d));
    assert!(elems.is_some(), "tensor {:?}: dimensions overflow", t.name);
    let elems = elems.unwrap_or(0);
    let block = t.ty.block_elems() as u64;
    assert!(
        elems.is_multiple_of(block),
        "tensor {:?}: {elems} elements are not a whole number of {} blocks",
        t.name,
        t.ty.name()
    );
    // the reader derives each row's bytes from `dims[0]` and refuses a row that is not a whole number of blocks, so a
    // tensor whose *product* is a block multiple but whose innermost dimension is not would be a file it cannot read
    assert!(
        t.dims[0].is_multiple_of(block),
        "tensor {:?}: the innermost dimension {} is not a whole number of {} blocks",
        t.name,
        t.dims[0],
        t.ty.name()
    );
    let bytes = (elems / block).checked_mul(t.ty.block_bytes() as u64);
    assert!(
        bytes.is_some(),
        "tensor {:?}: the byte size overflows",
        t.name
    );
    bytes.unwrap_or(0)
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend((s.len() as u64).to_le_bytes());
    out.extend(s.as_bytes());
}

fn type_id(v: &Value) -> u32 {
    match v {
        Value::U8(_) => 0,
        Value::I8(_) => 1,
        Value::U16(_) => 2,
        Value::I16(_) => 3,
        Value::U32(_) => 4,
        Value::I32(_) => 5,
        Value::F32(_) => 6,
        Value::Bool(_) => 7,
        Value::Str(_) => 8,
        Value::Array(_) => 9,
        Value::U64(_) => 10,
        Value::I64(_) => 11,
        Value::F64(_) => 12,
    }
}

fn put_value(out: &mut Vec<u8>, v: &Value, empty_ty: Option<u32>) {
    match v {
        Value::U8(x) => out.push(*x),
        Value::I8(x) => out.push(*x as u8),
        Value::U16(x) => out.extend(x.to_le_bytes()),
        Value::I16(x) => out.extend(x.to_le_bytes()),
        Value::U32(x) => out.extend(x.to_le_bytes()),
        Value::I32(x) => out.extend(x.to_le_bytes()),
        Value::F32(x) => out.extend(x.to_le_bytes()),
        Value::Bool(x) => out.push(u8::from(*x)),
        Value::Str(x) => put_str(out, x),
        Value::Array(items) => {
            // The `Value` model has no element type, so an empty array cannot carry one; the caller may declare it per
            // key (otherwise U32, the historical default). A declared type on a non-empty array must agree with it.
            let ty = match items.first() {
                Some(first) => {
                    let ty = type_id(first);
                    if let Some(declared) = empty_ty {
                        assert_eq!(
                            declared, ty,
                            "declared array element type {declared} does not match the elements ({ty})"
                        );
                    }
                    ty
                }
                None => empty_ty.unwrap_or(4),
            };
            // GGUF arrays are homogeneous and one-dimensional; a mixed or nested array would write a length prefix
            // the item bytes do not match, i.e. a file the reader rejects as truncated (a caller bug, like a
            // duplicate key)
            assert!(
                items.iter().all(|i| type_id(i) == ty),
                "a GGUF array must have one element type"
            );
            assert!(
                !items.iter().any(|i| matches!(i, Value::Array(_))),
                "a GGUF array cannot be nested"
            );
            // the reader's caps (S01-R025): a writer-produced file must not need the reader to refuse it
            let n = items.len() as u64;
            assert!(
                n <= crate::file::MAX_ARRAY_LEN,
                "a GGUF array holds at most {} elements, got {n}",
                crate::file::MAX_ARRAY_LEN
            );
            assert!(
                n.checked_mul(std::mem::size_of::<Value>() as u64)
                    .is_some_and(|need| need <= crate::file::MAX_ARRAY_MEMORY),
                "a GGUF array of {n} elements exceeds the reader's metadata budget"
            );
            out.extend(ty.to_le_bytes());
            out.extend((items.len() as u64).to_le_bytes());
            items.iter().for_each(|i| put_value(out, i, None));
        }
        Value::U64(x) => out.extend(x.to_le_bytes()),
        Value::I64(x) => out.extend(x.to_le_bytes()),
        Value::F64(x) => out.extend(x.to_le_bytes()),
    }
}

/// Serialises a GGUF v3 file, with the element type of arrays given explicitly by key. The `Value` model does not
/// carry an array element type, so an empty array would otherwise be written as U32; a reader keeps only the
/// emptiness. Each entry must name a key whose value is a `Value::Array` and a scalar GGUF type id (0..=12, not 9: the
/// writer refuses nested arrays); a non-empty array's declared type must match its elements.
///
/// `general.alignment` is written when `alignment != 32` and the caller did not give it; a conflicting or duplicate key
/// is a caller bug (the result would be a file its own reader refuses).
#[must_use]
pub fn write_gguf_with_array_types(
    kv: &[(String, Value)],
    tensors: &[TensorSpec],
    alignment: u64,
    empty_arrays: &[(&str, u32)],
) -> Vec<u8> {
    for (key, ty) in empty_arrays {
        assert!(
            *ty <= 12 && *ty != 9,
            "empty array element type {ty} for {key:?} is not a scalar GGUF type"
        );
        let found = kv.iter().find(|(k, _)| k == key).map(|(_, v)| v);
        assert!(
            found.is_some(),
            "empty array type names missing key {key:?}"
        );
        let Some(v) = found else { continue };
        assert!(
            matches!(v, Value::Array(_)),
            "{key:?} declares an array element type but is not an array"
        );
    }
    write_gguf_inner(kv, tensors, alignment, empty_arrays)
}

/// Serialises a GGUF v3 file. An empty array is written as an array of U32 (use
/// [`write_gguf_with_array_types`] to declare another element type). `general.alignment` is written when
/// `alignment != 32` and the caller did not give it; a conflicting or duplicate key is a caller bug (the result would
/// be a file its own reader refuses).
#[must_use]
pub fn write_gguf(kv: &[(String, Value)], tensors: &[TensorSpec], alignment: u64) -> Vec<u8> {
    write_gguf_with_array_types(kv, tensors, alignment, &[])
}

fn write_gguf_inner(
    kv: &[(String, Value)],
    tensors: &[TensorSpec],
    alignment: u64,
    empty_arrays: &[(&str, u32)],
) -> Vec<u8> {
    assert!(alignment > 0, "alignment must be positive");
    assert!(
        alignment.is_power_of_two() && alignment <= u64::from(u32::MAX),
        "alignment {alignment} must be a power of two that fits in u32"
    );
    let declared = kv
        .iter()
        .find(|(k, _)| k == "general.alignment")
        .map(|(_, v)| v);
    if let Some(v) = declared {
        assert_eq!(
            v.as_u64(),
            Some(alignment),
            "general.alignment in kv must equal the alignment argument"
        );
    }
    // the reader's top-level caps (S01-R025): a writer-produced file must not need the reader to refuse it
    assert!(
        (kv.len() as u64) <= crate::file::MAX_KV_ENTRIES,
        "a GGUF holds at most {} metadata entries, got {}",
        crate::file::MAX_KV_ENTRIES,
        kv.len()
    );
    assert!(
        (tensors.len() as u64) <= crate::file::MAX_TENSORS,
        "a GGUF holds at most {} tensors, got {}",
        crate::file::MAX_TENSORS,
        tensors.len()
    );
    let mut seen = std::collections::BTreeSet::new();
    for (k, _) in kv {
        assert!(seen.insert(k.as_str()), "duplicate metadata key {k:?}");
    }
    let mut names = std::collections::BTreeSet::new();
    for t in tensors {
        assert!(
            names.insert(t.name.as_str()),
            "duplicate tensor name {:?}",
            t.name
        );
    }
    let mut out = b"GGUF".to_vec();
    out.extend(3u32.to_le_bytes());
    out.extend((tensors.len() as u64).to_le_bytes());
    let extra = u64::from(alignment != 32 && declared.is_none());
    out.extend((kv.len() as u64 + extra).to_le_bytes());
    for (k, v) in kv {
        put_str(&mut out, k);
        out.extend(type_id(v).to_le_bytes());
        let empty_ty = empty_arrays
            .iter()
            .find(|(name, _)| *name == k)
            .map(|(_, ty)| *ty);
        put_value(&mut out, v, empty_ty);
    }
    if extra != 0 {
        put_str(&mut out, "general.alignment");
        out.extend(4u32.to_le_bytes());
        out.extend((alignment as u32).to_le_bytes());
    }
    let mut offsets = Vec::with_capacity(tensors.len());
    let mut off = 0u64;
    for t in tensors {
        // the layout must be the one the reader derives from `dims` x `ty`, or the file reads padding and the next
        // tensor's bytes as weights with no error anywhere
        assert_eq!(
            t.data.len() as u64,
            tensor_bytes(t),
            "tensor {:?}: {} data bytes do not match its dimensions",
            t.name,
            t.data.len()
        );
        offsets.push(off);
        off += (t.data.len() as u64).div_ceil(alignment) * alignment;
    }
    for (t, o) in tensors.iter().zip(&offsets) {
        put_str(&mut out, &t.name);
        out.extend((t.dims.len() as u32).to_le_bytes());
        t.dims.iter().for_each(|d| out.extend(d.to_le_bytes()));
        out.extend(t.ty.id().to_le_bytes());
        out.extend(o.to_le_bytes());
    }
    while !(out.len() as u64).is_multiple_of(alignment) {
        out.push(0);
    }
    for t in tensors {
        out.extend(&t.data);
        while !(out.len() as u64).is_multiple_of(alignment) {
            out.push(0);
        }
    }
    out
}
