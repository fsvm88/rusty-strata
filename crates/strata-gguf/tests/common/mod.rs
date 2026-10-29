//! Test helper: a minimal GGUF v3 writer for synthetic files.
#![allow(dead_code, missing_docs)]

pub mod hostile;

pub enum V {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(&'static str),
    Arr(u32, Vec<V>),
    U64(u64),
    I64(i64),
    F64(f64),
}

pub struct T {
    pub name: &'static str,
    pub dims: Vec<u64>,
    pub ty: u32,
    pub data: Vec<u8>,
}

fn s(out: &mut Vec<u8>, v: &str) {
    out.extend((v.len() as u64).to_le_bytes());
    out.extend(v.as_bytes());
}

pub fn type_id(v: &V) -> u32 {
    match v {
        V::U8(_) => 0,
        V::I8(_) => 1,
        V::U16(_) => 2,
        V::I16(_) => 3,
        V::U32(_) => 4,
        V::I32(_) => 5,
        V::F32(_) => 6,
        V::Bool(_) => 7,
        V::Str(_) => 8,
        V::Arr(..) => 9,
        V::U64(_) => 10,
        V::I64(_) => 11,
        V::F64(_) => 12,
    }
}

fn val(out: &mut Vec<u8>, v: &V) {
    match v {
        V::U8(x) => out.push(*x),
        V::I8(x) => out.push(*x as u8),
        V::U16(x) => out.extend(x.to_le_bytes()),
        V::I16(x) => out.extend(x.to_le_bytes()),
        V::U32(x) => out.extend(x.to_le_bytes()),
        V::I32(x) => out.extend(x.to_le_bytes()),
        V::F32(x) => out.extend(x.to_le_bytes()),
        V::Bool(x) => out.push(u8::from(*x)),
        V::Str(x) => s(out, x),
        V::Arr(et, items) => {
            out.extend(et.to_le_bytes());
            out.extend((items.len() as u64).to_le_bytes());
            items.iter().for_each(|i| val(out, i));
        }
        V::U64(x) => out.extend(x.to_le_bytes()),
        V::I64(x) => out.extend(x.to_le_bytes()),
        V::F64(x) => out.extend(x.to_le_bytes()),
    }
}

/// Writes a GGUF file. `align` is the data alignment used for padding (also written as `general.alignment` when != 32).
pub fn write(version: u32, kv: &[(&str, V)], tensors: &[T], align: u64) -> Vec<u8> {
    let mut out = b"GGUF".to_vec();
    out.extend(version.to_le_bytes());
    out.extend((tensors.len() as u64).to_le_bytes());
    let extra = u64::from(align != 32);
    out.extend((kv.len() as u64 + extra).to_le_bytes());
    for (k, v) in kv {
        s(&mut out, k);
        out.extend(type_id(v).to_le_bytes());
        val(&mut out, v);
    }
    if align != 32 {
        s(&mut out, "general.alignment");
        out.extend(4u32.to_le_bytes());
        out.extend((align as u32).to_le_bytes());
    }
    let mut off = 0u64;
    let mut offs = Vec::new();
    for t in tensors {
        offs.push(off);
        off += (t.data.len() as u64).div_ceil(align) * align;
    }
    for (t, o) in tensors.iter().zip(&offs) {
        s(&mut out, t.name);
        out.extend((t.dims.len() as u32).to_le_bytes());
        t.dims.iter().for_each(|d| out.extend(d.to_le_bytes()));
        out.extend(t.ty.to_le_bytes());
        out.extend(o.to_le_bytes());
    }
    while !(out.len() as u64).is_multiple_of(align) {
        out.push(0);
    }
    for t in tensors {
        out.extend(&t.data);
        while !(out.len() as u64).is_multiple_of(align) {
            out.push(0);
        }
    }
    out
}
