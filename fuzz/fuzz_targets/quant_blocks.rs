//! Coverage-guided fuzzing of the block dequantisers (spec S01): arbitrary block bytes (scales, exponents, tables) must
//! dequantise to finite or non-finite floats, never panic or read out of bounds. The first input byte selects a type.
#![no_main]

use libfuzzer_sys::fuzz_target;
use strata_gguf::{GgmlType, dequantize_row};

fuzz_target!(|data: &[u8]| {
    let Some((&id, rest)) = data.split_first() else {
        return;
    };
    let Ok(ty) = GgmlType::from_id(u32::from(id)) else {
        return;
    };
    let (be, bb) = (ty.block_elems(), ty.block_bytes());
    let blocks = rest.len() / bb;
    if blocks == 0 || blocks > 64 {
        return;
    }
    let mut out = vec![0f32; blocks * be];
    let _ = dequantize_row(ty, &rest[..blocks * bb], &mut out);
});
