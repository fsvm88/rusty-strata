//! Coverage-guided fuzzing of the GGUF container reader (spec S01-R008): arbitrary bytes must give a typed error or
//! a readable set, never a panic, and a readable set's tensor directory, data slices and dequantised rows must stay in
//! bounds.
#![no_main]

use libfuzzer_sys::fuzz_target;
use strata_gguf::{GgufSet, dequantize_row};

fuzz_target!(|data: &[u8]| {
    let Ok(set) = GgufSet::from_bytes(data.to_vec()) else {
        return;
    };
    let _ = set.check_complete();
    // bound the work per input: the parser caps the tensor count, but a fuzz iteration should stay cheap
    for (i, name) in set.tensor_names().enumerate() {
        if i >= 64 {
            break;
        }
        let Some(info) = set.tensor_info(name) else {
            continue;
        };
        let Ok(bytes) = set.tensor_data(name) else {
            continue;
        };
        // the outermost dimension is the row width (the builder and the loaders agree on this convention)
        let Some(&cols) = info.dims.first() else {
            continue;
        };
        let Ok(cols) = usize::try_from(cols) else {
            continue;
        };
        // a row big enough to be a whole number of blocks, small enough not to make the fuzzer allocate gigabytes
        if cols == 0 || cols > 1 << 16 {
            continue;
        }
        let (be, bb) = (info.ty.block_elems(), info.ty.block_bytes());
        if !cols.is_multiple_of(be) {
            continue;
        }
        let row_bytes = cols / be * bb;
        if bytes.len() < row_bytes {
            continue;
        }
        let mut out = vec![0f32; cols];
        let _ = dequantize_row(info.ty, &bytes[..row_bytes], &mut out);
    }
});
