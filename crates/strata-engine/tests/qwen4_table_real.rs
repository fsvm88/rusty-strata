//! The real Qwen4-35B-A3B n-gram table (`per_layer_token_embd.weight`, Q5_1, 128-wide rows, 160,003,584 rows) decodes as an independent
//! Python decode of the same bytes says (3 rows, `testdata/qwen4/q51_table_rows.txt`, f16 scale and minimum as in ggml's `block_q5_1`).
//! Gated: needs `STRATA_QWEN4_TABLE` (the first shard) or `$STRATA_TEST_MODELS/qwen4-35b-a3b/UD-Q5_K_XL/*-00001-of-00002.gguf (its set holds shard 2, the table)`; skips when absent.
#![allow(missing_docs)]

use std::path::PathBuf;
use strata_engine::linear::Matrix;
use strata_gguf::GgufSet;

fn table_path() -> Option<PathBuf> {
    let p = match std::env::var_os("STRATA_QWEN4_TABLE") {
        Some(p) => PathBuf::from(p),
        None => PathBuf::from(std::env::var_os("STRATA_TEST_MODELS")?)
            .join("qwen4-35b-a3b/UD-Q5_K_XL/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf"),
    };
    p.exists().then_some(p)
}

#[test]
fn the_q5_1_table_rows_match_an_independent_decode() {
    let Some(path) = table_path() else {
        eprintln!("SKIP: no Qwen4 table file (STRATA_QWEN4_TABLE / STRATA_TEST_MODELS)");
        return;
    };
    let set = GgufSet::open(&path).unwrap();
    let info = set.tensor_info("per_layer_token_embd.weight").unwrap();
    assert_eq!(info.dims, [128, 160_003_584]);
    let m = Matrix::new(
        set.tensor_data("per_layer_token_embd.weight").unwrap(),
        info.ty,
        160_003_584,
        128,
    )
    .unwrap();
    let text = std::fs::read_to_string(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../testdata/qwen4/q51_table_rows.txt"),
    )
    .unwrap();
    let mut checked = 0;
    for line in text.lines().filter(|l| !l.starts_with('#')) {
        let mut it = line.split_whitespace();
        let r: usize = it.next().unwrap().parse().unwrap();
        let want: Vec<f32> = it.map(|v| v.parse().unwrap()).collect();
        assert_eq!(want.len(), 128);
        let mut got = vec![0f32; 128];
        m.row_into(r, &mut got);
        for (i, w) in want.iter().enumerate() {
            assert!(
                (got[i] - w).abs() <= 1e-6 * w.abs().max(1e-3),
                "row {r} value {i}: got {} want {w}",
                got[i]
            );
        }
        checked += 1;
    }
    assert_eq!(checked, 3);
}
