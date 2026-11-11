//! S17-R001 at the server boundary: an unsupported model is refused up front, in plain words.
#![allow(missing_docs)]

use strata_gguf::writer::{TensorSpec, write_gguf};
use strata_gguf::{GgmlType, Value};
use strata_server::cpu::CpuEngine;

// covers S17-R001
#[test]
fn an_unsupported_architecture_is_refused_with_the_supported_list() {
    let d = tempfile::tempdir().unwrap();
    let p = d.path().join("llama.gguf");
    let meta = vec![(
        "general.architecture".to_owned(),
        Value::Str("llama".into()),
    )];
    let ts = vec![TensorSpec {
        name: "a".into(),
        dims: vec![32],
        ty: GgmlType::F32,
        data: vec![0; 128],
    }];
    std::fs::write(&p, write_gguf(&meta, &ts, 32)).unwrap();
    let Err(e) = CpuEngine::open_lazy(&p, "m", 1024) else {
        panic!("must refuse")
    };
    let msg = e.to_string();
    assert!(
        msg.contains("\"llama\"") && msg.contains("qwen35moe, qwen35, qwen4exp"),
        "{msg}"
    );
    let Err(e2) = CpuEngine::load(&p, "m", 1024) else {
        panic!("must refuse")
    };
    assert_eq!(e2.to_string(), msg);
}
