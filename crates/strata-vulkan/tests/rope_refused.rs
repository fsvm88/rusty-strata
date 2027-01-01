//! A file whose `rope.scaling.*` keys ask for a scaling that the Vulkan `qwen35`/`qwen35moe` and `qwen4exp` engines do
//! not apply is refused at load instead of run unscaled (spec S20). The check comes before the device, so no adapter is
//! needed.

use strata_gguf::{GgmlType, Value};
use strata_testkit::device::{qwen4, qwen35};
use strata_vulkan::{Qwen4Vk, Qwen35Vk};

fn linear_scaling(arch: &str) -> Vec<(String, Value)> {
    vec![
        (format!("{arch}.rope.scaling.factor"), Value::F32(2.0)),
        (
            format!("{arch}.rope.scaling.type"),
            Value::Str("linear".into()),
        ),
    ]
}

// covers S20-R009
#[test]
fn qwen35_refuses_a_file_with_rope_scaling() {
    let cfg = qwen35::Cfg35 {
        extra_meta: linear_scaling("qwen35moe"),
        ..qwen35::Cfg35::base(1, qwen4::Kinds4::a(), GgmlType::Bf16)
    };
    let set = qwen35::set_of(&cfg);
    let e = Qwen35Vk::open(&set, 16).err().expect("refused").to_string();
    assert!(e.contains("rope scaling"), "{e}");
}

// covers S20-R009
#[test]
fn qwen4exp_refuses_a_file_with_rope_scaling() {
    let cfg = qwen4::Cfg4 {
        extra_meta: linear_scaling("qwen4exp"),
        ..qwen4::Cfg4::base(1, qwen4::Kinds4::a(), GgmlType::Bf16)
    };
    let set = qwen4::set_of(&cfg);
    let e = Qwen4Vk::open(&set, 16).err().expect("refused").to_string();
    assert!(e.contains("rope scaling"), "{e}");
}
