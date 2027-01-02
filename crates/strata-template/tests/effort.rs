//! The model side of `reasoning_effort` (spec S12a-R010): the template declares which efforts it accepts, and
//! `ChatTemplate::resolve_effort` turns the client's value into one the template takes. Real templates from `testdata/template`.
#![allow(missing_docs)]

use serde_json::{Value, json};
use std::path::PathBuf;
use strata_template::{ChatTemplate, TemplateError};

fn load(name: &str) -> ChatTemplate {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../testdata/template");
    ChatTemplate::new(&std::fs::read_to_string(p.join(name)).unwrap()).unwrap()
}

/// `(reasoning_effort, enable_thinking)` of the context after resolving `effort`.
fn resolved(t: &ChatTemplate, effort: Value) -> (Option<Value>, Option<Value>) {
    let mut ctx = json!({"messages": [], "reasoning_effort": effort});
    t.resolve_effort(&mut ctx);
    (
        ctx.get("reasoning_effort").cloned(),
        ctx.get("enable_thinking").cloned(),
    )
}

fn effort(v: &str) -> (Option<Value>, Option<Value>) {
    (Some(json!(v)), None)
}

const DISABLED: (Option<Value>, Option<Value>) = (None, Some(Value::Bool(false)));

// covers S12a-R010
#[test]
fn a_template_declares_the_efforts_it_accepts() {
    assert_eq!(
        load("qwen4.jinja").accepted_efforts(),
        ["xhigh", "high", "low", "off"]
    );
    assert_eq!(
        load("swift.jinja").accepted_efforts(),
        ["xhigh", "medium", "low"]
    );
    // gpt-oss and the DeepSeek V4 templates do not validate the value: nothing declared
    assert!(load("gptoss.jinja").accepted_efforts().is_empty());
    assert!(load("deepseek_v4.jinja").accepted_efforts().is_empty());
}

// covers S12a-R010
#[test]
fn qwen4_takes_its_own_values_as_they_are_and_maps_the_rest() {
    let t = load("qwen4.jinja");
    for v in ["xhigh", "high", "low", "off"] {
        assert_eq!(resolved(&t, json!(v)), effort(v), "{v}");
    }
    assert_eq!(resolved(&t, json!("medium")), effort("high"));
    assert_eq!(resolved(&t, json!("max")), effort("xhigh"));
    assert_eq!(resolved(&t, json!("maximum")), effort("xhigh"));
    for v in ["none", "minimal", "disabled", "false"] {
        assert_eq!(resolved(&t, json!(v)), effort("off"), "{v}");
    }
    // a value nobody maps is left for the template to refuse
    assert_eq!(resolved(&t, json!("turbo")), effort("turbo"));
}

// covers S12a-R010
#[test]
fn swift_keeps_the_old_mapping() {
    let t = load("swift.jinja");
    for v in ["xhigh", "medium", "low"] {
        assert_eq!(resolved(&t, json!(v)), effort(v), "{v}");
    }
    assert_eq!(resolved(&t, json!("high")), effort("xhigh"));
    assert_eq!(resolved(&t, json!("max")), effort("xhigh"));
    for v in ["none", "off", "minimal", "disabled", "false"] {
        assert_eq!(resolved(&t, json!(v)), DISABLED, "{v}");
    }
    assert_eq!(resolved(&t, json!("turbo")), effort("turbo"));
}

// covers S12a-R010
#[test]
fn a_template_that_declares_nothing_gets_the_value_as_passed() {
    for name in ["gptoss.jinja", "deepseek_v4.jinja"] {
        let t = load(name);
        for v in ["low", "medium", "high", "xhigh", "max"] {
            assert_eq!(resolved(&t, json!(v)), effort(v), "{name} {v}");
        }
        for v in ["none", "off", "disabled"] {
            assert_eq!(resolved(&t, json!(v)), DISABLED, "{name} {v}");
        }
    }
}

// covers S12a-R010
#[test]
fn nothing_to_resolve_leaves_the_context_alone() {
    let t = load("qwen4.jinja");
    let mut ctx = json!({"messages": [], "enable_thinking": true});
    let before = ctx.clone();
    t.resolve_effort(&mut ctx);
    assert_eq!(ctx, before);
    for odd in [json!(null), json!(7), json!(["high"])] {
        let mut c = json!({"reasoning_effort": odd.clone()});
        t.resolve_effort(&mut c);
        assert_eq!(c["reasoning_effort"], odd);
    }
}

// covers S12a-R010
#[test]
fn qwen4_renders_the_resolved_effort_and_refuses_an_unknown_one() {
    let t = load("qwen4.jinja");
    let render = |v: &str| {
        let mut ctx = json!({"messages": [{"role": "user", "content": "hi"}],
                             "add_generation_prompt": true, "reasoning_effort": v});
        t.resolve_effort(&mut ctx);
        t.render(&ctx)
    };
    assert!(
        render("medium")
            .unwrap()
            .contains("Reasoning effort is set to high.")
    );
    assert!(
        render("xhigh")
            .unwrap()
            .contains("Reasoning effort is set to xhigh.")
    );
    assert!(render("none").unwrap().ends_with("<think></think>"));
    assert!(matches!(render("turbo"), Err(TemplateError::Refused(_))));
}

// covers S12a-R018: the server hands templates bare function objects; the gpt-oss template reads `tool.function`
#[test]
fn the_harmony_template_gets_its_tools_wrapped() {
    let tools = json!([{"name": "get_weather", "description": "Current weather", "parameters":
        {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}]);
    let ctx = json!({"messages": [{"role": "user", "content": "hi"}], "tools": tools, "add_generation_prompt": true});
    let text = load("gptoss.jinja").render(&ctx).unwrap();
    assert!(text.contains("type get_weather = (_: {"), "{text}");
    // another template gets what the server has
    let other = ChatTemplate::new("{{ tools[0].name }}").unwrap();
    assert_eq!(other.render(&ctx).unwrap(), "get_weather");
}
