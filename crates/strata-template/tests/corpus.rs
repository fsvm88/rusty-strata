//! S03 render cases vs the Python reference (testdata/template/corpus.json, two real model templates).
#![allow(missing_docs)]

use std::path::PathBuf;
use strata_template::{ChatTemplate, TemplateError};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../testdata/template")
}

// covers S03-R003
#[test]
fn the_string_filter_uses_python_repr_for_lists_and_maps() {
    // Python's `str(list)`/`str(dict)` is their `repr`: quoted strings, `True`/`None`; minijinja's display differs
    let t = ChatTemplate::new("{{ l|string }}|{{ m|string }}").unwrap();
    let out = t
        .render(&serde_json::json!({"l": [1, true, null, "s"], "m": {"a": 1}}))
        .unwrap();
    assert_eq!(out, "[1, True, None, 's']|{'a': 1}");
}

// covers S03-R001
// covers S03-R002
// covers S03-R003
// covers S03-R004
// covers S03-R005
// covers S03-R006
// covers S03-R008
#[test]
fn every_case_matches_the_python_reference() {
    let f: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root().join("corpus.json")).unwrap()).unwrap();
    let cases = f["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 108);
    let mut templates = std::collections::HashMap::new();
    let (mut ok, mut refused, mut diffs) = (0, 0, Vec::new());
    for c in cases {
        let tname = c["template"].as_str().unwrap();
        let t = templates.entry(tname.to_owned()).or_insert_with(|| {
            ChatTemplate::new(
                &std::fs::read_to_string(root().join(format!("{tname}.jinja"))).unwrap(),
            )
            .unwrap()
        });
        let got = t.render(&c["ctx"]);
        let name = c["name"].as_str().unwrap();
        let want = &c["expected"];
        if let Some(text) = want.get("ok") {
            ok += 1;
            match got {
                Ok(s) if s == text.as_str().unwrap() => {}
                Ok(s) => diffs.push(format!(
                    "{tname}/{name}: output differs at byte {}:\n  want ...{:?}\n  got  ...{:?}",
                    first_diff(&s, text.as_str().unwrap()),
                    around(
                        text.as_str().unwrap(),
                        first_diff(&s, text.as_str().unwrap())
                    ),
                    around(&s, first_diff(&s, text.as_str().unwrap()))
                )),
                Err(e) => diffs.push(format!("{tname}/{name}: unexpected error {e}")),
            }
        } else {
            let err = &want["err"];
            match (err["kind"].as_str().unwrap(), got) {
                ("refused", Err(TemplateError::Refused(m))) => {
                    refused += 1;
                    if m != err["msg"].as_str().unwrap() {
                        diffs.push(format!(
                            "{tname}/{name}: refusal text {m:?} != {:?}",
                            err["msg"]
                        ));
                    }
                }
                (k, other) => {
                    diffs.push(format!("{tname}/{name}: expected {k} error, got {other:?}"))
                }
            }
        }
    }
    assert!(
        diffs.is_empty(),
        "{} of {} cases differ:\n{}",
        diffs.len(),
        cases.len(),
        diffs.join("\n=====\n")
    );
    assert_eq!((ok, refused), (91, 17));
}

// covers S03-R003
#[test]
fn python_style_json() {
    use strata_template::py_json::{dumps, float_repr};
    let cases = [
        (1.0, "1.0"),
        (0.1, "0.1"),
        (1e-7, "1e-07"),
        (1e16, "1e+16"),
        (1e22, "1e+22"),
        (1.2345678901234568e17, "1.2345678901234568e+17"),
        (1e15, "1000000000000000.0"),
        (0.0001, "0.0001"),
        (0.00001, "1e-05"),
        (-0.0, "-0.0"),
        (5e-324, "5e-324"),
        (f64::MAX, "1.7976931348623157e+308"),
        (0.1 + 0.2, "0.30000000000000004"),
        (100.0, "100.0"),
        (1234567.125, "1234567.125"),
        (1.2345678901234568e16, "1.2345678901234568e+16"),
        (f64::NAN, "NaN"),
        (f64::INFINITY, "Infinity"),
        (f64::NEG_INFINITY, "-Infinity"),
    ];
    for (x, want) in cases {
        assert_eq!(float_repr(x), want, "{x:e}");
    }
    let v: serde_json::Value = serde_json::from_str(r#"{"b":[1,{"a":null}],"a":"é \u007f\u001f\"\\\n\t","c":true,"d":-5,"e":18446744073709551615}"#).unwrap();
    assert_eq!(
        dumps(&v, None, false),
        "{\"b\": [1, {\"a\": null}], \"a\": \"é\u{2028}\u{7f}\\u001f\\\"\\\\\\n\\t\", \"c\": true, \"d\": -5, \"e\": 18446744073709551615}"
    );
    let v: serde_json::Value =
        serde_json::from_str(r#"{"b":[1,{"a":null}],"a":[],"c":{}}"#).unwrap();
    assert_eq!(
        dumps(&v, Some(2), true),
        "{\n  \"a\": [],\n  \"b\": [\n    1,\n    {\n      \"a\": null\n    }\n  ],\n  \"c\": {}\n}"
    );
    assert_eq!(
        dumps(&serde_json::json!([1, [2]]), Some(0), false),
        "[\n1,\n[\n2\n]\n]"
    );
}

// covers S03-R005
#[test]
fn trim_uses_python_whitespace() {
    let t = ChatTemplate::new("[{{ x|trim }}]").unwrap();
    // U+001C..U+001F are whitespace to Python's str.strip() but not to Rust's char::is_whitespace
    let out = t
        .render(&serde_json::json!({"x": "\u{1c}\u{1f} a b \u{85}\u{a0}\u{3000}"}))
        .unwrap();
    assert_eq!(out, "[a b]");
}

// covers S03-R007
#[test]
fn runaway_templates_error_instead_of_hanging() {
    let t = ChatTemplate::new(
        "{% for i in range(100000) %}{% for j in range(100000) %}x{% endfor %}{% endfor %}",
    )
    .unwrap();
    let start = std::time::Instant::now();
    assert!(matches!(
        t.render(&serde_json::json!({})),
        Err(TemplateError::Render(_))
    ));
    assert!(start.elapsed().as_secs() < 20);
    let deep = ChatTemplate::new("{% macro f(n) %}{{ f(n+1) }}{% endmacro %}{{ f(0) }}").unwrap();
    assert!(deep.render(&serde_json::json!({})).is_err());
}

// covers S03-R007
#[test]
fn a_huge_render_and_a_self_referential_namespace_are_bounded() {
    // fuel counts VM instructions, not bytes: a single 9 MiB repetition must hit the capped writer, not be returned
    let t = ChatTemplate::new("{{ 'x' * 9000000 }}").unwrap();
    let e = t
        .render(&serde_json::json!({}))
        .expect_err("over the render cap");
    assert!(e.to_string().contains("larger"), "{e}");
    // a namespace can hold itself; the depth bound must print an ellipsis instead of recursing until the stack aborts
    let t = ChatTemplate::new("{% set ns = namespace() %}{% set ns.self = ns %}{{ ns }}").unwrap();
    let out = t.render(&serde_json::json!({})).unwrap();
    assert!(out.contains("..."), "{out}");
}

// covers S03-R006
#[test]
fn no_autoescape_and_no_trailing_newline() {
    let t = ChatTemplate::new("<b>{{ x }}</b>\n").unwrap();
    assert_eq!(
        t.render(&serde_json::json!({"x": "<&>"})).unwrap(),
        "<b><&></b>"
    );
}

// covers S03-R002
#[test]
fn undefined_is_lenient() {
    let t = ChatTemplate::new(
        "[{{ nope }}][{{ a.b if a is defined else 'd' }}]{{ x.missing is undefined }}",
    )
    .unwrap();
    assert_eq!(
        t.render(&serde_json::json!({"x": {}})).unwrap(),
        "[][d]True"
    );
    assert!(
        ChatTemplate::new("{{ nope.attr }}")
            .unwrap()
            .render(&serde_json::json!({}))
            .is_err(),
        "attribute access on undefined errors"
    );
}

// covers S03-R013
#[test]
fn none_is_not_iterable_and_a_tools_guard_renders_both_ways() {
    // the guard of Nemotron's and many other templates: Python short-circuits on `None is iterable`
    let t = ChatTemplate::new(
        "{% if tools is iterable and tools | length > 0 %}tools:{{ tools | length }}{% else %}none{% endif %}",
    )
    .unwrap();
    assert_eq!(
        t.render(&serde_json::json!({"tools": null})).unwrap(),
        "none"
    );
    assert_eq!(t.render(&serde_json::json!({})).unwrap(), "none");
    assert_eq!(t.render(&serde_json::json!({"tools": []})).unwrap(), "none");
    assert_eq!(
        t.render(&serde_json::json!({"tools": [{"a": 1}, {"a": 2}]}))
            .unwrap(),
        "tools:2"
    );
    // strings and mappings stay iterable, as in Python
    let u = ChatTemplate::new(
        "{{ s is iterable }}{{ d is iterable }}{{ n is iterable }}{{ i is iterable }}",
    )
    .unwrap();
    assert_eq!(
        u.render(&serde_json::json!({"s": "ab", "d": {"k": 1}, "n": null, "i": 3}))
            .unwrap(),
        "TrueTrueFalseFalse"
    );
}

// covers S03-R014
#[test]
fn generation_tags_render_their_body() {
    let t = ChatTemplate::new(
        "{%- for m in messages -%}{{ m.role }}:{%- if m.role == 'assistant' -%}{%- generation -%}[{{ m.content }}]{%- endgeneration -%}{%- else -%}{{ m.content }}{%- endif -%};{%- endfor -%}",
    )
    .unwrap();
    let ctx = serde_json::json!({"messages": [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "yo"},
    ]});
    assert_eq!(t.render(&ctx).unwrap(), "user:hi;assistant:[yo];");
    // a `generation` variable or text containing the word is untouched
    let u = ChatTemplate::new("{% set generation = 3 %}{{ generation }}{# generation #}").unwrap();
    assert_eq!(u.render(&serde_json::json!({})).unwrap(), "3");
}

// covers S03-R014
#[test]
fn generation_tags_inside_strings_raw_blocks_and_comments_are_literal() {
    let source = concat!(
        "{{ '{% generation %}' }}|",
        "{{ \"{%- endgeneration -%}\" }}|",
        "{% raw %}{% generation %}X{% endgeneration %}{% endraw %}|",
        "{%- raw -%}{% generation %}{%- endraw -%}|",
        "{# {% generation %} {% endgeneration %} #}|",
        "{% generation %}Y{% endgeneration %}",
    );
    let t = ChatTemplate::new(source).unwrap();
    assert_eq!(
        t.render(&serde_json::json!({})).unwrap(),
        "{% generation %}|{%- endgeneration -%}|{% generation %}X{% endgeneration %}|{% generation %}||Y"
    );
}

// covers S03-R014
#[test]
fn a_tag_delimiter_inside_a_string_literal_does_not_end_the_tag() {
    // the scanner must not stop at the `%}`/`}}` inside the string, or the rest of the tag is emitted as text
    let t = ChatTemplate::new("{% set x = 'a %} b' %}{{ x }}").unwrap();
    assert_eq!(t.render(&serde_json::json!({})).unwrap(), "a %} b");
    let t = ChatTemplate::new("{{ 'a }} b' }}").unwrap();
    assert_eq!(t.render(&serde_json::json!({})).unwrap(), "a }} b");
    let t = ChatTemplate::new(r#"{{ "a \" %} b" }}"#).unwrap();
    assert_eq!(t.render(&serde_json::json!({})).unwrap(), "a \" %} b");
    // a generation tag inside a string in a statement tag is part of that tag too
    let t = ChatTemplate::new("{% set x = '{% generation %}' %}{{ x }}").unwrap();
    assert_eq!(
        t.render(&serde_json::json!({})).unwrap(),
        "{% generation %}"
    );
}

// covers S03-R009
#[test]
fn compile_errors_are_typed() {
    assert!(matches!(
        ChatTemplate::new("{% if %}"),
        Err(TemplateError::Compile(_))
    ));
}

// covers S03-R009
#[test]
fn template_comes_from_the_gguf() {
    let Some(root) = std::env::var_os("STRATA_TEST_MODELS") else {
        eprintln!("SKIP: STRATA_TEST_MODELS not set");
        return;
    };
    let p = PathBuf::from(root)
        .join("swift-IQ2_XS/Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf");
    if !p.exists() {
        return;
    }
    let set = strata_gguf::GgufSet::open(&p).unwrap();
    let t = ChatTemplate::from_gguf(&set).unwrap();
    assert_eq!(
        t.source(),
        std::fs::read_to_string(root_path().join("swift.jinja")).unwrap()
    );
}

fn root_path() -> PathBuf {
    root()
}

fn first_diff(a: &str, b: &str) -> usize {
    a.bytes()
        .zip(b.bytes())
        .position(|(x, y)| x != y)
        .unwrap_or(a.len().min(b.len()))
}

fn around(s: &str, at: usize) -> String {
    let start = (0..=at.saturating_sub(40))
        .rev()
        .find(|&i| s.is_char_boundary(i))
        .unwrap_or(0);
    let end = (at + 60..=s.len())
        .find(|&i| s.is_char_boundary(i))
        .unwrap_or(s.len());
    s[start..end].to_owned()
}
