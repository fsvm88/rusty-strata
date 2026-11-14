//! Hostile *rendered* values (spec S03-R007, hardening pass 10): a template can build self-referential or deeply
//! nested values with a few loop iterations. Every such render must finish with a bounded string or a typed error,
//! never a stack overflow (an abort) and never an unbounded allocation.
#![allow(missing_docs)]

use strata_template::ChatTemplate;

fn render(source: &str) -> Result<String, String> {
    let t = ChatTemplate::new(source).map_err(|e| e.to_string())?;
    t.render(&serde_json::json!({})).map_err(|e| e.to_string())
}

// covers S03-R007
#[test]
fn a_lazy_concat_self_reference_is_repr_capped() {
    // `l + [ns]` is an `Iterable`, not a `Seq`; it used to reach minijinja's unbounded `Display` and abort
    let out = render("{% set ns = namespace(l=[]) %}{% set ns.l = ns.l + [ns] %}{{ ns.l }}")
        .expect("a self-referential list renders an ellipsis");
    assert!(out.len() < 4096, "unbounded output: {} bytes", out.len());
    assert!(out.contains("..."), "{out}");
}

// covers S03-R007
#[test]
fn a_breadth_unbounded_self_reference_stays_bounded() {
    // depth is capped, but two references per level is 2^depth nodes without the node budget
    let out = render("{% set ns = namespace() %}{% set ns.l = [ns, ns] %}{{ ns.l }}")
        .expect("a two-way self-reference renders an ellipsis");
    assert!(
        out.len() < 16 << 20,
        "unbounded output: {} bytes",
        out.len()
    );
    assert!(out.contains("..."), "the output was not capped");
}

// covers S03-R007
#[test]
fn a_deeply_nested_tojson_value_is_an_error_not_an_abort() {
    // The context value is built here (parsing caps input nesting at 128, so this is a unit-level case): serialising it
    // used to recurse once per level until the stack overflowed.
    let mut v = serde_json::json!(1);
    for _ in 0..200 {
        v = serde_json::json!([v]);
    }
    let t = ChatTemplate::new("{{ x|tojson }}").expect("compiles");
    let err = t
        .render(&serde_json::json!({"x": v}))
        .expect_err("a deep value must be refused");
    assert!(err.to_string().contains("nested too deeply"), "{err}");
}

// covers S03-R007
#[test]
fn an_absurd_tojson_indent_is_refused() {
    for indent in ["100000000", "18446744073709551615"] {
        let src = format!("{{{{ [1]|tojson(indent={indent}) }}}}");
        let err = render(&src).expect_err("an absurd indent must be refused");
        assert!(err.contains("at most 16"), "{indent}: {err}");
    }
}
