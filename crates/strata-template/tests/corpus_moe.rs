//! S03-R012: the real chat templates of gpt-oss and the DeepSeek models render byte-identically to the Python reference
//! (`testdata/template/corpus_moe.json`, made by `tools/oracle/gen_template_corpus_moe.py`; `strftime_now` fixed at the corpus's
//! `now_unix`). A case where Python itself raises something other than `raise_exception` (a type error, an undefined attribute) must
//! fail here too; the error text is not compared.
#![allow(missing_docs)]

use std::path::PathBuf;
use strata_template::{ChatTemplate, TemplateError};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../testdata/template")
}

fn first_diff(a: &str, b: &str) -> usize {
    a.bytes().zip(b.bytes()).take_while(|(x, y)| x == y).count()
}

// covers S03-R012
#[test]
fn every_moe_template_case_matches_the_python_reference() {
    let f: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root().join("corpus_moe.json")).unwrap()).unwrap();
    let now = f["provenance"]["now_unix"].as_i64().unwrap();
    let cases = f["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 336);
    let mut templates = std::collections::HashMap::new();
    let (mut ok, mut refused, mut other, mut diffs) = (0, 0, 0, Vec::new());
    for c in cases {
        let tname = c["template"].as_str().unwrap();
        let t = templates.entry(tname.to_owned()).or_insert_with(|| {
            ChatTemplate::new_at(
                &std::fs::read_to_string(root().join(format!("{tname}.jinja"))).unwrap(),
                Some(now),
            )
            .unwrap_or_else(|e| panic!("{tname}: {e}"))
        });
        let got = t.render(&c["ctx"]);
        let name = c["name"].as_str().unwrap();
        let want = &c["expected"];
        if let Some(text) = want.get("ok") {
            ok += 1;
            let text = text.as_str().unwrap();
            match got {
                Ok(s) if s == text => {}
                Ok(s) => {
                    let at = first_diff(&s, text);
                    diffs.push(format!(
                        "{tname}/{name}: differs at byte {at}:\n  want ...{:?}\n  got  ...{:?}",
                        text.get(at.saturating_sub(40)..(at + 60).min(text.len())),
                        s.get(at.saturating_sub(40)..(at + 60).min(s.len()))
                    ));
                }
                Err(e) => diffs.push(format!("{tname}/{name}: unexpected error {e}")),
            }
        } else {
            let err = &want["err"];
            match (err["kind"].as_str().unwrap(), got) {
                ("refused", Err(TemplateError::Refused(m))) => {
                    refused += 1;
                    if m != err["msg"].as_str().unwrap() {
                        diffs.push(format!("{tname}/{name}: refusal text differs: {m:?}"));
                    }
                }
                ("other", Err(_)) => other += 1,
                (k, got) => diffs.push(format!("{tname}/{name}: expected {k} error, got {got:?}")),
            }
        }
    }
    eprintln!(
        "moe corpus: ok {ok}, refused {refused}, python-side errors {other}, differences {}",
        diffs.len()
    );
    assert!(
        diffs.is_empty(),
        "{} of {} cases differ:\n{}",
        diffs.len(),
        cases.len(),
        diffs.join("\n=====\n")
    );
}

// covers S03-R012
#[test]
fn strftime_now_and_from_json_follow_python() {
    // 2026-11-09 12:34:56 UTC is a Monday, day 313 of the year
    let t = ChatTemplate::new_at(
        "{{ strftime_now('%Y-%m-%d %H:%M:%S|%y|%e|%j|%a %A|%b %B|%I %p|%%|%F|%T|%R|%D') }}\n{{ ('{\"a\": [1, 2]}' | from_json).a[1] }}",
        Some(1_794_227_696),
    )
    .unwrap();
    let out = t.render(&serde_json::json!({})).unwrap();
    assert_eq!(
        out,
        "2026-11-09 12:34:56|26| 9|313|Mon Monday|Nov November|12 PM|%|2026-11-09|12:34:56|12:34|11/09/26\n2"
    );
    // before the epoch and a leap day
    let t = ChatTemplate::new_at("{{ strftime_now('%Y-%m-%d %A') }}", Some(-86_400)).unwrap();
    assert_eq!(
        t.render(&serde_json::json!({})).unwrap(),
        "1969-12-31 Wednesday"
    );
    let t = ChatTemplate::new_at("{{ strftime_now('%Y-%m-%d %j') }}", Some(1_709_164_800)).unwrap();
    assert_eq!(t.render(&serde_json::json!({})).unwrap(), "2024-02-29 060");
    // an unsupported specifier is an error, not a guess
    let t = ChatTemplate::new_at("{{ strftime_now('%Z') }}", Some(0)).unwrap();
    assert!(t.render(&serde_json::json!({})).is_err());
    // from_json of malformed text is an error
    let t = ChatTemplate::new("{{ 'nope' | from_json }}").unwrap();
    assert!(t.render(&serde_json::json!({})).is_err());
}

#[test]
fn the_calendar_knows_its_leap_years() {
    use strata_template::civil_from_days;
    for (days, date) in [
        (0, (1970, 1, 1)),
        (-1, (1969, 12, 31)),
        // 2000 is a leap year, 1900 and 2100 are not
        (11_016, (2000, 2, 29)),
        (11_017, (2000, 3, 1)),
        (-25_509, (1900, 2, 28)),
        (-25_508, (1900, 3, 1)),
        (47_540, (2100, 2, 28)),
        (47_541, (2100, 3, 1)),
    ] {
        assert_eq!(civil_from_days(days), date, "{days}");
    }
    // each day follows the one before it
    let mut last = civil_from_days(-200_000);
    for days in -199_999..200_000 {
        let (y, m, d) = civil_from_days(days);
        let follows = (y, m, d) == (last.0, last.1, last.2 + 1)
            || d == 1 && ((y, m) == (last.0, last.1 + 1) || (y, m, last.1) == (last.0 + 1, 1, 12));
        assert!(follows, "{last:?} then {y}-{m}-{d}");
        last = (y, m, d);
    }
}
