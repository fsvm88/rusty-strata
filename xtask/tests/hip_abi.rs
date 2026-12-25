//! S11-R013: `hip/stub.c` (the build without ROCm) and the kernels define exactly the C functions `ffi.rs` declares, with the
//! same parameters. Text only: a missing name otherwise shows up when a binary is linked without `hipcc`, and a wrong parameter
//! never does.
#![allow(missing_docs)]

use std::collections::BTreeMap;
use std::path::Path;

/// Every function's parameters, each as the kind of register or stack slot it takes.
type Abi = BTreeMap<String, Vec<String>>;

fn without_comments(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(i) = rest.find("/*") {
        out.push_str(&rest[..i]);
        rest = rest[i..].find("*/").map_or("", |j| &rest[i + j + 2..]);
    }
    out.push_str(rest);
    out.lines()
        .map(|l| l.split("//").next().unwrap_or_default())
        .collect::<Vec<_>>()
        .join("\n")
}

fn kind(ty: &str) -> String {
    if ty.contains('*') || ty == "HipStream" {
        return "pointer".into();
    }
    match ty {
        "c_int" | "i32" | "int" | "int32_t" => "i32",
        "u32" | "uint32_t" | "unsigned" | "unsigned int" => "u32",
        "u64" | "uint64_t" | "unsigned long long" => "u64",
        "usize" | "size_t" => "size",
        "f32" | "float" => "f32",
        other => other,
    }
    .into()
}

/// The functions of `text` whose parameter list is followed by one of `then`; `ty` takes the type out of a parameter.
fn functions(text: &str, then: &[char], ty: impl Fn(&str) -> String) -> Abi {
    const PREFIX: &str = "strata_hip_";
    let text = without_comments(text);
    let mut found = Abi::new();
    for (at, _) in text.match_indices(PREFIX) {
        let rest = &text[at..];
        let end = rest
            .find(|c: char| !c.is_ascii_alphanumeric() && c != '_')
            .unwrap_or(rest.len());
        let (name, rest) = rest.split_at(end);
        let Some((list, after)) = rest.strip_prefix('(').and_then(|r| r.split_once(')')) else {
            continue;
        };
        if !after.trim_start().starts_with(then) {
            continue;
        }
        let params = list
            .split(',')
            .map(str::trim)
            .filter(|p| !p.is_empty() && *p != "void")
            .map(|p| kind(&ty(p)))
            .collect();
        found.insert(name.to_owned(), params);
    }
    found
}

/// `name: c_int` declarations.
fn rust(text: &str) -> Abi {
    let start = text.find("extern \"C\" {").expect("extern block");
    let end = start + text[start..].find("\n}\n").expect("end of the block");
    functions(&text[start..end], &['-', ';'], |p| {
        p.split_once(':').map_or(p, |(_, t)| t).trim().to_owned()
    })
}

/// `const int name` definitions.
fn c(text: &str) -> Abi {
    functions(text, &['{'], |p| {
        let ty = p
            .rsplit_once(|c: char| c.is_whitespace() || c == '*')
            .map_or(p, |(t, _)| &p[..=t.len()]);
        ty.trim().trim_start_matches("const ").trim().to_owned()
    })
}

/// What is wrong with `defined` for the declarations `declared`, one line each.
fn differences(declared: &Abi, defined: &Abi, leftovers: bool) -> Vec<String> {
    let mut out = Vec::new();
    for (name, want) in declared {
        match defined.get(name) {
            None => out.push(format!("{name}: missing")),
            Some(have) if have.len() != want.len() => out.push(format!(
                "{name}: {} parameters, ffi.rs has {}",
                have.len(),
                want.len()
            )),
            Some(have) if have != want => {
                out.push(format!("{name}: {have:?}, ffi.rs has {want:?}"))
            }
            Some(_) => {}
        }
    }
    if leftovers {
        let left = defined.keys().filter(|n| !declared.contains_key(*n));
        out.extend(left.map(|n| format!("{n}: not in ffi.rs")));
    }
    out
}

fn read(name: &str) -> String {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../crates/strata-hip");
    std::fs::read_to_string(dir.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
}

fn declared() -> Abi {
    let text = read("src/ffi.rs");
    let abi = rust(&text);
    // a declaration the parser does not see would not be checked
    assert_eq!(abi.len(), text.matches("pub(crate) fn strata_hip_").count());
    assert!(abi.len() > 190, "{} declarations", abi.len());
    abi
}

// covers S11-R013
#[test]
fn the_stub_defines_every_function_of_the_ffi_and_no_other() {
    let wrong = differences(&declared(), &c(&read("hip/stub.c")), true);
    assert!(wrong.is_empty(), "hip/stub.c:\n{}", wrong.join("\n"));
}

// covers S11-R011
#[test]
fn the_kernels_define_every_function_of_the_ffi_with_its_parameters() {
    let text = ["kernels.hip", "blas.hip", "iq_kernels.cu", "native_mmvq.cu"]
        .map(|f| read(&format!("hip/{f}")))
        .join("\n");
    let wrong = differences(&declared(), &c(&text), false);
    assert!(wrong.is_empty(), "the kernels:\n{}", wrong.join("\n"));
}

#[test]
fn every_kind_of_difference_is_found() {
    let ffi = "extern \"C\" {\n    pub(crate) fn strata_hip_a(\n        p: *const f32, // w, x\n        n: c_int,\n    \
               ) -> c_int;\n    pub(crate) fn strata_hip_b() -> c_int;\n}\n";
    let check = |stub: &str| differences(&rust(ffi), &c(stub), true);
    let b = "int strata_hip_b(void) { return 1; }";
    let same =
        format!("/* strata_hip_c() {{ */ int strata_hip_a(const float* p, int n) {{ }}\n{b}");
    assert!(check(&same).is_empty(), "{:?}", check(&same));
    // `const float *p`, and a prototype is no definition
    let spaced = format!("int strata_hip_a(const float *p,\n  int n)\n{{ }}\n{b}");
    assert!(check(&spaced).is_empty(), "{:?}", check(&spaced));
    let prototype = format!("int strata_hip_a(const float* p, int n);\n{b}");
    assert_eq!(check(&prototype), ["strata_hip_a: missing"]);
    let short = format!("int strata_hip_a(const float* p) {{ }}\n{b}");
    assert_eq!(check(&short), ["strata_hip_a: 1 parameters, ffi.rs has 2"]);
    let other = format!("int strata_hip_a(const float* p, size_t n) {{ }}\n{b}");
    assert_eq!(check(&other).len(), 1);
    let more = format!("{same}\nint strata_hip_d(void) {{ }}");
    assert_eq!(check(&more), ["strata_hip_d: not in ffi.rs"]);
}
