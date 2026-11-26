//! Compiles `shaders/*.comp` (GLSL) to SPIR-V with `glslc` and generates `shaders.rs`, a table of `(name, bytes)`. Without `glslc` the table is
//! empty (the crate still builds; `shader` answers `None`, like the HIP crate's stub without `hipcc`).
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "a build script reports failure by panicking (ADR 0040)"
)]

use std::path::{Path, PathBuf};
use std::process::Command;

fn glslc() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("GLSLC") {
        return Some(PathBuf::from(p));
    }
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path)
        .map(|d| d.join("glslc"))
        .find(|p| p.exists())
}

fn main() {
    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR"));
    let dir = Path::new("shaders");
    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-env-changed=GLSLC");
    let mut table =
        String::from("#[allow(missing_docs)]\npub static SHADERS: &[(&str, &[u8])] = &[\n");
    if let Some(glslc) = glslc() {
        let mut names: Vec<_> = std::fs::read_dir(dir)
            .map(|d| d.filter_map(Result::ok).map(|e| e.path()).collect())
            .unwrap_or_default();
        names.sort();
        for src in names {
            if src.extension().and_then(|e| e.to_str()) != Some("comp") {
                continue;
            }
            let stem = src
                .file_stem()
                .and_then(|s| s.to_str())
                .expect("shader name")
                .to_owned();
            let spv = out.join(format!("{stem}.spv"));
            let status = Command::new(&glslc)
                .args(["--target-env=vulkan1.3", "-O", "-o"])
                .arg(&spv)
                .arg(&src)
                .status()
                .expect("run glslc");
            assert!(status.success(), "glslc failed for {}", src.display());
            table.push_str(&format!(
                "    (\"{stem}\", include_bytes!(concat!(env!(\"OUT_DIR\"), \"/{stem}.spv\"))),\n"
            ));
        }
    }
    table.push_str("];\n");
    std::fs::write(out.join("shaders.rs"), table).expect("write shaders.rs");
}
