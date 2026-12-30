//! Compiles the kernels to SPIR-V and generates `shaders.rs`, a table of `(name, bytes)`:
//! - `shaders/*.comp` (GLSL) through `glslc` (the documented exception list of ADR 0061 and the kernels not yet ported);
//! - `shaders/rust` (Rust kernels) through rust-gpu's `spirv-builder` 0.11 (`cargo-gpu-install` installs its pinned
//!   nightly and codegen backend in `~/.cache/rust-gpu` on first use; ADR 0061 W0).
//!
//! Without `glslc` the GLSL table is empty (the crate still builds; `shader` answers `None`, like the HIP crate's
//! stub without `hipcc`). The Rust table is always required.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "a build script reports failure by panicking (ADR 0040)"
)]

use anyhow::Result;
use cargo_gpu_install::install::Install;
use cargo_gpu_install::spirv_builder::{Capability, ShaderPanicStrategy, SpirvMetadata};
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

fn glsl_shaders(out: &Path) {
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

fn rust_shaders(out: &Path) -> Result<()> {
    println!("cargo:rerun-if-changed=shaders/rust");
    let crate_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders/rust");
    let install = Install::from_shader_crate(crate_path.clone())
        .within_build_script()
        .run()?;
    let mut builder = install.to_spirv_builder(crate_path, "spirv-unknown-vulkan1.3");
    builder.build_script.defaults = true;
    builder.shader_panic_strategy = ShaderPanicStrategy::SilentExit;
    builder.spirv_metadata = SpirvMetadata::None;
    builder.multimodule = true;
    // Capabilities are crate-wide target features for every module; keep the list to what any Rust kernel in this
    // crate needs (W0: subgroup and cooperative-matrix features when the first kernel needs them; integer dot is a
    // GLSL exception because rust-gpu 0.11's linker cannot lower OpSDot).
    for c in [
        Capability::Float16,
        Capability::Float64,
        Capability::GroupNonUniform,
        Capability::GroupNonUniformArithmetic,
        Capability::GroupNonUniformBallot,
        Capability::GroupNonUniformShuffle,
        Capability::GroupNonUniformShuffleRelative,
        Capability::GroupNonUniformVote,
    ] {
        builder.capabilities.push(c);
    }
    let compile_result = builder.build()?;
    let modules = compile_result.module.unwrap_multi();
    let mut table = String::from(
        "#[allow(missing_docs)]\npub static RUST_SHADERS: &[(&str, &str, &[u8])] = &[\n",
    );
    for (name, path) in modules {
        let path = path.to_str().expect("shader path");
        table.push_str(&format!(
            "    ({name:?}, {name:?}, include_bytes!({path:?})),\n"
        ));
    }
    table.push_str("];\n");
    std::fs::write(out.join("shaders_rust.rs"), table).expect("write shaders_rust.rs");
    Ok(())
}

fn main() -> Result<()> {
    println!("cargo:rerun-if-changed=build.rs");
    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR"));
    glsl_shaders(&out);
    rust_shaders(&out)?;
    Ok(())
}
