//! Compiles the HIP kernels with the ROCm `hipcc` for the local GPU architecture.
//!
//! Without `hipcc` the crate builds a stub (`hip_backend_missing`): the API still exists and returns
//! [`strata_hip::HipError::Missing`], so the workspace builds on machines without ROCm.
//!
//! `STRATA_HIP_ARCH` overrides the offload architecture (default: the first `gfx` name in `rocminfo`, else `gfx1201`).
//! `ROCM_PATH`/`HIP_PATH` override `/opt/rocm`.

#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "a build script reports failure by panicking (ADR 0040)"
)]

use std::env;
use std::path::PathBuf;
use std::process::Command;

fn rocm() -> PathBuf {
    env::var_os("ROCM_PATH")
        .or_else(|| env::var_os("HIP_PATH"))
        .map_or_else(|| PathBuf::from("/opt/rocm"), PathBuf::from)
}

fn arch() -> String {
    if let Some(a) = env::var_os("STRATA_HIP_ARCH") {
        let a = a.to_string_lossy().into_owned();
        // The value becomes one `--offload-arch=` argument, not a shell word, but a typo (or a path) must fail here with
        // its name in the message instead of inside hipcc's output.
        let ok = a.strip_prefix("gfx").is_some_and(|rest| {
            !rest.is_empty() && rest.chars().all(|c| c.is_ascii_alphanumeric())
        });
        assert!(
            ok,
            "STRATA_HIP_ARCH={a:?} is not a gfx architecture name (for example gfx1201)"
        );
        return a;
    }
    // The first gfx name rocminfo reports (the CPU agent is listed first and has no gfx name).
    if let Ok(out) = Command::new(rocm().join("bin/rocminfo")).output() {
        let text = String::from_utf8_lossy(&out.stdout);
        for word in text.split_whitespace() {
            if word.starts_with("gfx")
                && word.len() > 3
                && word[3..].starts_with(|c: char| c.is_ascii_digit())
            {
                return word.trim().to_owned();
            }
        }
    }
    "gfx1201".to_owned()
}

fn main() {
    println!("cargo:rustc-check-cfg=cfg(hip_backend)");
    println!("cargo:rustc-check-cfg=cfg(hip_backend_missing)");
    println!("cargo:rerun-if-changed=hip");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=STRATA_HIP_ARCH");
    println!("cargo:rerun-if-env-changed=ROCM_PATH");
    println!("cargo:rerun-if-env-changed=HIP_PATH");
    let root = rocm();
    let hipcc = root.join("bin/hipcc");
    if !hipcc.exists() {
        // A set-but-wrong ROCM_PATH/HIP_PATH used to build the stub silently: say which variable named the missing
        // tool, so a typo is not mistaken for "no ROCm installed".
        if let Some(var) = env::var_os("ROCM_PATH")
            .map(|_| "ROCM_PATH")
            .or_else(|| env::var_os("HIP_PATH").map(|_| "HIP_PATH"))
        {
            println!(
                "cargo:warning={var} is set but {} does not exist: building the stub HIP backend (every device call returns HipError::Missing)",
                hipcc.display()
            );
        }
        let out = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
        let obj = out.join("stub.o");
        let status = Command::new("cc")
            .args(["-O2", "-c", "hip/stub.c", "-o"])
            .arg(&obj)
            .status()
            .expect("cc for the HIP stub");
        assert!(status.success(), "cc failed for hip/stub.c");
        let lib = out.join("libstrata_hip_kernels.a");
        let _ = std::fs::remove_file(&lib);
        assert!(
            Command::new("ar")
                .arg("crs")
                .arg(&lib)
                .arg(&obj)
                .status()
                .expect("ar")
                .success(),
            "ar failed for the HIP stub"
        );
        println!("cargo:rustc-link-search=native={}", out.display());
        println!("cargo:rustc-link-lib=static=strata_hip_kernels");
        println!("cargo:rustc-cfg=hip_backend_missing");
        return;
    }
    let out = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let arch = arch();
    let sources = ["native_mmvq.cu", "iq_kernels.cu", "kernels.hip", "blas.hip"];
    let mut objects = Vec::new();
    for src in sources {
        let obj = out.join(format!("{src}.o"));
        let mut cmd = Command::new(&hipcc);
        cmd.args([
            format!("--rocm-path={}", root.display()).as_str(),
            &format!(
                "--rocm-device-lib-path={}",
                root.join("amdgcn/bitcode").display()
            ),
            "-O3",
            "-std=c++20",
            // The exact kernels (kernels.hip) reproduce the CPU's operation by operation: a product is rounded before
            // the add that follows it unless the code asks for `fmaf`. hipcc's default contracts `a * b + c` into an
            // fma even through `__fmul_rn`/`__fadd_rn`, which changes the last bit (the vendored upstream kernels keep
            // their own flags: they are tolerance-bounded).
            if src == "kernels.hip" {
                "-ffp-contract=off"
            } else {
                "-O3"
            },
            &format!("--offload-arch={arch}"),
            "-fPIC",
            "-DSTRATA_USE_HIP=1",
            "-D__HIP_PLATFORM_AMD__=1",
            "-D__HIP_ROCclr__=1",
        ]);
        if src == "blas.hip" {
            // no compatibility shims: the hipBLASLt headers conflict with them
        } else {
            cmd.args([
                "-I",
                "hip/ggml",
                "-I",
                "hip/include",
                "-I",
                "hip/include/strata/hip_compat",
                "-I",
                "hip",
                "-include",
                "hip/include/strata/hip_compat/cuda_runtime.h",
            ]);
        }
        cmd.args(["-c", &format!("hip/{src}"), "-o"]);
        cmd.arg(&obj);
        let status = cmd
            .status()
            .unwrap_or_else(|e| panic!("cannot run {}: {e}", hipcc.display()));
        if !status.success() {
            panic!("hipcc failed for hip/{src} (arch {arch})");
        }
        objects.push(obj);
    }
    let lib = out.join("libstrata_hip_kernels.a");
    let mut ar = Command::new("ar");
    ar.arg("crs").arg(&lib);
    for o in &objects {
        ar.arg(o);
    }
    assert!(ar.status().expect("ar").success(), "ar failed");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=strata_hip_kernels");
    println!(
        "cargo:rustc-link-search=native={}",
        root.join("lib").display()
    );
    println!("cargo:rustc-link-lib=dylib=amdhip64");
    // the prefill GEMM (ADR 0030) calls rocBLAS, part of the same ROCm install
    println!("cargo:rustc-link-lib=dylib=rocblas");
    println!("cargo:rustc-link-lib=dylib=hipblaslt");
    println!("cargo:rustc-link-lib=dylib=stdc++");
    println!("cargo:rustc-link-lib=dylib=m");
    println!("cargo:rustc-cfg=hip_backend");
}
