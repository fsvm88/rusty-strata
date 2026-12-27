//! S11-R013: switching ROCm on or off in a reused target directory must replace the previous backend.

#[test]
fn kernel_archive_matches_the_selected_backend() {
    let archive = concat!(env!("OUT_DIR"), "/libstrata_hip_kernels.a");
    let output = std::process::Command::new("ar")
        .args(["t", archive])
        .output()
        .unwrap();
    assert!(output.status.success());
    let names = String::from_utf8(output.stdout).unwrap();
    assert_eq!(
        names.lines().any(|n| n == "stub.o"),
        cfg!(hip_backend_missing),
        "{names}"
    );
    assert_eq!(
        names.lines().any(|n| n == "kernels.hip.o"),
        cfg!(hip_backend),
        "{names}"
    );
}
