use std::process::Command;

#[test]
fn unknown_codegen_option_exits_with_usage_error() {
    let output = Command::new(env!("CARGO_BIN_EXE_xtask"))
        .args(["codegen", "--chek"])
        .output()
        .expect("xtask process must start");

    assert!(!output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("usage: cargo xtask codegen [--check]")
    );
}
