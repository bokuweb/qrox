use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rustc-check-cfg=cfg(qrox_blood)");
    println!("cargo:rerun-if-env-changed=QROX_BLOOD");
    println!("cargo:rerun-if-changed=blood");
    if env::var("QROX_BLOOD").as_deref() != Ok("1") {
        return;
    }
    assert_eq!(
        env::var("HOST"),
        env::var("TARGET"),
        "Blood needs a native build"
    );
    let dir = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let status = Command::new("blood")
        .current_dir("blood")
        .args([
            "build",
            "qrox_gdn",
            "--release",
            "--emit",
            "staticlib",
            "-o",
        ])
        .arg(dir.join("libqrox_template.a"))
        .status()
        .expect("QROX_BLOOD=1 requires blood on PATH");
    assert!(status.success(), "Blood static library build failed");
    println!("cargo:rustc-link-search=native={}", dir.display());
    println!("cargo:rustc-cfg=qrox_blood");
}
