use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn extract_schema_hash(header_path: &Path) -> u64 {
    let text = fs::read_to_string(header_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", header_path.display()));
    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("#define META_FLOW_ARENA_SCHEMA_HASH") {
            let hex = rest
                .trim()
                .trim_start_matches("UINT64_C(")
                .trim_end_matches(')')
                .trim()
                .trim_start_matches("0x")
                .trim_start_matches("0X");
            return u64::from_str_radix(hex, 16).unwrap_or_else(|e| {
                panic!("failed to parse META_FLOW_ARENA_SCHEMA_HASH from '{trimmed}': {e}")
            });
        }
    }
    panic!("META_FLOW_ARENA_SCHEMA_HASH not found in {}", header_path.display());
}

fn main() {
    let watches = [
        "csrc/meta_ring0.c",
        "csrc/meta_wire.c",
        "include/meta_ring0.h",
        "include/meta_flow_arena.h",
        "include/meta_flow_gate.h",
        "include/meta_schema_hash.h",
        "spec/meta_arena.fspec",
        "spec/meta_gate_a.fasm",
        "spec/meta_gate_b.fasm",
    ];
    for p in watches {
        println!("cargo:rerun-if-changed={p}");
    }
    println!("cargo:rerun-if-env-changed=CC");
    println!("cargo:rerun-if-env-changed=AR");
    println!("cargo:rerun-if-env-changed=FLOW_DIR");

    let flow_dir = PathBuf::from(env::var("FLOW_DIR").unwrap_or_else(|_| "../FLOW".to_string()));
    let flow_core = flow_dir.join("core");
    let flow_sdk = flow_dir.join("sdk");
    for h in [flow_core.join("flow.h"), flow_core.join("searu.h")] {
        println!("cargo:rerun-if-changed={}", h.display());
        assert!(h.exists(), "required FLOW header missing: {}", h.display());
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR missing"));
    let schema_hash = extract_schema_hash(Path::new("include/meta_flow_arena.h"));
    fs::write(
        out_dir.join("meta_flow_const.rs"),
        format!("pub const META_EXPECTED_SCHEMA_HASH: u64 = 0x{schema_hash:016X};\n"),
    )
    .expect("failed to write meta_flow_const.rs");

    let cc = env::var("CC").unwrap_or_else(|_| "clang".to_string());
    let ar = env::var("AR").unwrap_or_else(|_| "ar".to_string());
    let ring0_obj = out_dir.join("meta_ring0.o");
    let wire_obj = out_dir.join("meta_wire.o");
    for (src, obj) in [
        ("csrc/meta_ring0.c", &ring0_obj),
        ("csrc/meta_wire.c", &wire_obj),
    ] {
        let status = Command::new(&cc)
            .args([
                "-std=c17",
                "-O3",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wpedantic",
                "-Wconversion",
                "-fPIC",
                "-Iinclude",
            ])
            .arg(format!("-I{}", flow_core.display()))
            .arg(format!("-I{}", flow_sdk.display()))
            .args(["-c", src, "-o"])
            .arg(obj)
            .status()
            .unwrap_or_else(|e| panic!("failed to spawn C compiler '{cc}': {e}"));
        assert!(status.success(), "{src} compilation failed: {status}");
    }

    let archive = out_dir.join("libmeta_core.a");
    if archive.exists() {
        let _ = fs::remove_file(&archive);
    }
    let ar_status = Command::new(&ar)
        .arg("rcs")
        .arg(&archive)
        .arg(&ring0_obj)
        .arg(&wire_obj)
        .status()
        .unwrap_or_else(|e| panic!("failed to spawn archiver '{ar}': {e}"));
    assert!(ar_status.success(), "ar failed: {ar_status}");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=meta_core");
}
