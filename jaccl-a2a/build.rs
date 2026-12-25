use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let csrc_dir = manifest_dir.join("csrc");

    let sources = [
        "jaccl_a2a/rdma.cpp",
        "jaccl_a2a/tcp.cpp",
        "jaccl_a2a/mesh.cpp",
        "jaccl_a2a/c_api.cpp",
    ];

    println!("cargo:rerun-if-changed=csrc/jaccl_a2a");

    let mut objs = Vec::new();
    for src in &sources {
        let src_path = csrc_dir.join(src);
        let obj_name = src.replace('/', "_").replace(".cpp", ".o");
        let obj_path = out_dir.join(obj_name);

        let status = Command::new("xcrun")
            .args([
                "clang++",
                "-std=c++20",
                "-O3",
                "-fPIC",
                "-fvisibility=hidden",
                "-fvisibility-inlines-hidden",
                "-DNDEBUG",
                "-I",
                csrc_dir.to_str().unwrap(),
                "-c",
                src_path.to_str().unwrap(),
                "-o",
                obj_path.to_str().unwrap(),
            ])
            .status()
            .expect("failed to launch xcrun clang++");
        assert!(status.success(), "clang++ failed compiling {src}");
        objs.push(obj_path);
    }

    let lib_path = out_dir.join("libjaccl_a2a.a");
    let mut ar_cmd = Command::new("ar");
    ar_cmd.arg("rcs").arg(&lib_path);
    for obj in &objs {
        ar_cmd.arg(obj);
    }
    let status = ar_cmd.status().expect("failed to launch ar");
    assert!(status.success(), "ar failed archiving libjaccl_a2a.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=jaccl_a2a");
    println!("cargo:rustc-link-lib=c++");
}
