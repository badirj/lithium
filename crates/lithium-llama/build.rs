//! Builds llama.cpp and the C++ shim with CMake and links them statically.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::{env, fs};

fn main() {
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let llama = manifest.join("../../third_party/llama.cpp");
    assert!(
        llama.join("CMakeLists.txt").exists(),
        "llama.cpp is missing. Run: git submodule update --init --depth 1"
    );
    println!("cargo:rerun-if-changed=native");
    println!("cargo:rerun-if-changed=build.rs");
    println!(
        "cargo:rerun-if-changed={}",
        llama.join("include/llama.h").display()
    );
    for v in ["LITHIUM_ARM_ARCH", "ANDROID_NDK_HOME", "CMAKE_GENERATOR"] {
        println!("cargo:rerun-if-env-changed={v}");
    }

    let os = env::var("CARGO_CFG_TARGET_OS").unwrap();
    let vendor = env::var("CARGO_CFG_TARGET_VENDOR").unwrap();
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    let abi = env::var("CARGO_CFG_TARGET_ENV").unwrap();
    let abi_kind = env::var("CARGO_CFG_TARGET_ABI").unwrap_or_default();
    let on = |f: &str| env::var_os(format!("CARGO_FEATURE_{f}")).is_some();
    let flag = |b: bool| if b { "ON" } else { "OFF" };
    let apple = vendor == "apple";
    let metal = apple && !on("NO_METAL");

    let mut c = cmake::Config::new("native");
    // Always optimised: a debug ggml is unusably slow and says nothing about Lithium.
    c.profile("Release")
        .define("LITHIUM_LLAMA_DIR", &llama)
        .define("GGML_NATIVE", flag(on("NATIVE")))
        .define("GGML_OPENMP", "OFF")
        .define("GGML_VULKAN", flag(on("VULKAN")))
        .define("GGML_METAL", flag(metal))
        .define("GGML_BLAS", flag(apple))
        .define("GGML_CCACHE", "ON")
        .build_target("lithium_shim");
    if arch == "aarch64" && !apple && !on("NATIVE") {
        // Dot-product instructions are the largest single win on ARM and present on phones since
        // about 2018. lithium-core checks for them before it loads a model.
        let isa =
            env::var("LITHIUM_ARM_ARCH").unwrap_or_else(|_| "armv8.2-a+dotprod+fp16".to_owned());
        c.define("GGML_CPU_ARM_ARCH", isa);
    }
    if os == "android" {
        let ndk = env::var("ANDROID_NDK_HOME").expect("ANDROID_NDK_HOME must point to the NDK");
        let android_abi = match arch.as_str() {
            "aarch64" => "arm64-v8a",
            "x86_64" => "x86_64",
            a => panic!("unsupported Android architecture {a}"),
        };
        if arch == "x86_64" {
            // For emulators, which offer no more than the ABI guarantees: SSE 4.2.
            for f in ["AVX", "AVX2", "FMA", "F16C", "BMI2"] {
                c.define(format!("GGML_{f}"), "OFF");
            }
        }
        c.define(
            "CMAKE_TOOLCHAIN_FILE",
            Path::new(&ndk).join("build/cmake/android.toolchain.cmake"),
        )
        .define("ANDROID_ABI", android_abi)
        .define("ANDROID_PLATFORM", "android-28")
        .define("ANDROID_STL", "c++_static");
    }
    if os == "windows" {
        c.define("GGML_WIN_VER", "0x0A00");
    }
    if abi == "msvc" {
        // The cmake crate replaces these flags with its own, which have no optimisation at all.
        let features = env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default();
        let (flag, name) = if features.split(',').any(|f| f == "crt-static") {
            ("/MT", "MultiThreaded")
        } else {
            ("/MD", "MultiThreadedDLL")
        };
        let release = format!("{flag} /O2 /Ob2 /DNDEBUG");
        c.define("CMAKE_C_FLAGS_RELEASE", &release)
            .define("CMAKE_CXX_FLAGS_RELEASE", &release)
            .define("CMAKE_MSVC_RUNTIME_LIBRARY", name);
    }
    let build = c.build().join("build");

    // ggml drops the `lib` prefix on Windows, which rustc needs to find an archive.
    let lib_dir = PathBuf::from(env::var("OUT_DIR").unwrap()).join("lithium-libs");
    let _ = fs::remove_dir_all(&lib_dir);
    fs::create_dir_all(&lib_dir).unwrap();
    let mut found = Vec::new();
    collect(&build, &lib_dir, &mut found);
    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    // Dependents first, for linkers that resolve archives in order.
    for name in [
        "lithium_shim",
        "llama",
        "ggml",
        "ggml-cpu",
        "ggml-metal",
        "ggml-blas",
        "ggml-vulkan",
        "ggml-base",
    ] {
        if found.iter().any(|f| f == name) {
            println!("cargo:rustc-link-lib=static={name}");
        }
    }

    match os.as_str() {
        "windows" => {
            println!("cargo:rustc-link-lib=advapi32");
            if abi != "msvc" {
                println!("cargo:rustc-link-lib=c++");
            }
        }
        "android" => {
            println!("cargo:rustc-link-lib=c++_static");
            println!("cargo:rustc-link-lib=c++abi");
            println!("cargo:rustc-link-lib=log");
        }
        _ if apple => {
            println!("cargo:rustc-link-lib=c++");
            println!("cargo:rustc-link-lib=framework=Accelerate");
            println!("cargo:rustc-link-lib=framework=Foundation");
            if metal {
                println!("cargo:rustc-link-lib=framework=Metal");
                println!("cargo:rustc-link-lib=framework=MetalKit");
                // ggml-metal asks for the system version at run time (`@available`). The function
                // behind it is in clang's runtime library, which rustc does not link.
                let out = Command::new("xcrun")
                    .args(["clang", "--print-resource-dir"])
                    .output()
                    .expect("xcrun clang --print-resource-dir");
                let dir = String::from_utf8(out.stdout).unwrap();
                println!("cargo:rustc-link-search=native={}/lib/darwin", dir.trim());
                let rt = match (os.as_str(), abi_kind.as_str()) {
                    ("ios", "sim") => "iossim",
                    ("ios", _) => "ios",
                    _ => "osx",
                };
                println!("cargo:rustc-link-lib=clang_rt.{rt}");
            }
        }
        _ => println!("cargo:rustc-link-lib=stdc++"),
    }
    if on("VULKAN") {
        let name = if os == "windows" {
            "vulkan-1"
        } else {
            "vulkan"
        };
        println!("cargo:rustc-link-lib={name}");
    }
}

fn collect(dir: &Path, out: &Path, found: &mut Vec<String>) {
    for entry in fs::read_dir(dir).unwrap().flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect(&path, out, found);
            continue;
        }
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
        if ext != "a" && ext != "lib" {
            continue;
        }
        let stem = path.file_stem().unwrap().to_str().unwrap();
        let name = stem.strip_prefix("lib").unwrap_or(stem).to_owned();
        let file = if ext == "a" {
            format!("lib{name}.a")
        } else {
            format!("{name}.lib")
        };
        fs::copy(&path, out.join(file)).unwrap();
        found.push(name);
    }
}
