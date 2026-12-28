use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn find_glslc() -> Option<PathBuf> {
    for var in ["VULKAN_GLSLC_EXECUTABLE", "Vulkan_GLSLC_EXECUTABLE"] {
        if let Ok(p) = env::var(var) {
            let pb = PathBuf::from(p);
            if pb.is_file() {
                return Some(pb);
            }
        }
    }
    if let Ok(out) = Command::new("which").arg("glslc").output()
        && out.status.success()
    {
        let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if !s.is_empty() {
            return Some(PathBuf::from(s));
        }
    }
    for cand in ["/usr/bin/glslc", "/usr/local/bin/glslc"] {
        let pb = PathBuf::from(cand);
        if pb.is_file() {
            return Some(pb);
        }
    }
    None
}

fn is_companion_lib(name: &str, target_os: &str) -> bool {
    let prefixes = ["libllama", "libmtmd", "libggml"];
    if !prefixes.iter().any(|p| name.starts_with(p)) {
        return false;
    }
    if target_os == "macos" {
        name.ends_with(".dylib") || name.contains(".dylib")
    } else {
        name.ends_with(".so") || name.contains(".so.")
    }
}

fn walk_collect_libs(dir: &Path, target_os: &str, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_dir() {
            walk_collect_libs(&path, target_os, out);
        } else if let Some(name) = path.file_name().and_then(|n| n.to_str())
            && is_companion_lib(name, target_os)
        {
            out.push(path);
        }
    }
}

fn emit_link_search_dirs(dirs: &[PathBuf]) {
    let mut seen = std::collections::BTreeSet::new();
    for p in dirs {
        if let Some(parent) = p.parent()
            && seen.insert(parent.to_path_buf())
        {
            println!("cargo:rustc-link-search=native={}", parent.display());
        }
    }
}

fn cargo_profile_dir(out_dir: &Path) -> Option<PathBuf> {
    // OUT_DIR is `<target>/<triple?>/<profile>/build/<pkg>/<hash>/out` (or `<pkg>-<hash>/out`).
    // Walk up until we find the directory named `build`, and return its parent.
    let mut cur = out_dir;
    while let Some(parent) = cur.parent() {
        if cur.file_name().and_then(|n| n.to_str()) == Some("build") {
            return Some(parent.to_path_buf());
        }
        cur = parent;
    }
    None
}

fn copy_companion_libs(libs: &[PathBuf], profile_dir: &Path, target_os: &str) {
    let mut copied_names = std::collections::BTreeSet::new();
    for src in libs {
        let Some(name) = src.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        // Avoid duplicate names (prefer first found, and skip cmake install/staging duplicates).
        if !copied_names.insert(name.to_string()) {
            continue;
        }
        let dst = profile_dir.join(name);
        if target_os == "android" {
            // Android jniLibs forbids symlinks and unversioned .so names are expected.
            if let Ok(real) = fs::canonicalize(src) {
                let _ = fs::remove_file(&dst);
                let _ = fs::copy(&real, &dst);
            }
        } else {
            let Ok(meta) = fs::symlink_metadata(src) else {
                continue;
            };
            let _ = fs::remove_file(&dst);
            if meta.file_type().is_symlink() {
                if let Ok(target) = fs::read_link(src) {
                    #[cfg(unix)]
                    let _ = std::os::unix::fs::symlink(&target, &dst);
                    #[cfg(not(unix))]
                    let _ = fs::copy(src, &dst);
                }
            } else {
                let _ = fs::copy(src, &dst);
            }
        }
    }
}

fn try_prebuilt_llama(
    manifest_dir: &Path,
    target_os: &str,
    target_arch: &str,
    profile_dir: Option<&Path>,
) -> Option<PathBuf> {
    let raw = env::var("LLAMA_CPP_PREBUILT_DIR").ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let prebuilt_dir = PathBuf::from(trimmed).canonicalize().unwrap_or_else(|e| {
        panic!("LLAMA_CPP_PREBUILT_DIR='{trimmed}' is not accessible: {e}")
    });

    // Skip if prebuilt artifact targets a different OS/arch (e.g. host vs cross-compile).
    let target_stamp = prebuilt_dir.join("target.txt");
    println!("cargo:rerun-if-changed={}", target_stamp.display());
    if let Ok(stamped_target) = fs::read_to_string(&target_stamp) {
        let expected = format!("{target_os}-{target_arch}");
        let actual = stamped_target.trim();
        if !actual.is_empty() && actual != expected {
            println!(
                "cargo:warning=ignoring LLAMA_CPP_PREBUILT_DIR={} (built for {actual}, need {expected})",
                prebuilt_dir.display()
            );
            return None;
        }
    }

    let lib_dir = prebuilt_dir.join("lib");
    assert!(
        lib_dir.is_dir(),
        "LLAMA_CPP_PREBUILT_DIR={} is missing lib/",
        prebuilt_dir.display()
    );
    for rel in ["include/llama.h", "ggml/include/ggml-backend.h", "tools/mtmd/mtmd.h"] {
        assert!(
            prebuilt_dir.join(rel).is_file(),
            "LLAMA_CPP_PREBUILT_DIR={} is missing {rel}",
            prebuilt_dir.display()
        );
    }

    // Guard against ABI drift when the third_party/llama.cpp submodule is checked out.
    let commit_file = prebuilt_dir.join("commit.txt");
    println!("cargo:rerun-if-changed={}", commit_file.display());
    let submodule_dir = manifest_dir.join("../../third_party/llama.cpp");
    if let Ok(prebuilt_commit) = fs::read_to_string(&commit_file) {
        let prebuilt_commit = prebuilt_commit.trim();
        if !prebuilt_commit.is_empty() && submodule_dir.join(".git").exists() {
            if let Ok(out) = Command::new("git")
                .args(["-c", "safe.directory=*", "-C"])
                .arg(&submodule_dir)
                .args(["rev-parse", "HEAD"])
                .output()
                && out.status.success()
            {
                let sub_commit = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if !sub_commit.is_empty() && sub_commit != prebuilt_commit {
                    panic!(
                        "LLAMA_CPP_PREBUILT_DIR commit ({prebuilt_commit}) does not match \
                         third_party/llama.cpp ({sub_commit}); update LLAMA_CPP_COMMIT in the Containerfile"
                    );
                }
            }
        }
    }

    let mut libs = Vec::new();
    walk_collect_libs(&lib_dir, target_os, &mut libs);
    assert!(
        !libs.is_empty(),
        "no llama/mtmd/ggml libraries found under {}",
        lib_dir.display()
    );
    emit_link_search_dirs(&libs);
    if let Some(pd) = profile_dir {
        copy_companion_libs(&libs, pd, target_os);
        println!("cargo:rustc-link-search=native={}", pd.display());
    }
    Some(prebuilt_dir)
}

fn main() {
    println!("cargo:rerun-if-env-changed=LLAMA_CPP_DIR");
    println!("cargo:rerun-if-env-changed=LLAMA_CPP_PREBUILT_DIR");
    println!("cargo:rerun-if-env-changed=VULKAN_GLSLC_EXECUTABLE");
    println!("cargo:rerun-if-env-changed=Vulkan_GLSLC_EXECUTABLE");
    println!("cargo:rerun-if-changed=shim/lumen_llama_shim.h");
    println!("cargo:rerun-if-changed=shim/lumen_llama_shim.cpp");

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let profile_dir = cargo_profile_dir(&out_dir);

    let headers_root = if let Some(prebuilt) =
        try_prebuilt_llama(&manifest_dir, &target_os, &target_arch, profile_dir.as_deref())
    {
        prebuilt
    } else {
        let llama_dir = if let Ok(p) = env::var("LLAMA_CPP_DIR") {
            PathBuf::from(p)
        } else {
            manifest_dir.join("../../third_party/llama.cpp")
        };
        let llama_dir = llama_dir.canonicalize().unwrap_or_else(|e| {
            panic!(
                "llama.cpp source directory not found at {}: {e}",
                llama_dir.display()
            )
        });
        if !llama_dir.join("CMakeLists.txt").is_file() {
            panic!(
                "llama.cpp source directory at {} is missing CMakeLists.txt \
                 (initialize submodules with: git submodule update --init --recursive)",
                llama_dir.display()
            );
        }

        let use_vulkan = env::var_os("CARGO_FEATURE_VULKAN").is_some()
            && env::var_os("CARGO_FEATURE_CPU_ONLY").is_none()
            && target_os != "macos";
        let use_metal = env::var_os("CARGO_FEATURE_METAL").is_some()
            && env::var_os("CARGO_FEATURE_CPU_ONLY").is_none()
            && target_os == "macos";

        let backend_tag = if use_vulkan {
            "vulkan"
        } else if use_metal {
            "metal"
        } else {
            "cpu"
        };
        // Share one Release CMake build dir across debug/release/test/expand for each
        // (target_os, target_arch, backend) so llama.cpp is only built once per target.
        let target_root = profile_dir
            .as_ref()
            .and_then(|p| p.parent())
            .map(Path::to_path_buf);
        let shared_cmake_out = target_root
            .as_ref()
            .map(|p| p.join(format!("llama-cpp-{target_os}-{target_arch}-{backend_tag}")))
            .unwrap_or_else(|| out_dir.clone());
        let _ = fs::create_dir_all(&shared_cmake_out);

        let mut cfg = cmake::Config::new(&llama_dir);
        cfg.out_dir(&shared_cmake_out)
            .profile("Release")
            .define("BUILD_SHARED_LIBS", "ON")
            .define("GGML_BACKEND_DL", "ON")
            .define("GGML_CPU_ALL_VARIANTS", "ON")
            .define("GGML_NATIVE", "OFF")
            .define("GGML_OPENMP", "OFF")
            .define("GGML_LLAMAFILE", "OFF")
            .define("LLAMA_BUILD_TESTS", "OFF")
            .define("LLAMA_BUILD_EXAMPLES", "OFF")
            .define("LLAMA_BUILD_SERVER", "OFF")
            .define("LLAMA_BUILD_TOOLS", "ON")
            .define("LLAMA_BUILD_COMMON", "ON")
            .define("LLAMA_CURL", "OFF")
            .define("CMAKE_POSITION_INDEPENDENT_CODE", "ON")
            .build_target("mtmd");

        if env::var_os("CMAKE_GENERATOR").is_none()
            && Command::new("ninja")
                .arg("--version")
                .output()
                .is_ok_and(|o| o.status.success())
        {
            cfg.generator("Ninja");
        }

        if target_os == "android" {
            let ndk = env::var("ANDROID_NDK_HOME")
                .or_else(|_| env::var("ANDROID_NDK_ROOT"))
                .or_else(|_| env::var("NDK_HOME"))
                .expect("ANDROID_NDK_HOME must be set when building lumen-ml-llama for Android");
            let toolchain = PathBuf::from(&ndk).join("build/cmake/android.toolchain.cmake");
            let abi = match target_arch.as_str() {
                "aarch64" => "arm64-v8a",
                "arm" => "armeabi-v7a",
                "x86_64" => "x86_64",
                "x86" => "x86",
                other => panic!("unsupported Android arch: {other}"),
            };
            let platform =
                env::var("ANDROID_PLATFORM").unwrap_or_else(|_| "android-29".to_string());
            cfg.define("CMAKE_TOOLCHAIN_FILE", toolchain)
                .define("ANDROID_ABI", abi)
                .define("ANDROID_PLATFORM", platform)
                .define("ANDROID_STL", "c++_shared");
        }

        if use_vulkan {
            cfg.define("GGML_VULKAN", "ON");
            if let Some(glslc) = find_glslc() {
                cfg.define("Vulkan_GLSLC_EXECUTABLE", glslc);
            }
            // Android NDK omits C++ vulkan.hpp headers. Copy only vulkan/ and vk_video/
            // into an isolated include dir so host /usr/include never shadows NDK sysroot headers.
            if target_os == "android" {
                let vk_inc = shared_cmake_out.join("vulkan-inc");
                let mut has_vk_hpp = vk_inc.join("vulkan/vulkan.hpp").is_file();
                if !has_vk_hpp {
                    for base in ["/usr/include", "/usr/local/include"] {
                        let src_vk = Path::new(base).join("vulkan");
                        if src_vk.join("vulkan.hpp").is_file() {
                            let dst_vk = vk_inc.join("vulkan");
                            let _ = fs::create_dir_all(&dst_vk);
                            if let Ok(entries) = fs::read_dir(&src_vk) {
                                for e in entries.flatten() {
                                    if e.file_type().is_ok_and(|t| t.is_file()) {
                                        let _ = fs::copy(e.path(), dst_vk.join(e.file_name()));
                                    }
                                }
                            }
                            let src_vid = Path::new(base).join("vk_video");
                            if src_vid.is_dir() {
                                let dst_vid = vk_inc.join("vk_video");
                                let _ = fs::create_dir_all(&dst_vid);
                                if let Ok(entries) = fs::read_dir(&src_vid) {
                                    for e in entries.flatten() {
                                        if e.file_type().is_ok_and(|t| t.is_file()) {
                                            let _ = fs::copy(e.path(), dst_vid.join(e.file_name()));
                                        }
                                    }
                                }
                            }
                            has_vk_hpp = dst_vk.join("vulkan.hpp").is_file();
                            break;
                        }
                    }
                }
                if has_vk_hpp {
                    cfg.cxxflag(format!("-I{}", vk_inc.display()));
                    cfg.cflag(format!("-I{}", vk_inc.display()));
                }
            }
        } else {
            cfg.define("GGML_VULKAN", "OFF");
        }

        if use_metal {
            cfg.define("GGML_METAL", "ON");
        } else if target_os == "macos" {
            cfg.define("GGML_METAL", "OFF");
        }

        let dst = cfg.build();
        let build_dir = shared_cmake_out.join("build");

        let mut libs = Vec::new();
        walk_collect_libs(&build_dir, &target_os, &mut libs);
        if libs.is_empty() {
            walk_collect_libs(&dst, &target_os, &mut libs);
        }
        emit_link_search_dirs(&libs);

        if let Some(ref pd) = profile_dir {
            copy_companion_libs(&libs, pd, &target_os);
            println!("cargo:rustc-link-search=native={}", pd.display());
        }

        llama_dir
    };

    // Compile the thin C++ shim against llama.cpp & mtmd headers.
    let mut shim = cc::Build::new();
    shim.cpp(true)
        .std("c++17")
        .pic(true)
        .file(manifest_dir.join("shim/lumen_llama_shim.cpp"))
        .include(manifest_dir.join("shim"))
        .include(headers_root.join("include"))
        .include(headers_root.join("ggml/include"))
        .include(headers_root.join("tools/mtmd"))
        .warnings(false);
    if target_os == "android" {
        shim.flag_if_supported("-D__ANDROID__");
    }
    shim.compile("lumen_llama_shim");

    // Link shared core libraries; ggml backend plugins (vulkan + cpu-<isa>) load dynamically at runtime.
    println!("cargo:rustc-link-lib=dylib=mtmd");
    println!("cargo:rustc-link-lib=dylib=llama");
    println!("cargo:rustc-link-lib=dylib=ggml");
    println!("cargo:rustc-link-lib=dylib=ggml-base");

    if target_os == "linux" {
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN");
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN/..");
        println!("cargo:rustc-link-lib=dylib=stdc++");
        println!("cargo:rustc-link-lib=dylib=pthread");
        println!("cargo:rustc-link-lib=dylib=m");
        println!("cargo:rustc-link-lib=dylib=dl");
    } else if target_os == "android" {
        println!("cargo:rustc-link-lib=dylib=c++_shared");
        println!("cargo:rustc-link-lib=dylib=log");
        println!("cargo:rustc-link-lib=dylib=android");
    } else if target_os == "macos" {
        println!("cargo:rustc-link-arg=-Wl,-rpath,@loader_path");
        println!("cargo:rustc-link-lib=dylib=c++");
    }
}
