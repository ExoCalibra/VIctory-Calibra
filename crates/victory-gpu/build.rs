//! Fingerprints the shader translator by its explicit [`TRANSLATOR_ABI_VERSION`]
//! (`crates/victory-shader/src/lib.rs`) rather than `Cargo.lock` or source-file
//! byte layout, so pure refactors, module splits, comments, and dependency
//! updates never wipe pre-warmed shader caches.

use std::path::{Path, PathBuf};

/// Exact `VICTORY_TRANSLATOR` digest emitted on baseline `exp/wave5-perf`
/// (`TRANSLATOR_ABI_VERSION == 1`), preserved verbatim so existing pre-warmed
/// shader caches remain 100% valid until DXIL emission semantics change.
const ABI_V1_TRANSLATOR_ID: &str =
    "a3b96a26a14e354762cfc955d18e88c6ae5f7bc6a627b20e99ef1251f452f5fa";

fn parse_translator_abi_version(shader_lib: &Path) -> u32 {
    let Ok(text) = std::fs::read_to_string(shader_lib) else {
        return 1;
    };
    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("pub const TRANSLATOR_ABI_VERSION: u32 =")
            && let Some(num) = rest.split(';').next()
            && let Ok(version) = num.trim().parse::<u32>()
        {
            return version;
        }
    }
    panic!(
        "failed to parse `pub const TRANSLATOR_ABI_VERSION: u32 = <N>;` in {}",
        shader_lib.display()
    );
}

fn translator_digest(version: u32) -> String {
    if version == 1 {
        return ABI_V1_TRANSLATOR_ID.to_owned();
    }
    let mut hash = blake3::Hasher::new();
    hash.update(b"victory-translator-abi\0");
    hash.update(&version.to_le_bytes());
    hash.finalize().to_hex().to_string()
}

fn main() {
    let here = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap_or_default());
    let shader_lib = here.join("../victory-shader/src/lib.rs");
    println!("cargo:rerun-if-changed={}", shader_lib.display());
    println!("cargo:rerun-if-changed=build.rs");

    let abi_version = parse_translator_abi_version(&shader_lib);
    let translator = translator_digest(abi_version);

    // The build the F3 panel names: `VICTORY_BUILD_NAME` when set, else the
    // release tag it was built at (v2026.11.28.03), with the commits since
    // when it was built later (v2026.11.28.03-290), else the commit.
    println!("cargo:rerun-if-env-changed=VICTORY_BUILD_NAME");
    let git = |args: &[&str]| {
        std::process::Command::new("git")
            .args(args)
            .current_dir(&here)
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
            .filter(|s| !s.is_empty())
    };
    for path in ["HEAD", "logs/HEAD", "packed-refs", "refs/tags"] {
        if let Some(p) = git(&["rev-parse", "--path-format=absolute", "--git-path", path]) {
            println!("cargo:rerun-if-changed={p}");
        }
    }
    let build = std::env::var("VICTORY_BUILD_NAME")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .unwrap_or_else(|| match git(&["describe", "--tags", "--match", "v20*", "--long", "HEAD"]) {
            // tag-commits-gHASH
            Some(d) => {
                let mut parts = d.rsplitn(3, '-');
                let (_, since, tag) = (parts.next(), parts.next().unwrap_or("0"), parts.next().unwrap_or(&d));
                if since == "0" { tag.to_owned() } else { format!("{tag}-{since}") }
            }
            None => git(&["rev-parse", "--short=8", "HEAD"]).unwrap_or_else(|| "unknown".to_owned()),
        });
    println!("cargo:rustc-env=VICTORY_BUILD={build}");
    println!("cargo:rustc-env=VICTORY_TRANSLATOR={translator}");
}
