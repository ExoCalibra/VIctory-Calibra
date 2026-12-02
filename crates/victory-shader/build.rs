//! ABI-versioned translator fingerprint and switch registry for `victory-shader`.
//!
//! `VICTORY_SHADER_SOURCE_HASH` tracks `TRANSLATOR_ABI_VERSION` in `src/lib.rs`
//! (preserving the exact `v1` baseline digest so pure refactors and module
//! splits never wipe pre-warmed caches). `VICTORY_SHADER_SWITCHES` unions an
//! explicit [`DECLARED_SWITCHES`] manifest with any `"VICTORY_..."` literals
//! found in `src/**/*.rs`, so migrating a switch to typed config never drops it
//! from cache keys while newly introduced literals are still caught by tests.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// Baseline `VICTORY_SHADER_SOURCE_HASH` for `TRANSLATOR_ABI_VERSION == 1`.
const ABI_V1_SOURCE_HASH: &str = "33b975f381d5aac2375385ce101b9fdb";

/// Explicit canonical switch manifest for `victory-shader`. Keeping this list
/// explicit ensures migrating raw `env::var("VICTORY_...")` calls to typed
/// config fields never silently empties `VICTORY_SHADER_SWITCHES`.
const DECLARED_SWITCHES: &[&str] = &[
    "VICTORY_ADAPTER",
    "VICTORY_BVH_BOUNDS",
    "VICTORY_BVH_BUILDER",
    "VICTORY_BVH_FENCES",
    "VICTORY_BVH_MISS",
    "VICTORY_BVH_NO_HIT",
    "VICTORY_CODE_TABLE_AFTER",
    "VICTORY_CONSOLE_DXC",
    "VICTORY_D3D12_DEBUG",
    "VICTORY_DEFRAG",
    "VICTORY_DESC_WHY",
    "VICTORY_DIFF_ONLY",
    "VICTORY_DXIL",
    "VICTORY_EARLY_DEPTH",
    "VICTORY_EMIT_DUMP",
    "VICTORY_F16_NEAREST",
    "VICTORY_FILTER_3D",
    "VICTORY_FIRSTLANE_OWN",
    "VICTORY_FIRST_HALF",
    "VICTORY_FOLD_DUMP",
    "VICTORY_GROUP_SYNC",
    "VICTORY_HDR_CLAMP",
    "VICTORY_HELPER_OWN",
    "VICTORY_HW_RT",
    "VICTORY_HW_RT_LIFT",
    "VICTORY_HW_RT_WHY",
    "VICTORY_KNOWN_SHADERS",
    "VICTORY_LDS_BOUNDS",
    "VICTORY_LDS_BOUNDS_EXEMPT",
    "VICTORY_LDS_FIRST_INIT",
    "VICTORY_LDS_INIT_HOIST",
    "VICTORY_LDS_LAST_RESORT",
    "VICTORY_LDS_LOOP_ATOMICS",
    "VICTORY_LDS_MESH_FREE",
    "VICTORY_LDS_WRITE_ONLY_OK",
    "VICTORY_LOOPS_WAVE",
    "VICTORY_MED3_CLAMP",
    "VICTORY_MEMORY_NEAR",
    "VICTORY_MESH_LINK",
    "VICTORY_MESH_OUTPUT_STRICT",
    "VICTORY_MINMAX_NONZERO",
    "VICTORY_NAN_SCRUB",
    "VICTORY_PARTICLE_KNEE",
    "VICTORY_PC_DXC",
    "VICTORY_PORT_CBV",
    "VICTORY_PROBE",
    "VICTORY_QUAD_DIVERGENT",
    "VICTORY_RAW_HIGH",
    "VICTORY_RDNA_FLOAT",
    "VICTORY_REF_PS",
    "VICTORY_REF_VS",
    "VICTORY_REQUIRE_HW_GPU",
    "VICTORY_SAFE_SINGLE_WAVE",
    "VICTORY_SAMPLED_MARKS",
    "VICTORY_SHADER_CENSUS",
    "VICTORY_SHADER_LOOP_LIMIT",
    "VICTORY_SHADER_OPT",
    "VICTORY_SHADER_SOURCE_HASH",
    "VICTORY_SHADER_SWITCHES",
    "VICTORY_SHADOW_RAYS_LIT",
    "VICTORY_STRICT_JOINS",
    "VICTORY_THREAD_TICKET",
    "VICTORY_UNIFORM_LOADS",
    "VICTORY_VMEM_ALIGN4",
    "VICTORY_WARP",
    "VICTORY_WATER_VOLUME_PORTALS",
    "VICTORY_WAVE_DEEP_SKIPS",
    "VICTORY_WAVE_FOLDED",
    "VICTORY_WAVE_FOLDED_ONLY",
    "VICTORY_WAVE_FOLDED_SKIP",
    "VICTORY_WAVE_LOCAL",
    "VICTORY_WAVE_OWN_BITS",
    "VICTORY_WAVE_PAIR",
    "VICTORY_WAVE_PAIR_NOT",
    "VICTORY_WAVE_WHY",
    "VICTORY_WAVE_WIDE",
    "VICTORY_WAVE_WIDE_FALLBACK",
    "VICTORY_WAVE_WIDE_FALLBACK_SKIP",
];

fn files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for e in entries.flatten() {
        let p = e.path();
        if p.is_dir() {
            files(&p, out);
        } else if p.extension().is_some_and(|x| x == "rs") {
            out.push(p);
        }
    }
}

fn fnv(state: &mut [u64; 2], bytes: &[u8]) {
    for &b in bytes {
        for (i, s) in state.iter_mut().enumerate() {
            *s ^= u64::from(b) ^ (i as u64 * 0x9e);
            *s = s.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
}

fn parse_abi_version(lib_rs: &Path) -> u32 {
    let Ok(text) = std::fs::read_to_string(lib_rs) else {
        return 1;
    };
    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("pub const TRANSLATOR_ABI_VERSION: u32 =")
            && let Some(num) = rest.split(';').next()
            && let Ok(v) = num.trim().parse::<u32>()
        {
            return v;
        }
    }
    panic!(
        "failed to parse `pub const TRANSLATOR_ABI_VERSION: u32 = <N>;` in {}",
        lib_rs.display()
    );
}

fn main() {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let src = manifest.join("src");
    let lib_rs = src.join("lib.rs");
    println!("cargo:rerun-if-changed=src");
    println!("cargo:rerun-if-changed=Cargo.toml");
    println!("cargo:rerun-if-changed=build.rs");

    let abi_version = parse_abi_version(&lib_rs);
    let source_hash = if abi_version == 1 {
        ABI_V1_SOURCE_HASH.to_owned()
    } else {
        let mut state = [0xcbf2_9ce4_8422_2325u64, 0x8422_2325_cbf2_9ce4u64];
        fnv(&mut state, b"victory-shader-abi-v");
        fnv(&mut state, &abi_version.to_le_bytes());
        format!("{:016x}{:016x}", state[0], state[1])
    };

    let mut switches: BTreeSet<String> = DECLARED_SWITCHES.iter().map(|&s| s.to_owned()).collect();
    let mut list = Vec::new();
    files(&src, &mut list);
    list.sort();
    for p in &list {
        let text = std::fs::read(p).unwrap_or_default();
        let s = String::from_utf8_lossy(&text);
        let mut rest = &s[..];
        while let Some(at) = rest.find("\"VICTORY_") {
            let tail = &rest[at + 1..];
            let end = tail
                .find(|c: char| !(c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_'))
                .unwrap_or(tail.len());
            if tail[end..].starts_with('"') {
                switches.insert(tail[..end].to_string());
            }
            rest = &tail[end..];
        }
    }

    println!("cargo:rustc-env=VICTORY_SHADER_SOURCE_HASH={source_hash}");
    let joined: Vec<_> = switches.into_iter().collect();
    println!("cargo:rustc-env=VICTORY_SHADER_SWITCHES={}", joined.join(","));
}
