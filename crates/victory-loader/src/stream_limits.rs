//! Title texture streaming limits sized for the console, raised/adjusted at
//! load when requested (each off without its switch):
//! - `VICTORY_TITLE_STREAM_RING=<16..=64>`: raises the title's 16-slot batch ring.
//! - `VICTORY_TITLE_TEX_JOB_CAPS=<1..=4>`: multiplies per-frame texture job caps.
//! - `VICTORY_TITLE_TEX_POOL_MB=<1024..=6236>`: lowers the title's texture level pool cap.
//!
//! Ported from ReTerryDavis/ReVIctory (`stream_limits.rs`). Verifies exact
//! function prefix bytes of `game_scarlett_master.exe` 1.0.2.1 before patching;
//! any other build is left untouched.

use crate::submit_merge::Patched;

pub struct Field {
    pub at: usize,
    pub width: usize,
    pub original: u32,
}

pub struct Window {
    pub at: usize,
    pub bytes: &'static [u8],
    pub fields: &'static [Field],
}

pub const RING: Window = Window {
    at: 0x28c_b7d0,
    bytes: &[
        0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x28, 0x48, 0x83, 0x3d, 0xa7, 0x28, 0x37, 0x07, 0x00, 0x0f, 0x85, 0x14,
        0x01, 0x00, 0x00, 0xb9, 0x80, 0x00, 0x00, 0x00, 0xe8, 0x3f, 0xb9, 0x6c, 0x02, 0x48, 0x8d, 0x35, 0x88, 0xa6, 0x02, 0x05,
        0x48, 0x89, 0x05, 0x89, 0x28, 0x37, 0x07, 0xc6, 0x05, 0xb9, 0x28, 0x37, 0x07, 0x00, 0xc7, 0x05, 0xa8, 0x28, 0x37, 0x07,
        0xff, 0x0f, 0x00, 0x00, 0x48, 0x8b, 0x05, 0x69, 0xa6, 0x02, 0x05, 0x48, 0x89, 0xf1, 0xba, 0x00, 0x10, 0x00, 0x00, 0x41,
        0xb0, 0x01, 0x41, 0xb9, 0x02, 0x00, 0x00, 0x00, 0xc7, 0x44, 0x24, 0x20, 0x00, 0x00, 0x00, 0x00, 0xff, 0x90, 0x10, 0x02,
        0x00, 0x00, 0x0f, 0xb6, 0x0d, 0x82, 0x28, 0x37, 0x07, 0x48, 0x8b, 0x15, 0x44, 0x28, 0x37, 0x07, 0x41, 0x89, 0xc8, 0x41,
        0xc1, 0xe0, 0x03, 0x4a, 0x89, 0x04, 0x02, 0x48, 0x8b, 0x05, 0x32, 0x28, 0x37, 0x07, 0x4a, 0x83, 0x3c, 0x00, 0x00, 0x74,
        0x0f, 0xff, 0xc1, 0x88, 0x0d, 0x5a, 0x28, 0x37, 0x07, 0x80, 0xf9, 0x10, 0x72, 0xa6,
    ],
    fields: &[
        Field { at: 0x18, width: 4, original: 0x80 },
        Field { at: 0x97, width: 1, original: 0x10 },
    ],
};

pub const CAPS: Window = Window {
    at: 0x3bd_d9b0,
    bytes: &[
        0x83, 0xf9, 0x01, 0xb8, 0x00, 0x00, 0x10, 0x00, 0x41, 0xb9, 0x00, 0x04, 0x00, 0x00, 0xba, 0x00, 0x02, 0x00, 0x00, 0x41,
        0xb8, 0x80, 0x00, 0x00, 0x00, 0x44, 0x0f, 0x44, 0xc8, 0x0f, 0x44, 0xd0, 0x44, 0x0f, 0x44, 0xc0, 0x44, 0x89, 0x0d, 0xed,
        0x07, 0x06, 0x06, 0x89, 0x15, 0xe3, 0x07, 0x06, 0x06, 0x44, 0x89, 0x05, 0xd8, 0x07, 0x06, 0x06, 0xc3,
    ],
    fields: &[
        Field { at: 10, width: 4, original: 0x400 },
        Field { at: 15, width: 4, original: 0x200 },
        Field { at: 21, width: 4, original: 0x80 },
    ],
};

pub const POOL: Window = Window {
    at: 0x247_9690,
    bytes: &[
        0x48, 0x83, 0xec, 0x28, 0xe8, 0xa7, 0xba, 0xbf, 0xfd, 0x84, 0xc0, 0xb8, 0x00, 0x00, 0x50, 0x40, 0xb9, 0x00, 0x00, 0xf0,
        0x73, 0xba, 0x00, 0x00, 0x60, 0x0f, 0x41, 0xb9, 0x00, 0x00, 0x00, 0x01, 0x41, 0xba, 0x00, 0x00, 0x00, 0x04, 0x41, 0xb8,
        0x00, 0x00, 0x80, 0x0c, 0x49, 0xbb, 0x00, 0x00, 0xc0, 0x85, 0x01, 0x00, 0x00, 0x00, 0x48, 0x0f, 0x45, 0xc8, 0xb8, 0x00,
        0x00, 0x00, 0x06, 0x4d, 0x0f, 0x45, 0xd1, 0x41, 0xb9, 0x00, 0x00, 0x90, 0xf8, 0x48, 0x0f, 0x45, 0xd0, 0xb8, 0x00, 0x00,
        0x40, 0x06, 0x4d, 0x0f, 0x45, 0xd9, 0x4c, 0x0f, 0x45, 0xc0, 0x45, 0x31, 0xc9, 0x48, 0x89, 0x15, 0xf4, 0x8f, 0x45, 0x07,
        0x4c, 0x89, 0x15, 0x0d, 0x90, 0x45, 0x07, 0x48, 0xc7, 0x05, 0x0a, 0x90, 0x45, 0x07, 0x00, 0x00, 0x80, 0x00, 0x48, 0x89,
        0x0d, 0xd3, 0x8f, 0x45, 0x07, 0x48, 0xc7, 0x05, 0xe0, 0x8f, 0x45, 0x07, 0x00, 0x00, 0x00, 0x05, 0x48, 0x89, 0x05, 0xe1,
        0x8f, 0x45, 0x07, 0x4c, 0x89, 0x15, 0xf2, 0x8f, 0x45, 0x07, 0x48, 0xc7, 0x05, 0xef, 0x8f, 0x45, 0x07, 0x00, 0x00, 0x10,
        0x00, 0x4c, 0x89, 0x1d, 0x28, 0x49, 0x7c, 0x07,
    ],
    fields: &[
        Field { at: 0x2e, width: 4, original: 0x85c0_0000 },
        Field { at: 0x32, width: 4, original: 0x1 },
        Field { at: 0x45, width: 4, original: 0xf890_0000 },
    ],
};

pub const POOL_LIMIT: usize = 0x9c3_e060;

pub fn parse_pool(spec: &str) -> Option<u32> {
    spec.trim().parse::<u32>().ok().filter(|mb| (1_024..=6_236).contains(mb))
}

pub fn pool_values(mb: u32) -> [u32; 3] {
    let bytes = u64::from(mb) << 20;
    let small = u64::from(POOL.fields[2].original).min(bytes);
    [bytes as u32, (bytes >> 32) as u32, small as u32]
}

pub fn parse_ring(spec: &str) -> Option<u32> {
    spec.trim().parse::<u32>().ok().filter(|n| (16..=64).contains(n))
}

pub fn parse_caps(spec: &str) -> Option<u32> {
    spec.trim().parse::<u32>().ok().filter(|x| (1..=4).contains(x))
}

pub fn ring_values(n: u32) -> [u32; 2] {
    [n * 8, n]
}

pub fn caps_values(x: u32) -> [u32; 3] {
    let f = CAPS.fields;
    [f[0].original * x, f[1].original * x, f[2].original * x]
}

pub fn with_values(window: &Window, values: &[u32]) -> Option<Vec<u8>> {
    if values.len() != window.fields.len() {
        return None;
    }
    let mut out = window.bytes.to_vec();
    for (field, &value) in window.fields.iter().zip(values) {
        let bytes = value.to_le_bytes();
        if (field.width == 1 && value > 0xff) || (field.width != 1 && field.width != 4) {
            return None;
        }
        out.get_mut(field.at..field.at + field.width)?.copy_from_slice(&bytes[..field.width]);
    }
    Some(out)
}

#[cfg(test)]
fn originals(window: &Window) -> Vec<u32> {
    window
        .fields
        .iter()
        .map(|f| {
            let mut v = [0; 4];
            v[..f.width].copy_from_slice(&window.bytes[f.at..f.at + f.width]);
            u32::from_le_bytes(v)
        })
        .collect()
}

/// Sets the fields of `window` in the image of `size` bytes at `base`.
///
/// # Safety
/// The image stays mapped and no thread runs its code yet.
#[cfg(windows)]
pub unsafe fn apply(base: usize, size: usize, window: &Window, values: &[u32]) -> Patched {
    let Some(code) = with_values(window, values) else {
        return Patched::Failed("a value does not fit the title's field");
    };
    // SAFETY: as the caller says.
    match unsafe { crate::submit_merge::matches(base, size, window.at, window.bytes) } {
        Err(why) => return Patched::Failed(why),
        Ok(false) => return Patched::Differs,
        Ok(true) => {}
    }
    for field in window.fields {
        let at = field.at..field.at + field.width;
        // SAFETY: inside the verified window; no thread runs it yet.
        if let Err(why) = unsafe { crate::submit_merge::write_code(base + window.at + field.at, &code[at]) } {
            return Patched::Failed(why);
        }
    }
    Patched::Done
}

#[cfg(windows)]
fn log(what: &str, offset: usize, done: Patched) {
    let site = format_args!("{offset:#x}");
    match done {
        Patched::Done => tracing::info!(%site, "texture streaming: title {what} patched"),
        Patched::Differs => tracing::warn!(%site, "texture streaming: {what} bytes differ (another build?), left unpatched"),
        Patched::Failed(why) => tracing::warn!(%site, why, "texture streaming: {what} not patched"),
    }
}

/// Reads `VICTORY_TITLE_STREAM_RING`, `VICTORY_TITLE_TEX_POOL_MB`, and
/// `VICTORY_TITLE_TEX_JOB_CAPS` and applies any requested patches.
///
/// # Safety
/// The image of `size` bytes at `base` stays mapped and no thread runs yet.
#[cfg(windows)]
pub unsafe fn apply_asked(base: usize, size: usize) {
    if let Ok(spec) = std::env::var("VICTORY_TITLE_STREAM_RING") {
        match parse_ring(&spec) {
            None => eprintln!("VIctory: VICTORY_TITLE_STREAM_RING={spec}: expected 16 to 64 batches"),
            Some(16) => {}
            Some(n) => {
                // SAFETY: caller's contract.
                let done = unsafe { apply(base, size, &RING, &ring_values(n)) };
                log("streaming batch ring size", RING.at, done);
                if done == Patched::Done {
                    println!("texture streaming: title batch ring holds {n} batches (stock 16)");
                }
            }
        }
    }
    if let Ok(spec) = std::env::var("VICTORY_TITLE_TEX_POOL_MB") {
        match parse_pool(&spec) {
            None => eprintln!("VIctory: VICTORY_TITLE_TEX_POOL_MB={spec}: expected 1024 to 6236 (MB)"),
            Some(6_236) => {}
            Some(mb) => {
                // SAFETY: caller's contract.
                let done = unsafe { apply(base, size, &POOL, &pool_values(mb)) };
                log("texture level pool limit", POOL.at, done);
                if done == Patched::Done {
                    println!("texture streaming: title texture pool capped at {mb} MB (stock 6236)");
                }
            }
        }
    }
    if let Ok(spec) = std::env::var("VICTORY_TITLE_TEX_JOB_CAPS") {
        match parse_caps(&spec) {
            None => eprintln!("VIctory: VICTORY_TITLE_TEX_JOB_CAPS={spec}: expected 1 to 4"),
            Some(1) => {}
            Some(x) => {
                let [pages, changes, new] = caps_values(x);
                // SAFETY: caller's contract.
                let done = unsafe { apply(base, size, &CAPS, &[pages, changes, new]) };
                log("texture job list caps", CAPS.at, done);
                if done == Patched::Done {
                    println!("texture streaming: texture job caps {pages} pages, {changes} changes, {new} new/frame");
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streaming_limit_fields_match_originals() {
        assert_eq!(originals(&RING), ring_values(16));
        assert_eq!(originals(&CAPS), caps_values(1));
        assert_eq!(originals(&POOL), pool_values(6_236));
        assert_eq!(parse_ring("32"), Some(32));
        assert_eq!(parse_ring("15"), None);
        assert_eq!(parse_caps("2"), Some(2));
        assert_eq!(parse_caps("5"), None);
        assert_eq!(parse_pool("3000"), Some(3000));
        assert_eq!(parse_pool("7000"), None);
    }
}
