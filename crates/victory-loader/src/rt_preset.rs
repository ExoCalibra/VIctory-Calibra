//! PC ray-tracing GI preset tuning (`VICTORY_RT_PRESET`, off by default).
//!
//! Ported from ReTerryDavis/ReVIctory (`rt_preset.rs`).
//!
//! In `game_scarlett_master.exe` (1.0.2.1), `globalIlluminationQuality`
//! (live value `1` on Series X) indexes a table of four 256-byte presets at
//! `+0x6b4d760` (getter `+0x5451e10`), so Series X runs **Preset 1** at
//! `+0x6b4d860`. (Series S runs Preset 0 by default unless
//! `VICTORY_TITLE_QUALITY=globalIlluminationQuality=1` selects Preset 1.)
//!
//! Opt-in via `VICTORY_RT_PRESET`:
//! - `balanced`: keeps half-res RT VBuffer/Reflection/Alpha and all P1 GI
//!   feature flags while halving ScreenProbe rays (`1.0 -> 0.5`), max tile
//!   layers (`4 -> 2`), and GI budget (`24 -> 12`), tightening glossy roughness
//!   cutoffs (`0.3/0.4 -> 0.2/0.3`), and trimming far trace distance (`50 -> 35`).
//! - `performance`: cuts ScreenProbe rays to `35%` (`1.0 -> 0.35`), drops RT
//!   VBuffer/Reflection/Alpha targets to quarter-res (`1 -> 2`), and uses
//!   Preset 0's smaller cache tier (`5 -> 3`), specular ramps, and disabled
//!   extra subpasses.
//!
//! All 256 bytes of Preset 1 are verified before patching so another build is
//! left untouched.

/// Image RVA of GI Preset 1 (`globalIlluminationQuality = 1`, Series X live).
pub const PRESET1_AT: usize = 0x6b4d860;
/// Size of one GI preset entry in bytes.
pub const PRESET_LEN: usize = 256;

/// Exact 256-byte stock Series X Preset 1 from `game_scarlett_master.exe` (1.0.2.1).
pub const EXPECTED_PRESET1: [u8; PRESET_LEN] = [
    0x20, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x00, 0x40,
    0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00,
    0x02, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    0x18, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x9a, 0x99, 0x99, 0x3e, 0xcd, 0xcc, 0xcc, 0x3e, 0x9a, 0x99, 0x99, 0x3e, 0x9a, 0x99, 0x99, 0x3e,
    0x00, 0x00, 0x00, 0x3f, 0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x00, 0x3f, 0x00, 0x00, 0x00, 0x3f,
    0x00, 0x00, 0x80, 0x3e, 0x00, 0x00, 0x40, 0x3f, 0x00, 0x00, 0x80, 0x3e, 0x00, 0x00, 0x80, 0x3e,
    0x00, 0x00, 0x40, 0x3f, 0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x40, 0x3f, 0x00, 0x00, 0x40, 0x3f,
    0x00, 0x00, 0x40, 0x3f, 0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x40, 0x3f, 0x00, 0x00, 0x40, 0x3f,
    0x00, 0x00, 0x40, 0x3f, 0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x40, 0x3f, 0x00, 0x00, 0x40, 0x3f,
    0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x80, 0x3f, 0x01, 0x01, 0x01, 0x01,
    0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00,
    0x04, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x48, 0x42,
    0x00, 0x00, 0x48, 0x42, 0x00, 0x00, 0x48, 0x42, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x05, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];

/// Selected PC RT tuning profile (`VICTORY_RT_PRESET`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Preset {
    Balanced,
    Performance,
}

impl Preset {
    pub fn name(self) -> &'static str {
        match self {
            Preset::Balanced => "balanced",
            Preset::Performance => "performance",
        }
    }

    /// Builds the 256-byte patched Preset 1 buffer for this profile.
    pub fn bytes(self) -> [u8; PRESET_LEN] {
        let mut out = EXPECTED_PRESET1;
        let put_u32 = |buf: &mut [u8; PRESET_LEN], off: usize, v: u32| {
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
        };
        let put_f32 = |buf: &mut [u8; PRESET_LEN], off: usize, v: f32| {
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
        };
        // Both profiles halve screen probes per tile (+0x04: 4 -> 2) and GI budget (+0x40: 24 -> 12).
        put_u32(&mut out, 0x04, 2);
        put_u32(&mut out, 0x40, 12);
        match self {
            Preset::Balanced => {
                // Halve ScreenProbe rays (+0x08: 1.0 -> 0.5) while keeping half-res
                // VBuffer (+0x20/+0x24/+0x28 = 1) and all P1 feature flags (+0xbc..+0xc0).
                // Tighten glossy roughness cutoff to P0's [0.2, 0.3] and trim trace distance 50 -> 35.
                put_f32(&mut out, 0x08, 0.5);
                for (off, v) in [(0x50, 0.2f32), (0x54, 0.3), (0x58, 0.2), (0x5c, 0.2)] {
                    put_f32(&mut out, off, v);
                }
                for off in [0xdc, 0xe0, 0xe4] {
                    put_f32(&mut out, off, 35.0);
                }
            }
            Preset::Performance => {
                // Cut ScreenProbe rays to 35% (+0x08: 1.0 -> 0.35) and drop RT
                // VBuffer / Reflection / Alpha targets from half-res (1) to quarter-res (2).
                // Also apply tighter glossy cutoff [0.15, 0.25], P0 specular ramps,
                // P0 extra-subpass flags off, and P0's smaller GI cache tier (5 -> 3).
                put_f32(&mut out, 0x08, 0.35);
                for off in [0x20, 0x24, 0x28] {
                    put_u32(&mut out, off, 2);
                }
                for (off, v) in [(0x50, 0.15f32), (0x54, 0.25), (0x58, 0.15), (0x5c, 0.15)] {
                    put_f32(&mut out, off, v);
                }
                for base in [0x80, 0x90, 0xa0] {
                    put_f32(&mut out, base, 0.5);
                    put_f32(&mut out, base + 4, 1.0);
                    put_f32(&mut out, base + 8, 0.5);
                    put_f32(&mut out, base + 12, 0.5);
                }
                for off in 0xbc..=0xc0 {
                    out[off] = 0;
                }
                for off in [0xdc, 0xe0, 0xe4] {
                    put_f32(&mut out, off, 0.0);
                }
                put_u32(&mut out, 0xf8, 3);
            }
        }
        out
    }
}

/// Parses `VICTORY_RT_PRESET` (`balanced` / `performance`; unset, `0`, `off`, `stock`: `None`).
pub fn parse(set: Option<&str>) -> Option<Preset> {
    match set.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("balanced" | "1") => Some(Preset::Balanced),
        Some("performance" | "perf" | "2") => Some(Preset::Performance),
        _ => None,
    }
}

/// Returns the requested preset from `VICTORY_RT_PRESET`, if any.
pub fn asked() -> Option<Preset> {
    parse(std::env::var("VICTORY_RT_PRESET").ok().as_deref())
}

/// What became of the patch site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Patched {
    Done,
    /// Bytes at [`PRESET1_AT`] do not match [`EXPECTED_PRESET1`]: left alone.
    Differs,
    Failed(&'static str),
}

/// Checks `image` (`size` bytes at `base`) and patches Preset 1 at
/// `base + PRESET1_AT` when all 256 stock bytes match [`EXPECTED_PRESET1`].
///
/// # Safety
/// The image stays mapped and no thread runs its code yet.
#[cfg(windows)]
pub unsafe fn apply(base: usize, size: usize, preset: Preset) -> Patched {
    // SAFETY: caller's contract.
    unsafe { apply_at(base, size, PRESET1_AT, preset) }
}

#[cfg(windows)]
unsafe fn apply_at(base: usize, size: usize, site_at: usize, preset: Preset) -> Patched {
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};

    let done = (|| {
        if site_at.checked_add(PRESET_LEN).is_none_or(|end| end > size) {
            return Patched::Failed("outside the image");
        }
        let at = base + site_at;
        // SAFETY: inside the mapped image (checked above).
        let there = unsafe { std::slice::from_raw_parts(at as *const u8, PRESET_LEN) };
        if there != EXPECTED_PRESET1 {
            return Patched::Differs;
        }
        let patched = preset.bytes();
        let mut old = 0;
        // SAFETY: the 256-byte preset in `.data`, made writable for this write
        // and restored before any title code runs.
        unsafe {
            if VirtualProtect(at as *const _, PRESET_LEN, PAGE_READWRITE, &mut old) == 0 {
                return Patched::Failed("Windows would not make it writable");
            }
            std::ptr::copy_nonoverlapping(patched.as_ptr(), at as *mut u8, PRESET_LEN);
            VirtualProtect(at as *const _, PRESET_LEN, old, &mut old);
        }
        Patched::Done
    })();

    let offset = format_args!("{:#x}", site_at);
    match done {
        Patched::Done => {
            println!("rt preset: GI preset 1 patched to {}", preset.name());
            tracing::info!(
                site = %offset,
                preset = preset.name(),
                "rt preset: patched GI preset 1 table (VICTORY_RT_PRESET)"
            );
        }
        Patched::Differs => tracing::warn!(
            site = %offset,
            "rt preset: not patched, GI preset 1 bytes differ from expected (another build?)"
        ),
        Patched::Failed(why) => tracing::warn!(site = %offset, why, "rt preset: not patched"),
    }
    done
}

/// Applies `VICTORY_RT_PRESET` if set.
///
/// # Safety
/// Same as [`apply`].
#[cfg(windows)]
pub unsafe fn apply_asked(base: usize, size: usize) -> Option<Patched> {
    let preset = asked()?;
    // SAFETY: caller's contract.
    Some(unsafe { apply(base, size, preset) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_presets() {
        assert_eq!(parse(None), None);
        assert_eq!(parse(Some("")), None);
        assert_eq!(parse(Some("0")), None);
        assert_eq!(parse(Some("stock")), None);
        assert_eq!(parse(Some("balanced")), Some(Preset::Balanced));
        assert_eq!(parse(Some("1")), Some(Preset::Balanced));
        assert_eq!(parse(Some("performance")), Some(Preset::Performance));
        assert_eq!(parse(Some("perf")), Some(Preset::Performance));
        assert_eq!(parse(Some("2")), Some(Preset::Performance));
    }

    #[test]
    fn preset_fields_match_expected_layout() {
        let u32_at = |b: &[u8; PRESET_LEN], off: usize| u32::from_le_bytes(b[off..off + 4].try_into().unwrap());
        let f32_at = |b: &[u8; PRESET_LEN], off: usize| f32::from_le_bytes(b[off..off + 4].try_into().unwrap());

        assert_eq!(u32_at(&EXPECTED_PRESET1, 0x00), 32);
        assert_eq!(u32_at(&EXPECTED_PRESET1, 0x04), 4);
        assert_eq!(f32_at(&EXPECTED_PRESET1, 0x08), 1.0);
        assert_eq!(u32_at(&EXPECTED_PRESET1, 0x20), 1);
        assert_eq!(u32_at(&EXPECTED_PRESET1, 0x24), 1);
        assert_eq!(u32_at(&EXPECTED_PRESET1, 0x28), 1);
        assert_eq!(u32_at(&EXPECTED_PRESET1, 0x40), 24);
        assert_eq!(f32_at(&EXPECTED_PRESET1, 0x50), 0.3);
        assert_eq!(f32_at(&EXPECTED_PRESET1, 0x54), 0.4);
        assert_eq!(f32_at(&EXPECTED_PRESET1, 0xdc), 50.0);
        assert_eq!(u32_at(&EXPECTED_PRESET1, 0xf8), 5);

        let bal = Preset::Balanced.bytes();
        assert_eq!(u32_at(&bal, 0x04), 2);
        assert_eq!(f32_at(&bal, 0x08), 0.5);
        assert_eq!(u32_at(&bal, 0x20), 1);
        assert_eq!(u32_at(&bal, 0x24), 1);
        assert_eq!(u32_at(&bal, 0x28), 1);
        assert_eq!(u32_at(&bal, 0x40), 12);
        assert_eq!(f32_at(&bal, 0x50), 0.2);
        assert_eq!(f32_at(&bal, 0x54), 0.3);
        assert_eq!(bal[0xbc..=0xc0], [1, 1, 1, 1, 1]);
        assert_eq!(f32_at(&bal, 0xdc), 35.0);
        assert_eq!(u32_at(&bal, 0xf8), 5);

        let perf = Preset::Performance.bytes();
        assert_eq!(u32_at(&perf, 0x04), 2);
        assert_eq!(f32_at(&perf, 0x08), 0.35);
        assert_eq!(u32_at(&perf, 0x20), 2);
        assert_eq!(u32_at(&perf, 0x24), 2);
        assert_eq!(u32_at(&perf, 0x28), 2);
        assert_eq!(u32_at(&perf, 0x40), 12);
        assert_eq!(f32_at(&perf, 0x50), 0.15);
        assert_eq!(f32_at(&perf, 0x54), 0.25);
        assert_eq!(perf[0xbc..=0xc0], [0, 0, 0, 0, 0]);
        assert_eq!(f32_at(&perf, 0xdc), 0.0);
        assert_eq!(u32_at(&perf, 0xf8), 3);
    }

    #[cfg(windows)]
    #[test]
    fn patches_matching_image_and_rejects_mismatched() {
        let mut fake = vec![0u8; 512];
        fake[64..64 + PRESET_LEN].copy_from_slice(&EXPECTED_PRESET1);
        // SAFETY: `fake` is a live writable buffer of 512 bytes.
        let r1 = unsafe { apply_at(fake.as_mut_ptr() as usize, fake.len(), 64, Preset::Balanced) };
        assert_eq!(r1, Patched::Done);
        assert_eq!(&fake[64..64 + PRESET_LEN], &Preset::Balanced.bytes());
        // Applying a second time must refuse because bytes no longer match stock.
        let r2 = unsafe { apply_at(fake.as_mut_ptr() as usize, fake.len(), 64, Preset::Performance) };
        assert_eq!(r2, Patched::Differs);
    }
}
