//! Glass screen-space reflections (`VICTORY_GLASS_SSR`, off by default).
//!
//! Ported from ReTerryDavis/ReVIctory (`glass_ssr.rs`).
//!
//! In `game_scarlett_master.exe` (1.0.2.1), the reflection pre-pass selector
//! at `+0x35915a0` tests a bitmask of the surface type (`1 << type`: bit 0 =
//! opaque, bit 1 = glass/alpha, bit 2 = water) against `0x05` (`test cl, 5`
//! at `+0x3592854`, bytes `f6 c1 05`), allowing only opaque and water to pick
//! their `*_SSR` pre-pass. Changing `0x05` to `0x07` includes glass (`1 << 1`)
//! in the SSR path. Experimental and opt-in (`VICTORY_GLASS_SSR=1` or `on`),
//! mainly intended for RT-off runs.

/// Where the `test cl, 5` instruction sits in `game_scarlett_master.exe`
/// (1.0.2.1, image RVA).
pub const SITE_AT: usize = 0x3592854;
/// Byte offset of the immediate operand (`0x05` -> `0x07`) from [`SITE_AT`].
pub const MASK_OFFSET: usize = 2;
/// Expected 16-byte instruction sequence at [`SITE_AT`]:
/// `test cl, 5 ; setne cl ; mov edx, ecx ; not dl ; or dl, al ; test dl, 1 ; je +4`
pub const EXPECTED: [u8; 16] = [
    0xf6, 0xc1, 0x05, 0x0f, 0x95, 0xc1, 0x89, 0xca, 0xf6, 0xd2, 0x08, 0xc2, 0xf6, 0xc2, 0x01, 0x74,
];
/// Replacement immediate (`0b111`: opaque, glass, water).
pub const MASK_WITH_GLASS: u8 = 0x07;

/// Whether `VICTORY_GLASS_SSR` asks for the patch (`1` or `on`; unset, `0` or
/// `off`: off).
pub fn asked() -> bool {
    parse(std::env::var("VICTORY_GLASS_SSR").ok().as_deref())
}

pub fn parse(set: Option<&str>) -> bool {
    matches!(set.map(str::trim), Some("1" | "on" | "true"))
}

/// What became of the patch site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Patched {
    Done,
    /// Bytes at [`SITE_AT`] do not match [`EXPECTED`]: left alone.
    Differs,
    Failed(&'static str),
}

/// Checks `image` (`size` bytes at `base`) and flips `test cl, 5` -> `test cl, 7`
/// at `base + SITE_AT + MASK_OFFSET` when [`EXPECTED`] matches.
///
/// # Safety
/// The image stays mapped and no thread runs its code yet.
#[cfg(windows)]
pub unsafe fn apply(base: usize, size: usize) -> Patched {
    // SAFETY: caller's contract.
    unsafe { apply_at(base, size, SITE_AT) }
}

#[cfg(windows)]
unsafe fn apply_at(base: usize, size: usize, site_at: usize) -> Patched {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let done = (|| {
        if site_at.checked_add(EXPECTED.len()).is_none_or(|end| end > size) {
            return Patched::Failed("outside the image");
        }
        let at = base + site_at;
        // SAFETY: inside the mapped image (checked above).
        let there = unsafe { std::slice::from_raw_parts(at as *const u8, EXPECTED.len()) };
        if there != EXPECTED {
            return Patched::Differs;
        }
        let target = at + MASK_OFFSET;
        let mut old = 0;
        // SAFETY: the single immediate byte inside the mapped image, made
        // writable for this write and restored before any title code runs.
        unsafe {
            if VirtualProtect(target as *const _, 1, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
                return Patched::Failed("Windows would not make it writable");
            }
            (target as *mut u8).write(MASK_WITH_GLASS);
            VirtualProtect(target as *const _, 1, old, &mut old);
            FlushInstructionCache(GetCurrentProcess(), target as *const _, 1);
        }
        Patched::Done
    })();

    let offset = format_args!("{:#x}", site_at);
    match done {
        Patched::Done => tracing::info!(
            site = %offset,
            "glass SSR: patched reflection pre-pass mask 0x05 -> 0x07 (VICTORY_GLASS_SSR)"
        ),
        Patched::Differs => tracing::warn!(
            site = %offset,
            "glass SSR: not patched, the title's bytes there are not the ones expected (another build?)"
        ),
        Patched::Failed(why) => tracing::warn!(site = %offset, why, "glass SSR: not patched"),
    }
    done
}

/// Applies the glass SSR patch if `VICTORY_GLASS_SSR` asks for it.
///
/// # Safety
/// Same as [`apply`].
#[cfg(windows)]
pub unsafe fn apply_asked(base: usize, size: usize) -> Option<Patched> {
    if !asked() {
        return None;
    }
    // SAFETY: caller's contract.
    Some(unsafe { apply(base, size) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_parsing() {
        assert!(!parse(None));
        assert!(!parse(Some("")));
        assert!(!parse(Some("0")));
        assert!(!parse(Some("off")));
        assert!(parse(Some("1")));
        assert!(parse(Some("on")));
        assert!(parse(Some(" true ")));
    }

    #[cfg(windows)]
    #[test]
    fn patch_verifies_bytes_and_flips_mask_byte_only() {
        let mut buf = vec![0x90u8; 64];
        let at = 16usize;
        buf[at..at + EXPECTED.len()].copy_from_slice(&EXPECTED);
        assert_eq!(unsafe { apply(buf.as_ptr() as usize, buf.len()) }, Patched::Failed("outside the image"));
        assert_eq!(unsafe { apply_at(buf.as_ptr() as usize, buf.len(), at) }, Patched::Done);
        let mut want = EXPECTED;
        want[MASK_OFFSET] = MASK_WITH_GLASS;
        assert_eq!(&buf[at..at + EXPECTED.len()], &want);
        // Applying again sees 0x07 != 0x05 and leaves bytes untouched.
        assert_eq!(unsafe { apply_at(buf.as_ptr() as usize, buf.len(), at) }, Patched::Differs);
        assert_eq!(&buf[at..at + EXPECTED.len()], &want);
    }
}
