//! The title's quality levels the console build fixes (`VICTORY_TITLE_QUALITY`,
//! off without it): values of its settings that `settings.xml` cannot hold,
//! put in place at load.
//!
//! Ported from ReTerryDavis/ReVIctory (`title_quality.rs`).
//!
//! Both sites' bytes, and the getter's first bytes, are compared before
//! anything is written; another build of the title is left alone and said so.

/// A level that can be set: its name in the title's settings, its offset in
/// the settings object, and the highest value it takes.
pub struct Knob {
    pub name: &'static str,
    pub offset: usize,
    pub max: u32,
}

/// The enum members of the settings object (graphics, then advancedGraphics),
/// at their offsets from the object (game_scarlett_master.exe 1.0.2.1).
pub const KNOBS: &[Knob] = &[
    Knob { name: "ambientLightingQuality", offset: 0x44, max: 7 },
    Knob { name: "directionalShadowQuality", offset: 0x50, max: 3 },
    Knob { name: "globalIlluminationQuality", offset: 0x58, max: 7 },
    Knob { name: "hairQuality", offset: 0x60, max: 7 },
    Knob { name: "lightingQuality", offset: 0x64, max: 7 },
    Knob { name: "localShadowQuality", offset: 0x68, max: 3 },
    Knob { name: "mirrorQuality", offset: 0x6c, max: 7 },
    Knob { name: "particleQuality", offset: 0x70, max: 7 },
    Knob { name: "reflectionQuality", offset: 0x74, max: 7 },
    Knob { name: "tessellation", offset: 0x80, max: 7 },
    Knob { name: "textureQuality", offset: 0x84, max: 7 },
    Knob { name: "volumetricsQuality", offset: 0x88, max: 7 },
    Knob { name: "waterQuality", offset: 0x8c, max: 7 },
    Knob { name: "decalQuality", offset: 0xb0, max: 7 },
    Knob { name: "particleLightingQuality", offset: 0x128, max: 7 },
    Knob { name: "scatteringVolumeQuality", offset: 0x148, max: 7 },
    Knob { name: "terrainQuality", offset: 0x16c, max: 7 },
    Knob { name: "terrainShadowQuality", offset: 0x170, max: 7 },
    Knob { name: "treeQuality", offset: 0x178, max: 7 },
    Knob { name: "imposterQuality", offset: 0x180, max: 7 },
    Knob { name: "volumetricsLightingQuality", offset: 0x190, max: 7 },
    Knob { name: "waterLightingQuality", offset: 0x19c, max: 7 },
    Knob { name: "waterReflectionQuality", offset: 0x1ac, max: 7 },
    Knob { name: "waterRefractionQuality", offset: 0x1b0, max: 7 },
    Knob { name: "waterSimulationQuality", offset: 0x1b4, max: 7 },
    Knob { name: "waterTessellationQuality", offset: 0x1bc, max: 7 },
];

/// A store: the member's offset in the settings object and its value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Store {
    pub offset: usize,
    pub value: u32,
}

/// `name=value,name=value` (names as in [`KNOBS`], case ignored): the stores,
/// or why not.
pub fn parse(spec: &str) -> Result<Vec<Store>, String> {
    let mut stores: Vec<Store> = Vec::new();
    for item in spec.split([',', ';']).map(str::trim).filter(|s| !s.is_empty()) {
        let (name, value) = item.split_once('=').ok_or_else(|| format!("{item}: expected name=value"))?;
        let knob = KNOBS
            .iter()
            .find(|k| k.name.eq_ignore_ascii_case(name.trim()))
            .ok_or_else(|| format!("{}: not one of the levels offered", name.trim()))?;
        let value: u32 = value.trim().parse().map_err(|_| format!("{item}: the value is not a number"))?;
        if value > knob.max {
            return Err(format!("{item}: at most {}", knob.max));
        }
        stores.retain(|s| s.offset != knob.offset);
        stores.push(Store { offset: knob.offset, value });
    }
    if stores.is_empty() {
        return Err("nothing asked".into());
    }
    Ok(stores)
}

/// The name of the member at `offset`.
pub fn name_of(offset: usize) -> &'static str {
    KNOBS.iter().find(|k| k.offset == offset).map_or("?", |k| k.name)
}

/// `VICTORY_TITLE_QUALITY`: the stores asked for, `None` if unset or
/// malformed (said why).
pub fn asked() -> Option<Vec<Store>> {
    let spec = std::env::var("VICTORY_TITLE_QUALITY").ok()?;
    if spec.trim().is_empty() {
        return None;
    }
    match parse(&spec) {
        Ok(stores) => Some(stores),
        Err(why) => {
            eprintln!("VIctory: VICTORY_TITLE_QUALITY={spec}: {why} (levels: {})", KNOBS.iter().map(|k| k.name).collect::<Vec<_>>().join(", "));
            None
        }
    }
}

/// Where the pieces are.
pub struct Layout {
    /// The getter's thunk (`jmp rel32` to the getter) and its bytes.
    pub thunk_at: usize,
    pub thunk: &'static [u8],
    /// The getter and its first bytes.
    pub getter_at: usize,
    pub getter_head: &'static [u8],
    /// The apply function and its first bytes; its first [`PROLOGUE`] bytes
    /// are the ones replaced.
    pub apply_at: usize,
    pub apply_head: &'static [u8],
}

/// `push rsi ; push rdi ; push rbp ; push rbx ; sub rsp, 38h`.
pub const PROLOGUE: [u8; 8] = [0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x38];

/// game_scarlett_master.exe 1.0.2.1.
pub const TITLE: Layout = Layout {
    // jmp +0x504c1c0
    thunk_at: 0x504_c1b0,
    thunk: &[0xe9, 0x0b, 0x00, 0x00, 0x00],
    // sub rsp, 28h ; mov rax, [+0xaad3ce0] ; lea rdx, [+0x5073a10] ; mov rcx, [rax+8] ;
    // mov rax, [rcx] ; mov rax, [rax+48h]
    getter_at: 0x504_c1c0,
    getter_head: &[
        0x48, 0x83, 0xec, 0x28, 0x48, 0x8b, 0x05, 0x15, 0x7b, 0xa8, 0x05, 0x48, 0x8d, 0x15, 0x3e, 0x78, 0x02, 0x00, 0x48, 0x8b,
        0x48, 0x08, 0x48, 0x8b, 0x01, 0x48, 0x8b, 0x40, 0x48,
    ],
    // PROLOGUE ; vmovaps [rsp+20h], xmm6 ; mov ebx, edx ; mov rsi, rcx ; test dl, dl
    apply_at: 0x224_34a0,
    apply_head: &[
        0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x38, 0xc5, 0xf8, 0x29, 0x74, 0x24, 0x20, 0x89, 0xd3, 0x48, 0x89, 0xce, 0x84,
        0xd2,
    ],
};

/// `rel32` from the end of an instruction at `end` to `to`.
fn rel(end: usize, to: usize) -> Option<[u8; 4]> {
    Some(i32::try_from(to as i64 - end as i64).ok()?.to_le_bytes())
}

/// `mov dword [base + offset], value` for each store; `modrm` 0x80 for
/// `rax`, 0x81 for `rcx`.
fn stores_code(modrm: u8, stores: &[Store]) -> Option<Vec<u8>> {
    let mut code = Vec::with_capacity(stores.len() * 10);
    for s in stores {
        code.extend([0xc7, modrm]);
        code.extend(u32::try_from(s.offset).ok()?.to_le_bytes());
        code.extend(s.value.to_le_bytes());
    }
    Some(code)
}

/// The getter's stub at `stub`: `sub rsp, 28h ; call getter ; add rsp, 28h ;
/// the stores into [rax] ; ret` (rax, the settings, returned as it was).
fn getter_stub(stub: usize, getter: usize, stores: &[Store]) -> Option<Vec<u8>> {
    let mut code = vec![0x48, 0x83, 0xec, 0x28, 0xe8];
    code.extend(rel(stub + 9, getter)?);
    code.extend([0x48, 0x83, 0xc4, 0x28]);
    code.extend(stores_code(0x80, stores)?);
    code.push(0xc3);
    Some(code)
}

/// The apply function's stub at `stub`: the stores into [rcx], the
/// prologue, `jmp` back behind it.
fn apply_stub(stub: usize, apply: usize, stores: &[Store]) -> Option<Vec<u8>> {
    let mut code = stores_code(0x81, stores)?;
    code.extend(PROLOGUE);
    code.push(0xe9);
    let end = stub + code.len() + 4;
    code.extend(rel(end, apply + PROLOGUE.len())?);
    Some(code)
}

/// What became of the patch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Patched {
    Done,
    /// The bytes are not the ones expected: left alone.
    Differs,
    Failed(&'static str),
}

/// Applies the patch to the image of `size` bytes at `base`.
///
/// # Safety
/// The image stays mapped and no thread runs its code yet.
#[cfg(windows)]
pub unsafe fn apply(base: usize, size: usize, layout: &Layout, stores: &[Store]) -> Patched {
    use crate::submit_merge::{matches, write_code};
    if layout.thunk.len() != 5 || layout.thunk[0] != 0xe9 || !layout.apply_head.starts_with(&PROLOGUE) {
        return Patched::Failed("the layout's sites are not a jump and the prologue");
    }
    let jumps_to = (layout.thunk_at + 5) as i64 + i64::from(i32::from_le_bytes(layout.thunk[1..5].try_into().unwrap_or_default()));
    if jumps_to != layout.getter_at as i64 {
        return Patched::Failed("the layout's thunk does not jump to its getter");
    }
    // SAFETY: as the caller says.
    let same = unsafe {
        [
            matches(base, size, layout.thunk_at, layout.thunk),
            matches(base, size, layout.getter_at, layout.getter_head),
            matches(base, size, layout.apply_at, layout.apply_head),
        ]
    };
    for s in same {
        match s {
            Err(why) => return Patched::Failed(why),
            Ok(false) => return Patched::Differs,
            Ok(true) => {}
        }
    }
    let thunk = base + layout.thunk_at;
    let apply = base + layout.apply_at;
    let Some(stubs) = crate::console_insn::near(thunk) else {
        return Patched::Failed("no room for code near the title's");
    };
    let Some(getter_code) = getter_stub(stubs, base + layout.getter_at, stores) else {
        return Patched::Failed("out of reach");
    };
    let apply_stub_at = stubs + getter_code.len().next_multiple_of(16);
    let Some(apply_code) = apply_stub(apply_stub_at, apply, stores) else {
        return Patched::Failed("out of reach");
    };
    let (Some(to_getter), Some(to_apply)) = (rel(thunk + 5, stubs), rel(apply + 5, apply_stub_at)) else {
        return Patched::Failed("out of reach");
    };
    let mut thunk_code = vec![0xe9];
    thunk_code.extend(to_getter);
    let mut apply_jump = vec![0xe9];
    apply_jump.extend(to_apply);
    apply_jump.extend([0x0f, 0x1f, 0x00]); // a 3-byte nop: the 8 bytes of the prologue
    // SAFETY: our own fresh code memory, which nothing runs yet; then the
    // thunk's one instruction and the prologue's whole instructions
    // (compared above).
    unsafe {
        std::ptr::copy_nonoverlapping(getter_code.as_ptr(), stubs as *mut u8, getter_code.len());
        std::ptr::copy_nonoverlapping(apply_code.as_ptr(), apply_stub_at as *mut u8, apply_code.len());
        if let Err(why) = write_code(apply, &apply_jump) {
            return Patched::Failed(why);
        }
        if let Err(why) = write_code(thunk, &thunk_code) {
            return Patched::Failed(why);
        }
    }
    Patched::Done
}

/// Reads the switch and applies the patch if asked, saying what was done.
///
/// # Safety
/// The image of `size` bytes at `base` stays mapped and no thread runs its
/// code yet.
#[cfg(windows)]
pub unsafe fn apply_asked(base: usize, size: usize) {
    let Some(stores) = asked() else {
        return;
    };
    let what = stores.iter().map(|s| format!("{}={}", name_of(s.offset), s.value)).collect::<Vec<_>>().join(", ");
    // SAFETY: as the caller says.
    let done = unsafe { apply(base, size, &TITLE, &stores) };
    let site = format_args!("{:#x}, {:#x}", TITLE.thunk_at, TITLE.apply_at);
    match done {
        Patched::Done => {
            println!("quality: the title's settings hold {what}");
            tracing::info!(%site, levels = %what, "quality: the title's settings getter and apply at title+site patched to hold the levels asked (VICTORY_TITLE_QUALITY)");
        }
        Patched::Differs => {
            println!("quality: not patched (another build of the title?)");
            tracing::warn!(%site, "quality: not patched, the title's bytes there are not the ones expected (another build?)");
        }
        Patched::Failed(why) => tracing::warn!(%site, why, "quality: not patched"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levels_are_parsed() {
        let s = parse("directionalShadowQuality=1, localshadowquality = 0").unwrap();
        assert_eq!(s, vec![Store { offset: 0x50, value: 1 }, Store { offset: 0x68, value: 0 }]);
        // The last of the same name wins.
        assert_eq!(parse("volumetricsQuality=2;volumetricsQuality=1").unwrap(), vec![Store { offset: 0x88, value: 1 }]);
        assert!(parse("directionalShadowQuality=4").is_err());
        assert!(parse("shadows=1").is_err());
        assert!(parse("lodScale=1").is_err(), "not an enum: settings.xml holds it");
        assert!(parse("").is_err());
        assert!(parse("taa").is_err());
    }

    #[test]
    fn knobs_are_distinct_and_inside_the_object() {
        for (i, a) in KNOBS.iter().enumerate() {
            // The collection is 0x2a8 bytes; enums are 4-byte aligned.
            assert!(a.offset < 0x2a8 && a.offset.is_multiple_of(4), "{}", a.name);
            assert!(KNOBS[i + 1..].iter().all(|b| b.offset != a.offset && b.name != a.name), "{}", a.name);
        }
    }

    #[test]
    fn the_title_layout_is_consistent() {
        let h = TITLE.getter_head;
        let d = i32::from_le_bytes(h[7..11].try_into().unwrap());
        assert_eq!((TITLE.getter_at + 11) as i64 + i64::from(d), 0xaad_3ce0);
        let d = i32::from_le_bytes(h[14..18].try_into().unwrap());
        assert_eq!((TITLE.getter_at + 18) as i64 + i64::from(d), 0x507_3a10);
        assert!(TITLE.apply_head.starts_with(&PROLOGUE));
    }

    #[test]
    fn the_stubs_store_then_go_on() {
        let stores = [Store { offset: 0x50, value: 1 }, Store { offset: 0x1ac, value: 0 }];
        let g = getter_stub(0x1000, 0x2000, &stores).unwrap();
        assert_eq!(g.len(), 13 + 20 + 1);
        assert_eq!(0x1000 + 9 + i64::from(i32::from_le_bytes(g[5..9].try_into().unwrap())), 0x2000);
        assert_eq!(&g[13..23], &[0xc7, 0x80, 0x50, 0, 0, 0, 1, 0, 0, 0]);
        assert_eq!(*g.last().unwrap(), 0xc3);
        let a = apply_stub(0x3000, 0x4000, &stores).unwrap();
        assert_eq!(&a[..10], &[0xc7, 0x81, 0x50, 0, 0, 0, 1, 0, 0, 0]);
        assert_eq!(&a[20..28], &PROLOGUE);
        let end = 0x3000 + a.len();
        assert_eq!(end as i64 + i64::from(i32::from_le_bytes(a[29..33].try_into().unwrap())), 0x4008);
        assert!(getter_stub(0, 1 << 40, &stores).is_none());
    }

    #[cfg(windows)]
    #[test]
    fn the_patched_title_sees_the_levels() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree};
        static THUNK: [u8; 5] = [0xe9, 0x0b, 0x00, 0x00, 0x00];
        static GETTER: [u8; 8] = [0x48, 0x8d, 0x05, 0xe9, 0x06, 0x00, 0x00, 0xc3];
        static APPLY: [u8; 20] = [
            0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x38, 0x48, 0x83, 0xc4, 0x38, 0x5b, 0x5d, 0x5f, 0x5e, 0x8b, 0x41, 0x50, 0xc3,
        ];
        let layout = Layout { thunk_at: 0x100, thunk: &THUNK, getter_at: 0x110, getter_head: &GETTER, apply_at: 0x200, apply_head: &APPLY };
        let stores = [Store { offset: 0x50, value: 1 }, Store { offset: 0x68, value: 3 }];
        // SAFETY: fresh memory of our own, written and run inside it.
        unsafe {
            let image = VirtualAlloc(std::ptr::null(), 0x10000, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) as *mut u8;
            assert!(!image.is_null());
            std::ptr::copy_nonoverlapping(THUNK.as_ptr(), image.add(0x100), THUNK.len());
            std::ptr::copy_nonoverlapping(GETTER.as_ptr(), image.add(0x110), GETTER.len());
            std::ptr::copy_nonoverlapping(APPLY.as_ptr(), image.add(0x200), APPLY.len());
            let settings = image.add(0x800);
            let get: extern "system" fn() -> *mut u8 = std::mem::transmute(image.add(0x100));
            let apply_fn: extern "system" fn(*mut u8) -> u32 = std::mem::transmute(image.add(0x200));
            assert_eq!(get(), settings);
            assert_eq!(apply_fn(settings), 0);
            assert_eq!(apply(image as usize, 0x10000, &layout, &stores), Patched::Done);
            assert_eq!(get(), settings);
            assert_eq!(settings.add(0x50).cast::<u32>().read(), 1);
            assert_eq!(settings.add(0x68).cast::<u32>().read(), 3);
            let other = image.add(0xa00);
            assert_eq!(apply_fn(other), 1);
            assert_eq!(other.add(0x68).cast::<u32>().read(), 3);
            assert_eq!(apply(image as usize, 0x10000, &layout, &stores), Patched::Differs);
            VirtualFree(image.cast(), 0, MEM_RELEASE);
        }
    }
}
