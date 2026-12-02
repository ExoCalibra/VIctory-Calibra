//! Everything specific to the title: its container formats, build
//! identities, and the hooks we place in its code (located by per-build
//! offsets or byte-pattern signatures). What may and may not be stored here
//! is defined in docs/asset-policy.md.

pub mod prompts;
pub mod sgd5;

/// A specific build of the title executable we know how to run.
#[derive(Debug, Clone, Copy)]
pub struct KnownBuild {
    /// Our own label, e.g. "1.0.0 retail".
    pub label: &'static str,
    /// BLAKE3 of the original executable, hex.
    pub blake3: &'static str,
    /// Where the build keeps what the keyboard prompts hook needs.
    pub key_prompts: Option<prompts::HookOffsets>,
    /// Changes to its code made before it is mapped.
    pub patches: &'static [CodePatch],
    /// The title's graphics heap, for `VICTORY_HEAP_TWIN` (`None`: not known
    /// for this build, the switch does nothing).
    pub graphics_heap: Option<GraphicsHeap>,
    /// The places `VICTORY_CBV_ALIGN` changes so constant buffers start on
    /// 256 bytes (`None`: not known for this build).
    pub cbv_align: Option<CbvAlign>,
    /// Offsets in the mapped image of flag stores that `VICTORY_WRITE_SITES=auto`
    /// makes look first (`victory_loader::write_sites`).
    pub write_sites: &'static [u32],
}

/// How the title asks for its graphics heap: one reservation below 4 GiB of
/// `total` bytes with allocation type `kind`, later split into parts whose
/// first `prefix` bytes stay as they are and whose rest gets the ReBAR twin.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GraphicsHeap {
    pub total: usize,
    pub prefix: usize,
    pub kind: u32,
}

/// A change to title code that goes through code of ours: at `rva`, the
/// bytes `expect` become a jump to `body` (our own instructions), which
/// jumps back to the instruction after them.
#[derive(Debug, Clone, Copy)]
pub struct CodeDetour {
    pub name: &'static str,
    pub rva: u32,
    pub expect: &'static [u8],
    pub body: &'static [u8],
}

/// The places `VICTORY_CBV_ALIGN` changes so that the title's constant
/// buffers start on 256 bytes instead of 16.
#[derive(Debug, Clone, Copy)]
pub struct CbvAlign {
    pub pool: &'static [CodePatch],
    pub view_block: CodePatch,
    pub heap_shifts: &'static [CodePatch],
    pub heap_rounds: &'static [CodeDetour],
}

const MOV_R8D_16: &[u8] = &[0x41, 0xb8, 0x10, 0x00, 0x00, 0x00];
const MOV_R8D_256: &[u8] = &[0x41, 0xb8, 0x00, 0x01, 0x00, 0x00];

const fn pool_site(name: &'static str, rva: u32) -> CodePatch {
    CodePatch { name, rva, expect: MOV_R8D_16, write: MOV_R8D_256 }
}

/// A change to title code: at `rva`, the bytes `expect` (a short signature
/// checked before anything is written) become `write`, our own code.
#[derive(Debug, Clone, Copy)]
pub struct CodePatch {
    /// Our name for it, as logged.
    pub name: &'static str,
    pub rva: u32,
    pub expect: &'static [u8],
    pub write: &'static [u8],
}

/// `mov eax, 6; ret`: the upscaler a Series X uses.
const UPSCALER_6: &[u8] = &[0xb8, 0x06, 0x00, 0x00, 0x00, 0xc3];

/// Builds we support.
pub const KNOWN_BUILDS: &[KnownBuild] = &[KnownBuild {
    label: "Xbox Series master",
    blake3: "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93",
    key_prompts: Some(prompts::HookOffsets {
        movie_address_builder: prompts::PointerOffset(0x62f_3388),
        string_assign: prompts::CodeOffset(0xeb_ba60),
    }),
    // The title picks its upscaler by console: on a Series S with the
    // FidelityFX upscaler's capability, FSR 4 (type 7), else its own
    // (type 6, as on a Series X). Both functions that make the choice
    // return 6, so a Series S runs its own render profile with its own
    // upscaler. (From fxceless/victory-fork#798, where FSR 4's frames were
    // black with `--console series-s`.) On this tree FSR 4 runs, through
    // the translator, and costs: in the prologue's cell (RTX 3090 Ti,
    // 4,300 to 4,700 draws a frame) a median of 28.5 frames a second with
    // it against 30.9 without, 88 against 38 MB a frame of title memory
    // copied for the card and 21.6 against 0.8 MB a frame copied back.
    // Not applied when the title's FidelityFX path is asked for (DLSS,
    // frame generation, `VICTORY_FSR_PATH`: `victory run` says so).
    patches: &[
        CodePatch {
            name: "upscaler choice",
            rva: 0x7e_93f0,
            expect: &[0x48, 0x83, 0xec, 0x28, 0x80, 0x3d],
            write: UPSCALER_6,
        },
        CodePatch {
            name: "upscaler choice (the per-frame copy)",
            rva: 0x540_0190,
            expect: &[0x48, 0x83, 0xec, 0x28, 0x48, 0x8b],
            write: UPSCALER_6,
        },
    ],
    // 185 MB in five parts; the first two (10 MB and 1 MB) keep their
    // treatment, the last three are the transient pool, the per-frame arenas
    // and the constant heaps the card reads.
    graphics_heap: Some(GraphicsHeap { total: 0xb90_0000, prefix: 0xb0_0000, kind: 0x4_2000 }),
    cbv_align: Some(CbvAlign {
        pool: &[
            pool_site("graphics constants, copied", 0x3_78dd),
            pool_site("graphics constants, written by a callback", 0x248_d6ed),
            pool_site("graphics constants, copied (second form)", 0x4d9_f530),
            pool_site("compute constants, copied", 0x4_c11d),
            pool_site("compute constants, written by a callback", 0x248_d79d),
            pool_site("compute constants, copied (second form)", 0x4ee_ccd0),
        ],
        view_block: CodePatch {
            name: "per-view constant block",
            rva: 0x2bd_271a,
            expect: &[0x41, 0xb8, 0x01, 0x00, 0x00, 0x00],
            write: MOV_R8D_256,
        },
        heap_shifts: &[
            CodePatch {
                name: "material heap: units",
                rva: 0x5ac_f120,
                expect: &[0x48, 0xc1, 0xea, 0x04],
                write: &[0x48, 0xc1, 0xea, 0x08],
            },
            CodePatch {
                name: "material heap: address of a unit",
                rva: 0xf_a08f,
                expect: &[0x48, 0xc1, 0xe0, 0x04],
                write: &[0x48, 0xc1, 0xe0, 0x08],
            },
            CodePatch {
                name: "material heap: first unit given back",
                rva: 0x4fb_0356,
                expect: &[0x48, 0xc1, 0xe8, 0x04],
                write: &[0x48, 0xc1, 0xe8, 0x08],
            },
        ],
        heap_rounds: &[
            CodeDetour {
                name: "material heap: units taken",
                rva: 0xf_9f11,
                expect: &[0x48, 0x83, 0xc2, 0x0f, 0x48, 0xc1, 0xea, 0x04],
                body: &[0x48, 0x81, 0xc2, 0xff, 0x00, 0x00, 0x00, 0x48, 0xc1, 0xea, 0x08],
            },
            CodeDetour {
                name: "material heap: units given back",
                rva: 0x4fb_033b,
                expect: &[0x49, 0x83, 0xc0, 0x0f, 0x49, 0xc1, 0xe8, 0x04],
                body: &[0x49, 0x81, 0xc0, 0xff, 0x00, 0x00, 0x00, 0x49, 0xc1, 0xe8, 0x08],
            },
        ],
    }),
    // `or byte [r9+9eh], 1` and `or byte [r9+31h], 80h`: "drawn this frame"
    // flags raised again at nearly every use, in memory the card reads.
    write_sites: &[0x4e9_d2ae, 0x4e9_d821],
}];

/// Looks up a build by the BLAKE3 hash of its executable.
pub fn identify(blake3_hex: &str) -> Option<&'static KnownBuild> {
    KNOWN_BUILDS
        .iter()
        .find(|b| b.blake3.eq_ignore_ascii_case(blake3_hex))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_builds_are_well_formed() {
        for build in KNOWN_BUILDS {
            assert_eq!(build.blake3.len(), 64);
            assert!(build.blake3.bytes().all(|b| b.is_ascii_hexdigit()));
            assert_eq!(
                identify(&build.blake3.to_uppercase()).map(|b| b.label),
                Some(build.label)
            );
            for patch in build.patches {
                assert!(!patch.write.is_empty(), "{}", patch.name);
                assert_eq!(patch.expect.len(), patch.write.len(), "{}", patch.name);
            }
        }
        assert!(identify("00").is_none());
    }
}
