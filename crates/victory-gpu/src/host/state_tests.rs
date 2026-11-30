use super::{legal_for, sane_parts, texture_state};

const ALL: u32 = 0x1 | 0x2 | 0x4;

/// The measured cases: what failed `Close`
/// comes out as a state that passes it.
#[test]
fn a_write_state_stands_alone() {
    for (asked, made) in [
        (0x480, 0x400),   // COPY_DEST | PIXEL_SHADER_RESOURCE
        (0x88, 0x8),      // UNORDERED_ACCESS | PIXEL_SHADER_RESOURCE
        (0x84, 0x4),      // RENDER_TARGET | PIXEL_SHADER_RESOURCE
        (0xC, 0x4),       // RENDER_TARGET | UNORDERED_ACCESS
        (0x30, 0x10),     // DEPTH_WRITE | DEPTH_READ
        (0x90, 0x10),     // DEPTH_WRITE | PIXEL_SHADER_RESOURCE
        (0x1400, 0x400),  // RESOLVE_DEST | COPY_DEST
        (0xC00, 0x400),   // COPY_DEST | COPY_SOURCE
        (0x1080, 0x1000), // RESOLVE_DEST | PIXEL_SHADER_RESOURCE
    ] {
        assert_eq!(legal_for(ALL, asked), made, "{asked:#x}");
    }
}

#[test]
fn states_d3d12_takes_stay_as_they_are() {
    for state in [
        0, 0x4, 0x8, 0x10, 0x20, 0x40, 0x80, 0xC0, 0x400, 0x800, 0x8C0, 0x1000, 0x2000, 0x2080, 0xE0, 0x820,
        0x0100_28C0,
    ] {
        assert_eq!(legal_for(ALL, state), state, "{state:#x}");
        assert_eq!(sane_parts(state), (state, [false, false]), "{state:#x}");
    }
}

#[test]
fn bits_that_are_no_texture_state_go() {
    for bit in [
        0x4000, 0x8000, 0x1_0000, 0x2_0000, 0x4_0000, 0x8_0000, 0x10_0000, 0x20_0000, 0x40_0000, 0x80_0000,
    ] {
        assert_eq!(legal_for(ALL, bit | 0x80), 0x80, "{bit:#x}");
        assert_eq!(legal_for(ALL, bit), 0, "{bit:#x}");
    }
    assert_eq!(legal_for(ALL, texture_state(0xAC3)), 0x8C0);
    assert_eq!(sane_parts(0x4080), (0x80, [true, false]));
    assert_eq!(sane_parts(0x4480), (0x400, [true, true]));
}

/// What `Close` takes as a texture state of a transition: only the eleven
/// texture states, none the texture's flags forbid, and a write state alone.
fn close_takes(flags: u32, state: u32) -> bool {
    let needs = |bits: u32, flag: u32| state & bits != 0 && flags & flag == 0;
    state & !0x0100_3CFC == 0
        && !needs(0x4, 0x1)
        && !needs(0x10 | 0x20, 0x2)
        && !needs(0x8, 0x4)
        && !(state & (0x40 | 0x80) != 0 && flags & 0x8 != 0)
        && (state & (0x4 | 0x8 | 0x10 | 0x400 | 0x1000) == 0 || state.is_power_of_two())
}

/// Whatever the title asks, on whatever texture: the state that comes
/// out is one `Close` takes.
#[test]
fn every_state_comes_out_as_one_close_takes() {
    for flags in [0u32, 0x1, 0x2, 0x4, 0x5, 0x2 | 0x8, 0x1 | 0x8] {
        for high in [0u32, 0x0100_0000, 0x0080_0000, 0x0041_0000, 0xFE00_0000] {
            for low in 0..0x1_0000u32 {
                let asked = high | low;
                let after = legal_for(flags, texture_state(asked));
                assert!(close_takes(flags, after), "flags {flags:#x}: {asked:#x} became {after:#x}");
            }
        }
    }
}

/// The flags decide first: a state the texture cannot have is no part
/// of a mix.
#[test]
fn a_forbidden_write_state_leaves_the_read_states() {
    assert_eq!(legal_for(0x2, 0x8 | 0x20 | 0x80), 0x20 | 0x80);
    assert_eq!(legal_for(0, 0x4 | 0x80), 0x80);
    assert_eq!(legal_for(0x4, 0x8 | 0x80), 0x8);
}
