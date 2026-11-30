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

#[test]
fn scoped_uav_barriers_dedup_and_sync_card_compare() {
    use super::{CARD_COMPARE, card_pass, compile, host, scoped_uav_barriers};
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::core::Interface;

    let Some(host) = host() else {
        return;
    };
    let (shadow_buf, shadow_ptr) = host.shared_buffer(128 * 1024).unwrap();
    let (before_buf, before_ptr) = host.shared_buffer(4096).unwrap();
    let (differs_buf, differs_ptr) = host.shared_buffer(4096).unwrap();

    // 1. Empty input emits no barriers; duplicates collapse in first-seen order
    //    and every barrier carries its exact non-null COM resource pointer.
    assert!(scoped_uav_barriers(std::iter::empty()).is_empty());
    let barriers = scoped_uav_barriers([&shadow_buf, &before_buf, &shadow_buf, &differs_buf, &before_buf]);
    assert_eq!(barriers.len(), 3);
    let want_raws = [shadow_buf.as_raw(), before_buf.as_raw(), differs_buf.as_raw()];
    for (b, want) in barriers.iter().zip(want_raws) {
        assert_eq!(b.Type, D3D12_RESOURCE_BARRIER_TYPE_UAV);
        // SAFETY: `Type == UAV` selects the `UAV` union variant.
        let res = unsafe { &b.Anonymous.UAV.pResource };
        let ptr = res.as_ref().expect("scoped UAV barrier must carry non-null resource").as_raw();
        assert_eq!(ptr, want);
    }

    // 2. End-to-end GPU check: `CARD_COMPARE` hashes two 64 KiB pieces, a
    //    compute shader mutates piece 1 via UAV, scoped UAV barriers synchronize
    //    `shadow_buf`/`before_buf`/`differs_buf`, and `CARD_COMPARE` mode 1
    //    flags piece 1 (`1`) while leaving piece 0 untouched (`0`).
    const MUTATE_PIECE1: &str = r#"
#define RS "UAV(u0)"
RWByteAddressBuffer buf : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint acc = tid.x + 1u;
    [loop]
    for (uint i = 0u; i < 4000u; ++i) {
        acc = acc * 1664525u + 1013904223u;
    }
    if (tid.x == 0u && (acc | 1u) != 0u) {
        buf.Store(65536 + 16, 0xCAFEBABEu);
    }
}
"#;
    let cmp_code = compile(CARD_COMPARE, windows::core::s!("main"), windows::core::s!("cs_5_1")).unwrap();
    let mut_code = compile(MUTATE_PIECE1, windows::core::s!("main"), windows::core::s!("cs_5_1")).unwrap();
    // SAFETY: valid compiled compute shaders with embedded root signatures.
    let (cmp_root, cmp_pso, mut_root, mut_pso) = unsafe {
        let cmp_root: ID3D12RootSignature = host.device.CreateRootSignature(0, &cmp_code).unwrap();
        let cmp_pso: ID3D12PipelineState = host
            .device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&cmp_root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: cmp_code.as_ptr().cast(), BytecodeLength: cmp_code.len() },
                ..Default::default()
            })
            .unwrap();
        let mut_root: ID3D12RootSignature = host.device.CreateRootSignature(0, &mut_code).unwrap();
        let mut_pso: ID3D12PipelineState = host
            .device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&mut_root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: mut_code.as_ptr().cast(), BytecodeLength: mut_code.len() },
                ..Default::default()
            })
            .unwrap();
        (cmp_root, cmp_pso, mut_root, mut_pso)
    };
    // SAFETY: mappings cover their full buffer sizes.
    unsafe {
        std::ptr::write_bytes(shadow_ptr, 0x33, 128 * 1024);
        std::ptr::write_bytes(before_ptr, 0, 4096);
        std::ptr::write_bytes(differs_ptr, 0xFF, 4096);
    }
    let span = crate::shadow::CardSpan { first: 0, pieces: 2, skew: 0, from: 0, to: 128 * 1024 };

    // List 1: seed baseline hashes (`mode = 0`).
    let seed = host.new_list().unwrap();
    // SAFETY: open list, live PSO/root signature/buffers.
    unsafe {
        let differs_gpu = differs_buf.GetGPUVirtualAddress();
        seed.list.SetComputeRootSignature(&cmp_root);
        seed.list.SetPipelineState(&cmp_pso);
        seed.list.SetComputeRootShaderResourceView(1, shadow_buf.GetGPUVirtualAddress());
        seed.list.SetComputeRootUnorderedAccessView(2, before_buf.GetGPUVirtualAddress());
        seed.list.SetComputeRootUnorderedAccessView(3, differs_gpu);
        seed.list.SetComputeRootUnorderedAccessView(4, differs_gpu);
        seed.list.SetComputeRootUnorderedAccessView(5, differs_gpu);
        card_pass(&seed.list, &span, 128 * 1024, 0, 0, [0; 3]);
    }
    seed.close();

    // List 2: title compute shader mutates piece 1 via UAV.
    let writer = host.new_list().unwrap();
    // SAFETY: open list, live PSO/root signature/buffer.
    unsafe {
        writer.list.SetComputeRootSignature(&mut_root);
        writer.list.SetPipelineState(&mut_pso);
        writer.list.SetComputeRootUnorderedAccessView(0, shadow_buf.GetGPUVirtualAddress());
        writer.list.Dispatch(256, 1, 1);
    }
    writer.close();

    // List 3: compare prelude with resource-scoped UAV barriers (`mode = 1`).
    let check = host.new_list().unwrap();
    // SAFETY: open list, live PSO/root signature/buffers.
    unsafe {
        let uav = scoped_uav_barriers([&shadow_buf, &before_buf, &differs_buf]);
        check.list.ResourceBarrier(&uav);
        let differs_gpu = differs_buf.GetGPUVirtualAddress();
        check.list.SetComputeRootSignature(&cmp_root);
        check.list.SetPipelineState(&cmp_pso);
        check.list.SetComputeRootShaderResourceView(1, shadow_buf.GetGPUVirtualAddress());
        check.list.SetComputeRootUnorderedAccessView(2, before_buf.GetGPUVirtualAddress());
        check.list.SetComputeRootUnorderedAccessView(3, differs_gpu);
        check.list.SetComputeRootUnorderedAccessView(4, differs_gpu);
        check.list.SetComputeRootUnorderedAccessView(5, differs_gpu);
        card_pass(&check.list, &span, 128 * 1024, 0, 1, [0; 3]);
    }
    check.close();

    host.execute(&[&seed, &writer, &check]);
    assert_eq!(host.log_messages(), None);

    // SAFETY: GPU execution finished (`host.execute` waited).
    let got = unsafe { std::slice::from_raw_parts(differs_ptr.cast::<u32>(), 2) };
    assert_eq!(got[0] & 1, 0, "piece 0 must remain unchanged");
    assert_eq!(got[1] & 1, 1, "piece 1 must be flagged after heavy UAV write");
    assert_ne!(got[0] >> 1, got[1] >> 1, "piece hashes must differ after mutation");
}
