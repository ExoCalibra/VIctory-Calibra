//! Hardware ray-tracing support (DXR 1.1: native BLAS/TLAS builds via
//! `ID3D12Device5` / `ID3D12GraphicsCommandList4` and SM 6.6 `RayQuery`
//! execution on the host GPU's RT cores).
//!
//! Gated behind `VICTORY_HW_RT=1`. When enabled and the host GPU supports
//! `D3D12_RAYTRACING_TIER_1_1`, VIctory intercepts `XboxBvhBuilder.dll` via
//! HLE, builds native host BLASes and TLASes keyed by console GPU VA, remaps
//! TLAS `D3D12_RAYTRACING_INSTANCE_DESC::AccelerationStructure` addresses on
//! the GPU with a tiny compute shader, and hands host TLAS GPU VAs to lifted
//! `RayQuery` trace shaders.
//!
//! Ported from Leslie-d-a/VIctory-NVIDIA-HWRT 61e389e0 + 5f55bca8 (hwrt branch
//! 7fdb87fa); original by dakisback2/VIctory-Nvidia-Linux ecc49d5b and 72f8316a
//! (GPL-3.0). Adapted to this tree: its descriptor views, residency books and
//! counters.
//!
//! What the card is given is made safe at each build (#3706, a device removal
//! after minutes with no command of the title's among those it stopped):
//! - indices are copied on the card and a triangle naming a vertex at or past
//!   `VertexCount` becomes `0,0,0` (`clamp_ib`), at every build and refit,
//!   whatever the CPU could read of the title's buffer, and a geometry that
//!   cannot be given keeps its place as an inactive one, so `GeometryIndex`
//!   stays the title's (idea from mrvdkpro/VIctory-NativeRT);
//! - positions that are not finite or farther than 1e10 become NaN, which DXR
//!   takes for an inactive triangle (`copy_vb`, and [`sane_position`] for the
//!   vertices decoded here) (idea from mrvdkpro/VIctory-NativeRT);
//! - every build has scratch and instance memory of its own, used again only
//!   once the list that used it has run its last time ([`LeasePool`]), and a
//!   TLAS keeps the BLASes it may name until it is built again or let go
//!   (idea from akimfomin/VIctory-NVIDIA-Lab issue #8 (TuxBox #455)).

// The `XboxBvhBuilder` entry points take the title's pointers as the DLL's do
// (`victory-hle`'s `xboxbvh` calls them from its exports), as `descriptor.rs`.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Interface, s};

use crate::host::{HostList, host, retire, retire_resource};
use crate::object::{E_INVALIDARG, HRESULT, S_OK, This};

/// `VICTORY_HW_RT=1` (off by default; being measured): hardware ray tracing.
/// The title's `XboxBvhBuilder` calls (`victory-hle`'s `xboxbvh` module, in
/// place of the title's DLL) become DXR 1.1 structures built by the host, and
/// the translator lifts the console's traversal loops to `RayQuery`
/// (`victory_shader::emit::hw_rt`, the same variable). Not with
/// `VICTORY_BVH_BUILDER=1`: the DLL is replaced, so its builder never runs;
/// with both set hardware ray tracing is kept and `VICTORY_BVH_BUILDER` is
/// made `0` here, at load, before anything reads it.
pub fn requested() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_HW_RT").is_some_and(|v| v == "1");
        if on && std::env::var_os("VICTORY_BVH_BUILDER").is_some_and(|v| v == "1") {
            tracing::warn!(
                "VICTORY_HW_RT=1 with VICTORY_BVH_BUILDER=1: hardware ray tracing kept, the title's structure builder off"
            );
            // SAFETY: read once at load (the HLE module list), before the
            // threads that read the builder's switch run.
            unsafe { std::env::set_var("VICTORY_BVH_BUILDER", "0") };
        }
        if on && std::env::var_os("VICTORY_BVH_MISS").is_some_and(|v| v != "1") {
            tracing::warn!(
                "VICTORY_BVH_MISS=0 overridden: with VICTORY_HW_RT=1 the console structures are never written, so loops left on the software walk miss every node"
            );
        }
        if on && !victory_shader::emit::hw_rt_lift() {
            tracing::warn!(
                "VICTORY_HW_RT_LIFT=0 (diagnostic): structures built as usual, no traversal loop lifted, every ray misses"
            );
        }
        on
    })
}

/// Whether per-frame dynamic BLAS `PERFORM_UPDATE` refits are enabled
/// (on by default when `VICTORY_HW_RT=1`; set `VICTORY_HW_RT_REFIT=0` to
/// force full BLAS rebuilds).
fn blas_refit_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HW_RT_REFIT").is_none_or(|v| v != "0"))
}

/// Whether host BLAS allocations are suballocated from 16 MiB
/// `D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE` slabs instead of
/// issuing `CreateCommittedResource` per BLAS (on by default; set
/// `VICTORY_HWRT_BLAS_POOL=0` to revert to committed per-BLAS buffers).
fn blas_pool_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HWRT_BLAS_POOL").is_none_or(|v| v != "0"))
}

/// Queries the host D3D12 device's DXR raytracing tier.
pub(crate) fn raytracing_tier(device: &ID3D12Device) -> D3D12_RAYTRACING_TIER {
    let mut opts5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
    // SAFETY: plain CheckFeatureSupport query for OPTIONS5.
    let ok = unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS5,
            (&raw mut opts5).cast(),
            size_of_val(&opts5) as u32,
        )
    }
    .is_ok();
    if ok {
        opts5.RaytracingTier
    } else {
        D3D12_RAYTRACING_TIER_NOT_SUPPORTED
    }
}

/// Whether the host GPU supports DXR 1.1 (`RayQuery` + `ID3D12Device5` +
/// `ID3D12GraphicsCommandList4`).
pub(crate) fn supported(device: &ID3D12Device) -> bool {
    raytracing_tier(device).0 >= D3D12_RAYTRACING_TIER_1_1.0
        && device.cast::<ID3D12Device5>().is_ok()
}

/// Whether hardware RT is both requested and active on the host GPU.
pub(crate) fn active() -> bool {
    requested() && manager().is_some()
}

// ---------------------------------------------------------------------------
// Xbox GDK / D3D12 DXR ABI structs (verified against XboxBvhBuilder.dll)
// ---------------------------------------------------------------------------

/// `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS` (24 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XboxBuildInputs {
    /// 0 = TOP_LEVEL, 1 = BOTTOM_LEVEL.
    pub kind: u32,
    pub flags: u32,
    pub num_descs: u32,
    /// 0 = ARRAY, 1 = ARRAY_OF_POINTERS.
    pub descs_layout: u32,
    /// `InstanceDescs` (GPU VA) for TLAS, or `pGeometryDescs` / `ppGeometryDescs` for BLAS.
    pub descs: u64,
}
const _: () = assert!(size_of::<XboxBuildInputs>() == 0x18);

/// `D3D12_RAYTRACING_GEOMETRY_DESC` (56 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XboxGeometryDesc {
    /// 0 = TRIANGLES, 1 = PROCEDURAL_PRIMITIVE_AABBS.
    pub kind: u32,
    pub flags: u32,
    /// Triangles or AABBs payload (48 bytes).
    pub data: [u64; 6],
}
const _: () = assert!(size_of::<XboxGeometryDesc>() == 0x38);

/// `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC` (48 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XboxBuildDesc {
    pub dest_va: u64,
    pub inputs: XboxBuildInputs,
    pub source_va: u64,
    pub scratch_va: u64,
}
const _: () = assert!(size_of::<XboxBuildDesc>() == 0x30);

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XboxPostbuildDesc {
    pub dest_buffer: u64,
    pub info_type: u32,
    pub _pad: u32,
}
const _: () = assert!(size_of::<XboxPostbuildDesc>() == 0x10);

/// `D3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2` (80 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XboxBatchedBuildDesc2 {
    pub desc: XboxBuildDesc,
    pub num_postbuild_info_descs: u32,
    pub _pad: u32,
    pub postbuild_info_descs: *const XboxPostbuildDesc,
    pub stream_desc: [u64; 2],
}
const _: () = assert!(size_of::<XboxBatchedBuildDesc2>() == 0x50);

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO` (24 bytes).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct XboxPrebuildInfo {
    pub result_data_max_size: u64,
    pub scratch_data_size: u64,
    pub update_scratch_data_size: u64,
}
const _: () = assert!(size_of::<XboxPrebuildInfo>() == 0x18);

// ---------------------------------------------------------------------------
// Owned recording ops (safe across `VICTORY_THIN=1` worker threads)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
pub(crate) enum OwnedGeometry {
    Triangles {
        flags: u32,
        transform3x4: u64,
        index_format: u32,
        vertex_format: u32,
        index_count: u32,
        vertex_count: u32,
        index_buffer: u64,
        vertex_buffer: u64,
        vertex_stride: u64,
    },
    Aabbs {
        flags: u32,
        count: u64,
        start_address: u64,
        stride: u64,
    },
}

#[derive(Clone)]
pub(crate) struct OwnedBuild {
    pub dest_va: u64,
    pub source_va: u64,
    pub is_tlas: bool,
    pub is_rehydrate: bool,
    pub flags: u32,
    pub num_descs: u32,
    pub instance_descs_va: u64,
    pub geometries: Vec<OwnedGeometry>,
    pub postbuild: Vec<(u64, u32)>,
}

pub(crate) enum HwRtOp {
    Build(Vec<OwnedBuild>),
    Copy { dest: u64, src: u64, mode: u32 },
}

/// Converts a slice of `XboxGeometryDesc` (array or array-of-pointers) into
/// owned geometry descriptions.
///
/// # Safety
/// `inputs` must point to valid geometry descriptors for `inputs.num_descs`.
unsafe fn read_geometries(inputs: &XboxBuildInputs) -> Vec<OwnedGeometry> {
    if inputs.kind != 1 || inputs.num_descs == 0 || inputs.descs == 0 {
        return Vec::new();
    }
    let n = inputs.num_descs as usize;
    let mut out = Vec::with_capacity(n);
    // A null pointer keeps its place (`GeometryIndex`): it becomes an
    // inactive geometry of the kind of the others, given at the end.
    let mut nulls = Vec::new();
    for i in 0..n {
        let g = if inputs.descs_layout == 1 {
            // SAFETY: ARRAY_OF_POINTERS layout.
            let ptr = unsafe { *(inputs.descs as *const *const XboxGeometryDesc).add(i) };
            if ptr.is_null() {
                nulls.push(out.len());
                out.push(OwnedGeometry::Triangles {
                    flags: 0,
                    transform3x4: 0,
                    index_format: 0,
                    vertex_format: 0,
                    index_count: 0,
                    vertex_count: 0,
                    index_buffer: 0,
                    vertex_buffer: 0,
                    vertex_stride: 0,
                });
                continue;
            }
            // SAFETY: non-null geometry descriptor pointer.
            unsafe { ptr.read_unaligned() }
        } else {
            // SAFETY: contiguous ARRAY layout.
            unsafe { (inputs.descs as *const XboxGeometryDesc).add(i).read_unaligned() }
        };
        if g.kind == 0 {
            let transform3x4 = g.data[0];
            let index_format = g.data[1] as u32;
            let vertex_format = (g.data[1] >> 32) as u32;
            let index_count = g.data[2] as u32;
            let vertex_count = (g.data[2] >> 32) as u32;
            let index_buffer = g.data[3];
            let vertex_buffer = g.data[4];
            let vertex_stride = g.data[5];
            out.push(OwnedGeometry::Triangles {
                flags: g.flags & 0x3,
                transform3x4,
                index_format,
                vertex_format,
                index_count,
                vertex_count,
                index_buffer,
                vertex_buffer,
                vertex_stride,
            });
        } else {
            out.push(OwnedGeometry::Aabbs {
                flags: g.flags & 0x3,
                count: g.data[0],
                start_address: g.data[1],
                stride: g.data[2],
            });
        }
    }
    if out.iter().any(|g| matches!(g, OwnedGeometry::Aabbs { .. })) {
        for i in nulls {
            out[i] = OwnedGeometry::Aabbs { flags: 0, count: 0, start_address: 0, stride: 0 };
        }
    }
    out
}

/// Masks console build flags to PC-valid `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS`.
fn pc_build_flags(flags: u32, want_compaction: bool) -> D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS {
    // PC bits: ALLOW_UPDATE(0x1) | ALLOW_COMPACTION(0x2) | PREFER_FAST_TRACE(0x4)
    //        | PREFER_FAST_BUILD(0x8) | MINIMIZE_MEMORY(0x10) | PERFORM_UPDATE(0x20)
    let mut f = flags & 0x3F;
    if want_compaction {
        f |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION.0 as u32;
    }
    // D3D12 forbids both PREFER_FAST_TRACE and PREFER_FAST_BUILD together.
    if (f & 0x4) != 0 && (f & 0x8) != 0 {
        f &= !0x8;
    }
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(f as i32)
}

/// The title builder's own geometry formats (worked out from
/// `XboxBvhBuilder.dll::LoadTriangles`):
/// - `IndexFormat == 53` (`DXGI_FORMAT_R16_TYPELESS`): meshlet-compressed index buffer.
/// - `VertexFormat == 16` (`DXGI_FORMAT_R32G32_FLOAT`): 24-24-16 quantized 3D
///   positions (8 bytes/vertex) with a 32-byte `(bias.xyz, swizzle, scale.xyz)`
///   header at `VertexBuffer.StartAddress - 0x20`.
const TITLE_MESHLET_IFMT: u32 = 53;
const TITLE_QUANT24_VFMT: u32 = 16;

fn pc_vertex_format(console_fmt: u32) -> DXGI_FORMAT {
    match crate::resource::pc_format(console_fmt) {
        // D3D12 DXR forbids 4-component float32 and typeless vertex formats;
        // XYZ layout is identical to R32G32B32_FLOAT (and XY to R32G32_FLOAT)
        // with the original stride. the title's quant24 (16) is decoded to float3.
        1 | 2 | 5 | TITLE_QUANT24_VFMT => DXGI_FORMAT_R32G32B32_FLOAT,
        15 => DXGI_FORMAT_R32G32_FLOAT,
        f => DXGI_FORMAT(f as i32),
    }
}

/// Returns the required byte alignment for a DXR 1.1 supported `VertexFormat`,
/// or `None` if `fmt` is not a valid DXR triangle vertex format.
fn dxr_vertex_align(fmt: DXGI_FORMAT) -> Option<u64> {
    match fmt {
        DXGI_FORMAT_R32G32B32_FLOAT
        | DXGI_FORMAT_R32G32_FLOAT
        | DXGI_FORMAT_R10G10B10A2_UNORM => Some(4),
        DXGI_FORMAT_R16G16B16A16_FLOAT
        | DXGI_FORMAT_R16G16_FLOAT
        | DXGI_FORMAT_R16G16B16A16_SNORM
        | DXGI_FORMAT_R16G16_SNORM
        | DXGI_FORMAT_R16G16B16A16_UNORM
        | DXGI_FORMAT_R16G16_UNORM => Some(2),
        DXGI_FORMAT_R8G8B8A8_UNORM
        | DXGI_FORMAT_R8G8_UNORM
        | DXGI_FORMAT_R8G8B8A8_SNORM
        | DXGI_FORMAT_R8G8_SNORM => Some(1),
        _ => None,
    }
}

fn pc_index_format(console_fmt: u32) -> DXGI_FORMAT {
    match crate::resource::pc_format(console_fmt) {
        0 => DXGI_FORMAT_UNKNOWN,
        39 | 42 => DXGI_FORMAT_R32_UINT,
        TITLE_MESHLET_IFMT | 57 => DXGI_FORMAT_R16_UINT,
        other => DXGI_FORMAT(other as i32),
    }
}

fn format_bytes(fmt: DXGI_FORMAT) -> u64 {
    crate::resource::element(fmt.0 as u32).map_or(12, |(b, _)| b)
}

/// Returns how many contiguous committed, CPU-readable bytes exist starting at
/// `addr` (stopping as soon as at least `min_bytes` are confirmed; may return
/// more when the final `VirtualQuery` region extends further).
fn readable_extent(addr: u64, min_bytes: u64) -> u64 {
    #[repr(C)]
    #[derive(Default)]
    struct MemBasicInfo {
        base_address: usize,
        allocation_base: usize,
        allocation_protect: u32,
        partition_id: u16,
        _pad: u16,
        region_size: usize,
        state: u32,
        protect: u32,
        ty: u32,
        _pad2: u32,
    }
    unsafe extern "system" {
        fn VirtualQuery(
            address: *const std::ffi::c_void,
            buffer: *mut MemBasicInfo,
            length: usize,
        ) -> usize;
    }
    const MEM_COMMIT: u32 = 0x1000;
    const PAGE_NOACCESS: u32 = 0x01;
    const PAGE_GUARD: u32 = 0x100;

    if addr == 0 || min_bytes == 0 {
        return 0;
    }
    // Views the runtime keeps in its books alone (`VICTORY_SOFT_VIEWS`) are
    // placeholders to Windows until something touches them: make them
    // mappings of the host's before asking about the pages, as every touch
    // the fault handler does not see must (`watch::materialize`). Without
    // this nearly every the title's quant24 VB and meshlet IB read as not there
    // and the ray-tracing scene had 7 meshes instead of ~950 (nvrt-1).
    crate::watch::materialize(addr as usize, min_bytes as usize);
    let mut cur = addr;
    let end = addr.saturating_add(min_bytes);
    while cur < end {
        let mut mbi = MemBasicInfo::default();
        // SAFETY: plain VirtualQuery on a process VA.
        let got = unsafe { VirtualQuery(cur as *const std::ffi::c_void, &mut mbi, size_of::<MemBasicInfo>()) };
        if got == 0 || mbi.state != MEM_COMMIT {
            break;
        }
        if (mbi.protect & 0xFF) == PAGE_NOACCESS || (mbi.protect & PAGE_GUARD) != 0 {
            break;
        }
        let next = (mbi.base_address as u64).saturating_add(mbi.region_size as u64);
        if next <= cur {
            break;
        }
        cur = next;
    }
    cur.saturating_sub(addr)
}

/// Returns how many contiguous committed, CPU-readable bytes exist starting at
/// `addr` (capped at `max_bytes`).
fn readable_len(addr: u64, max_bytes: u64) -> u64 {
    readable_extent(addr, max_bytes).min(max_bytes)
}

fn title_readable(addr: u64, len: u64) -> bool {
    len > 0 && readable_extent(addr, len) >= len
}

#[inline]
fn align_stage(stage: &mut Vec<u8>) -> u64 {
    let rem = stage.len() & 15;
    if rem != 0 {
        stage.resize(stage.len() + (16 - rem), 0);
    }
    stage.len() as u64
}

/// Decodes the title's meshlet-compressed index buffer (`IndexFormat == 53`,
/// `DXGI_FORMAT_R16_TYPELESS`) into standard `DXGI_FORMAT_R16_UINT` indices
/// appended into `stage`.
///
/// Format (verified against `XboxBvhBuilder.dll::LoadTriangles`):
/// - `[0..4]`: `num_meshlets = w0 & 0x1FFFF`
/// - `[4..8]`: `num_packed_tris = w1`
/// - `[12 .. 12 + num_meshlets*16]`: 16-byte meshlet headers;
///   `base_vi = ((m0 << 2) & 0x10000) | (m1 & 0xFFFF)`
/// - `[packed_tris_off .. packed_tris_off + num_packed_tris*4]`: 4-byte packed
///   triangles `(i0_loc:7, i1_loc:7, i2_loc:7, meshlet_id:11)`
/// - `[vertex_indices_off ..]`: `u16` vertex indices referenced by `base_vi + i_loc`
fn decode_title_meshlet_ib(
    ib_va: u64,
    icount: u32,
    vertex_count: u32,
    flip_winding: bool,
    stage: &mut Vec<u8>,
) -> Option<(u64, u32)> {
    let ib = ib_va & !3;
    let req_tris = icount / 3;
    if ib == 0 || req_tris == 0 || vertex_count == 0 {
        return None;
    }
    let mut known_readable = readable_extent(ib, 12);
    if known_readable < 12 {
        return None;
    }
    // SAFETY: `known_readable >= 12` verified.
    let (w0, w1) = unsafe {
        let p = ib as *const u32;
        (p.read_unaligned(), p.add(1).read_unaligned())
    };
    let num_meshlets = w0 & 0x1_FFFF;
    let num_packed_tris = w1;
    let tris = req_tris.min(num_packed_tris);
    if num_meshlets == 0 || tris == 0 {
        return None;
    }
    let packed_tris_off = 12u64.checked_add(u64::from(num_meshlets) * 16)?;
    let vertex_indices_off = packed_tris_off.checked_add(u64::from(num_packed_tris) * 4)?;
    if known_readable < vertex_indices_off {
        known_readable = readable_extent(ib, vertex_indices_off);
        if known_readable < vertex_indices_off {
            return None;
        }
    }
    let vi_addr = ib.checked_add(vertex_indices_off)?;
    let base_ptr = ib as *const u8;
    let packed_ptr = (ib + packed_tris_off) as *const u32;

    // Decode reachable meshlet `base_vi` headers (`meshlet_id` is 11 bits) into a
    // stack array and compute the exact max `(base_vi + i_loc)` referenced by `tris`
    // before querying past `known_readable`.
    let reachable_meshlets = num_meshlets.min(2048) as usize;
    let mut meshlet_base_vi = [0u32; 2048];
    for (m, slot) in meshlet_base_vi[..reachable_meshlets].iter_mut().enumerate() {
        let m_off = 12usize + m * 16;
        // SAFETY: `m < num_meshlets` is inside `[12, packed_tris_off)` verified above.
        let (m0, m1) = unsafe {
            let mp = base_ptr.add(m_off).cast::<u32>();
            (mp.read_unaligned(), mp.add(1).read_unaligned())
        };
        *slot = ((m0 << 2) & 0x1_0000) | (m1 & 0xFFFF);
    }
    let meshlet_base_vi = &meshlet_base_vi[..reachable_meshlets];

    let mut needed_vi_u16s = 0u64;
    for t in 0..tris as usize {
        // SAFETY: `known_readable >= vertex_indices_off` covers all packed tris.
        let packed = unsafe { packed_ptr.add(t).read_unaligned() };
        let meshlet_id = (packed >> 21) & 0x7FF;
        if let Some(&base_vi) = meshlet_base_vi.get(meshlet_id as usize) {
            let i0_loc = packed & 0x7F;
            let i1_loc = (packed >> 7) & 0x7F;
            let i2_loc = (packed >> 14) & 0x7F;
            let max_loc = i0_loc.max(i1_loc).max(i2_loc);
            needed_vi_u16s = needed_vi_u16s.max(u64::from(base_vi + max_loc) + 1);
        }
    }

    let max_vi_u16s = if needed_vi_u16s > 0 {
        let need_bytes = needed_vi_u16s * 2;
        let already = known_readable.saturating_sub(vertex_indices_off);
        let got = if already >= need_bytes {
            needed_vi_u16s
        } else {
            readable_len(vi_addr, need_bytes) / 2
        };
        if got == 0 {
            return None;
        }
        got
    } else {
        0
    };

    let stage_off = align_stage(stage);
    stage.reserve((tris as usize) * 6);
    let vi_ptr = vi_addr as *const u16;
    let mut bad_tris = 0u32;

    for t in 0..tris as usize {
        // SAFETY: `known_readable >= vertex_indices_off` covers all packed tris.
        let packed = unsafe { packed_ptr.add(t).read_unaligned() };
        let i0_loc = packed & 0x7F;
        let i1_loc = (packed >> 7) & 0x7F;
        let i2_loc = (packed >> 14) & 0x7F;
        let meshlet_id = (packed >> 21) & 0x7FF;
        let Some(&base_vi) = meshlet_base_vi.get(meshlet_id as usize) else {
            bad_tris += 1;
            stage.extend_from_slice(&[0u8; 6]);
            continue;
        };
        let max_loc = i0_loc.max(i1_loc).max(i2_loc);
        if u64::from(base_vi + max_loc) >= max_vi_u16s {
            bad_tris += 1;
            stage.extend_from_slice(&[0u8; 6]);
            continue;
        }
        // SAFETY: `base_vi + max_loc < max_vi_u16s` verified above.
        let (mut v0, v1, mut v2) = unsafe {
            (
                vi_ptr.add((base_vi + i0_loc) as usize).read_unaligned(),
                vi_ptr.add((base_vi + i1_loc) as usize).read_unaligned(),
                vi_ptr.add((base_vi + i2_loc) as usize).read_unaligned(),
            )
        };
        if flip_winding {
            std::mem::swap(&mut v0, &mut v2);
        }
        let tri = [u32::from(v0), u32::from(v1), u32::from(v2)];
        if sane_triangle(tri, vertex_count) != tri {
            bad_tris += 1;
            stage.extend_from_slice(&[0u8; 6]);
            continue;
        }
        let b0 = v0.to_le_bytes();
        let b1 = v1.to_le_bytes();
        let b2 = v2.to_le_bytes();
        stage.extend_from_slice(&[b0[0], b0[1], b1[0], b1[1], b2[0], b2[1]]);
    }
    if bad_tris > 0 {
        static BAD_MESHLET: AtomicU64 = AtomicU64::new(0);
        if BAD_MESHLET.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::warn!(
                ib = format_args!("{ib_va:#x}"),
                tris,
                bad_tris,
                num_meshlets,
                vertex_count,
                "hwrt: meshlet IB had out-of-range triangles (degenerated)"
            );
        }
    }
    Some((stage_off, tris * 3))
}

/// Decodes the title's 24-24-16 quantized 3D vertex buffer (`VertexFormat == 16`,
/// `DXGI_FORMAT_R32G32_FLOAT`, 8 bytes/vertex) into standard
/// `DXGI_FORMAT_R32G32B32_FLOAT` (`stride = 12`) appended into `stage`.
///
/// Quantization header lives at `vb_va - 0x20` (`XboxBvhBuilder.dll` binds
/// `vb_va - 0x80` and reads `+0x60` and `+0x70`):
/// - `vb - 0x20`: `bias: [f32; 3]`, `swizzle: u32` (`0`, `1`, `2`)
/// - `vb - 0x10`: `scale: [f32; 3]`
fn decode_title_quant24_vb(
    vb_va: u64,
    vcount: u32,
    stride: u64,
    stage: &mut Vec<u8>,
) -> Option<(u64, [f32; 3], [f32; 3], u32, [f32; 3])> {
    let actual_stride = (stride & 0x7FFF).max(8);
    if vb_va < 0x20 || vcount == 0 {
        return None;
    }
    let vbytes = u64::from(vcount.saturating_sub(1))
        .checked_mul(actual_stride)?
        .checked_add(8)?;
    let total = vbytes.checked_add(0x20)?;
    if !title_readable(vb_va - 0x20, total) {
        return None;
    }
    // SAFETY: `title_readable(vb_va - 0x20, 0x20)` verified.
    let (bias, swizzle, scale) = unsafe {
        let h = (vb_va - 0x20) as *const u32;
        (
            [
                f32::from_bits(h.read_unaligned()),
                f32::from_bits(h.add(1).read_unaligned()),
                f32::from_bits(h.add(2).read_unaligned()),
            ],
            h.add(3).read_unaligned(),
            [
                f32::from_bits(h.add(4).read_unaligned()),
                f32::from_bits(h.add(5).read_unaligned()),
                f32::from_bits(h.add(6).read_unaligned()),
            ],
        )
    };
    if !bias.iter().all(|f| f.is_finite()) || !scale.iter().all(|f| f.is_finite()) {
        return None;
    }

    let stage_off = align_stage(stage);
    stage.reserve((vcount as usize) * 12);
    let mut first_pos = [0.0f32; 3];
    for i in 0..vcount as usize {
        // SAFETY: `title_readable(vb_va, vbytes)` verified.
        let (w0, w1) = unsafe {
            let p = (vb_va + (i as u64) * actual_stride) as *const u32;
            (p.read_unaligned(), p.add(1).read_unaligned())
        };
        let q0 = w0 >> 8;
        let q1 = ((w1 & 0xFFFF) << 8) | (w0 & 0xFF);
        let q2 = w1 >> 16;
        let a = scale[0].mul_add(q0 as f32, bias[0]);
        let b = scale[1].mul_add(q1 as f32, bias[1]);
        let c = scale[2].mul_add(q2 as f32, bias[2]);
        let pos = sane_position(match swizzle {
            0 => [c, b, a],
            1 => [b, c, a],
            _ => [a, b, c],
        });
        if i == 0 {
            first_pos = pos;
        }
        let mut out = [0u8; 12];
        out[0..4].copy_from_slice(&pos[0].to_le_bytes());
        out[4..8].copy_from_slice(&pos[1].to_le_bytes());
        out[8..12].copy_from_slice(&pos[2].to_le_bytes());
        stage.extend_from_slice(&out);
    }
    Some((stage_off, bias, scale, swizzle, first_pos))
}

// ---------------------------------------------------------------------------
// What the builds are given: indices in range, sane positions, a place for
// every geometry (#3706)
// ---------------------------------------------------------------------------

/// The bits of 1e10 as an `f32`: a position component whose magnitude's bits
/// are above these is farther than 1e10, infinite or NaN (`copy_vb` compares
/// the same bits).
const FAR_BITS: u32 = 0x5015_02F9;
/// A quiet NaN: a vertex DXR is given with it makes its triangle inactive.
const NAN_BITS: u32 = 0x7FC0_0000;

/// A vertex position as the builds are given it: with a component not finite
/// or farther than 1e10, NaN (an inactive triangle, which a build must take;
/// infinities and huge values it need not). The rule of `copy_vb`, for the
/// vertices decoded on the CPU. (Idea from mrvdkpro/VIctory-NativeRT.)
fn sane_position(p: [f32; 3]) -> [f32; 3] {
    if p.iter().any(|c| c.to_bits() & 0x7FFF_FFFF > FAR_BITS) {
        [f32::from_bits(NAN_BITS); 3]
    } else {
        p
    }
}

/// A triangle's indices as the builds are given them: one naming a vertex at
/// or past `vertex_count` becomes `0,0,0` (degenerate: it keeps its place, so
/// `PrimitiveIndex` stays the title's). The rule of `clamp_ib`, for the
/// indices decoded on the CPU. (Idea from mrvdkpro/VIctory-NativeRT.)
fn sane_triangle(t: [u32; 3], vertex_count: u32) -> [u32; 3] {
    if t.iter().any(|&i| i >= vertex_count) { [0; 3] } else { t }
}

/// The copies made on the card before a BLAS build: `clamp_ib` (title
/// indices, 16 or 32 bits, to 32-bit ones in range) and `copy_vb` (float
/// positions to float3 with [`sane_position`]'s rule). Integer work on the
/// bits only, so no compiler folds a NaN test away. Sources are read through
/// a root view 16-byte aligned, `src_bias` bytes in.
const SANITIZE_HLSL: &str = r#"
#define RS "RootConstants(num32BitConstants=4, b0), SRV(t0), UAV(u0)"

cbuffer Params : register(b0) {
    uint count;     // triangles (clamp_ib) or vertices (copy_vb)
    uint limit;     // vertex count (clamp_ib) or source stride in bytes (copy_vb)
    uint src_bias;
    uint mode;      // clamp_ib: 1 for 32-bit indices; copy_vb: components (2 or 3)
};
ByteAddressBuffer g_src : register(t0);
RWByteAddressBuffer g_dst : register(u0);

uint index_at(uint i) {
    if (mode == 1) {
        return g_src.Load(src_bias + i * 4);
    }
    uint at = src_bias + i * 2;
    uint w = g_src.Load(at & ~3u);
    return (at & 2u) != 0 ? (w >> 16) : (w & 0xFFFFu);
}

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void clamp_ib(uint3 tid : SV_DispatchThreadID) {
    uint t = tid.x;
    if (t >= count) {
        return;
    }
    uint3 tri = uint3(index_at(t * 3), index_at(t * 3 + 1), index_at(t * 3 + 2));
    if (tri.x >= limit || tri.y >= limit || tri.z >= limit) {
        tri = uint3(0, 0, 0);
    }
    g_dst.Store3(t * 12, tri);
}

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void copy_vb(uint3 tid : SV_DispatchThreadID) {
    uint v = tid.x;
    if (v >= count) {
        return;
    }
    uint at = src_bias + v * limit;
    uint3 p = uint3(g_src.Load(at), g_src.Load(at + 4), mode >= 3 ? g_src.Load(at + 8) : 0u);
    uint3 m = p & 0x7FFFFFFFu;
    if (m.x > 0x501502F9u || m.y > 0x501502F9u || m.z > 0x501502F9u) {
        p = uint3(0x7FC00000u, 0x7FC00000u, 0x7FC00000u);
    }
    g_dst.Store3(v * 12, p);
}
"#;

/// The most threads one of the sanitising copies is given (one dimension of
/// 64-thread groups).
const SANITIZE_MOST: u32 = 65_535 * 64;

/// The smallest piece of scratch or instance memory handed out.
const LEASE_MIN: u64 = 64 << 10;
/// Default cap on spare scratch/instance leases kept warm (`VICTORY_HWRT_LEASE_SPARE_MB`
/// overrides, clamped 32..=512 MiB).
const LEASE_SPARE: u64 = 256 << 20;

fn lease_spare() -> u64 {
    static BYTES: OnceLock<u64> = OnceLock::new();
    *BYTES.get_or_init(|| {
        std::env::var("VICTORY_HWRT_LEASE_SPARE_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(LEASE_SPARE, |mb| mb.clamp(32, 512) << 20)
    })
}

/// Pieces of card memory for the structure builds' scratch, instances and
/// sanitised copies, by size (powers of two from [`LEASE_MIN`]). A piece
/// taken is the taker's alone until it is given back, which happens when the
/// list that used it is reset after its last execution ([`HostList::hold`]):
/// two lists, or two executions in flight, never share one. Before, one
/// scratch buffer and one instance buffer served every list. (Idea from
/// akimfomin/VIctory-NVIDIA-Lab issue #8 (TuxBox #455).)
struct LeasePool<T> {
    free: Vec<(u64, T)>,
    free_bytes: u64,
    limit: u64,
}

impl<T> LeasePool<T> {
    const fn new() -> Self {
        Self::with_limit(LEASE_SPARE)
    }

    const fn with_limit(limit: u64) -> Self {
        Self { free: Vec::new(), free_bytes: 0, limit }
    }

    /// The size of the piece that holds `bytes`.
    fn bucket(bytes: u64) -> u64 {
        bytes.max(LEASE_MIN).next_power_of_two()
    }

    /// A free piece of size `bucket`, if one was given back.
    fn take(&mut self, bucket: u64) -> Option<T> {
        let i = self.free.iter().rposition(|(b, _)| *b == bucket)?;
        let (b, piece) = self.free.swap_remove(i);
        self.free_bytes -= b;
        Some(piece)
    }

    /// `piece` (of size `bucket`) given back; returned when the spare
    /// pieces are at their most, to be let go.
    fn give(&mut self, bucket: u64, piece: T) -> Option<T> {
        if self.free_bytes + bucket > self.limit {
            return Some(piece);
        }
        self.free_bytes += bucket;
        self.free.push((bucket, piece));
        None
    }
}

/// A piece of [`LeasePool`] that a list holds until it is reset.
struct Lease {
    buffer: Option<ID3D12Resource>,
    bucket: u64,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Lease {}

impl Drop for Lease {
    fn drop(&mut self) {
        let Some(buffer) = self.buffer.take() else { return };
        let over = match manager() {
            Some(mgr) => mgr.leases.lock().unwrap_or_else(|e| e.into_inner()).give(self.bucket, buffer),
            None => Some(buffer),
        };
        if let Some(buffer) = over {
            retire_resource(buffer);
        }
    }
}

/// The BLAS buffers a TLAS may name (those of the remap table it was built
/// from): kept with it until it is built again or let go, then retired, so
/// that a BLAS built anew elsewhere or evicted is never freed under a TLAS
/// still used. (Idea from akimfomin/VIctory-NVIDIA-Lab issue #8 (TuxBox
/// #455).)
#[derive(Default)]
struct BlasRefs {
    #[allow(dead_code)]
    held: Vec<ID3D12Resource>,
    /// Their memory ([`BlasMemory`]): counted pinned while a TLAS or a
    /// table in flight holds it.
    #[allow(dead_code)]
    memory: Vec<Arc<BlasMemory>>,
    /// The console BLAS of each slot of the table (0: empty): what the
    /// card's marks of use ([`Feedback`]) name.
    slots: Vec<u64>,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for BlasRefs {}
// SAFETY: as above.
unsafe impl Sync for BlasRefs {}

// ---------------------------------------------------------------------------
// BLAS memory budget, least recently used out (#3706)
// ---------------------------------------------------------------------------

// #3706: BLASes went only when the title freed their memory. RTX 4090: AS
// memory 370 MB at 3 min, 1,583 MB at 20 min (10.2k BLAS live); RTX 5070 Ti
// 16 GB: the card's memory grew 1.1-1.2 GB per 3 min, past the budget within
// 4 min, then a device loss. Past a budget, the BLASes no TLAS instance named
// for longest go; one named again is built again from the title's last
// request (through the per-frame budget, its instances masked meanwhile).
// Which BLASes the instances name is known only on the card: the remap marks
// the table slots it finds ([`REMAP_HLSL`], `g_used`), copied back and read
// once the list is reset after its last execution ([`Feedback`]). (Point of
// akimfomin on #3706: never free under a TLAS still in flight.)

/// The BLAS budget: this share (percent) of the card's local budget (DXGI)
/// by default (`VICTORY_HWRT_BLAS_SHARE_PCT` overrides, clamped 5..=25)...
const BLAS_BUDGET_SHARE: u64 = 10;
/// ...at most...
const BLAS_BUDGET_MOST: u64 = 1536 << 20;
/// ...and at least (before the budget is known too).
const BLAS_BUDGET_LEAST: u64 = 256 << 20;
/// Past the budget, BLASes go until live is this share (percent) of it.
const BLAS_EVICT_DOWN_TO: u64 = 90;
/// A BLAS named by an instance (or asked for by the title) in the last this
/// many frames whose TLASes all came back stays.
const BLAS_KEEP_FRAMES: u64 = 120;
/// BLASes evicted per frame, at most.
const BLAS_EVICT_PER_FRAME: usize = 512;
/// A TLAS whose marks have not come back after this many frames (a list
/// never reset) no longer holds the judgement back.
const FEEDBACK_LOST_FRAMES: u64 = 600;
/// Frames between two looks at the card's budget.
const BUDGET_LOOK_FRAMES: u64 = 300;

/// Configured share (percent) of the card's local budget for BLASes.
fn blas_budget_share() -> u64 {
    static SHARE: OnceLock<u64> = OnceLock::new();
    *SHARE.get_or_init(|| {
        std::env::var("VICTORY_HWRT_BLAS_SHARE_PCT")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(BLAS_BUDGET_SHARE, |p| p.clamp(5, 25))
    })
}

/// The BLAS budget for a card's local budget of `local` bytes (0: unknown)
/// at `share` percent.
fn blas_budget_with_share(local: u64, share: u64) -> u64 {
    (local / 100 * share).clamp(BLAS_BUDGET_LEAST, BLAS_BUDGET_MOST)
}

/// The BLAS budget for a card's local budget of `local` bytes (0: unknown).
fn blas_budget(local: u64) -> u64 {
    blas_budget_with_share(local, blas_budget_share())
}

// ---------------------------------------------------------------------------
// Suballocated BLAS slab pool (eliminates per-BLAS CreateCommittedResource)
// ---------------------------------------------------------------------------

/// Slab size for suballocated host BLASes (16 MiB). BLASes larger than half a
/// slab fall back to their own committed default buffer.
const BLAS_SLAB_BYTES: u64 = 16 << 20;
const BLAS_SLAB_MAX_ALLOC: u64 = BLAS_SLAB_BYTES / 2;
/// Empty slabs kept warm before retiring excess empty slabs back to D3D12.
const BLAS_SLAB_SPARE: usize = 2;
/// Minimum wall-clock quarantine (ms) after `BlasMemory::drop` before a freed
/// BLAS GPU-VA slice can be reallocated inside its slab (matching `pool.rs`'s
/// 2 s rest rule so no unsubmitted thin list or descriptor-bound TLAS read can
/// ever traverse a slice overwritten by a newer BLAS build).
const BLAS_SLAB_REST_MS: u64 = 2000;

/// Coalescing tightest-fit free-range map inside one BLAS slab (`start -> len`).
struct BlasSlabRanges {
    free: BTreeMap<u64, u64>,
}

impl BlasSlabRanges {
    fn new(size: u64) -> Self {
        let mut free = BTreeMap::new();
        free.insert(0, size);
        Self { free }
    }

    fn take(&mut self, len: u64) -> Option<u64> {
        let (&start, &avail) = self
            .free
            .iter()
            .filter(|(_, l)| **l >= len)
            .min_by_key(|&(&s, &l)| (l, s))?;
        self.free.remove(&start);
        if avail > len {
            self.free.insert(start + len, avail - len);
        }
        Some(start)
    }

    fn give(&mut self, mut start: u64, mut len: u64) {
        if let Some((&ps, &pl)) = self.free.range(..start).next_back()
            && ps + pl == start
        {
            self.free.remove(&ps);
            start = ps;
            len += pl;
        }
        if let Some(&nl) = self.free.get(&(start + len)) {
            self.free.remove(&(start + len));
            len += nl;
        }
        self.free.insert(start, len);
    }

    fn is_whole(&self, size: u64) -> bool {
        self.free.len() == 1 && self.free.get(&0) == Some(&size)
    }
}

struct BlasSlab<B> {
    buffer: B,
    gpu_va: u64,
    ranges: BlasSlabRanges,
}

struct BlasPoolInner<B> {
    slab_bytes: u64,
    spare: usize,
    slabs: Vec<Option<BlasSlab<B>>>,
    /// Quarantined slices waiting until BOTH `now_ms >= ready_ms` AND
    /// `finished_sub >= retired_sub` before merging back into `slab.free`.
    /// `(ready_ms, retired_sub, slab_idx, offset, len)`.
    resting: std::collections::VecDeque<(u64, u64, usize, u64, u64)>,
}

impl<B: Clone> BlasPoolInner<B> {
    fn new(slab_bytes: u64, spare: usize) -> Self {
        Self {
            slab_bytes,
            spare,
            slabs: Vec::new(),
            resting: std::collections::VecDeque::new(),
        }
    }

    /// Reclaims slices whose rest period AND GPU submission watermark have both
    /// passed, returning any excess completely-empty slab buffers to retire
    /// outside the lock.
    fn reclaim(&mut self, now_ms: u64, finished_sub: u64) -> Vec<B> {
        let mut any_whole = false;
        while let Some(&(ready_ms, retired_sub, slab_idx, off, len)) = self.resting.front() {
            if ready_ms > now_ms || retired_sub > finished_sub {
                break;
            }
            self.resting.pop_front();
            if let Some(Some(slab)) = self.slabs.get_mut(slab_idx) {
                slab.ranges.give(off, len);
                any_whole |= slab.ranges.is_whole(self.slab_bytes);
            }
        }
        let mut retired = Vec::new();
        if any_whole {
            let mut empty = 0usize;
            for slot in &mut self.slabs {
                if slot.as_ref().is_some_and(|s| s.ranges.is_whole(self.slab_bytes)) {
                    empty += 1;
                    if empty > self.spare
                        && let Some(s) = slot.take()
                    {
                        retired.push(s.buffer);
                    }
                }
            }
        }
        retired
    }

    /// Tries to cut a `len`-byte slice from an existing slab after reclaiming
    /// graduated resting slices, preferring the tightest hole in a partially
    /// used slab before opening an empty slab.
    fn try_take(
        &mut self,
        len: u64,
        now_ms: u64,
        finished_sub: u64,
    ) -> (Option<(usize, u64, B, u64)>, Vec<B>) {
        let retired = self.reclaim(now_ms, finished_sub);
        let mut best: Option<(u64, usize)> = None;
        for (i, slot) in self.slabs.iter().enumerate() {
            let Some(slab) = slot.as_ref() else { continue };
            let penalty = if slab.ranges.is_whole(self.slab_bytes) { u64::MAX / 2 } else { 0 };
            if let Some(&hole) = slab.ranges.free.values().filter(|&&l| l >= len).min() {
                let score = penalty.saturating_add(hole);
                if best.is_none_or(|(b, _)| score < b) {
                    best = Some((score, i));
                }
            }
        }
        let found = best.and_then(|(_, idx)| {
            let slab = self.slabs[idx].as_mut()?;
            let off = slab.ranges.take(len)?;
            Some((idx, off, slab.buffer.clone(), slab.gpu_va + off))
        });
        (found, retired)
    }

    /// Adds a newly created slab and cuts `len` bytes at offset 0.
    fn add_and_take(&mut self, buffer: B, gpu_va: u64, len: u64) -> (usize, u64, B, u64) {
        let mut ranges = BlasSlabRanges::new(self.slab_bytes);
        let off = ranges.take(len).expect("len <= slab_bytes");
        let slab = BlasSlab { buffer: buffer.clone(), gpu_va, ranges };
        let idx = match self.slabs.iter().position(Option::is_none) {
            Some(i) => {
                self.slabs[i] = Some(slab);
                i
            }
            None => {
                self.slabs.push(Some(slab));
                self.slabs.len() - 1
            }
        };
        (idx, off, buffer, gpu_va + off)
    }

    /// Quarantines a freed slice until both `ready_ms` and `retired_sub` pass.
    fn give(&mut self, slab_idx: usize, off: u64, len: u64, ready_ms: u64, retired_sub: u64) {
        self.resting.push_back((ready_ms, retired_sub, slab_idx, off, len));
    }
}

struct BlasPool(Mutex<BlasPoolInner<ID3D12Resource>>);

// SAFETY: D3D12 resources are free-threaded; accessed under `Mutex`.
unsafe impl Send for BlasPool {}
// SAFETY: as above.
unsafe impl Sync for BlasPool {}

impl BlasPool {
    fn new() -> Self {
        Self(Mutex::new(BlasPoolInner::new(BLAS_SLAB_BYTES, BLAS_SLAB_SPARE)))
    }

    fn reclaim_now(&self) {
        let now_ms = crate::host::now_ms();
        let (_, finished_sub) = crate::host::submissions();
        let retired = self
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .reclaim(now_ms, finished_sub);
        for buf in retired {
            retire_resource(buf);
        }
    }

    fn alloc(self: &Arc<Self>, device: &ID3D12Device, len: u64) -> Option<(ID3D12Resource, u64, BlasSlice)> {
        let now_ms = crate::host::now_ms();
        let (_, finished_sub) = crate::host::submissions();
        let (found, retired) = self
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .try_take(len, now_ms, finished_sub);
        for buf in retired {
            retire_resource(buf);
        }
        if let Some((slab, offset, buffer, gpu_va)) = found {
            return Some((buffer, gpu_va, BlasSlice { pool: Arc::clone(self), slab, offset, len }));
        }
        let buf = create_default_buffer(
            device,
            BLAS_SLAB_BYTES,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
        )
        .ok()?;
        // SAFETY: live resource.
        let base_va = unsafe { buf.GetGPUVirtualAddress() };
        crate::host::name(&buf, || format!("hwrt blas slab {base_va:#x} ({BLAS_SLAB_BYTES:#x})"));
        let (slab, offset, buffer, gpu_va) = self
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .add_and_take(buf, base_va, len);
        Some((buffer, gpu_va, BlasSlice { pool: Arc::clone(self), slab, offset, len }))
    }
}

/// Owned suballocated slice inside [`BlasPool`]. Dropped only inside
/// [`BlasMemory::drop`] strictly after every command list, `HostAs`, and TLAS
/// [`BlasRefs`] holding it has retired past its GPU fence; then quarantined in
/// [`BlasPoolInner::resting`] for [`BLAS_SLAB_REST_MS`] + submission completion.
struct BlasSlice {
    pool: Arc<BlasPool>,
    slab: usize,
    offset: u64,
    len: u64,
}

impl Drop for BlasSlice {
    fn drop(&mut self) {
        let ready_ms = crate::host::now_ms().saturating_add(BLAS_SLAB_REST_MS);
        let (started, _) = crate::host::submissions();
        let retired_sub = started.saturating_add(crate::queue::queued());
        self.pool
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .give(self.slab, self.offset, self.len, ready_ms, retired_sub);
    }
}

/// BLAS memory since the start: made, and let go after the last fence that
/// could see it (all, and of those evicted).
#[derive(Default)]
struct Ledger {
    alive: AtomicU64,
    freed: AtomicU64,
    freed_evicted: AtomicU64,
}

static LEDGER: Ledger = Ledger {
    alive: AtomicU64::new(0),
    freed: AtomicU64::new(0),
    freed_evicted: AtomicU64::new(0),
};

/// The bytes of one BLAS, from its making until no holder is left: the
/// lookup table ([`HostAs`], retired past the fences at its drop), every build
/// wave list that writes or refits it, and every TLAS or table in flight that
/// may name it ([`BlasRefs`], retired likewise). Counted freed at its drop,
/// never before; if suballocated from [`BlasPool`], returns its slice then too.
struct BlasMemory {
    bytes: u64,
    evicted: std::sync::atomic::AtomicBool,
    ledger: &'static Ledger,
    #[allow(dead_code)]
    slice: Option<BlasSlice>,
}

impl BlasMemory {
    #[cfg(test)]
    fn new(bytes: u64, ledger: &'static Ledger) -> Self {
        Self::new_with_slice(bytes, ledger, None)
    }

    fn new_with_slice(bytes: u64, ledger: &'static Ledger, slice: Option<BlasSlice>) -> Self {
        ledger.alive.fetch_add(bytes, Ordering::Relaxed);
        BlasMemory { bytes, evicted: std::sync::atomic::AtomicBool::new(false), ledger, slice }
    }
}

impl Drop for BlasMemory {
    fn drop(&mut self) {
        self.ledger.alive.fetch_sub(self.bytes, Ordering::Relaxed);
        self.ledger.freed.fetch_add(self.bytes, Ordering::Relaxed);
        if self.evicted.load(Ordering::Relaxed) {
            self.ledger.freed_evicted.fetch_add(self.bytes, Ordering::Relaxed);
        }
    }
}

/// A BLAS of the lookup table as the eviction sees it: its console keys
/// (copies share one structure) and bytes.
struct LiveBlas {
    keys: Vec<u64>,
    bytes: u64,
}

/// When each BLAS was last named or asked for, the title's last request for
/// each (what it is built again from), and those evicted.
struct BlasLru {
    keep: u64,
    last: BTreeMap<u64, u64>,
    recipes: BTreeMap<u64, OwnedBuild>,
    evicted: BTreeMap<u64, OwnedBuild>,
    /// TLAS builds whose marks have not come back: stamp, frame.
    in_flight: BTreeMap<u32, u64>,
    stamp: u32,
    /// Evicted BLASes an instance named: to build again.
    wanted: Vec<u64>,
    wanted_set: HashSet<u64>,
    /// Queued to be built again; counted when given.
    rebuilding: BTreeSet<u64>,
}

impl BlasLru {
    fn new(keep: u64) -> Self {
        BlasLru {
            keep,
            last: BTreeMap::new(),
            recipes: BTreeMap::new(),
            evicted: BTreeMap::new(),
            in_flight: BTreeMap::new(),
            stamp: 0,
            wanted: Vec::new(),
            wanted_set: HashSet::new(),
            rebuilding: BTreeSet::new(),
        }
    }

    /// The title asked for `b` at `frame`: in use, and its request is what
    /// it is built again from (a full build: no update, no postbuild).
    fn asked(&mut self, b: &OwnedBuild, frame: u64) {
        let key = b.dest_va;
        self.last.insert(key, frame);
        self.evicted.remove(&key);
        let update_flag = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0 as u32;
        if (b.flags & update_flag) != 0
            && let Some(existing) = self.recipes.get_mut(&key)
            && existing.geometries.len() == b.geometries.len()
        {
            existing.is_tlas = b.is_tlas;
            existing.is_rehydrate = b.is_rehydrate;
            existing.flags = b.flags & !update_flag;
            existing.num_descs = b.num_descs;
            existing.instance_descs_va = b.instance_descs_va;
            existing.geometries.copy_from_slice(&b.geometries);
            return;
        }
        let mut recipe = b.clone();
        recipe.flags &= !update_flag;
        recipe.source_va = 0;
        recipe.postbuild = Vec::new();
        self.recipes.insert(key, recipe);
    }

    /// `dest` is a copy of `src` at `frame`.
    fn copied(&mut self, dest: u64, src: u64, frame: u64) {
        let recipe = self.recipes.get(&src).or_else(|| self.evicted.get(&src)).cloned();
        self.evicted.remove(&dest);
        match recipe {
            Some(mut r) => {
                r.dest_va = dest;
                self.recipes.insert(dest, r);
            }
            None => {
                self.recipes.remove(&dest);
            }
        }
        self.last.insert(dest, frame);
    }

    /// Whether any tracked BLAS key falls in `[lo, hi)` (O(log N) range probe).
    fn has_in_range(&self, lo: u64, hi: u64) -> bool {
        self.evicted.range(lo..hi).next().is_some()
            || self.recipes.range(lo..hi).next().is_some()
            || self.last.range(lo..hi).next().is_some()
            || self.rebuilding.range(lo..hi).next().is_some()
    }

    /// Forgets all tracked BLAS keys in `[lo, hi)` in O(log N + K).
    fn forget_range(&mut self, lo: u64, hi: u64) {
        let last_keys: Vec<u64> = self.last.range(lo..hi).map(|(&k, _)| k).collect();
        for k in last_keys {
            self.last.remove(&k);
        }
        let recipe_keys: Vec<u64> = self.recipes.range(lo..hi).map(|(&k, _)| k).collect();
        for k in recipe_keys {
            self.recipes.remove(&k);
        }
        let evicted_keys: Vec<u64> = self.evicted.range(lo..hi).map(|(&k, _)| k).collect();
        for k in evicted_keys {
            self.evicted.remove(&k);
        }
        let reb_keys: Vec<u64> = self.rebuilding.range(lo..hi).copied().collect();
        for k in reb_keys {
            self.rebuilding.remove(&k);
        }
        if !self.wanted.is_empty() {
            self.wanted.retain(|&k| !(lo <= k && k < hi));
            self.wanted_set.retain(|&k| !(lo <= k && k < hi));
        }
    }

    /// Forgets the BLASes `gone` names (the title freed their memory).
    #[cfg(test)]
    fn forget(&mut self, gone: impl Fn(u64) -> bool) {
        self.last.retain(|&k, _| !gone(k));
        self.recipes.retain(|&k, _| !gone(k));
        self.evicted.retain(|&k, _| !gone(k));
        self.rebuilding.retain(|&k| !gone(k));
        self.wanted.retain(|&k| !gone(k));
        self.wanted_set.retain(|&k| !gone(k));
    }

    /// A TLAS built at `frame` whose marks will come back: its stamp
    /// (never 0, never one in flight).
    fn submit(&mut self, frame: u64) -> u32 {
        loop {
            self.stamp = self.stamp.wrapping_add(1);
            if self.stamp != 0 && !self.in_flight.contains_key(&self.stamp) {
                break;
            }
        }
        self.in_flight.insert(self.stamp, frame);
        self.stamp
    }

    /// The marks of TLAS `stamp` came back: the instances named `used`.
    fn complete(&mut self, stamp: u32, used: impl IntoIterator<Item = u64>) {
        let Some(frame) = self.in_flight.remove(&stamp) else { return };
        for key in used {
            if key == 0 {
                continue;
            }
            let last = self.last.entry(key).or_insert(frame);
            *last = (*last).max(frame);
            if self.evicted.contains_key(&key)
                && !self.rebuilding.contains(&key)
                && self.wanted_set.insert(key)
            {
                self.wanted.push(key);
            }
        }
    }

    /// The newest frame up to which every TLAS's marks are known: nothing
    /// is judged on a frame whose TLASes are still in flight.
    fn horizon(&mut self, now: u64) -> u64 {
        self.in_flight.retain(|_, &mut f| f.saturating_add(FEEDBACK_LOST_FRAMES) > now);
        self.in_flight.values().copied().min().map_or(now, |f| f.min(now))
    }

    /// The BLASes of `live` to evict to free `excess` bytes, least recently
    /// used first: only those with a recipe, not `skip`ped, and named by no
    /// TLAS for [`Self::keep`] frames before the horizon.
    fn victims(&mut self, now: u64, live: &[LiveBlas], excess: u64, most: usize, skip: impl Fn(u64) -> bool) -> Vec<usize> {
        let horizon = self.horizon(now);
        let mut old: Vec<(u64, usize)> = live
            .iter()
            .enumerate()
            .filter(|(_, b)| !b.keys.is_empty())
            .filter(|(_, b)| b.keys.iter().all(|k| self.recipes.contains_key(k) && !skip(*k)))
            .filter_map(|(i, b)| {
                let last = b.keys.iter().map(|k| self.last.get(k).copied().unwrap_or(0)).max().unwrap_or(0);
                (last.saturating_add(self.keep) <= horizon).then_some((last, i))
            })
            .collect();
        old.sort_unstable();
        let mut out = Vec::new();
        let mut freed = 0u64;
        for (_, i) in old {
            if freed >= excess || out.len() >= most {
                break;
            }
            freed = freed.saturating_add(live[i].bytes);
            out.push(i);
        }
        out
    }

    /// `key` was evicted: kept to be built again when named.
    fn evict(&mut self, key: u64) {
        if let Some(recipe) = self.recipes.remove(&key) {
            self.evicted.insert(key, recipe);
        }
    }

    /// The evicted BLASes named since, with what to build them from.
    fn take_wanted(&mut self) -> Vec<(u64, OwnedBuild)> {
        let wanted = std::mem::take(&mut self.wanted);
        self.wanted_set.clear();
        let mut out = Vec::with_capacity(wanted.len());
        for key in wanted {
            if let Some(recipe) = self.evicted.remove(&key) {
                self.rebuilding.insert(key);
                self.recipes.insert(key, recipe.clone());
                out.push((key, recipe));
            }
        }
        out
    }
}

/// The eviction, since the start: 0 BLASes evicted, 1 their bytes, 2 built
/// again after eviction, 3 named again after eviction, 4 the budget (bytes),
/// 5 TLAS marks read, 6 lost (a list dropped unread).
static LRU: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// The card's marks of the BLASes a TLAS's instances named
/// ([`REMAP_HLSL`]'s `g_used`, a `u32` per table slot equal to `stamp`
/// where found), copied into `readback`. Held by the list
/// ([`HostList::hold`]): read when it is reset after its last execution.
struct Feedback {
    stamp: u32,
    cap: u32,
    readback: Option<ID3D12Resource>,
    bucket: u64,
    /// The table the list was given at submission ([`BlasRefs::slots`]).
    table: Arc<Mutex<Option<Arc<BlasRefs>>>>,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Feedback {}

/// The slots of `marks` equal to `stamp`, as the keys `slots` names.
fn marked(marks: &[u32], stamp: u32, slots: &[u64]) -> Vec<u64> {
    marks
        .iter()
        .zip(slots)
        .filter(|&(&m, &k)| m == stamp && k != 0)
        .map(|(_, &k)| k)
        .collect()
}

impl Drop for Feedback {
    fn drop(&mut self) {
        let Some(mgr) = manager() else { return };
        let table = self.table.lock().unwrap_or_else(|e| e.into_inner()).take();
        let mut used = Vec::new();
        if let (Some(rb), Some(table)) = (&self.readback, &table) {
            let n = (self.cap as usize).min(table.slots.len());
            let mut ptr = std::ptr::null_mut();
            let range = D3D12_RANGE { Begin: 0, End: n * 4 };
            // SAFETY: a readback buffer of at least `cap` words, the list
            // that copied into it reset after its last execution.
            if unsafe { rb.Map(0, Some(&range), Some(&mut ptr)) }.is_ok() && !ptr.is_null() {
                // SAFETY: mapped above, `n` words.
                let marks = unsafe { std::slice::from_raw_parts(ptr.cast::<u32>(), n) };
                used = marked(marks, self.stamp, &table.slots);
                // SAFETY: mapped above; nothing written.
                unsafe { rb.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 })) };
                LRU[5].fetch_add(1, Ordering::Relaxed);
            }
        } else {
            LRU[6].fetch_add(1, Ordering::Relaxed);
        }
        {
            let mut lru = mgr.lru.write().unwrap_or_else(|e| e.into_inner());
            lru.complete(self.stamp, used);
            mgr.evicted_len.store(lru.evicted.len(), Ordering::Relaxed);
        }
        drop(table);
        if let Some(rb) = self.readback.take()
            && let Some(over) = mgr.readbacks.lock().unwrap_or_else(|e| e.into_inner()).give(self.bucket, rb)
        {
            retire_resource(over);
        }
    }
}

/// Currently bound sanitize compute PSO across a `blas_work` batch so
/// `SetComputeRootSignature` and `SetPipelineState` are not redundantly re-issued.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
enum SanitizePso {
    #[default]
    None,
    ClampIb,
    CopyVb,
}

impl SanitizePso {
    /// Transitions to `want`, returning `(bind_root_sig, bind_pso)`.
    fn transition(&mut self, want: SanitizePso) -> (bool, bool) {
        debug_assert_ne!(want, SanitizePso::None);
        let bind_root = *self == SanitizePso::None;
        let bind_pso = *self != want;
        *self = want;
        (bind_root, bind_pso)
    }
}

/// The sanitised copies of one BLAS batch: pieces of [`LeasePool`] filled in
/// turn, 16-byte aligned.
#[derive(Default)]
struct Work {
    /// The piece being filled: its buffer, GPU address and size.
    piece: Option<(ID3D12Resource, u64, u64)>,
    used: u64,
    /// The pieces written since the last flush: made readable by the builds
    /// (`NON_PIXEL_SHADER_RESOURCE`) before them, unordered access again
    /// after.
    touched: Vec<ID3D12Resource>,
    /// Newly populated persistent static-IB buffers written in `UNORDERED_ACCESS`
    /// during this batch: transitioned once to `NON_PIXEL_SHADER_RESOURCE` at flush
    /// and kept there permanently for future refits.
    newly_cached: Vec<ID3D12Resource>,
    /// Intra-batch deduplication of `(ib_va, icount, ifmt, eff_vc) -> dst_gpu_va`
    /// before persistent `ClampedIb::ready` flips past its fence.
    batch_ibs: HashMap<(u64, u32, i32, u32), u64>,
}

// ---------------------------------------------------------------------------
// Per-frame budget of BLAS work (#3706)
// ---------------------------------------------------------------------------

// #3706 (RTX 5070 Ti, 235 s): hitches of 0.46-3.7 s walking into newly
// streamed areas, with 14,763 builds and 2,319 rehydrates (11.3 s of CPU
// preparation); a 4070 Ti SUPER lost the device within 120 s. Thousands of
// builds in one submission can pass Windows' 2 s TDR. What a frame gives the
// card is bounded; the rest waits, in order of first request, for the next
// frames, and instances naming a structure that waits are masked (0) in the
// TLAS meanwhile.

/// Builds and rehydrates given per frame, at most. At least one is always
/// given, whatever its size, so nothing waits for ever.
const BUILDS_PER_FRAME: u32 = 256;
/// Bytes of their inputs (indices, vertices, boxes) per frame, at most.
const BUILD_BYTES_PER_FRAME: u64 = 64 << 20;
/// Refits per frame, at most: cheap each, but thousands still add up.
const REFITS_PER_FRAME: u32 = 2048;
/// One chunk of BLAS work (its own DRED marker): builds and input bytes.
const CHUNK_BUILDS: usize = 64;
const CHUNK_BYTES: u64 = 16 << 20;

/// What a BLAS request costs: builds and rehydrates share one budget.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum BlasJob {
    Build,
    Rehydrate,
    Refit,
}

#[derive(Clone, Copy, Debug)]
struct Caps {
    builds: u32,
    bytes: u64,
    refits: u32,
}

const CAPS: Caps = Caps { builds: BUILDS_PER_FRAME, bytes: BUILD_BYTES_PER_FRAME, refits: REFITS_PER_FRAME };

/// What the current frame has given so far.
#[derive(Debug)]
struct Budget {
    caps: Caps,
    frame: u64,
    builds: u32,
    bytes: u64,
    refits: u32,
    deferred: u32,
}

impl Budget {
    fn new(caps: Caps) -> Self {
        Budget { caps, frame: u64::MAX, builds: 0, bytes: 0, refits: 0, deferred: 0 }
    }

    /// At `frame`: a new one starts afresh. The builds and deferrals of the
    /// frame that ended.
    fn roll(&mut self, frame: u64) -> Option<(u32, u32)> {
        if frame == self.frame {
            return None;
        }
        let ended = (self.frame != u64::MAX).then_some((self.builds, self.deferred));
        *self = Budget { frame, ..Budget::new(self.caps) };
        ended
    }

    /// Whether `job` of `bytes` of inputs fits, counted if so.
    fn admit(&mut self, job: BlasJob, bytes: u64) -> bool {
        let fits = match job {
            BlasJob::Refit => self.refits < self.caps.refits,
            _ => {
                self.builds == 0
                    || (self.builds < self.caps.builds && self.bytes.saturating_add(bytes) <= self.caps.bytes)
            }
        };
        if fits {
            self.force(job, bytes);
        }
        fits
    }

    /// Counted whether it fits or not.
    fn force(&mut self, job: BlasJob, bytes: u64) {
        if job == BlasJob::Refit {
            self.refits += 1;
        } else {
            self.builds += 1;
            self.bytes = self.bytes.saturating_add(bytes);
        }
    }
}

struct Waiting<T> {
    item: T,
    job: BlasJob,
    bytes: u64,
    seq: u64,
}

/// Requests waiting for a later frame, by destination, in order of first
/// request.
struct Backlog<T> {
    order: std::collections::VecDeque<(u64, u64)>,
    items: HashMap<u64, Waiting<T>>,
    next_seq: u64,
}

impl<T> Backlog<T> {
    fn new() -> Self {
        Backlog {
            order: std::collections::VecDeque::new(),
            items: HashMap::new(),
            next_seq: 0,
        }
    }

    fn len(&self) -> usize {
        self.items.len()
    }

    fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    fn contains(&self, key: u64) -> bool {
        self.items.contains_key(&key)
    }

    fn keys(&self) -> impl Iterator<Item = u64> + '_ {
        self.order.iter().filter_map(|&(k, s)| {
            self.items
                .get(&k)
                .is_some_and(|w| w.seq == s)
                .then_some(k)
        })
    }

    /// `item` waits; a newer request for the same destination replaces what
    /// waits there, at its first place. Whether it is new.
    fn push(&mut self, key: u64, item: T, job: BlasJob, bytes: u64) -> bool {
        if let Some(w) = self.items.get_mut(&key) {
            *w = Waiting { item, job, bytes, seq: w.seq };
            return false;
        }
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        if self.order.len() > self.items.len().saturating_mul(2) + 64 {
            let items = &self.items;
            self.order.retain(|&(k, s)| items.get(&k).is_some_and(|w| w.seq == s));
        }
        self.order.push_back((key, seq));
        self.items.insert(key, Waiting { item, job, bytes, seq });
        true
    }

    /// Lazy O(1) removal: stale `(key, seq)` entries in `self.order` are skipped
    /// on `take` / `keys` without linear `VecDeque::retain` scans.
    fn remove(&mut self, key: u64) -> Option<(T, BlasJob, u64)> {
        let w = self.items.remove(&key)?;
        Some((w.item, w.job, w.bytes))
    }

    /// Those that `budget` admits, oldest first. Builds (with rehydrates) and
    /// refits each stop at their first refused: none passes one older.
    fn take(&mut self, budget: &mut Budget) -> Vec<(u64, T, BlasJob)> {
        let mut out = Vec::new();
        let (mut builds_stopped, mut refits_stopped) = (false, false);
        let mut kept = std::collections::VecDeque::with_capacity(self.items.len());
        while let Some((key, seq)) = self.order.pop_front() {
            let (job, bytes) = match self.items.get(&key) {
                Some(w) if w.seq == seq => (w.job, w.bytes),
                _ => continue,
            };
            if builds_stopped && refits_stopped {
                kept.push_back((key, seq));
                continue;
            }
            let stopped = if job == BlasJob::Refit { &mut refits_stopped } else { &mut builds_stopped };
            if !*stopped && budget.admit(job, bytes) {
                if let Some(w) = self.items.remove(&key) {
                    out.push((key, w.item, job));
                }
            } else {
                *stopped = true;
                kept.push_back((key, seq));
            }
        }
        self.order = kept;
        out
    }

    /// Keeps those whose destination `keep` says; how many went.
    fn retain(&mut self, keep: impl Fn(u64) -> bool) -> usize {
        let before = self.items.len();
        self.items.retain(|&k, _| keep(k));
        let items = &self.items;
        self.order.retain(|&(k, s)| items.get(&k).is_some_and(|w| w.seq == s));
        before - self.items.len()
    }
}

/// `items` (their input bytes, in order) cut into chunks of at most `most`
/// and `most_bytes` (one alone may pass `most_bytes`).
fn chunks(bytes: &[u64], most: usize, most_bytes: u64) -> Vec<std::ops::Range<usize>> {
    let mut out = Vec::new();
    let (mut start, mut sum) = (0usize, 0u64);
    for (i, &b) in bytes.iter().enumerate() {
        if i > start && (i - start >= most || sum.saturating_add(b) > most_bytes) {
            out.push(start..i);
            start = i;
            sum = 0;
        }
        sum = sum.saturating_add(b);
    }
    if start < bytes.len() {
        out.push(start..bytes.len());
    }
    out
}

/// Bytes a BLAS request reads: its indices, vertices and boxes.
fn input_bytes(b: &OwnedBuild) -> u64 {
    b.geometries
        .iter()
        .map(|g| match *g {
            OwnedGeometry::Triangles { index_format, index_count, vertex_format, vertex_count, vertex_stride, .. } => {
                let index = match pc_index_format(index_format) {
                    DXGI_FORMAT_R16_UINT => 2,
                    _ => 4,
                };
                let stride = if vertex_format == TITLE_QUANT24_VFMT { 12 } else { (vertex_stride & 0x7FFF).max(12) };
                u64::from(index_count)
                    .saturating_mul(index)
                    .saturating_add(u64::from(vertex_count).saturating_mul(stride))
            }
            OwnedGeometry::Aabbs { count, stride, .. } => count.saturating_mul(stride.max(24)),
        })
        .fold(0u64, u64::saturating_add)
}

/// The waiting requests and the frame's budget.
struct BlasQueue {
    budget: Budget,
    waiting: Backlog<OwnedBuild>,
}

/// The budget, since the start: 0 builds deferred, 1 rehydrates deferred,
/// 2 refits deferred, 3 frames that began with requests waiting, 4 chunks,
/// 5 given past the budget (with postbuild info, or a copy's source); since
/// the last line: 6 the most builds and rehydrates a frame gave, 7 the most
/// a frame deferred, 8 the most waiting at once; 9 instances masked for a
/// BLAS not built yet at the last line (the card's count).
static BUDGET: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

/// The remap table ([`REMAP_HLSL`]) of `cap` (a power of two) slots: `live`
/// (console BLAS, host BLAS) by linear probing, those in `waiting` with host
/// address 0 (the shader masks their instances: a brief miss, never a stale
/// structure). The places in `live` of the BLASes the table names.
fn table_entries(cap: u32, live: &[(u64, u64)], waiting: &std::collections::HashSet<u64>) -> (Vec<[u64; 2]>, Vec<usize>) {
    let mut entries = vec![[0u64, 0u64]; cap as usize];
    let mask = (cap - 1) as usize;
    let limit = (cap as usize * 3) / 4;
    let mut inserted = 0usize;
    let mut named = Vec::new();
    let mut put = |entries: &mut Vec<[u64; 2]>, key: u64, host: u64| -> bool {
        if inserted >= limit {
            return false;
        }
        let mut slot = (hash_u64(key) as usize) & mask;
        for _ in 0..64 {
            if entries[slot][0] == 0 {
                entries[slot] = [key, host];
                inserted += 1;
                return true;
            }
            slot = (slot + 1) & mask;
        }
        false
    };
    for (i, &(key, host)) in live.iter().enumerate() {
        if key == 0 {
            continue;
        }
        if waiting.contains(&key) {
            put(&mut entries, key, 0);
        } else if put(&mut entries, key, host) {
            named.push(i);
        }
    }
    if !waiting.is_empty() {
        let known: std::collections::HashSet<u64> = live.iter().map(|&(k, _)| k).collect();
        for &key in waiting {
            if key != 0 && !known.contains(&key) {
                put(&mut entries, key, 0);
            }
        }
    }
    (entries, named)
}

/// What [`REMAP_HLSL`] finds for console BLAS `key` in `entries`.
#[cfg(test)]
#[derive(PartialEq, Eq, Debug)]
enum Remap {
    Host(u64),
    NotReady,
    Missing,
}

#[cfg(test)]
fn remap_lookup(entries: &[[u64; 2]], key: u64) -> Remap {
    let mask = entries.len() - 1;
    let slot = (hash_u64(key) as usize) & mask;
    for step in 0..64 {
        let e = entries[(slot + step) & mask];
        if e[0] == 0 {
            break;
        }
        if e[0] == key {
            return if e[1] != 0 { Remap::Host(e[1]) } else { Remap::NotReady };
        }
    }
    Remap::Missing
}

// ---------------------------------------------------------------------------
// GPU instance-VA remap compute shader (`console_blas_va -> host_blas_va`)
// ---------------------------------------------------------------------------

/// Remaps `D3D12_RAYTRACING_INSTANCE_DESC::AccelerationStructure` (+0x38)
/// from console BLAS GPU VA to host DXR BLAS GPU VA via a power-of-2 linear
/// probing hash table. Missing/zero BLASes get `InstanceMask = 0` and VA = 0
/// so hardware traversal cleanly skips them without page faulting.
const REMAP_HLSL: &str = r#"
#define RS "RootConstants(num32BitConstants=4, b0), SRV(t0), SRV(t1), UAV(u0), UAV(u1), UAV(u2)"

cbuffer Params : register(b0) {
    uint num_instances;
    uint table_mask;
    uint src_bias;
    // This build's mark (never 0) in `g_used`, a word per table slot.
    uint stamp;
};
ByteAddressBuffer g_src : register(t0);
ByteAddressBuffer g_table : register(t1);
RWByteAddressBuffer g_dst : register(u0);
RWByteAddressBuffer g_stats : register(u1);
RWByteAddressBuffer g_used : register(u2);

uint hash_u64(uint lo, uint hi) {
    uint h = lo ^ (hi * 0x9e3779b9u);
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    h ^= h >> 16;
    return h;
}

groupshared uint gs_matched;

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void remap(uint3 tid : SV_DispatchThreadID, uint gtid : SV_GroupIndex) {
    if (gtid == 0) {
        gs_matched = 0;
    }
    GroupMemoryBarrierWithGroupSync();

    uint idx = tid.x;
    if (idx < num_instances) {
        uint src_off = src_bias + idx * 64;
        uint dst_off = idx * 64;

        uint4 d0 = g_src.Load4(src_off + 0);
        uint4 d1 = g_src.Load4(src_off + 16);
        uint4 d2 = g_src.Load4(src_off + 32);
        uint4 d3 = g_src.Load4(src_off + 48);

        uint c_lo = d3.z;
        uint c_hi = d3.w;
        uint h_lo = 0;
        uint h_hi = 0;
        bool found = false;
        bool not_ready = false;

        if ((c_lo | c_hi) != 0) {
            uint slot = hash_u64(c_lo, c_hi) & table_mask;
            // Probe up to 64 slots (table load factor <= 0.5).
            [loop]
            for (uint step = 0; step < 64; ++step) {
                uint at = (slot + step) & table_mask;
                uint4 entry = g_table.Load4(at * 16);
                if ((entry.x | entry.y) == 0) {
                    break;
                }
                if (entry.x == c_lo && entry.y == c_hi) {
                    // Named by an instance (built, waiting or evicted): the
                    // LRU's mark, read back once the list has run.
                    g_used.Store(at * 4, stamp);
                    h_lo = entry.z;
                    h_hi = entry.w;
                    // Host address 0: its build waits for a later frame
                    // (the per-frame budget): masked meanwhile.
                    found = (h_lo | h_hi) != 0;
                    not_ready = !found;
                    break;
                }
            }
        }

        if (found) {
            d3.z = h_lo;
            d3.w = h_hi;
            uint dummy;
            InterlockedAdd(gs_matched, 1, dummy);
        } else {
            // Mask off InstanceMask (high 8 bits of dword 12 = d3.x) and clear VA.
            d3.x &= 0x00FFFFFFu;
            d3.z = 0;
            d3.w = 0;
            if (not_ready) {
                uint seen;
                g_stats.InterlockedAdd(16, 1, seen);
            } else if ((c_lo | c_hi) != 0) {
                uint prev;
                g_stats.InterlockedAdd(4, 1, prev);
                if (prev == 0) {
                    g_stats.Store2(8, uint2(c_lo, c_hi));
                }
            }
        }

        g_dst.Store4(dst_off + 0, d0);
        g_dst.Store4(dst_off + 16, d1);
        g_dst.Store4(dst_off + 32, d2);
        g_dst.Store4(dst_off + 48, d3);
    }

    GroupMemoryBarrierWithGroupSync();
    if (gtid == 0 && gs_matched != 0) {
        uint dummy;
        g_stats.InterlockedAdd(0, gs_matched, dummy);
    }
}
"#;

#[inline]
fn hash_u64(va: u64) -> u32 {
    let lo = va as u32;
    let hi = (va >> 32) as u32;
    let mut h = lo ^ hi.wrapping_mul(0x9e37_79b9);
    h ^= h >> 16;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2_ae35);
    h ^= h >> 16;
    h
}

// ---------------------------------------------------------------------------
// Host DXR Acceleration Structure Manager
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum AsKind {
    Blas,
    Tlas,
}

#[derive(Clone, PartialEq, Eq, Debug)]
enum GeomKey {
    Triangles {
        flags: i32,
        has_transform: bool,
        index_format: i32,
        vertex_format: i32,
        index_count: u32,
        vertex_count: u32,
        /// The title's index buffer (0 without one): the topology must be
        /// the same under a DXR 1.1 `PERFORM_UPDATE` refit. The host's copy
        /// moves at every build (`clamp_ib`), the title's buffer does not.
        index_buffer: u64,
    },
    Aabbs {
        flags: i32,
        count: u64,
    },
}

/// `topology`: the title's index buffer of each geometry ([`GeomKey`]).
fn geom_keys_from_descs(geoms: &[D3D12_RAYTRACING_GEOMETRY_DESC], topology: &[u64]) -> Vec<GeomKey> {
    geoms
        .iter()
        .zip(topology)
        .map(|(g, &index_buffer)| {
            if g.Type == D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES {
                // SAFETY: `Type == TRIANGLES`.
                let tri = unsafe { &g.Anonymous.Triangles };
                GeomKey::Triangles {
                    flags: g.Flags.0,
                    has_transform: tri.Transform3x4 != 0,
                    index_format: tri.IndexFormat.0,
                    vertex_format: tri.VertexFormat.0,
                    index_count: tri.IndexCount,
                    vertex_count: tri.VertexCount,
                    index_buffer,
                }
            } else {
                // SAFETY: `Type == PROCEDURAL_PRIMITIVE_AABBS`.
                let aabb = unsafe { &g.Anonymous.AABBs };
                GeomKey::Aabbs {
                    flags: g.Flags.0,
                    count: aabb.AABBCount,
                }
            }
        })
        .collect()
}

struct PreparedBlas<'a> {
    dest_va: u64,
    source_va: u64,
    was_update_req: bool,
    flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS,
    geoms: Vec<D3D12_RAYTRACING_GEOMETRY_DESC>,
    /// The title's index buffer of each geometry ([`GeomKey`]).
    topology: Vec<u64>,
    patches: Vec<(usize, u8)>,
    postbuild: &'a [(u64, u32)],
}

struct ReadyBlas<'a> {
    was_update_req: bool,
    is_refit: bool,
    flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS,
    geoms: Vec<D3D12_RAYTRACING_GEOMETRY_DESC>,
    dest_as: Arc<HostAs>,
    src_as: Option<Arc<HostAs>>,
    source_gpu_va: u64,
    scratch_off: u64,
    postbuild: &'a [(u64, u32)],
}

struct HostAs {
    kind: AsKind,
    buffer: ID3D12Resource,
    gpu_va: u64,
    size: u64,
    allow_update: bool,
    base_flags: i32,
    update_scratch: u64,
    geom_keys: Vec<GeomKey>,
    num_descs: u32,
    /// A TLAS: the BLASes its last build may name ([`BlasRefs`]).
    refs: Mutex<Option<Arc<BlasRefs>>>,
    /// A BLAS: its bytes in the budget's ledger ([`BlasMemory`]).
    memory: Option<Arc<BlasMemory>>,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for HostAs {}
// SAFETY: as above.
unsafe impl Sync for HostAs {}

impl Drop for HostAs {
    fn drop(&mut self) {
        STATS[14].fetch_sub(self.size, Ordering::Relaxed);
        // Defer GPU resource release past in-flight submissions; a BLAS's
        // bytes are counted freed then too.
        match self.memory.take() {
            Some(memory) => retire((self.buffer.clone(), memory)),
            None => retire_resource(self.buffer.clone()),
        }
        if let Some(refs) = self.refs.get_mut().unwrap_or_else(|e| e.into_inner()).take() {
            retire(refs);
        }
    }
}

struct ScratchPool {
    postbuild: ID3D12Resource,
    stats: ID3D12Resource,
    stats_rb: Option<(ID3D12Resource, *const u32)>,
}

// SAFETY: D3D12 resources and persistently mapped readback pointer are
// free-threaded; accessed under `Mutex`.
unsafe impl Send for ScratchPool {}

type GivenTable = Arc<Mutex<Option<Arc<BlasRefs>>>>;

struct SharedTableTargets {
    done: bool,
    targets: Vec<(u64, GivenTable)>,
}

struct PendingTableUpload {
    list_id: (usize, u64),
    frame: u64,
    record_ver: u64,
    cap: u32,
    buffer: ID3D12Resource,
    gpu_va: u64,
    shared: Arc<Mutex<SharedTableTargets>>,
}

// SAFETY: D3D12 resources are free-threaded; accessed under `blas_table` mutex.
unsafe impl Send for PendingTableUpload {}

struct ClearPendingTable {
    list_id: (usize, u64),
}

impl Drop for ClearPendingTable {
    fn drop(&mut self) {
        if let Some(mgr) = manager() {
            let mut cached = mgr.blas_table.lock().unwrap_or_else(|e| e.into_inner());
            if cached.pending.as_ref().is_some_and(|p| p.list_id == self.list_id) {
                cached.pending = None;
            }
        }
    }
}

/// CPU-cached linear-probing BLAS remap hash table (`console_va -> host_va`).
/// Rebuilt in cached RAM only when `as_map_version` changes, then copied
/// sequentially (write-only) into each TLAS upload buffer with zero WC reads.
#[derive(Default)]
struct CachedBlasTable {
    version: u64,
    cap: u32,
    entries: Vec<[u64; 2]>,
    /// The buffers of the BLASes in `entries`.
    refs: Option<Arc<BlasRefs>>,
    /// Active `plane_upload` shared by consecutive TLAS builds on the same
    /// command list at the same `as_map_version`.
    pending: Option<PendingTableUpload>,
}

/// Maximum VRAM kept for cached clamped static `R32_UINT` index buffers.
const CLAMPED_IB_BUDGET: u64 = 64 << 20;
const CLAMPED_IB_MAX_ENTRIES: usize = 4096;

type ClampedIbKey = (u64, u32, i32, u32);

struct ClampedIbBuf(ID3D12Resource);

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for ClampedIbBuf {}
// SAFETY: as above.
unsafe impl Sync for ClampedIbBuf {}

impl Drop for ClampedIbBuf {
    fn drop(&mut self) {
        retire_resource(self.0.clone());
    }
}

struct ClampedIb<B = ClampedIbBuf> {
    buffer: B,
    gpu_va: u64,
    bytes: u64,
    shadow: std::sync::Weak<crate::shadow::Shadow>,
    /// Set once the command list that populated and transitioned `buffer` to
    /// `NON_PIXEL_SHADER_RESOURCE` has retired past its GPU fence.
    ready: AtomicBool,
    last_frame: AtomicU64,
}

struct ClampedIbReady<B = ClampedIbBuf>(Arc<ClampedIb<B>>);

impl<B> Drop for ClampedIbReady<B> {
    fn drop(&mut self) {
        self.0.ready.store(true, Ordering::Release);
    }
}

struct ClampedIbCache<B = ClampedIbBuf> {
    map: BTreeMap<ClampedIbKey, Arc<ClampedIb<B>>>,
    total_bytes: u64,
}

impl<B> Default for ClampedIbCache<B> {
    fn default() -> Self {
        Self {
            map: BTreeMap::new(),
            total_bytes: 0,
        }
    }
}

impl<B> ClampedIbCache<B> {
    /// Inserts `entry` for `key` and trims least-recently-used entries down to
    /// the 75% watermark when `total_bytes > budget` or `map.len() > max_entries`.
    /// Returns evicted entries so the caller can drop them outside the write lock.
    fn insert(
        &mut self,
        key: ClampedIbKey,
        entry: Arc<ClampedIb<B>>,
        budget: u64,
        max_entries: usize,
    ) -> Vec<Arc<ClampedIb<B>>> {
        let mut trimmed = Vec::new();
        let alloc_bytes = entry.bytes;
        if let Some(old) = self.map.insert(key, entry) {
            self.total_bytes = self.total_bytes.saturating_sub(old.bytes);
            trimmed.push(old);
        }
        self.total_bytes = self.total_bytes.saturating_add(alloc_bytes);
        if self.total_bytes > budget || self.map.len() > max_entries {
            let target_bytes = (budget * 3) / 4;
            let target_len = (max_entries * 3) / 4;
            let mut order: Vec<(u64, ClampedIbKey)> = self
                .map
                .iter()
                .map(|(&k, v)| (v.last_frame.load(Ordering::Relaxed), k))
                .collect();
            order.sort_unstable();
            for (_, k) in order {
                if self.total_bytes <= target_bytes && self.map.len() <= target_len {
                    break;
                }
                if k == key {
                    continue;
                }
                if let Some(gone) = self.map.remove(&k) {
                    self.total_bytes = self.total_bytes.saturating_sub(gone.bytes);
                    trimmed.push(gone);
                }
            }
        }
        trimmed
    }

    /// Removes `key` only if it still points to `expected`, avoiding clobbering
    /// a fresh entry inserted concurrently between read and write locks.
    fn remove_if_same(
        &mut self,
        key: &ClampedIbKey,
        expected: &Arc<ClampedIb<B>>,
    ) -> Option<Arc<ClampedIb<B>>> {
        let same = self.map.get(key).is_some_and(|cur| Arc::ptr_eq(cur, expected));
        if !same {
            return None;
        }
        let old = self.map.remove(key)?;
        self.total_bytes = self.total_bytes.saturating_sub(old.bytes);
        Some(old)
    }

    /// Whether any cached clamped IB key falls in `[lo, hi)` (O(log N)).
    fn has_in_range(&self, lo: u64, hi: u64) -> bool {
        self.map
            .range((lo, 0, i32::MIN, 0)..(hi, 0, i32::MIN, 0))
            .next()
            .is_some()
    }

    /// Removes all entries whose guest index buffer address falls in `[lo, hi)`.
    fn invalidate_range(&mut self, lo: u64, hi: u64) -> Vec<Arc<ClampedIb<B>>> {
        let keys: Vec<ClampedIbKey> = self
            .map
            .range((lo, 0, i32::MIN, 0)..(hi, 0, i32::MIN, 0))
            .map(|(&k, _)| k)
            .collect();
        let mut freed = Vec::with_capacity(keys.len());
        let mut removed_bytes = 0u64;
        for k in keys {
            if let Some(entry) = self.map.remove(&k) {
                removed_bytes = removed_bytes.saturating_add(entry.bytes);
                freed.push(entry);
            }
        }
        self.total_bytes = self.total_bytes.saturating_sub(removed_bytes);
        freed
    }
}

struct DecodedIb {
    buffer: ID3D12Resource,
    gpu_va: u64,
    icount: u32,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for DecodedIb {}
// SAFETY: as above.
unsafe impl Sync for DecodedIb {}

impl Drop for DecodedIb {
    fn drop(&mut self) {
        retire_resource(self.buffer.clone());
    }
}

struct HwRtManager {
    device: ID3D12Device,
    device5: ID3D12Device5,
    remap_root: ID3D12RootSignature,
    remap_pso: ID3D12PipelineState,
    /// `SANITIZE_HLSL`: its root signature, `clamp_ib`, `copy_vb`.
    sanitize_root: ID3D12RootSignature,
    clamp_ib_pso: ID3D12PipelineState,
    copy_vb_pso: ID3D12PipelineState,
    /// Three NaN vertices (at 0) and a NaN box (at 64): what a geometry that
    /// cannot be given is built from, inactive, in its place.
    inactive: ID3D12Resource,
    leases: Mutex<LeasePool<ID3D12Resource>>,
    empty_tlas: Arc<HostAs>,
    as_map: RwLock<BTreeMap<u64, Arc<HostAs>>>,
    as_map_len: AtomicUsize,
    /// Monotonically incremented whenever a BLAS `console_va -> host_va`
    /// mapping is inserted, replaced with a new GPU VA, copied, or evicted.
    as_map_version: AtomicU64,
    /// Monotonically incremented whenever a TLAS is built, copied, or freed so
    /// `draw.rs` can cache `(console_va, host_gpu_va)` per root slot lock-free.
    tlas_version: AtomicU64,
    blas_table: Mutex<CachedBlasTable>,
    /// Cache of decoded title meshlet index buffers (`(ib_va, icount, vcount, flip)` -> UPLOAD buffer).
    /// Skinned dynamic BLAS updates reuse the same immutable meshlet IB every frame.
    decoded_ibs: RwLock<BTreeMap<(u64, u32, u32, bool), Arc<DecodedIb>>>,
    /// Cache of clamped static `R32_UINT` GPU index buffers (`(ib_va, icount, ifmt, eff_vc)` -> DEFAULT buffer)
    /// across `PERFORM_UPDATE` refits when `!sh.written()`.
    clamped_ibs: RwLock<ClampedIbCache>,
    /// Cache of scanned `max_idx` for standard (non-meshlet) index buffers so
    /// per-frame dynamic BLAS updates skip `VirtualQuery` + linear CPU scans.
    /// Only a hint for widening `VertexCount`: every build's indices are
    /// clamped on the card against the count given (`clamp_ib`).
    validated_ibs: RwLock<BTreeMap<(u64, u32, i32), u32>>,
    pool: Mutex<ScratchPool>,
    /// BLAS requests past the frame's budget (#3706). Lock order:
    /// `blas_table`, this, `as_map`.
    queue: Mutex<BlasQueue>,
    waiting_len: AtomicUsize,
    /// The BLAS budget's LRU (#3706). Lock order: `blas_table`, `queue`,
    /// this, `as_map`.
    lru: RwLock<BlasLru>,
    evicted_len: AtomicUsize,
    /// Suballocated 16 MiB slabs for host BLASes ([`blas_pool_enabled`]).
    blas_pool: Arc<BlasPool>,
    /// Readback buffers for the TLASes' marks ([`Feedback`]).
    readbacks: Mutex<LeasePool<ID3D12Resource>>,
    /// The BLAS budget in bytes and the frame it was looked at.
    blas_budget: Mutex<(u64, u64)>,
}

// SAFETY: D3D12 devices, roots, PSOs and synchronized maps are free-threaded.
unsafe impl Send for HwRtManager {}
// SAFETY: as above.
unsafe impl Sync for HwRtManager {}

static STATS: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];
// 0: blas_builds, 1: blas_refits, 2: tlas_builds, 3: rehydrates, 4: copies,
// 5: evictions, 6: tlas_hits, 7: tlas_misses, 8: decoded_quant24_vbs,
// 9: decoded_meshlet_ibs, 10: blas_update_fallbacks, 11: blas_waves,
// 12: blas_prep_us, 13: tlas_prep_us,
// (ours) 14: bytes of host structures alive, 15: bytes decoded (quant24
// vertices, meshlet indices)

/// What the builds were given since the start (#3706): 0 index buffers
/// clamped on the card, 1 vertex buffers sanitised on the card, 2 geometries
/// given inactive in their place, 3 geometries whose `VertexCount` stays
/// below an index the CPU saw (those triangles degenerate), 4 pieces of
/// scratch/instance/copy memory made, 5 their bytes.
static SANITY: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Compute programs with traversal loops, as their translations come (from
/// the translator or the shader cache): all lifted, some, none.
static PROGRAMS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Their dispatches since the last report line: all lifted, some, none.
static DISPATCHES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// 0: every loop lifted, 1: some, 2: none; `None` without loops.
fn lift_class(q: &victory_shader::emit::RayQueries) -> Option<usize> {
    let (found, lifted) = (q.found(), q.lifted());
    (found > 0).then_some(if lifted == found { 0 } else if lifted > 0 { 1 } else { 2 })
}

/// A compute program's translation is there (`crate::pipeline`): one line
/// for one with traversal loops, how many of them run on the card's ray
/// tracing hardware and why the first that does not.
pub(crate) fn note_program(container: &[u8], q: &victory_shader::emit::RayQueries) {
    if !requested() {
        return;
    }
    let Some(class) = lift_class(q) else { return };
    PROGRAMS[class].fetch_add(1, Ordering::Relaxed);
    tracing::info!(
        program = format_args!("{:08x}", victory_shader::emit::program_key(container)),
        "ray queries lifted {} of {} (bvh64 {}/{}, bvh32 {}/{}), fell back: {}",
        q.lifted(),
        q.found(),
        q.lifted[0],
        q.found[0],
        q.lifted[1],
        q.found[1],
        q.why.as_deref().unwrap_or("none")
    );
}

/// A dispatch of a compute program ([`note_program`]).
pub(crate) fn note_dispatch(q: &victory_shader::emit::RayQueries) {
    if let Some(class) = lift_class(q) {
        DISPATCHES[class].fetch_add(1, Ordering::Relaxed);
    }
}

/// The lines of the log every five seconds, over `frames` frames.
pub(crate) fn report_line(frames: f64) {
    if !requested() {
        return;
    }
    let [whole, partly, none] = PROGRAMS.each_ref().map(|c| c.load(Ordering::Relaxed));
    let [dw, dp, dn] = DISPATCHES.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames.max(1.0));
    tracing::info!(
        "ray queries: lifted shaders {whole}, partly {partly}, fell back {none} (software); per frame \
         {dw:.1} dispatches all lifted, {dp:.1} partly, {dn:.1} none"
    );
    let Some(mgr) = manager() else {
        tracing::info!("hardware RT: no DXR 1.1 manager (the card lacks tier 1.1, or it failed to start)");
        return;
    };
    let (blas, tlas) = {
        let map = mgr.as_map.read().unwrap_or_else(|e| e.into_inner());
        map.values().fold((0u32, 0u32), |(b, t), e| if e.kind == AsKind::Blas { (b + 1, t) } else { (b, t + 1) })
    };
    let s = |i: usize| STATS[i].load(Ordering::Relaxed);
    tracing::info!(
        "hardware RT: BLAS live {blas} (built {}, refit {}, refit->rebuild {}, rehydrated {}), TLAS live {tlas} \
         (builds {}), TLAS asked {} found / {} misses (console TLAS with no host one), copies {}, evicted {}, \
         quant24 VB {} / meshlet IB {} decoded ({} MB), BLAS prep {} ms, TLAS prep {} ms, AS memory {} MB",
        s(0),
        s(1),
        s(10),
        s(3),
        s(2),
        s(6),
        s(7),
        s(4),
        s(5),
        s(8),
        s(9),
        s(15) >> 20,
        s(12) / 1000,
        s(13) / 1000,
        s(14) >> 20,
    );
    let z = |i: usize| SANITY[i].load(Ordering::Relaxed);
    let spare = mgr.leases.lock().unwrap_or_else(|e| e.into_inner()).free_bytes;
    tracing::info!(
        "hardware RT inputs: index buffers clamped on the card {}, vertex buffers sanitised {}, geometries \
         given inactive in their place {}, with indices past their vertex count {}; build memory pieces made {} \
         ({} MB), spare {} MB",
        z(0),
        z(1),
        z(2),
        z(3),
        z(4),
        z(5) >> 20,
        spare >> 20,
    );
    let waiting = mgr.queue.lock().unwrap_or_else(|e| e.into_inner()).waiting.len();
    // The card's count of instances masked for a BLAS not built yet, as of
    // its last copy back (every TLAS build).
    let masked_total = {
        let pool = mgr.pool.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: persistently mapped 256-byte readback buffer.
        pool.stats_rb.as_ref().map_or(0, |&(_, ptr)| u64::from(unsafe { ptr.add(4).read_volatile() }))
    };
    let masked = masked_total.saturating_sub(BUDGET[9].swap(masked_total, Ordering::Relaxed));
    let b = |i: usize| BUDGET[i].load(Ordering::Relaxed);
    let most = |i: usize| BUDGET[i].swap(0, Ordering::Relaxed);
    tracing::info!(
        "hardware RT budget (per frame {BUILDS_PER_FRAME} builds+rehydrates / {} MB inputs, {REFITS_PER_FRAME} refits): \
         deferred builds {}, rehydrates {}, refits {}; per frame at most {} given, {} deferred; at most {} waiting, \
         {waiting} now; frames with a backlog {}; chunks {}; past the budget (postbuild/copy) {}; instances masked \
         for a BLAS not built yet {masked}",
        BUILD_BYTES_PER_FRAME >> 20,
        b(0),
        b(1),
        b(2),
        most(6),
        most(7),
        most(8),
        b(3),
        b(4),
        b(5),
    );
    // The BLAS budget (#3706): live in the lookup table (each structure
    // once), pinned (out of it, still held by a TLAS or a list in flight),
    // freed only past the last fence that could see them.
    let (live_n, live_bytes) = {
        let map = mgr.as_map.read().unwrap_or_else(|e| e.into_inner());
        let mut seen = std::collections::HashSet::new();
        map.values()
            .filter(|e| e.kind == AsKind::Blas && seen.insert(Arc::as_ptr(e) as usize))
            .fold((0u64, 0u64), |(n, b), e| (n + 1, b + e.size))
    };
    let alive = LEDGER.alive.load(Ordering::Relaxed);
    let (evicted_now, kept) = {
        let lru = mgr.lru.read().unwrap_or_else(|e| e.into_inner());
        (lru.evicted.len(), lru.recipes.len())
    };
    let l = |i: usize| LRU[i].load(Ordering::Relaxed);
    tracing::info!(
        "hardware RT BLAS memory: budget {} MB, live {} MB ({live_n} BLAS), pinned {} MB; evicted {} ({} MB), {evicted_now}          evicted now, named again {}, rebuilt after eviction {}; bytes freed past their fence {} MB (of them evicted {} MB);          requests kept {kept}; TLAS marks read {}, lost {}",
        l(4) >> 20,
        live_bytes >> 20,
        alive.saturating_sub(live_bytes) >> 20,
        l(0),
        l(1) >> 20,
        l(3),
        l(2),
        LEDGER.freed.load(Ordering::Relaxed) >> 20,
        LEDGER.freed_evicted.load(Ordering::Relaxed) >> 20,
        l(5),
        l(6),
    );
}

fn create_default_buffer(
    device: &ID3D12Device,
    bytes: u64,
    flags: D3D12_RESOURCE_FLAGS,
    state: D3D12_RESOURCE_STATES,
) -> windows::core::Result<ID3D12Resource> {
    let mut res: Option<ID3D12Resource> = None;
    let width = bytes.max(256).next_multiple_of(256);
    // SAFETY: plain committed default buffer creation.
    unsafe {
        device.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: width,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: flags,
                ..Default::default()
            },
            state,
            None,
            &mut res,
        )?;
    }
    res.ok_or_else(windows::core::Error::empty)
}

impl HwRtManager {
    fn new(device: &ID3D12Device) -> windows::core::Result<Self> {
        let device5: ID3D12Device5 = device.cast()?;
        let code = crate::host::compile(REMAP_HLSL, s!("remap"), s!("cs_5_1"))?;
        // SAFETY: compiled shader carries its own root signature.
        let (remap_root, remap_pso) = unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &code)?;
            let pso: ID3D12PipelineState =
                device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })?;
            (root, pso)
        };
        let clamp_code = crate::host::compile(SANITIZE_HLSL, s!("clamp_ib"), s!("cs_5_1"))?;
        let copy_code = crate::host::compile(SANITIZE_HLSL, s!("copy_vb"), s!("cs_5_1"))?;
        // SAFETY: compiled shaders carrying the same root signature.
        let (sanitize_root, clamp_ib_pso, copy_vb_pso) = unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &clamp_code)?;
            let pso = |code: &[u8]| -> windows::core::Result<ID3D12PipelineState> {
                device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
            };
            let clamp = pso(&clamp_code)?;
            let copy = pso(&copy_code)?;
            (root, clamp, copy)
        };
        let inactive = {
            let mut res: Option<ID3D12Resource> = None;
            // SAFETY: plain upload buffer creation, filled once through a map.
            unsafe {
                device.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_UPLOAD,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: 256,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    None,
                    &mut res,
                )?;
                let buffer = res.ok_or_else(windows::core::Error::empty)?;
                let mut ptr = std::ptr::null_mut();
                buffer.Map(0, None, Some(&mut ptr))?;
                // NaN everywhere: nine vertex components, then the box.
                std::slice::from_raw_parts_mut(ptr.cast::<u32>(), 64).fill(NAN_BITS);
                buffer.Unmap(0, None);
                buffer
            }
        };

        // Build one valid 0-instance empty TLAS so unbound/missing TLAS slots
        // cleanly miss every ray without page faulting.
        let empty_tlas = Self::build_empty_tlas(device, &device5)?;
        let postbuild = create_default_buffer(
            device,
            4096,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )?;
        let stats = create_default_buffer(
            device,
            256,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )?;
        let stats_rb = {
            let mut res: Option<ID3D12Resource> = None;
            // SAFETY: plain readback buffer creation + persistent map.
            let ok = unsafe {
                device.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_READBACK,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: 256,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut res,
                )
            }
            .is_ok();
            if ok && let Some(rb) = res {
                let mut ptr = std::ptr::null_mut();
                // SAFETY: valid readback buffer mapping.
                if unsafe { rb.Map(0, None, Some(&mut ptr)) }.is_ok() && !ptr.is_null() {
                    Some((rb, ptr.cast::<u32>() as *const u32))
                } else {
                    None
                }
            } else {
                None
            }
        };

        tracing::info!(
            tier = raytracing_tier(device).0,
            empty_tlas = format_args!("{:#x}", empty_tlas.gpu_va),
            "hardware DXR 1.1 RT manager initialized (VICTORY_HW_RT=1)"
        );

        Ok(HwRtManager {
            device: device.clone(),
            device5,
            remap_root,
            remap_pso,
            sanitize_root,
            clamp_ib_pso,
            copy_vb_pso,
            inactive,
            leases: Mutex::new(LeasePool::with_limit(lease_spare())),
            empty_tlas,
            as_map: RwLock::new(BTreeMap::new()),
            as_map_len: AtomicUsize::new(0),
            as_map_version: AtomicU64::new(1),
            tlas_version: AtomicU64::new(1),
            blas_table: Mutex::new(CachedBlasTable::default()),
            decoded_ibs: RwLock::new(BTreeMap::new()),
            clamped_ibs: RwLock::new(ClampedIbCache::default()),
            validated_ibs: RwLock::new(BTreeMap::new()),
            pool: Mutex::new(ScratchPool {
                postbuild,
                stats,
                stats_rb,
            }),
            queue: Mutex::new(BlasQueue { budget: Budget::new(CAPS), waiting: Backlog::new() }),
            waiting_len: AtomicUsize::new(0),
            lru: RwLock::new(BlasLru::new(BLAS_KEEP_FRAMES)),
            evicted_len: AtomicUsize::new(0),
            blas_pool: Arc::new(BlasPool::new()),
            readbacks: Mutex::new(LeasePool::new()),
            blas_budget: Mutex::new((BLAS_BUDGET_LEAST, u64::MAX)),
        })
    }

    fn build_empty_tlas(
        device: &ID3D12Device,
        device5: &ID3D12Device5,
    ) -> windows::core::Result<Arc<HostAs>> {
        let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
            NumDescs: 0,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                InstanceDescs: 0,
            },
        };
        let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        // SAFETY: valid inputs and out pointer.
        unsafe { device5.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info) };
        let size = info.ResultDataMaxSizeInBytes.max(256);
        let buffer = create_default_buffer(
            device,
            size,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
        )?;
        let scratch = create_default_buffer(
            device,
            info.ScratchDataSizeInBytes.max(256),
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )?;
        // SAFETY: one-shot build of empty TLAS on a temporary direct queue.
        let gpu_va = unsafe {
            let gpu_va = buffer.GetGPUVirtualAddress();
            let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })?;
            let alloc: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let list: ID3D12GraphicsCommandList4 =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)?;
            list.BuildRaytracingAccelerationStructure(
                &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                    DestAccelerationStructureData: gpu_va,
                    Inputs: inputs,
                    SourceAccelerationStructureData: 0,
                    ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress(),
                },
                None,
            );
            list.Close()?;
            let cl: ID3D12CommandList = list.cast()?;
            queue.ExecuteCommandLists(&[Some(cl)]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            queue.Signal(&fence, 1)?;
            while fence.GetCompletedValue() < 1 {
                std::thread::yield_now();
            }
            gpu_va
        };
        STATS[14].fetch_add(size, Ordering::Relaxed);
        Ok(Arc::new(HostAs {
            kind: AsKind::Tlas,
            buffer,
            gpu_va,
            size,
            allow_update: false,
            base_flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE.0,
            update_scratch: 0,
            geom_keys: Vec::new(),
            num_descs: 0,
            refs: Mutex::new(None),
            memory: None,
        }))
    }

    /// A piece of card memory of at least `bytes` (unordered access, as a
    /// build's scratch and the instance remap's output need) that only
    /// `list` uses until it is reset after its last execution
    /// ([`LeasePool`]): its buffer and its GPU address.
    fn lease(&self, list: &HostList, bytes: u64) -> Option<(ID3D12Resource, u64)> {
        let bucket = LeasePool::<ID3D12Resource>::bucket(bytes);
        let spare = self.leases.lock().unwrap_or_else(|e| e.into_inner()).take(bucket);
        let buffer = match spare {
            Some(buffer) => buffer,
            None => {
                let made = create_default_buffer(
                    &self.device,
                    bucket,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )
                .ok()?;
                SANITY[4].fetch_add(1, Ordering::Relaxed);
                SANITY[5].fetch_add(bucket, Ordering::Relaxed);
                crate::host::name(&made, || format!("hwrt lease {bucket:#x}"));
                made
            }
        };
        // SAFETY: live resource.
        let gpu_va = unsafe { buffer.GetGPUVirtualAddress() };
        list.hold(Box::new(Lease { buffer: Some(buffer.clone()), bucket }));
        Some((buffer, gpu_va))
    }

    /// A readback buffer of at least `bytes` (copy destination) for one
    /// [`Feedback`], which gives it back: its buffer and size.
    fn readback(&self, bytes: u64) -> Option<(ID3D12Resource, u64)> {
        let bucket = LeasePool::<ID3D12Resource>::bucket(bytes);
        if let Some(buffer) = self.readbacks.lock().unwrap_or_else(|e| e.into_inner()).take(bucket) {
            return Some((buffer, bucket));
        }
        let mut res: Option<ID3D12Resource> = None;
        // SAFETY: plain readback buffer creation.
        unsafe {
            self.device.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: bucket,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut res,
            )
        }
        .ok()?;
        res.map(|r| (r, bucket))
    }

    /// The BLAS budget (#3706): [`blas_budget`] of the card's local budget,
    /// looked at every [`BUDGET_LOOK_FRAMES`] frames.
    fn blas_budget_now(&self, frame: u64) -> u64 {
        let mut b = self.blas_budget.lock().unwrap_or_else(|e| e.into_inner());
        if b.1 == u64::MAX || frame.saturating_sub(b.1) >= BUDGET_LOOK_FRAMES {
            if let Some([local, ..]) = host().and_then(|h| h.video_memory()) {
                b.0 = blas_budget(local);
            }
            b.1 = frame;
            LRU[4].store(b.0, Ordering::Relaxed);
        }
        b.0
    }

    /// Past the BLAS budget, the least recently named BLASes go from the
    /// lookup table, down to [`BLAS_EVICT_DOWN_TO`] percent of it (#3706).
    /// Their memory stays while a TLAS or a list in flight holds it
    /// ([`BlasMemory`]); named again, they are built again (`blas_work`).
    /// Never one waiting, nor one without a request to build it from.
    fn evict_over_budget(&self, frame: u64, waiting: &std::collections::HashSet<u64>) {
        let budget = self.blas_budget_now(frame);
        // Fast path: `LEDGER.alive` is `live_bytes + pinned_bytes >= live_bytes`.
        // When total alive BLAS bytes are already within budget, skip walking
        // `as_map` and allocating the temporary live-BLAS index altogether.
        if LEDGER.alive.load(Ordering::Relaxed) <= budget {
            return;
        }
        let live: Vec<LiveBlas> = {
            let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
            let mut by_buffer: HashMap<usize, LiveBlas> = HashMap::new();
            for (&key, entry) in map.iter() {
                if entry.kind != AsKind::Blas || key == 0 {
                    continue;
                }
                by_buffer
                    .entry(Arc::as_ptr(entry) as usize)
                    .or_insert_with(|| LiveBlas { keys: Vec::new(), bytes: entry.size })
                    .keys
                    .push(key);
            }
            by_buffer.into_values().collect()
        };
        let total: u64 = live.iter().map(|b| b.bytes).sum();
        if total <= budget {
            return;
        }
        let excess = total - budget / 100 * BLAS_EVICT_DOWN_TO;
        let mut lru = self.lru.write().unwrap_or_else(|e| e.into_inner());
        let victims = lru.victims(frame, &live, excess, BLAS_EVICT_PER_FRAME, |k| waiting.contains(&k));
        if victims.is_empty() {
            return;
        }
        let mut map = self.as_map.write().unwrap_or_else(|e| e.into_inner());
        let mut gone = Vec::new();
        for i in victims {
            let b = &live[i];
            let mut bytes = 0;
            for &key in &b.keys {
                if let Some(entry) = map.get(&key)
                    && entry.kind == AsKind::Blas
                {
                    if let Some(m) = &entry.memory {
                        m.evicted.store(true, Ordering::Relaxed);
                    }
                    bytes = entry.size;
                    gone.push(map.remove(&key));
                    lru.evict(key);
                    LRU[0].fetch_add(1, Ordering::Relaxed);
                }
            }
            LRU[1].fetch_add(bytes, Ordering::Relaxed);
        }
        self.as_map_len.store(map.len(), Ordering::Relaxed);
        self.evicted_len.store(lru.evicted.len(), Ordering::Relaxed);
        drop(map);
        drop(lru);
        self.as_map_version.fetch_add(1, Ordering::Release);
        // (Dropped out of the locks: each structure retires past the fences.)
        drop(gone);
    }

    /// `bytes` of [`Work`] (16-byte aligned): a new piece when the one being
    /// filled is full. Its GPU address.
    fn work(&self, list: &HostList, work: &mut Work, bytes: u64) -> Option<u64> {
        let bytes = bytes.next_multiple_of(16);
        if let Some((buffer, va, cap)) = &work.piece
            && work.used + bytes <= *cap
        {
            let (buffer, at) = (buffer.clone(), va + work.used);
            work.used += bytes;
            if !work.touched.iter().any(|b| b.as_raw() == buffer.as_raw()) {
                work.touched.push(buffer);
            }
            return Some(at);
        }
        let size = bytes.max(4 << 20);
        let (buffer, va) = self.lease(list, size)?;
        work.piece = Some((buffer.clone(), va, LeasePool::<ID3D12Resource>::bucket(size)));
        work.used = bytes;
        work.touched.push(buffer);
        Some(va)
    }
    /// One of `SANITIZE_HLSL`'s copies: `count` threads from `src` (any
    /// 4-byte aligned card address) to `dst` (16-byte aligned). Deduplicates
    /// `SetComputeRootSignature` and `SetPipelineState` across a `blas_work` batch.
    #[allow(clippy::too_many_arguments)]
    fn sanitize(
        &self,
        list4: &ID3D12GraphicsCommandList4,
        cur_pso: &mut SanitizePso,
        want: SanitizePso,
        pso: &ID3D12PipelineState,
        src: u64,
        dst: u64,
        count: u32,
        limit: u32,
        mode: u32,
    ) {
        let params: [u32; 4] = [count, limit, (src & 15) as u32, mode];
        let (bind_root, bind_pso) = cur_pso.transition(want);
        // SAFETY: open list; the source is a shadow kept on the list, the
        // destination a lease/buffer it holds; the title's binding is set again
        // after it (`bound`).
        unsafe {
            if bind_root {
                list4.SetComputeRootSignature(&self.sanitize_root);
            }
            if bind_pso {
                list4.SetPipelineState(pso);
            }
            list4.SetComputeRoot32BitConstants(0, 4, params.as_ptr().cast(), 0);
            list4.SetComputeRootShaderResourceView(1, src & !15);
            list4.SetComputeRootUnorderedAccessView(2, dst);
            list4.Dispatch(count.div_ceil(64), 1, 1);
        }
    }

    /// A geometry that cannot be given, inactive in its place (NaN vertices
    /// or box), so the geometries after it keep their `GeometryIndex`.
    fn inactive_geometry(&self, triangles: bool, flags: u32) -> D3D12_RAYTRACING_GEOMETRY_DESC {
        SANITY[2].fetch_add(1, Ordering::Relaxed);
        // SAFETY: live resource.
        let at = unsafe { self.inactive.GetGPUVirtualAddress() };
        if triangles {
            D3D12_RAYTRACING_GEOMETRY_DESC {
                Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(flags as i32),
                Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                    Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                        Transform3x4: 0,
                        IndexFormat: DXGI_FORMAT_UNKNOWN,
                        VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                        IndexCount: 0,
                        VertexCount: 3,
                        IndexBuffer: 0,
                        VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE { StartAddress: at, StrideInBytes: 12 },
                    },
                },
            }
        } else {
            D3D12_RAYTRACING_GEOMETRY_DESC {
                Type: D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS,
                Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(flags as i32),
                Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                    AABBs: D3D12_RAYTRACING_GEOMETRY_AABBS_DESC {
                        AABBCount: 1,
                        AABBs: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE { StartAddress: at + 64, StrideInBytes: 24 },
                    },
                },
            }
        }
    }

    /// Allocates or reuses a `HostAs` buffer for `console_va`.
    /// Never overwrites a buffer shared with a compacted/cloned copy
    /// (`Arc::strong_count > 1`).
    #[allow(clippy::too_many_arguments)]
    fn alloc_or_reuse_as(
        &self,
        console_va: u64,
        kind: AsKind,
        size: u64,
        allow_update: bool,
        base_flags: i32,
        update_scratch: u64,
        geom_keys: Vec<GeomKey>,
        num_descs: u32,
        force_new: bool,
    ) -> Option<Arc<HostAs>> {
        let need = size.max(256).next_multiple_of(256);
        if !force_new {
            let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
            if let Some(existing) = map.get(&console_va)
                && existing.kind == kind
                && existing.size >= need
                && (kind == AsKind::Tlas
                    || (existing.allow_update == allow_update
                        && existing.base_flags == base_flags
                        && existing.update_scratch == update_scratch
                        && existing.num_descs == num_descs
                        && existing.geom_keys == geom_keys))
                && Arc::strong_count(existing) == 1
            {
                return Some(existing.clone());
            }
        }
        // Round TLAS capacity up to a power of two so per-frame instance count
        // fluctuations reuse the same VRAM buffer and host GPU VA in place.
        let alloc_size = if kind == AsKind::Tlas {
            need.next_power_of_two().max(4096)
        } else {
            need
        };
        let (buffer, gpu_va, slice) = if kind == AsKind::Blas
            && blas_pool_enabled()
            && alloc_size <= BLAS_SLAB_MAX_ALLOC
        {
            let (b, va, s) = self.blas_pool.alloc(&self.device, alloc_size)?;
            (b, va, Some(s))
        } else {
            let buffer = create_default_buffer(
                &self.device,
                alloc_size,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
            )
            .ok()?;
            // SAFETY: live resource.
            let gpu_va = unsafe { buffer.GetGPUVirtualAddress() };
            let label = if kind == AsKind::Tlas { "tlas" } else { "blas" };
            crate::host::name(&buffer, || format!("hwrt {label} {console_va:#x} ({alloc_size:#x})"));
            (buffer, gpu_va, None)
        };
        STATS[14].fetch_add(alloc_size, Ordering::Relaxed);
        let entry = Arc::new(HostAs {
            kind,
            buffer,
            gpu_va,
            size: alloc_size,
            allow_update,
            base_flags,
            update_scratch,
            geom_keys,
            num_descs,
            refs: Mutex::new(None),
            memory: (kind == AsKind::Blas)
                .then(|| Arc::new(BlasMemory::new_with_slice(alloc_size, &LEDGER, slice))),
        });
        let replaced = {
            let mut map = self.as_map.write().unwrap_or_else(|e| e.into_inner());
            let old = map.insert(console_va, entry.clone());
            self.as_map_len.store(map.len(), Ordering::Relaxed);
            old
        };
        drop(replaced);
        if kind == AsKind::Blas {
            self.as_map_version.fetch_add(1, Ordering::Release);
        } else {
            self.tlas_version.fetch_add(1, Ordering::Release);
            crate::descriptor::refresh_tlas_views(console_va, entry.gpu_va, &entry.buffer);
        }
        Some(entry)
    }

    /// Acquires a BLAS remap table upload buffer for `list`, reusing the active
    /// `plane_upload` across consecutive TLAS builds on the same command list
    /// when `as_map_version` has not changed.
    fn acquire_blas_table(
        &self,
        list: &HostList,
        min_cap: u32,
        tlas_va: u64,
        given: GivenTable,
    ) -> Option<(ID3D12Resource, u64, u32)> {
        let list_id = (std::ptr::from_ref(list) as usize, list.epoch());
        let frame = crate::frame::current();
        let record_ver = self.as_map_version.load(Ordering::Acquire);
        {
            let cached = self.blas_table.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(p) = &cached.pending
                && p.list_id == list_id
                && p.frame == frame
                && p.record_ver == record_ver
                && p.cap >= min_cap
            {
                let mut sh = p.shared.lock().unwrap_or_else(|e| e.into_inner());
                if !sh.done {
                    sh.targets.push((tlas_va, given));
                    return Some((p.buffer.clone(), p.gpu_va, p.cap));
                }
            }
        }
        let cap = min_cap;
        let table_bytes = u64::from(cap) * 16;
        let shared = Arc::new(Mutex::new(SharedTableTargets {
            done: false,
            targets: vec![(tlas_va, given)],
        }));
        let shared_cb = shared.clone();
        let table_buf = list.plane_upload(table_bytes, (0, 0), move |dst_ptr| {
            let Some(mgr) = manager() else { return };
            let t0 = std::time::Instant::now();
            let targets = {
                let mut sh = shared_cb.lock().unwrap_or_else(|e| e.into_inner());
                sh.done = true;
                sh.targets.clone()
            };
            {
                let mut cached = mgr.blas_table.lock().unwrap_or_else(|e| e.into_inner());
                if cached
                    .pending
                    .as_ref()
                    .is_some_and(|p| p.list_id == list_id && p.record_ver == record_ver)
                {
                    cached.pending = None;
                }
            }
            let refs = mgr.fill_blas_table(cap, dst_ptr as *mut [u64; 2]);
            for (_, g) in &targets {
                *g.lock().unwrap_or_else(|e| e.into_inner()) = Some(refs.clone());
            }
            // Each TLAS keeps the BLASes the table names until its next build.
            let mut retired = Vec::new();
            {
                let map = mgr.as_map.read().unwrap_or_else(|e| e.into_inner());
                for &(va, _) in &targets {
                    let old = match map.get(&va).filter(|e| e.kind == AsKind::Tlas) {
                        Some(tlas) => tlas.refs.lock().unwrap_or_else(|e| e.into_inner()).replace(refs.clone()),
                        None => Some(refs.clone()),
                    };
                    if let Some(old) = old {
                        retired.push(old);
                    }
                }
            }
            for old in retired {
                retire(old);
            }
            STATS[13].fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
        })?;
        // SAFETY: live upload buffer kept on `list`.
        let gpu_va = unsafe { table_buf.GetGPUVirtualAddress() };
        {
            let mut cached = self.blas_table.lock().unwrap_or_else(|e| e.into_inner());
            cached.pending = Some(PendingTableUpload {
                list_id,
                frame,
                record_ver,
                cap,
                buffer: table_buf.clone(),
                gpu_va,
                shared,
            });
        }
        list.hold(Box::new(ClearPendingTable { list_id }));
        Some((table_buf, gpu_va, cap))
    }

    /// Populates `dst_ptr` (write-combined `UPLOAD` buffer of `cap` `[u64; 2]`
    /// slots) with a linear-probing `console_blas_va -> host_blas_va` hash
    /// table. Rebuilds the table in cached CPU RAM only when `as_map_version`
    /// changes, then issues one sequential write-only `memcpy` into WC memory.
    /// The BLASes the table names ([`BlasRefs`]).
    fn fill_blas_table(&self, cap: u32, dst_ptr: *mut [u64; 2]) -> Arc<BlasRefs> {
        let ver = self.as_map_version.load(Ordering::Acquire);
        let mut cached = self.blas_table.lock().unwrap_or_else(|e| e.into_inner());
        if cached.version != ver
            || cached.cap != cap
            || cached.entries.len() != cap as usize
            || cached.refs.is_none()
        {
            // Those waiting for their build, and those evicted (#3706):
            // host address 0, masked; an evicted one named is marked, and
            // built again.
            let queue = self.queue.lock().unwrap_or_else(|e| e.into_inner());
            let mut waiting: HashSet<u64> = queue.waiting.keys().collect();
            waiting.extend(self.lru.read().unwrap_or_else(|e| e.into_inner()).evicted.keys().copied());
            drop(queue);
            let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
            let mut live = Vec::new();
            let mut entries_of = Vec::new();
            for (&c_va, entry) in map.iter() {
                if entry.kind == AsKind::Blas && c_va != 0 {
                    live.push((c_va, entry.gpu_va));
                    entries_of.push(entry);
                }
            }
            let (entries, named) = table_entries(cap, &live, &waiting);
            let mut held = Vec::new();
            let mut held_ptrs: HashSet<usize> = HashSet::new();
            let mut memory = Vec::with_capacity(named.len());
            for i in named {
                let raw = entries_of[i].buffer.as_raw() as usize;
                if held_ptrs.insert(raw) {
                    held.push(entries_of[i].buffer.clone());
                }
                if let Some(m) = &entries_of[i].memory {
                    memory.push(m.clone());
                }
            }
            drop(entries_of);
            drop(map);
            let slots = entries.iter().map(|e| e[0]).collect();
            cached.entries = entries;
            cached.version = ver;
            cached.cap = cap;
            // The snapshot it replaces may still be held by TLASes: retired
            // with them.
            if let Some(old) = cached.refs.replace(Arc::new(BlasRefs { held, memory, slots })) {
                retire(old);
            }
        }
        // SAFETY: `dst_ptr` points to `cap` writable `[u64; 2]` slots from `plane_upload`.
        unsafe {
            std::ptr::copy_nonoverlapping(cached.entries.as_ptr(), dst_ptr, cap as usize);
        }
        cached.refs.clone().unwrap_or_default()
    }

    /// Looks up or decodes a title meshlet index buffer (`IndexFormat == 53`)
    /// into a cached host `UPLOAD` buffer (in system RAM under `no_upload_hvv`),
    /// avoiding repeated CPU decodes on per-frame skinned BLAS updates.
    fn cached_meshlet_ib(
        &self,
        list: &HostList,
        ib_va: u64,
        icount: u32,
        vertex_count: u32,
        flip_winding: bool,
    ) -> Option<(u64, u32)> {
        let key = (ib_va & !3, icount, vertex_count, flip_winding);
        {
            let cache = self.decoded_ibs.read().unwrap_or_else(|e| e.into_inner());
            if let Some(entry) = cache.get(&key) {
                list.keep(&entry.buffer);
                return Some((entry.gpu_va, entry.icount));
            }
        }
        let mut bytes = Vec::new();
        let (_, decoded_icount) =
            decode_title_meshlet_ib(ib_va, icount, vertex_count, flip_winding, &mut bytes)?;
        STATS[15].fetch_add(bytes.len() as u64, Ordering::Relaxed);
        let width = (bytes.len() as u64).max(256).next_multiple_of(256);
        let mut res: Option<ID3D12Resource> = None;
        // SAFETY: plain committed UPLOAD buffer creation + one-shot fill + Unmap.
        let entry = unsafe {
            self.device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_UPLOAD,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: width,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    None,
                    &mut res,
                )
                .ok()?;
            let buffer = res?;
            let mut ptr = std::ptr::null_mut();
            buffer.Map(0, None, Some(&mut ptr)).ok()?;
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.cast::<u8>(), bytes.len());
            buffer.Unmap(0, None);
            let gpu_va = buffer.GetGPUVirtualAddress();
            Arc::new(DecodedIb {
                buffer,
                gpu_va,
                icount: decoded_icount,
            })
        };
        list.keep(&entry.buffer);
        let ret = (entry.gpu_va, entry.icount);
        let mut cache = self.decoded_ibs.write().unwrap_or_else(|e| e.into_inner());
        cache.insert(key, entry);
        STATS[9].fetch_add(1, Ordering::Relaxed);
        Some(ret)
    }

    fn emit_blas_wave(
        &self,
        list: &HostList,
        list4: &ID3D12GraphicsCommandList4,
        wave: &mut Vec<ReadyBlas<'_>>,
        wave_scratch: u64,
    ) {
        if wave.is_empty() {
            return;
        }
        // The wave's own scratch: no other list, nor another execution of
        // this one in flight, builds in it.
        let Some((_, scratch_base)) = self.lease(list, wave_scratch) else {
            wave.clear();
            return;
        };
        let uav_barrier = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            ..Default::default()
        };

        // Pin every dest/src `BlasMemory` on `list` so suballocated `BlasPool`
        // slices cannot be returned until this command list retires past its
        // last GPU fence, even if replaced in `as_map` before submission.
        let hwrt_meter =
            crate::cardmeter::begin(&list.list, crate::cardmeter::MeterKey::LayerHwrt);
        let mut wave_mem: Vec<Arc<BlasMemory>> = Vec::with_capacity(wave.len());
        let mut last_kept: usize = 0;
        for r in wave.iter() {
            let dst_raw = r.dest_as.buffer.as_raw() as usize;
            if dst_raw != last_kept {
                list.keep(&r.dest_as.buffer);
                last_kept = dst_raw;
            }
            if let Some(ref m) = r.dest_as.memory {
                wave_mem.push(m.clone());
            }
            if let Some(ref src) = r.src_as {
                let src_raw = src.buffer.as_raw() as usize;
                if src_raw != last_kept {
                    list.keep(&src.buffer);
                    last_kept = src_raw;
                }
                if let Some(ref m) = src.memory {
                    wave_mem.push(m.clone());
                }
            }
            let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
                Flags: r.flags,
                NumDescs: r.geoms.len() as u32,
                DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                    pGeometryDescs: r.geoms.as_ptr(),
                },
            };

            // SAFETY: open list, live resources kept on `list`, disjoint scratch slices.
            unsafe {
                list4.BuildRaytracingAccelerationStructure(
                    &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                        DestAccelerationStructureData: r.dest_as.gpu_va,
                        Inputs: inputs,
                        SourceAccelerationStructureData: r.source_gpu_va,
                        ScratchAccelerationStructureData: scratch_base + r.scratch_off,
                    },
                    None,
                );
            }
        }
        if !wave_mem.is_empty() {
            list.hold(Box::new(wave_mem));
        }
        // One UAV barrier completes all concurrent BLAS builds/refits in this wave.
        // SAFETY: open list.
        unsafe { list4.ResourceBarrier(&[uav_barrier]) };
        crate::cardmeter::end(&list.list, hwrt_meter);
        STATS[11].fetch_add(1, Ordering::Relaxed);

        let mut builds = 0u64;
        let mut refits = 0u64;
        let mut fallbacks = 0u64;
        for r in wave.drain(..) {
            if !r.postbuild.is_empty() {
                self.emit_postbuild(list, list4, r.dest_as.gpu_va, r.dest_as.size, r.postbuild);
            }
            if r.is_refit {
                refits += 1;
            } else if r.was_update_req {
                fallbacks += 1;
            } else {
                builds += 1;
            }
        }
        if builds > 0 {
            STATS[0].fetch_add(builds, Ordering::Relaxed);
        }
        if refits > 0 {
            STATS[1].fetch_add(refits, Ordering::Relaxed);
        }
        if fallbacks > 0 {
            STATS[10].fetch_add(fallbacks, Ordering::Relaxed);
        }
    }

    fn flush_blas_batch(
        &self,
        list: &HostList,
        list4: &ID3D12GraphicsCommandList4,
        stage: &mut Vec<u8>,
        prepared: &mut Vec<PreparedBlas<'_>>,
        work: &mut Work,
    ) {
        if prepared.is_empty() {
            stage.clear();
            return;
        }
        // The sanitised copies, written by `SANITIZE_HLSL` in unordered
        // access, are read by the builds as their inputs: readable for them
        // (the transition waits for the writes), unordered access again after.
        // Persistent `newly_cached` static IBs stay in `NON_PIXEL_SHADER_RESOURCE`.
        let touched = std::mem::take(&mut work.touched);
        let newly_cached = std::mem::take(&mut work.newly_cached);
        work.batch_ibs.clear();
        let to_read: Vec<D3D12_RESOURCE_BARRIER> = touched
            .iter()
            .chain(newly_cached.iter())
            .map(|b| {
                crate::host::transition(
                    b,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                )
            })
            .collect();
        if !to_read.is_empty() {
            // SAFETY: open list, pieces the list holds.
            unsafe { list4.ResourceBarrier(&to_read) };
        }
        self.flush_blas_waves(list, list4, stage, prepared);
        let to_uav: Vec<D3D12_RESOURCE_BARRIER> = touched
            .iter()
            .map(|b| {
                crate::host::transition(
                    b,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )
            })
            .collect();
        if !to_uav.is_empty() {
            // SAFETY: as above.
            unsafe { list4.ResourceBarrier(&to_uav) };
        }
    }

    fn flush_blas_waves(
        &self,
        list: &HostList,
        list4: &ID3D12GraphicsCommandList4,
        stage: &mut Vec<u8>,
        prepared: &mut Vec<PreparedBlas<'_>>,
    ) {
        let stage_base = if !stage.is_empty() {
            let bytes = std::mem::take(stage);
            let len = bytes.len() as u64;
            let Some(buf) = list.plane_upload(len, (0, 0), move |dst| {
                // SAFETY: `plane_upload` allocated `len` writable bytes.
                unsafe {
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst as *mut u8, bytes.len());
                }
            }) else {
                prepared.clear();
                return;
            };
            list.keep(&buf);
            // SAFETY: live upload buffer kept on `list`.
            unsafe { buf.GetGPUVirtualAddress() }
        } else {
            0
        };

        let uav_barrier = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            ..Default::default()
        };
        // Ensure prior skinning/compute writes to VBs/IBs and prior BLAS builds
        // are visible to this batch.
        // SAFETY: open list.
        unsafe { list4.ResourceBarrier(&[uav_barrier]) };

        const ALLOW_UPDATE: i32 =
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE.0;
        const ALLOW_COMPACT: i32 =
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION.0;
        const PERFORM_UPDATE: i32 =
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0;
        // Cap per-wave scratch at 32 MiB so huge static rehydrate bursts stay
        // VRAM-friendly while per-frame dynamic refit batches run in 1 wave.
        const MAX_WAVE_SCRATCH: u64 = 32 << 20;

        let refit_on = blas_refit_enabled();
        let mut wave: Vec<ReadyBlas<'_>> = Vec::with_capacity(prepared.len());
        let mut wave_scratch = 0u64;

        for pb in prepared.drain(..) {
            let mut host_geoms = pb.geoms;
            if stage_base != 0 {
                for (gi, kind) in pb.patches {
                    // SAFETY: patched entries are always `TRIANGLES` descriptors.
                    let tri = unsafe { &mut host_geoms[gi].Anonymous.Triangles };
                    match kind {
                        1 => tri.VertexBuffer.StartAddress += stage_base,
                        2 => tri.IndexBuffer += stage_base,
                        3 => tri.Transform3x4 += stage_base,
                        _ => {}
                    }
                }
            }
            let geom_keys = geom_keys_from_descs(&host_geoms, &pb.topology);
            // If the title requested PERFORM_UPDATE, ensure ALLOW_UPDATE is set
            // so even a first-time fallback rebuild is refittable on subsequent frames.
            let mut cur_base_flags = pb.flags.0 & !PERFORM_UPDATE;
            if pb.was_update_req {
                cur_base_flags |= ALLOW_UPDATE;
            }

            // Attempt a spec-compliant DXR 1.1 BLAS PERFORM_UPDATE refit when
            // source exists with ALLOW_UPDATE, identical base flags, and exact
            // geometry topology parity (no PrebuildInfo COM call needed!).
            let refit_match: Option<(Arc<HostAs>, Arc<HostAs>, i32, u64)> = if pb.was_update_req
                && refit_on
                && pb.source_va != 0
            {
                enum RefitPlan {
                    Ready(Arc<HostAs>, Arc<HostAs>, i32, u64),
                    AllocDest(Arc<HostAs>),
                    None,
                }
                let plan = {
                    let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
                    if let Some(src_entry) = map.get(&pb.source_va)
                        && src_entry.kind == AsKind::Blas
                        && src_entry.allow_update
                        && src_entry.update_scratch > 0
                        && (cur_base_flags & !ALLOW_COMPACT)
                            == (src_entry.base_flags & !ALLOW_COMPACT)
                        && src_entry.geom_keys == geom_keys
                    {
                        let uf = src_entry.base_flags | PERFORM_UPDATE;
                        let us = src_entry.update_scratch;
                        if pb.dest_va == pb.source_va && Arc::strong_count(src_entry) == 1 {
                            let a = src_entry.clone();
                            RefitPlan::Ready(a.clone(), a, uf, us)
                        } else if let Some(dst_entry) = map.get(&pb.dest_va)
                            && dst_entry.kind == AsKind::Blas
                            && dst_entry.gpu_va != src_entry.gpu_va
                            && dst_entry.size >= src_entry.size
                            && dst_entry.allow_update == src_entry.allow_update
                            && dst_entry.base_flags == src_entry.base_flags
                            && dst_entry.update_scratch == src_entry.update_scratch
                            && dst_entry.geom_keys == src_entry.geom_keys
                            && Arc::strong_count(dst_entry) == 1
                        {
                            RefitPlan::Ready(src_entry.clone(), dst_entry.clone(), uf, us)
                        } else {
                            RefitPlan::AllocDest(src_entry.clone())
                        }
                    } else {
                        RefitPlan::None
                    }
                };
                match plan {
                    RefitPlan::Ready(src_as, dest_as, uf, us) => Some((src_as, dest_as, uf, us)),
                    RefitPlan::AllocDest(src_as) => self
                        .alloc_or_reuse_as(
                            pb.dest_va,
                            AsKind::Blas,
                            src_as.size,
                            src_as.allow_update,
                            src_as.base_flags,
                            src_as.update_scratch,
                            src_as.geom_keys.clone(),
                            src_as.num_descs,
                            true,
                        )
                        .map(|dest_as| {
                            let uf = src_as.base_flags | PERFORM_UPDATE;
                            let us = src_as.update_scratch;
                            (src_as, dest_as, uf, us)
                        }),
                    RefitPlan::None => None,
                }
            } else {
                None
            };

            let (ready_flags, dest_as, src_as, source_gpu_va, scratch_need, is_refit) =
                if let Some((src_as, dest_as, update_flags, update_scratch)) = refit_match {
                    let src_va = src_as.gpu_va;
                    (
                        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(update_flags),
                        dest_as,
                        Some(src_as),
                        src_va,
                        update_scratch,
                        true,
                    )
                } else {
                    let build_flags =
                        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(cur_base_flags);
                    let allow_update = (cur_base_flags & ALLOW_UPDATE) != 0;
                    let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
                        Flags: build_flags,
                        NumDescs: host_geoms.len() as u32,
                        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                            pGeometryDescs: host_geoms.as_ptr(),
                        },
                    };
                    let mut info =
                        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
                    // SAFETY: valid inputs and out pointer.
                    unsafe {
                        self.device5
                            .GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info)
                    };
                    let update_scratch = if allow_update {
                        info.UpdateScratchDataSizeInBytes
                    } else {
                        0
                    };
                    let Some(dest_as) = self.alloc_or_reuse_as(
                        pb.dest_va,
                        AsKind::Blas,
                        info.ResultDataMaxSizeInBytes,
                        allow_update,
                        cur_base_flags,
                        update_scratch,
                        geom_keys,
                        host_geoms.len() as u32,
                        false,
                    ) else {
                        continue;
                    };
                    (
                        build_flags,
                        dest_as,
                        None,
                        0,
                        info.ScratchDataSizeInBytes,
                        false,
                    )
                };

            let need_aligned = scratch_need.max(256).next_multiple_of(256);
            let dest_gpu = dest_as.gpu_va;
            let hazard = wave.iter().any(|w| {
                w.dest_as.gpu_va == dest_gpu
                    || (source_gpu_va != 0 && w.dest_as.gpu_va == source_gpu_va)
                    || (w.source_gpu_va != 0 && w.source_gpu_va == dest_gpu)
            });
            if !wave.is_empty() && (hazard || wave_scratch + need_aligned > MAX_WAVE_SCRATCH) {
                self.emit_blas_wave(list, list4, &mut wave, wave_scratch);
                wave_scratch = 0;
            }
            let scratch_off = wave_scratch;
            wave_scratch += need_aligned;
            wave.push(ReadyBlas {
                was_update_req: pb.was_update_req,
                is_refit,
                flags: ready_flags,
                geoms: host_geoms,
                dest_as,
                src_as,
                source_gpu_va,
                scratch_off,
                postbuild: pb.postbuild,
            });
        }
        self.emit_blas_wave(list, list4, &mut wave, wave_scratch);
    }

    /// What a BLAS request costs ([`Budget`]): a refit only when its source
    /// can be refitted.
    fn job_of(&self, b: &OwnedBuild) -> BlasJob {
        if b.is_rehydrate {
            return BlasJob::Rehydrate;
        }
        let update = b.flags & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0 as u32 != 0;
        if update && b.source_va != 0 && blas_refit_enabled() {
            let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
            if map.get(&b.source_va).is_some_and(|e| e.kind == AsKind::Blas && e.allow_update) {
                return BlasJob::Refit;
            }
        }
        BlasJob::Build
    }

    /// The BLAS requests `new` (in the title's order) within the frame's
    /// budget, after those waiting from earlier frames (oldest first); the
    /// rest waits ([`Backlog`]), its instances masked in the TLAS meanwhile.
    /// A request with postbuild info is never deferred (the title reads it).
    /// Given in chunks, each behind a DRED marker naming its counts.
    fn blas_work(&self, list: &HostList, bound: &mut bool, new: Vec<OwnedBuild>) {
        let mut go: Vec<(OwnedBuild, BlasJob, u64)> = Vec::new();
        let frame = crate::frame::current();
        let moved = {
            let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
            let BlasQueue { budget, waiting } = &mut *q;
            let mut moved = false;
            if let Some((given, deferred)) = budget.roll(frame) {
                BUDGET[6].fetch_max(u64::from(given), Ordering::Relaxed);
                BUDGET[7].fetch_max(u64::from(deferred), Ordering::Relaxed);
                if !waiting.is_empty() {
                    BUDGET[3].fetch_add(1, Ordering::Relaxed);
                }
                // Once a frame (#3706): the evicted BLASes an instance named
                // wait for their build again, behind those waiting; then,
                // past the BLAS budget, the least recently named go.
                let wanted = {
                    let mut lru = self.lru.write().unwrap_or_else(|e| e.into_inner());
                    let w = lru.take_wanted();
                    self.evicted_len.store(lru.evicted.len(), Ordering::Relaxed);
                    w
                };
                for (key, recipe) in wanted {
                    LRU[3].fetch_add(1, Ordering::Relaxed);
                    let (job, bytes) = (self.job_of(&recipe), input_bytes(&recipe));
                    moved |= waiting.push(key, recipe, job, bytes);
                }
                let held: HashSet<u64> = waiting.keys().collect();
                self.evict_over_budget(frame, &held);
                if frame.is_multiple_of(60) {
                    self.blas_pool.reclaim_now();
                }
            }
            let mut taken: HashMap<u64, usize> = HashMap::new();
            for (key, b, job) in waiting.take(budget) {
                moved = true;
                taken.insert(key, go.len());
                let bytes = input_bytes(&b);
                go.push((b, job, bytes));
            }
            {
                let mut lru = self.lru.write().unwrap_or_else(|e| e.into_inner());
                for b in new.iter().filter(|b| b.dest_va != 0 && !b.is_tlas) {
                    lru.asked(b, frame);
                }
                self.evicted_len.store(lru.evicted.len(), Ordering::Relaxed);
            }
            for b in new {
                if b.dest_va == 0 || b.is_tlas {
                    continue;
                }
                let (job, bytes) = (self.job_of(&b), input_bytes(&b));
                let key = b.dest_va;
                if let Some(&at) = taken.get(&key) {
                    // Taken from the backlog just now: the newer request
                    // in its place.
                    go[at] = (b, job, bytes);
                    continue;
                }
                if waiting.contains(key) {
                    if b.postbuild.is_empty() {
                        waiting.push(key, b, job, bytes);
                        continue;
                    }
                    waiting.remove(key);
                    moved = true;
                }
                if !b.postbuild.is_empty() {
                    budget.force(job, bytes);
                    BUDGET[5].fetch_add(1, Ordering::Relaxed);
                    go.push((b, job, bytes));
                } else if budget.admit(job, bytes) {
                    go.push((b, job, bytes));
                } else {
                    let i = match job {
                        BlasJob::Build => 0,
                        BlasJob::Rehydrate => 1,
                        BlasJob::Refit => 2,
                    };
                    BUDGET[i].fetch_add(1, Ordering::Relaxed);
                    budget.deferred += 1;
                    moved |= waiting.push(key, b, job, bytes);
                }
            }
            let wait_now = waiting.len();
            self.waiting_len.store(wait_now, Ordering::Relaxed);
            BUDGET[8].fetch_max(wait_now as u64, Ordering::Relaxed);
            {
                let mut lru = self.lru.write().unwrap_or_else(|e| e.into_inner());
                if !lru.rebuilding.is_empty() {
                    for (b, ..) in &go {
                        if lru.rebuilding.remove(&b.dest_va) {
                            LRU[2].fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            }
            moved
        };
        if moved {
            // The remap table masks those waiting, names those built.
            self.as_map_version.fetch_add(1, Ordering::Release);
        }
        if go.is_empty() {
            return;
        }
        let bytes: Vec<u64> = go.iter().map(|g| g.2).collect();
        let parts = chunks(&bytes, CHUNK_BUILDS, CHUNK_BYTES);
        let count = parts.len();
        let mut go = go.into_iter();
        let mut cur_pso = SanitizePso::None;
        for (k, r) in parts.into_iter().enumerate() {
            let chunk: Vec<(OwnedBuild, BlasJob, u64)> = go.by_ref().take(r.len()).collect();
            BUDGET[4].fetch_add(1, Ordering::Relaxed);
            // A marker before each chunk (diagnostics, `VICTORY_D3D12_DRED=1`):
            // a device removal among the structure builds names it (#3706).
            #[cfg(feature = "diagnostics")]
            {
                let n = |j: BlasJob| chunk.iter().filter(|c| c.1 == j).count();
                let (builds, rehydrates, refits) = (n(BlasJob::Build), n(BlasJob::Rehydrate), n(BlasJob::Refit));
                let mb = chunk.iter().map(|c| c.2).sum::<u64>() as f64 / (1 << 20) as f64;
                let first = chunk.first().map_or(0, |c| c.0.dest_va);
                list.note_op(|| {
                    format!(
                        "hardware RT: BLAS chunk {} of {count}: {builds} builds, {rehydrates} rehydrates, {refits} \
                         refits, {mb:.1} MB inputs, first {first:#x}",
                        k + 1
                    )
                });
            }
            #[cfg(not(feature = "diagnostics"))]
            let _ = (k, count);
            let builds: Vec<OwnedBuild> = chunk.into_iter().map(|c| c.0).collect();
            self.execute_blas_batch(list, bound, &mut cur_pso, &builds);
        }
    }

    /// A copy (or compaction) from `src` to `dest`: a build of `src` that
    /// waits is given now, before it; one of `dest` is dropped (the copy
    /// replaces it).
    fn copy_waiting(&self, list: &HostList, bound: &mut bool, dest: u64, src: u64) {
        let (from, dropped) = {
            let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
            let from = q.waiting.remove(src);
            if let Some((_, job, bytes)) = &from {
                q.budget.force(*job, *bytes);
                BUDGET[5].fetch_add(1, Ordering::Relaxed);
            }
            let dropped = q.waiting.remove(dest).is_some();
            self.waiting_len.store(q.waiting.len(), Ordering::Relaxed);
            (from, dropped)
        };
        if from.is_some() || dropped {
            self.as_map_version.fetch_add(1, Ordering::Release);
        }
        if let Some((b, _, _)) = from {
            BUDGET[4].fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            list.note_op(|| format!("hardware RT: BLAS chunk for a copy: 1 waiting build {src:#x} (to {dest:#x})"));
            let mut cur_pso = SanitizePso::None;
            self.execute_blas_batch(list, bound, &mut cur_pso, std::slice::from_ref(&b));
        }
    }

    /// `bound`: set when it bound a pipeline of its own (the sanitising
    /// copies; the title's is set again before its next dispatch).
    fn execute_blas_batch(
        &self,
        list: &HostList,
        bound: &mut bool,
        cur_pso: &mut SanitizePso,
        builds: &[OwnedBuild],
    ) {
        let _span = crate::timeline::span("hwrt: BLAS batch");
        let Some(list4) = list.list4() else {
            return;
        };
        let started = std::time::Instant::now();
        let mut stage: Vec<u8> = Vec::new();
        let mut work = Work::default();
        let mut prepared: Vec<PreparedBlas<'_>> = Vec::with_capacity(builds.len().min(64));

        for b in builds {
            if b.dest_va == 0 || b.is_tlas {
                continue;
            }
            let want_compaction = b.postbuild.iter().any(|&(_, kind)| kind == 0);
            let mut flags = pc_build_flags(b.flags, want_compaction);
            let was_update_req = (flags.0 as u32
                & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0 as u32)
                != 0;
            // Clear PERFORM_UPDATE during geometry preparation; `flush_blas_batch`
            // re-enables it only when DXR 1.1 flag/topology parity is verified.
            flags.0 &= !D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0;
            let cache_static_ib = was_update_req
                || (flags.0 & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE.0)
                    != 0;

            let mut host_geoms: Vec<D3D12_RAYTRACING_GEOMETRY_DESC> =
                Vec::with_capacity(b.geometries.len());
            let mut topology: Vec<u64> = Vec::with_capacity(b.geometries.len());
            let mut patches: Vec<(usize, u8)> = Vec::new();

            // Every geometry of the title's keeps its place (`GeometryIndex`):
            // one that cannot be given is given inactive.
            for g in &b.geometries {
                let gi = host_geoms.len();
                match *g {
                    OwnedGeometry::Triangles { flags: gflags, index_buffer, .. } => {
                        match self.prepare_triangles(
                            list,
                            &list4,
                            bound,
                            cur_pso,
                            b,
                            g,
                            &mut stage,
                            &mut work,
                            cache_static_ib,
                        ) {
                            Some((desc, staged)) => {
                                for (bit, kind) in [(1u8, 1u8), (2, 2), (4, 3)] {
                                    if staged & bit != 0 {
                                        patches.push((gi, kind));
                                    }
                                }
                                // SAFETY: a `TRIANGLES` descriptor of ours.
                                let indexed = unsafe { desc.Anonymous.Triangles.IndexCount } != 0;
                                host_geoms.push(desc);
                                topology.push(if indexed { index_buffer } else { 0 });
                            }
                            None => {
                                host_geoms.push(self.inactive_geometry(true, gflags));
                                topology.push(0);
                            }
                        }
                    }
                    OwnedGeometry::Aabbs { flags: gflags, count, start_address, stride } => {
                        let desc = self
                            .prepare_aabbs(list, gflags, count, start_address, stride)
                            .unwrap_or_else(|| self.inactive_geometry(false, gflags));
                        host_geoms.push(desc);
                        topology.push(0);
                    }
                }
            }

            if !host_geoms.is_empty() {
                prepared.push(PreparedBlas {
                    dest_va: b.dest_va,
                    source_va: b.source_va,
                    was_update_req,
                    flags,
                    geoms: host_geoms,
                    topology,
                    patches,
                    postbuild: &b.postbuild,
                });
                // Cap per-chunk staging buffer at 16 MiB so large initial rehydrate
                // batches stay friendly to upload-chunk pooling.
                if stage.len() >= (16 << 20) {
                    self.flush_blas_batch(list, &list4, &mut stage, &mut prepared, &mut work);
                }
            }
        }
        self.flush_blas_batch(list, &list4, &mut stage, &mut prepared, &mut work);
        STATS[12].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
    }

    /// A procedural geometry as the build is given it, `None` if it cannot be.
    fn prepare_aabbs(
        &self,
        list: &HostList,
        gflags: u32,
        count: u64,
        start_address: u64,
        stride: u64,
    ) -> Option<D3D12_RAYTRACING_GEOMETRY_DESC> {
        if start_address == 0 || count == 0 || stride < 24 {
            return None;
        }
        let bytes = count.saturating_mul(stride);
        let sh = crate::shadow::find(start_address, bytes)?;
        sh.refresh(list, start_address, bytes);
        list.keep(&sh.buffer);
        let host_aabb = sh.gpu(start_address);
        if host_aabb == 0 || !host_aabb.is_multiple_of(8) {
            return None;
        }
        Some(D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS,
            Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(gflags as i32),
            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                AABBs: D3D12_RAYTRACING_GEOMETRY_AABBS_DESC {
                    AABBCount: count,
                    AABBs: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                        StartAddress: host_aabb,
                        StrideInBytes: stride,
                    },
                },
            },
        })
    }

    /// A triangle geometry as the build is given it, and which of its
    /// addresses are offsets into `stage` (bits: 1 vertices, 2 indices, 4
    /// transform); `None` if it cannot be given. Indices are in range of the
    /// vertex count given and positions sane whatever the title's buffers
    /// hold: decoded on the CPU with [`sane_triangle`] / [`sane_position`],
    /// else copied on the card (`clamp_ib`, `copy_vb`) at every build and
    /// refit.
    #[allow(clippy::too_many_arguments)]
    fn prepare_triangles(
        &self,
        list: &HostList,
        list4: &ID3D12GraphicsCommandList4,
        bound: &mut bool,
        cur_pso: &mut SanitizePso,
        b: &OwnedBuild,
        g: &OwnedGeometry,
        stage: &mut Vec<u8>,
        work: &mut Work,
        cache_static_ib: bool,
    ) -> Option<(D3D12_RAYTRACING_GEOMETRY_DESC, u8)> {
        let OwnedGeometry::Triangles {
            flags: gflags,
            transform3x4,
            index_format,
            vertex_format,
            index_count,
            vertex_count,
            index_buffer,
            vertex_buffer,
            vertex_stride,
        } = *g
        else {
            return None;
        };
        if vertex_buffer == 0 || vertex_count == 0 {
            return None;
        }
        let mut staged = 0u8;
        // Bit 15 of StrideInBytes is title's winding-flip flag
        // for meshlet index buffers (`LoadTriangles`: `s14 >> 15`).
        let flip_winding = (vertex_stride & 0x8000) != 0;
        let actual_stride = vertex_stride & 0x7FFF;

        // Where the vertices come from: decoded into `stage` (sane already),
        // or the title's buffer on the card.
        let mut vb_shadow: Option<Arc<crate::shadow::Shadow>> = None;
        let (mut vfmt, mut host_vb, mut vstride, vb_staged) = if vertex_format == TITLE_QUANT24_VFMT {
            let Some((vb_off, bias, scale, swizzle, first_pos)) =
                decode_title_quant24_vb(vertex_buffer, vertex_count, actual_stride, stage)
            else {
                static BAD_Q24: AtomicU64 = AtomicU64::new(0);
                if BAD_Q24.fetch_add(1, Ordering::Relaxed) < 16 {
                    tracing::warn!(
                        rehydrate = b.is_rehydrate,
                        dest = format_args!("{:#x}", b.dest_va),
                        vb = format_args!("{vertex_buffer:#x}"),
                        vertex_count,
                        actual_stride,
                        "hwrt: failed to decode the title's quant24 VB; geometry given inactive"
                    );
                }
                return None;
            };
            STATS[15].fetch_add(u64::from(vertex_count) * 12, Ordering::Relaxed);
            let qn = STATS[8].fetch_add(1, Ordering::Relaxed);
            if qn < 6 {
                tracing::debug!(
                    idx = qn,
                    rehydrate = b.is_rehydrate,
                    dest = format_args!("{:#x}", b.dest_va),
                    vcount = vertex_count,
                    swizzle,
                    bias = ?bias,
                    scale = ?scale,
                    v0 = ?first_pos,
                    "hwrt: decoded the title's quant24 3D vertex buffer"
                );
            }
            staged |= 1;
            (DXGI_FORMAT_R32G32B32_FLOAT, vb_off, 12u64, true)
        } else {
            let vfmt = pc_vertex_format(vertex_format);
            let Some(valign) = dxr_vertex_align(vfmt) else {
                static BAD_FMT: AtomicU64 = AtomicU64::new(0);
                if BAD_FMT.fetch_add(1, Ordering::Relaxed) < 16 {
                    tracing::warn!(
                        console_fmt = vertex_format,
                        pc_fmt = vfmt.0,
                        rehydrate = b.is_rehydrate,
                        "hwrt: unsupported BLAS vertex format; geometry given inactive"
                    );
                }
                return None;
            };
            let fmt_sz = format_bytes(vfmt);
            let vstride = if actual_stride != 0 { actual_stride } else { fmt_sz };
            let vbytes = u64::from(vertex_count.saturating_sub(1))
                .saturating_mul(vstride)
                .saturating_add(fmt_sz.max(vstride))
                .max(16);
            let sh = crate::shadow::find(vertex_buffer, vbytes)?;
            sh.refresh(list, vertex_buffer, vbytes);
            list.keep(&sh.buffer);
            let host_vb = sh.gpu(vertex_buffer);
            if host_vb == 0 || !host_vb.is_multiple_of(valign) || !vstride.is_multiple_of(valign) {
                return None;
            }
            vb_shadow = Some(sh);
            (vfmt, host_vb, vstride, false)
        };

        let (host_ib, icount, ifmt_eff, vcount_eff) = if index_format == TITLE_MESHLET_IFMT {
            if index_buffer == 0 || index_count < 3 {
                return None;
            }
            // Decoded on the CPU: triangles out of range are `0,0,0`
            // ([`sane_triangle`]). Only cache decoded meshlet IBs in a dedicated
            // `UPLOAD` buffer for refittable dynamic/skinned BLASes
            // (`cache_static_ib`); one-shot static world builds and rehydrates
            // pack directly into the shared batch `stage` upload buffer with
            // zero per-geometry `CreateCommittedResource` calls.
            let decoded = if cache_static_ib {
                self.cached_meshlet_ib(list, index_buffer, index_count, vertex_count, flip_winding)
            } else {
                decode_title_meshlet_ib(index_buffer, index_count, vertex_count, flip_winding, stage).map(
                    |(off, n)| {
                        STATS[9].fetch_add(1, Ordering::Relaxed);
                        STATS[15].fetch_add(u64::from(n) * 2, Ordering::Relaxed);
                        staged |= 2;
                        (off, n)
                    },
                )
            };
            let Some((ib, decoded_icount)) = decoded else {
                static BAD_MIB: AtomicU64 = AtomicU64::new(0);
                if BAD_MIB.fetch_add(1, Ordering::Relaxed) < 16 {
                    tracing::warn!(
                        rehydrate = b.is_rehydrate,
                        dest = format_args!("{:#x}", b.dest_va),
                        ib = format_args!("{index_buffer:#x}"),
                        index_count,
                        vertex_count,
                        "hwrt: failed to decode title meshlet IB; geometry given inactive"
                    );
                }
                return None;
            };
            (ib, decoded_icount, DXGI_FORMAT_R16_UINT, vertex_count)
        } else {
            let ifmt = pc_index_format(index_format);
            if index_count > 0 || (index_buffer != 0 && ifmt != DXGI_FORMAT_UNKNOWN) {
                if index_buffer == 0
                    || index_count < 3
                    || !matches!(ifmt, DXGI_FORMAT_R16_UINT | DXGI_FORMAT_R32_UINT)
                {
                    return None;
                }
                let icount = (index_count / 3) * 3;
                let tris = icount / 3;
                if tris > SANITIZE_MOST {
                    return None;
                }
                let isize = if ifmt == DXGI_FORMAT_R16_UINT { 2u64 } else { 4u64 };
                let ibytes = u64::from(icount).saturating_mul(isize).max(4);
                let ib_key = (index_buffer, icount, ifmt.0);
                let cached_max = self
                    .validated_ibs
                    .read()
                    .unwrap_or_else(|e| e.into_inner())
                    .get(&ib_key)
                    .copied();

                // Resolve effective vertex count (`eff_vc`) using `vb_shadow` when
                // `cached_max` is already known so static-IB cache hits skip `shadow::find`
                // on `index_buffer`, `tris * 12` lease allocation, and `clamp_ib_pso`.
                let resolve_eff_vc = |max_opt: Option<u32>| -> u32 {
                    let Some(max_idx) = max_opt.filter(|&m| m >= vertex_count) else {
                        return vertex_count;
                    };
                    let exp_vc = max_idx.saturating_add(1);
                    let exp_bytes = u64::from(max_idx)
                        .saturating_mul(vstride)
                        .saturating_add(format_bytes(vfmt).max(vstride));
                    if !vb_staged {
                        if let Some(sh_vb) = &vb_shadow
                            && sh_vb.left(vertex_buffer) >= exp_bytes
                        {
                            sh_vb.refresh(list, vertex_buffer, exp_bytes);
                            return exp_vc;
                        }
                        if let Some(sh_exp) = crate::shadow::find(vertex_buffer, exp_bytes)
                            && sh_exp.gpu(vertex_buffer) == host_vb
                        {
                            sh_exp.refresh(list, vertex_buffer, exp_bytes);
                            list.keep(&sh_exp.buffer);
                            return exp_vc;
                        }
                    }
                    SANITY[3].fetch_add(1, Ordering::Relaxed);
                    static OOB_IB: AtomicU64 = AtomicU64::new(0);
                    if OOB_IB.fetch_add(1, Ordering::Relaxed) < 16 {
                        tracing::warn!(
                            rehydrate = b.is_rehydrate,
                            dest = format_args!("{:#x}", b.dest_va),
                            console_ifmt = index_format,
                            vertex_count,
                            icount,
                            max_idx,
                            "hwrt: BLAS index past the vertex count; those triangles degenerate"
                        );
                    }
                    vertex_count
                };

                // Fast path: static-IB cache hit (`ready` past its initial fence and `!sh.written()`).
                let fast_hit = if cache_static_ib && cached_max.is_some() {
                    let eff_vc = resolve_eff_vc(cached_max);
                    let ckey = (index_buffer, icount, ifmt.0, eff_vc);
                    if let Some(&dst) = work.batch_ibs.get(&ckey) {
                        Some((dst, icount, DXGI_FORMAT_R32_UINT, eff_vc))
                    } else {
                        let (hit, stale) = {
                            let cache = self.clamped_ibs.read().unwrap_or_else(|e| e.into_inner());
                            match cache.map.get(&ckey) {
                                Some(entry) => match entry.shadow.upgrade() {
                                    Some(sh)
                                        if !sh.written()
                                            && !crate::shadow::taken_over(&sh.buffer) =>
                                    {
                                        if entry.ready.load(Ordering::Acquire) {
                                            entry
                                                .last_frame
                                                .store(crate::frame::current(), Ordering::Relaxed);
                                            list.keep(&entry.buffer.0);
                                            (Some((entry.gpu_va, icount, DXGI_FORMAT_R32_UINT, eff_vc)), None)
                                        } else {
                                            (None, None)
                                        }
                                    }
                                    _ => (None, Some(entry.clone())),
                                },
                                None => (None, None),
                            }
                        };
                        if let Some(stale_entry) = stale {
                            let evicted = self
                                .clamped_ibs
                                .write()
                                .unwrap_or_else(|e| e.into_inner())
                                .remove_if_same(&ckey, &stale_entry);
                            drop(evicted);
                        }
                        hit
                    }
                } else {
                    None
                };

                if let Some(hit) = fast_hit {
                    hit
                } else {
                    let sh = crate::shadow::find(index_buffer, ibytes)?;
                    sh.refresh(list, index_buffer, ibytes);
                    list.keep(&sh.buffer);
                    let host_ib = sh.gpu(index_buffer);
                    if host_ib == 0 || !host_ib.is_multiple_of(isize) {
                        return None;
                    }
                    let sh_written = sh.written();
                    let scanned_max = if !sh_written && let Some(m) = cached_max {
                        Some(m)
                    } else if title_readable(index_buffer, ibytes) {
                        let m: u32 = if ifmt == DXGI_FORMAT_R16_UINT {
                            // SAFETY: `title_readable` verified `ibytes`.
                            unsafe { std::slice::from_raw_parts(index_buffer as *const u16, icount as usize) }
                                .iter()
                                .copied()
                                .max()
                                .map_or(0, u32::from)
                        } else {
                            // SAFETY: `title_readable` verified `ibytes`.
                            unsafe { std::slice::from_raw_parts(index_buffer as *const u32, icount as usize) }
                                .iter()
                                .copied()
                                .max()
                                .unwrap_or(0)
                        };
                        if !sh_written {
                            let mut vibs = self.validated_ibs.write().unwrap_or_else(|e| e.into_inner());
                            if vibs.len() >= 65_536 {
                                vibs.clear();
                            }
                            vibs.insert(ib_key, m);
                        }
                        Some(m)
                    } else {
                        None
                    };
                    let eff_vc = resolve_eff_vc(scanned_max);
                    let ckey = (index_buffer, icount, ifmt.0, eff_vc);
                    if !sh_written && let Some(&dst) = work.batch_ibs.get(&ckey) {
                        (dst, icount, DXGI_FORMAT_R32_UINT, eff_vc)
                    } else {
                        let need_bytes = u64::from(tris) * 12;
                        let has_live_entry = cache_static_ib && {
                            let cache = self.clamped_ibs.read().unwrap_or_else(|e| e.into_inner());
                            cache.map.get(&ckey).is_some_and(|e| {
                                e.shadow.upgrade().is_some_and(|s| {
                                    Arc::ptr_eq(&s, &sh)
                                        && !s.written()
                                        && !crate::shadow::taken_over(&s.buffer)
                                })
                            })
                        };
                        let can_populate_cache = cache_static_ib
                            && !sh_written
                            && !crate::shadow::taken_over(&sh.buffer)
                            && need_bytes <= (CLAMPED_IB_BUDGET / 4)
                            && !has_live_entry;

                        let dst_opt = if can_populate_cache
                            && let Ok(buf) = create_default_buffer(
                                &self.device,
                                need_bytes,
                                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                            )
                        {
                            // SAFETY: live resource.
                            let dst_va = unsafe { buf.GetGPUVirtualAddress() };
                            let alloc_bytes = need_bytes.max(256).next_multiple_of(256);
                            let entry = Arc::new(ClampedIb {
                                buffer: ClampedIbBuf(buf.clone()),
                                gpu_va: dst_va,
                                bytes: alloc_bytes,
                                shadow: Arc::downgrade(&sh),
                                ready: AtomicBool::new(false),
                                last_frame: AtomicU64::new(crate::frame::current()),
                            });
                            list.keep(&buf);
                            list.hold(Box::new(ClampedIbReady(entry.clone())));
                            work.newly_cached.push(buf);
                            work.batch_ibs.insert(ckey, dst_va);
                            let trimmed = self
                                .clamped_ibs
                                .write()
                                .unwrap_or_else(|e| e.into_inner())
                                .insert(ckey, entry, CLAMPED_IB_BUDGET, CLAMPED_IB_MAX_ENTRIES);
                            drop(trimmed);
                            Some(dst_va)
                        } else {
                            let d = self.work(list, work, need_bytes);
                            if !sh_written && let Some(va) = d {
                                work.batch_ibs.insert(ckey, va);
                            }
                            d
                        };

                        let dst = dst_opt?;
                        #[cfg(feature = "diagnostics")]
                        list.note_op(|| format!("hardware RT: index clamp, {tris} triangles, {eff_vc} vertices"));
                        self.sanitize(
                            list4,
                            cur_pso,
                            SanitizePso::ClampIb,
                            &self.clamp_ib_pso,
                            host_ib,
                            dst,
                            tris,
                            eff_vc,
                            u32::from(isize == 4),
                        );
                        *bound = true;
                        SANITY[0].fetch_add(1, Ordering::Relaxed);
                        (dst, icount, DXGI_FORMAT_R32_UINT, eff_vc)
                    }
                }
            } else {
                let vc = (vertex_count / 3) * 3;
                if vc < 3 {
                    return None;
                }
                (0, 0, DXGI_FORMAT_UNKNOWN, vc)
            }
        };

        // Float positions from the title's buffer: copied on the card with
        // those not finite or farther than 1e10 made NaN (an inactive
        // triangle). Packed formats cannot hold such values.
        if !vb_staged && matches!(vfmt, DXGI_FORMAT_R32G32B32_FLOAT | DXGI_FORMAT_R32G32_FLOAT) {
            if vcount_eff > SANITIZE_MOST {
                return None;
            }
            let dst = self.work(list, work, u64::from(vcount_eff) * 12)?;
            let components = if vfmt == DXGI_FORMAT_R32G32B32_FLOAT { 3 } else { 2 };
            #[cfg(feature = "diagnostics")]
            list.note_op(|| format!("hardware RT: vertex copy, {vcount_eff} vertices"));
            self.sanitize(
                list4,
                cur_pso,
                SanitizePso::CopyVb,
                &self.copy_vb_pso,
                host_vb,
                dst,
                vcount_eff,
                vstride as u32,
                components,
            );
            *bound = true;
            SANITY[1].fetch_add(1, Ordering::Relaxed);
            (vfmt, host_vb, vstride) = (DXGI_FORMAT_R32G32B32_FLOAT, dst, 12);
        }

        let host_tx = if transform3x4 != 0 {
            if let Some(sh) = crate::shadow::find(transform3x4, 48) {
                sh.refresh(list, transform3x4, 48);
                list.keep(&sh.buffer);
                let tx = sh.gpu(transform3x4);
                if tx.is_multiple_of(16) {
                    tx
                } else if title_readable(transform3x4, 48) {
                    let tx_off = align_stage(stage);
                    // SAFETY: `title_readable(transform3x4, 48)` verified.
                    let slice = unsafe { std::slice::from_raw_parts(transform3x4 as *const u8, 48) };
                    stage.extend_from_slice(slice);
                    staged |= 4;
                    tx_off
                } else {
                    0
                }
            } else {
                0
            }
        } else {
            0
        };

        Some((
            D3D12_RAYTRACING_GEOMETRY_DESC {
                Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(gflags as i32),
                Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                    Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                        Transform3x4: host_tx,
                        IndexFormat: ifmt_eff,
                        VertexFormat: vfmt,
                        IndexCount: icount,
                        VertexCount: vcount_eff,
                        IndexBuffer: host_ib,
                        VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                            StartAddress: host_vb,
                            StrideInBytes: vstride,
                        },
                    },
                },
            },
            staged,
        ))
    }

    /// `bound`: set when it bound a pipeline of its own (the title's are set
    /// again before its next dispatch, `crate::list::external`).
    fn execute_build(&self, list: &HostList, bound: &mut bool, b: &OwnedBuild) {
        if !b.is_tlas {
            let mut cur_pso = SanitizePso::None;
            self.execute_blas_batch(list, bound, &mut cur_pso, std::slice::from_ref(b));
            return;
        }
        let _span = crate::timeline::span("hwrt: TLAS build");
        let Some(list4) = list.list4() else {
            return;
        };
        if b.dest_va == 0 {
            return;
        }
        let started = std::time::Instant::now();
        let want_compaction = b.postbuild.iter().any(|&(_, kind)| kind == 0);
        let mut flags = pc_build_flags(b.flags, want_compaction);
        let uav_barrier = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            ..Default::default()
        };
        {
            // --- TLAS BUILD ---
            // Always perform full TLAS rebuild (fast on RT cores, avoids stale
            // instance-count / source-mismatch hazards).
            flags.0 &= !D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0;
            let allow_update =
                (flags.0 & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE.0) != 0;

            let n = b.num_descs;
            let mut host_inst_va = 0u64;
            let mut dst_inst_used: Option<ID3D12Resource> = None;
            if n > 0 && b.instance_descs_va != 0 {
                let ibytes = u64::from(n) * 64;
                let Some(src_shadow) = crate::shadow::find(b.instance_descs_va, ibytes) else {
                    tracing::warn!(
                        va = format_args!("{:#x}", b.instance_descs_va),
                        n,
                        "hwrt: TLAS InstanceDescs shadow not found"
                    );
                    return;
                };
                src_shadow.refresh(list, b.instance_descs_va, ibytes);
                list.keep(&src_shadow.buffer);
                let src_gpu = src_shadow.gpu(b.instance_descs_va);
                let src_bias = (src_gpu & 15) as u32;
                let src_aligned = src_gpu & !15;

                // Instances of this build's own: another list's remap, or
                // another execution of this one in flight, never writes them.
                let Some((dst_inst_buf, _)) = self.lease(list, ibytes) else {
                    return;
                };
                // Snapshot-at-submit hash table of all currently live BLAS mappings.
                // Reused across consecutive TLAS builds on the same command list when
                // `as_map_version` has not changed; atomic counts avoid locking 3 maps.
                let approx_blas = self.waiting_len.load(Ordering::Relaxed)
                    + self.evicted_len.load(Ordering::Relaxed)
                    + self.as_map_len.load(Ordering::Relaxed);
                let min_cap = ((approx_blas + 1024) * 2).next_power_of_two().max(4096) as u32;
                let tlas_va = b.dest_va;
                let given: GivenTable = Arc::new(Mutex::new(None));
                let Some((table_buf, table_gpu_va, cap)) =
                    self.acquire_blas_table(list, min_cap, tlas_va, given.clone())
                else {
                    return;
                };
                // The marks of the BLASes its instances name (#3706): a
                // word per slot, copied back, read when the list is reset.
                let Some((used_buf, used_va)) = self.lease(list, u64::from(cap) * 4) else {
                    return;
                };
                let Some((readback, rb_bucket)) = self.readback(u64::from(cap) * 4) else {
                    return;
                };
                list.keep(&table_buf);
                let stamp = self.lru.write().unwrap_or_else(|e| e.into_inner()).submit(crate::frame::current());
                list.keep(&readback);
                list.hold(Box::new(Feedback { stamp, cap, readback: Some(readback.clone()), bucket: rb_bucket, table: given }));

                let stats_buf = {
                    let pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
                    list.keep(&pool.stats);
                    pool.stats.clone()
                };

                // Run GPU instance-VA remapping compute shader right before TLAS build.
                let params: [u32; 4] = [n, cap - 1, src_bias, stamp];
                #[cfg(feature = "diagnostics")]
                list.note_op(|| format!("hardware RT: instance remap, {n} instances (table {cap})"));
                let inst_to_read = D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                            pResource: unsafe { std::mem::transmute_copy(&dst_inst_buf) },
                            Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                            StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                            StateAfter: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                        }),
                    },
                };
                // SAFETY: open list, live buffers kept on list, the title's binding is set again after it (`bound`).
                unsafe {
                    list4.ResourceBarrier(std::slice::from_ref(&uav_barrier));
                    list4.SetComputeRootSignature(&self.remap_root);
                    list4.SetPipelineState(&self.remap_pso);
                    list4.SetComputeRoot32BitConstants(0, 4, params.as_ptr().cast(), 0);
                    list4.SetComputeRootShaderResourceView(1, src_aligned);
                    list4.SetComputeRootShaderResourceView(2, table_gpu_va);
                    list4.SetComputeRootUnorderedAccessView(3, dst_inst_buf.GetGPUVirtualAddress());
                    list4.SetComputeRootUnorderedAccessView(4, stats_buf.GetGPUVirtualAddress());
                    list4.SetComputeRootUnorderedAccessView(5, used_va);
                    list4.Dispatch(n.div_ceil(64), 1, 1);
                    list4.ResourceBarrier(&[
                        inst_to_read,
                        crate::host::transition(
                            &used_buf,
                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                            D3D12_RESOURCE_STATE_COPY_SOURCE,
                        ),
                    ]);
                    list4.CopyBufferRegion(&readback, 0, &used_buf, 0, u64::from(cap) * 4);
                    list4.ResourceBarrier(&[crate::host::transition(
                        &used_buf,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    )]);
                    host_inst_va = dst_inst_buf.GetGPUVirtualAddress();
                }
                *bound = true;
                dst_inst_used = Some(dst_inst_buf);
            }

            let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
                Flags: flags,
                NumDescs: if host_inst_va != 0 { n } else { 0 },
                DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                    InstanceDescs: host_inst_va,
                },
            };
            let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
            // SAFETY: valid inputs and out pointer.
            unsafe { self.device5.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info) };
            let Some((_, scratch_va)) = self.lease(list, info.ScratchDataSizeInBytes) else {
                return;
            };
            let Some(dest_as) = self.alloc_or_reuse_as(
                b.dest_va,
                AsKind::Tlas,
                info.ResultDataMaxSizeInBytes,
                allow_update,
                flags.0,
                0,
                Vec::new(),
                inputs.NumDescs,
                false,
            ) else {
                return;
            };
            list.keep(&dest_as.buffer);

            let hwrt_meter =
                crate::cardmeter::begin(&list.list, crate::cardmeter::MeterKey::LayerHwrt);
            // SAFETY: open list, live resources kept on list.
            unsafe {
                list4.BuildRaytracingAccelerationStructure(
                    &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                        DestAccelerationStructureData: dest_as.gpu_va,
                        Inputs: inputs,
                        SourceAccelerationStructureData: 0,
                        ScratchAccelerationStructureData: scratch_va,
                    },
                    None,
                );
                if let Some(ref dst_inst_buf) = dst_inst_used {
                    let inst_to_uav = D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            Transition: std::mem::ManuallyDrop::new(
                                D3D12_RESOURCE_TRANSITION_BARRIER {
                                    pResource: std::mem::transmute_copy(dst_inst_buf),
                                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                    StateBefore: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                    StateAfter: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                },
                            ),
                        },
                    };
                    list4.ResourceBarrier(&[uav_barrier, inst_to_uav]);
                } else {
                    list4.ResourceBarrier(&[uav_barrier]);
                }
            }
            crate::cardmeter::end(&list.list, hwrt_meter);
            self.emit_postbuild(list, &list4, dest_as.gpu_va, info.ResultDataMaxSizeInBytes, &b.postbuild);
            self.tlas_version.fetch_add(1, Ordering::Release);
            STATS[13].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
            let tlas_n = STATS[2].fetch_add(1, Ordering::Relaxed) + 1;
            // The card's counts are copied back at every TLAS build (32
            // bytes): the 5 s line reads its instances masked for a BLAS
            // not built yet (`report_line`).
            {
                let (remap_matched, remap_missed, first_missed_blas) = {
                    let pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some((ref rb, ptr)) = pool.stats_rb {
                        // Zero-stall read of the previously completed snapshot,
                        // then queue a fresh GPU copy of `pool.stats` for the next log.
                        // SAFETY: persistently mapped 256-byte readback buffer.
                        let words = unsafe { std::slice::from_raw_parts(ptr, 4) };
                        let matched = words[0];
                        let missed = words[1];
                        let miss_va = u64::from(words[2]) | (u64::from(words[3]) << 32);
                        list.keep(&pool.stats);
                        list.keep(rb);
                        let to_src = D3D12_RESOURCE_BARRIER {
                            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                                Transition: std::mem::ManuallyDrop::new(
                                    D3D12_RESOURCE_TRANSITION_BARRIER {
                                        pResource: unsafe { std::mem::transmute_copy(&pool.stats) },
                                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                        StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                        StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                                    },
                                ),
                            },
                        };
                        let to_uav = D3D12_RESOURCE_BARRIER {
                            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                                Transition: std::mem::ManuallyDrop::new(
                                    D3D12_RESOURCE_TRANSITION_BARRIER {
                                        pResource: unsafe { std::mem::transmute_copy(&pool.stats) },
                                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                        StateBefore: D3D12_RESOURCE_STATE_COPY_SOURCE,
                                        StateAfter: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                    },
                                ),
                            },
                        };
                        // SAFETY: open list, buffers kept on list.
                        unsafe {
                            list4.ResourceBarrier(&[to_src]);
                            list4.CopyBufferRegion(rb, 0, &pool.stats, 0, 32);
                            list4.ResourceBarrier(&[to_uav]);
                        }
                        (matched, missed, miss_va)
                    } else {
                        (0, 0, 0)
                    }
                };
                if !(tlas_n <= 5 || tlas_n.is_multiple_of(600)) {
                    return;
                }
                let live = self.as_map_len.load(Ordering::Relaxed);
                tracing::info!(
                    tlas_builds = tlas_n,
                    blas_builds = STATS[0].load(Ordering::Relaxed),
                    blas_refits = STATS[1].load(Ordering::Relaxed),
                    blas_update_fb = STATS[10].load(Ordering::Relaxed),
                    blas_waves = STATS[11].load(Ordering::Relaxed),
                    blas_prep_ms = STATS[12].load(Ordering::Relaxed) / 1000,
                    tlas_prep_ms = STATS[13].load(Ordering::Relaxed) / 1000,
                    rehydrates = STATS[3].load(Ordering::Relaxed),
                    copies = STATS[4].load(Ordering::Relaxed),
                    evictions = STATS[5].load(Ordering::Relaxed),
                    tlas_hits = STATS[6].load(Ordering::Relaxed),
                    tlas_misses = STATS[7].load(Ordering::Relaxed),
                    q24_vbs = STATS[8].load(Ordering::Relaxed),
                    meshlet_ibs = STATS[9].load(Ordering::Relaxed),
                    remap_matched,
                    remap_missed,
                    first_missed_blas = format_args!("{first_missed_blas:#x}"),
                    live_as = live,
                    instances = inputs.NumDescs,
                    dest_va = format_args!("{:#x}", b.dest_va),
                    "hwrt: built native DXR TLAS"
                );
            }
        }
    }

    fn emit_postbuild(
        &self,
        list: &HostList,
        list4: &ID3D12GraphicsCommandList4,
        as_gpu_va: u64,
        told: u64,
        descs: &[(u64, u32)],
    ) {
        if descs.is_empty() {
            return;
        }
        let pb_buf = {
            let pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
            list.keep(&pool.postbuild);
            pool.postbuild.clone()
        };
        for &(dest_va, info_type) in descs {
            if dest_va == 0 {
                continue;
            }
            let (pc_type, bytes) = match postbuild_answer(info_type, told) {
                PostbuildAnswer::Skip => continue,
                PostbuildAnswer::Size(size) => {
                    let Some(sh) = crate::shadow::find(dest_va, 8) else {
                        continue;
                    };
                    sh.refresh(list, dest_va, 8);
                    sh.gpu_writes_back(list, dest_va, 8);
                    list.keep(&sh.buffer);
                    // SAFETY: live buffer.
                    let at = unsafe { sh.buffer.GetGPUVirtualAddress() } + sh.offset(dest_va);
                    let words = [(0u64, size as u32), (4, (size >> 32) as u32)].map(|(k, v)| {
                        D3D12_WRITEBUFFERIMMEDIATE_PARAMETER { Dest: at + k, Value: v }
                    });
                    // SAFETY: open list; the shadow buffer is written by
                    // copies here as below (common state, promoted).
                    unsafe { list4.WriteBufferImmediate(2, words.as_ptr(), None) };
                    #[cfg(feature = "diagnostics")]
                    crate::dxr::note_answer("hardware", if info_type == 0 { "compacted" } else { "current" }, None, [size, 0, 0]);
                    continue;
                }
                PostbuildAnswer::Host(t, bytes) => (t, bytes),
            };
            let Some(sh) = crate::shadow::find(dest_va, bytes) else {
                continue;
            };
            sh.refresh(list, dest_va, bytes);
            sh.gpu_writes_back(list, dest_va, bytes);
            list.keep(&sh.buffer);
            let pb_desc = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC {
                // SAFETY: live resource.
                DestBuffer: unsafe { pb_buf.GetGPUVirtualAddress() },
                InfoType: pc_type,
            };
            let to_src = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: unsafe { std::mem::transmute_copy(&pb_buf) },
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                    }),
                },
            };
            let to_uav = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: unsafe { std::mem::transmute_copy(&pb_buf) },
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: D3D12_RESOURCE_STATE_COPY_SOURCE,
                        StateAfter: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    }),
                },
            };
            // SAFETY: open list, live buffers kept on list.
            unsafe {
                list4.EmitRaytracingAccelerationStructurePostbuildInfo(&pb_desc, &[as_gpu_va]);
                list4.ResourceBarrier(&[to_src]);
                list4.CopyBufferRegion(&sh.buffer, sh.offset(dest_va), &pb_buf, 0, bytes);
                list4.ResourceBarrier(&[to_uav]);
            }
        }
    }

    fn execute_copy(&self, dest: u64, src: u64, _mode: u32) {
        if dest == 0 || src == 0 || dest == src {
            return;
        }
        let mut copied = false;
        let mut is_blas = false;
        {
            let mut map = self.as_map.write().unwrap_or_else(|e| e.into_inner());
            if let Some(existing) = map.get(&src).cloned() {
                copied = true;
                is_blas = existing.kind == AsKind::Blas;
                // Zero-overhead Arc copy; `alloc_or_reuse_as` checks `Arc::strong_count`
                // so a future build/update at `src` allocates a fresh buffer without
                // mutating `dest`!
                map.insert(dest, existing);
                self.as_map_len.store(map.len(), Ordering::Relaxed);
                STATS[4].fetch_add(1, Ordering::Relaxed);
            }
        }
        if is_blas {
            self.as_map_version.fetch_add(1, Ordering::Release);
            let mut lru = self.lru.write().unwrap_or_else(|e| e.into_inner());
            lru.copied(dest, src, crate::frame::current());
            self.evicted_len.store(lru.evicted.len(), Ordering::Relaxed);
        } else if copied {
            self.tlas_version.fetch_add(1, Ordering::Release);
        }
    }
}

fn manager() -> Option<&'static HwRtManager> {
    static MGR: OnceLock<Option<HwRtManager>> = OnceLock::new();
    MGR.get_or_init(|| {
        let host = host()?;
        if !supported(&host.device) {
            tracing::warn!(
                tier = raytracing_tier(&host.device).0,
                "VICTORY_HW_RT=1 requested, but host GPU lacks DXR 1.1"
            );
            return None;
        }
        HwRtManager::new(&host.device)
            .inspect_err(|e| tracing::warn!(error = %e, "hwrt: failed to initialize DXR 1.1 manager"))
            .ok()
    })
    .as_ref()
}

// ---------------------------------------------------------------------------
// Public API for `victory-hle` (`XboxBvhBuilder.dll`) and `victory-gpu`
// ---------------------------------------------------------------------------

/// `XboxBvhBuilder::GetRaytracingAccelerationStructurePrebuildInfo`.
pub fn prebuild_info(
    inputs: *const XboxBuildInputs,
    _stream_desc: *const u8,
    out: *mut XboxPrebuildInfo,
) {
    if out.is_null() {
        return;
    }
    // SAFETY: checked non-null out pointer.
    let out = unsafe { &mut *out };
    *out = XboxPrebuildInfo {
        result_data_max_size: 256,
        scratch_data_size: 256,
        update_scratch_data_size: 256,
    };
    if inputs.is_null() {
        return;
    }
    let Some(mgr) = manager() else { return };
    // SAFETY: checked non-null inputs.
    let inp = unsafe { inputs.read_unaligned() };
    let mut host_geoms = Vec::new();
    let host_inputs = if inp.kind == 0 {
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: pc_build_flags(inp.flags, false),
            NumDescs: inp.num_descs,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                InstanceDescs: 0,
            },
        }
    } else {
        // SAFETY: title passed valid geometry descriptors for `num_descs`.
        let geoms = unsafe { read_geometries(&inp) };
        host_geoms.reserve(geoms.len());
        for g in geoms {
            match g {
                OwnedGeometry::Triangles {
                    flags,
                    transform3x4,
                    index_format,
                    vertex_format,
                    index_count,
                    vertex_count,
                    vertex_stride,
                    ..
                } => {
                    let vfmt = pc_vertex_format(vertex_format);
                    if dxr_vertex_align(vfmt).is_none() || vertex_count == 0 {
                        continue;
                    }
                    let ifmt_raw = pc_index_format(index_format);
                    let (ifmt, icount) = if index_count > 0 {
                        if !matches!(ifmt_raw, DXGI_FORMAT_R16_UINT | DXGI_FORMAT_R32_UINT) {
                            continue;
                        }
                        (ifmt_raw, (index_count / 3) * 3)
                    } else {
                        (DXGI_FORMAT_UNKNOWN, 0)
                    };
                    host_geoms.push(D3D12_RAYTRACING_GEOMETRY_DESC {
                        Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                        Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(flags as i32),
                        Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                            Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                                // Only non-zero vs zero matters for prebuild sizing.
                                Transform3x4: if transform3x4 != 0 { 16 } else { 0 },
                                IndexFormat: ifmt,
                                VertexFormat: vfmt,
                                IndexCount: icount,
                                VertexCount: vertex_count,
                                IndexBuffer: 0,
                                VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                                    StartAddress: 0,
                                    StrideInBytes: if vertex_format == TITLE_QUANT24_VFMT {
                                        12
                                    } else {
                                        (vertex_stride & 0x7FFF).max(format_bytes(vfmt))
                                    },
                                },
                            },
                        },
                    });
                }
                OwnedGeometry::Aabbs {
                    flags,
                    count,
                    stride,
                    ..
                } => {
                    if count == 0 || stride < 24 {
                        continue;
                    }
                    host_geoms.push(D3D12_RAYTRACING_GEOMETRY_DESC {
                        Type: D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS,
                        Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(flags as i32),
                        Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                            AABBs: D3D12_RAYTRACING_GEOMETRY_AABBS_DESC {
                                AABBCount: count,
                                AABBs: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                                    StartAddress: 0,
                                    StrideInBytes: stride,
                                },
                            },
                        },
                    });
                }
            }
        }
        if host_geoms.is_empty() {
            return;
        }
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
            Flags: pc_build_flags(inp.flags, false),
            NumDescs: host_geoms.len() as u32,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                pGeometryDescs: host_geoms.as_ptr(),
            },
        }
    };
    let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
    // SAFETY: valid inputs and out pointer.
    unsafe { mgr.device5.GetRaytracingAccelerationStructurePrebuildInfo(&host_inputs, &mut info) };
    // Return aligned sizes; keep title scratch tiny since host manages its own VRAM scratch.
    out.result_data_max_size = told_size(info.ResultDataMaxSizeInBytes);
    out.scratch_data_size = 256;
    out.update_scratch_data_size = 256;
    #[cfg(feature = "diagnostics")]
    crate::dxr::note_answer(
        "hardware",
        "prebuild",
        crate::dxr::shape_key(inputs as u64),
        [out.result_data_max_size, out.scratch_data_size, out.update_scratch_data_size],
    );
}

/// The size the title is told a structure takes: the host's, at least
/// 256 bytes and a multiple of 256 (the structures' address alignment), so
/// what the title places after it stays aligned.
fn told_size(host: u64) -> u64 {
    host.max(256).next_multiple_of(256)
}

/// How a postbuild-info request of the title is answered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PostbuildAnswer {
    /// Written as a constant (`WriteBufferImmediate`, two dwords): a size.
    Size(u64),
    /// Emitted by the host and copied: this type, this many bytes.
    Host(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_TYPE, u64),
    Skip,
}

/// The compacted and current sizes are the size told at prebuild
/// ([`told_size`]), as the title's own builder path answers them
/// (`VICTORY_BVH_SIZE_ANSWER`, on by default): the title copies the
/// structure into memory of that size and places what follows after it.
/// The host's own numbers are another card's layout, with no promise of
/// being a multiple of 256, and nothing of the title's structure memory is
/// read on this path (the host holds the structures), so only the
/// placement they cause matters (#3706: misaligned views on NVIDIA).
fn postbuild_answer(info_type: u32, told: u64) -> PostbuildAnswer {
    match info_type {
        0 | 3 => PostbuildAnswer::Size(told_size(told)),
        2 => PostbuildAnswer::Host(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_SERIALIZATION, 16),
        _ => PostbuildAnswer::Skip,
    }
}

/// `XboxBvhBuilder::BuildRaytracingAccelerationStructureBatched2X`.
pub fn build_batched2(list: This, num_descs: u32, descs: *const XboxBatchedBuildDesc2) {
    if list.is_null() || descs.is_null() || num_descs == 0 {
        return;
    }
    let mut builds = Vec::with_capacity(num_descs as usize);
    for i in 0..num_descs as usize {
        // SAFETY: title passed `num_descs` descriptors.
        let d = unsafe { descs.add(i).read_unaligned() };
        let is_tlas = d.desc.inputs.kind == 0;
        // SAFETY: valid geometry array when BLAS.
        let geometries = unsafe { read_geometries(&d.desc.inputs) };
        let mut postbuild = Vec::new();
        if d.num_postbuild_info_descs > 0 && !d.postbuild_info_descs.is_null() {
            for j in 0..d.num_postbuild_info_descs as usize {
                // SAFETY: title passed `num_postbuild_info_descs` descriptors.
                let p = unsafe { d.postbuild_info_descs.add(j).read_unaligned() };
                postbuild.push((p.dest_buffer, p.info_type));
            }
        }
        builds.push(OwnedBuild {
            dest_va: d.desc.dest_va,
            source_va: d.desc.source_va,
            is_tlas,
            is_rehydrate: false,
            flags: d.desc.inputs.flags,
            num_descs: d.desc.inputs.num_descs,
            instance_descs_va: if is_tlas { d.desc.inputs.descs } else { 0 },
            geometries,
            postbuild,
        });
    }
    crate::list::record_hwrt(list, HwRtOp::Build(builds));
}

/// `XboxBvhBuilder::BuildRaytracingAccelerationStructure`.
pub fn build_single(
    list: This,
    desc: *const XboxBuildDesc,
    num_postbuild: u32,
    postbuild: *const XboxPostbuildDesc,
) {
    if list.is_null() || desc.is_null() {
        return;
    }
    // SAFETY: checked non-null.
    let d = unsafe { desc.read_unaligned() };
    let batched = XboxBatchedBuildDesc2 {
        desc: d,
        num_postbuild_info_descs: num_postbuild,
        _pad: 0,
        postbuild_info_descs: postbuild,
        stream_desc: [0, 0],
    };
    build_batched2(list, 1, &batched);
}

/// `XboxBvhBuilder::RehydrateRaytracingAccelerationStructureBatched2X` (and `BatchedX`).
pub fn rehydrate_batched2(
    list: This,
    num_descs: u32,
    descs: *const XboxBuildDesc,
    _src_vas: *const u64,
) -> HRESULT {
    if list.is_null() || (num_descs > 0 && descs.is_null()) {
        return E_INVALIDARG;
    }
    if num_descs == 0 {
        return S_OK;
    }
    let mut builds = Vec::with_capacity(num_descs as usize);
    for i in 0..num_descs as usize {
        // SAFETY: title passed `num_descs` descriptors.
        let d = unsafe { descs.add(i).read_unaligned() };
        // SAFETY: rehydration descriptors contain full `D3D12_RAYTRACING_GEOMETRY_DESC` buffers!
        let geometries = unsafe { read_geometries(&d.inputs) };
        builds.push(OwnedBuild {
            dest_va: d.dest_va,
            source_va: 0,
            is_tlas: false,
            is_rehydrate: true,
            flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE.0 as u32,
            num_descs: d.inputs.num_descs,
            instance_descs_va: 0,
            geometries,
            postbuild: Vec::new(),
        });
    }
    STATS[3].fetch_add(u64::from(num_descs), Ordering::Relaxed);
    crate::list::record_hwrt(list, HwRtOp::Build(builds));
    S_OK
}

/// `XboxBvhBuilder::CopyRaytracingAccelerationStructure`.
pub fn copy_as(list: This, dest_va: u64, src_va: u64, mode: u32) {
    if list.is_null() || dest_va == 0 || src_va == 0 {
        return;
    }
    crate::list::record_hwrt(
        list,
        HwRtOp::Copy {
            dest: dest_va,
            src: src_va,
            mode,
        },
    );
}

/// Executes a recorded `HwRtOp` on a real `HostList` (now, or in the title
/// list's order with `VICTORY_THIN=1`: `crate::list::external`). Whether it
/// bound a pipeline of its own.
pub(crate) fn execute_op(list: &HostList, op: HwRtOp) -> bool {
    let Some(mgr) = manager() else { return false };
    let mut bound = false;
    let _span = crate::timeline::span("hwrt: an op");
    match op {
        HwRtOp::Build(builds) => {
            // A marker before each piece of our own work on the card
            // (diagnostics, `VICTORY_D3D12_DRED=1`): a device removal among
            // the structure builds names them (#3706: none of the title's
            // commands was among those a removal stopped). BLAS work goes
            // in chunks with markers of their own (`blas_work`).
            let mut run: Vec<OwnedBuild> = Vec::new();
            for b in builds {
                if !b.is_tlas {
                    run.push(b);
                    continue;
                }
                // The BLAS requests before it, and those waiting from
                // earlier frames within the budget, first.
                mgr.blas_work(list, &mut bound, std::mem::take(&mut run));
                #[cfg(feature = "diagnostics")]
                {
                    let (dest, source) = (b.dest_va, b.source_va);
                    list.note_op(|| format!("hardware RT: TLAS build {dest:#x} (from {source:#x}, instance remap first)"));
                }
                mgr.execute_build(list, &mut bound, &b);
            }
            if !run.is_empty() {
                mgr.blas_work(list, &mut bound, run);
            }
        }
        HwRtOp::Copy { dest, src, mode } => {
            mgr.copy_waiting(list, &mut bound, dest, src);
            mgr.execute_copy(dest, src, mode);
        }
    }
    bound
}

/// Current TLAS generation counter for lock-free root SRV binding caching in `draw.rs`.
pub(crate) fn tlas_version() -> u64 {
    manager().map_or(0, |mgr| mgr.tlas_version.load(Ordering::Acquire))
}

/// Returns the host DXR TLAS GPU VA for `console_tlas_va` (keeping its buffer
/// alive on `list`), or the valid empty dummy TLAS if not built yet.
pub(crate) fn tlas_gpu_va(list: &HostList, console_tlas_va: u64) -> u64 {
    let Some(mgr) = manager() else { return 0 };
    if console_tlas_va != 0 {
        let map = mgr.as_map.read().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = map.get(&console_tlas_va)
            && entry.kind == AsKind::Tlas
        {
            STATS[6].fetch_add(1, Ordering::Relaxed);
            list.keep(&entry.buffer);
            // Pin the TLAS's BLAS references onto this `RayQuery` list so
            // suballocated BLAS slices stay alive until this list retires past
            // its last GPU execution, even if a newer TLAS build retires them
            // while this thin list is still translating.
            if let Some(refs) = entry.refs.lock().unwrap_or_else(|e| e.into_inner()).clone() {
                list.hold(Box::new(refs));
            }
            return entry.gpu_va;
        }
        STATS[7].fetch_add(1, Ordering::Relaxed);
    }
    list.keep(&mgr.empty_tlas.buffer);
    mgr.empty_tlas.gpu_va
}

/// Returns `(host_tlas_gpu_va, kept_resource)` for a host descriptor heap SRV.
pub(crate) fn tlas_for_descriptor(console_tlas_va: u64) -> Option<(u64, ID3D12Resource)> {
    let mgr = manager()?;
    if console_tlas_va != 0 {
        let map = mgr.as_map.read().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = map.get(&console_tlas_va)
            && entry.kind == AsKind::Tlas
        {
            STATS[6].fetch_add(1, Ordering::Relaxed);
            return Some((entry.gpu_va, entry.buffer.clone()));
        }
        STATS[7].fetch_add(1, Ordering::Relaxed);
    }
    Some((mgr.empty_tlas.gpu_va, mgr.empty_tlas.buffer.clone()))
}

/// Whether the title releasing a buffer lets go of the acceleration structures
/// and decoded index buffers kept for the memory it covered
/// (`VICTORY_HW_RT_EVICT=0`: kept, as before).
fn evict_on_release() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HW_RT_EVICT").is_none_or(|v| v != "0"))
}

/// The title released a buffer resource over `[at, at + len)` (see `Resource`'s
/// drop): any acceleration structures or cached index buffers built into it go
/// with it (adapted from `Leslie-d-a/VIctory-NVIDIA-HWRT` `93d25392`).
pub(crate) fn title_buffer_released(at: usize, len: usize) {
    if evict_on_release() {
        title_memory_freed(at, len);
    }
}

/// Evicts any host acceleration structures keyed inside `[at, at + len)` when
/// the title frees or unmaps that memory.
pub(crate) fn title_memory_freed(at: usize, len: usize) {
    if len == 0 || !requested() {
        return;
    }
    let Some(mgr) = manager() else { return };
    let lo = at as u64;
    let hi = lo.saturating_add(len as u64);
    // Most buffer releases cover nothing of ours: probe under read locks first
    // so unrelated streaming buffer drops never contend on write locks.
    let any_as = mgr
        .as_map
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .range(lo..hi)
        .next()
        .is_some();
    let any_ib = mgr
        .decoded_ibs
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .range((lo, 0, 0, false)..(hi, 0, 0, false))
        .next()
        .is_some();
    let any_vib = mgr
        .validated_ibs
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .range((lo, 0, i32::MIN)..(hi, 0, i32::MIN))
        .next()
        .is_some();
    let any_clamped = mgr
        .clamped_ibs
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .has_in_range(lo, hi);
    let any_waiting = mgr.waiting_len.load(Ordering::Relaxed) != 0;
    let any_lru = any_as
        || any_waiting
        || mgr
            .lru
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .has_in_range(lo, hi);
    if !(any_as || any_ib || any_vib || any_clamped || any_waiting || any_lru) {
        return;
    }
    let mut removed = 0usize;
    if any_as {
        let mut removed_as = Vec::new();
        {
            let mut map = mgr.as_map.write().unwrap_or_else(|e| e.into_inner());
            let keys: Vec<u64> = map.range(lo..hi).map(|(&va, _)| va).collect();
            for va in keys {
                if let Some(entry) = map.remove(&va) {
                    removed_as.push(entry);
                }
            }
            removed += removed_as.len();
            mgr.as_map_len.store(map.len(), Ordering::Relaxed);
        }
        drop(removed_as);
    }
    // Requests waiting for a structure there go with it.
    if any_waiting {
        let mut q = mgr.queue.lock().unwrap_or_else(|e| e.into_inner());
        removed += q.waiting.retain(|va| !(lo <= va && va < hi));
        mgr.waiting_len.store(q.waiting.len(), Ordering::Relaxed);
    }
    // Nor are those evicted or remembered built again.
    if any_lru {
        let mut lru = mgr.lru.write().unwrap_or_else(|e| e.into_inner());
        lru.forget_range(lo, hi);
        mgr.evicted_len.store(lru.evicted.len(), Ordering::Relaxed);
    }
    if any_ib {
        let mut freed_decoded = Vec::new();
        {
            let mut ibs = mgr.decoded_ibs.write().unwrap_or_else(|e| e.into_inner());
            let keys: Vec<_> = ibs
                .range((lo, 0, 0, false)..(hi, 0, 0, false))
                .map(|(&k, _)| k)
                .collect();
            for k in keys {
                if let Some(entry) = ibs.remove(&k) {
                    freed_decoded.push(entry);
                }
            }
        }
        drop(freed_decoded);
    }
    if any_clamped {
        let freed_clamped = mgr
            .clamped_ibs
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .invalidate_range(lo, hi);
        drop(freed_clamped);
    }
    if any_vib {
        let mut vibs = mgr.validated_ibs.write().unwrap_or_else(|e| e.into_inner());
        let keys: Vec<_> = vibs
            .range((lo, 0, i32::MIN)..(hi, 0, i32::MIN))
            .map(|(&k, _)| k)
            .collect();
        for k in keys {
            vibs.remove(&k);
        }
    }
    if removed > 0 {
        mgr.as_map_version.fetch_add(1, Ordering::Release);
        mgr.tlas_version.fetch_add(1, Ordering::Release);
        STATS[5].fetch_add(removed as u64, Ordering::Relaxed);
    }
}


#[cfg(test)]
mod tests {
    use super::{FAR_BITS, LEASE_MIN, LEASE_SPARE, LeasePool, NAN_BITS, SANITIZE_HLSL, lift_class, sane_position, sane_triangle};
    use super::{Backlog, BlasJob, Budget, Caps, Remap, chunks, remap_lookup, table_entries};
    use std::collections::HashSet;
    use victory_shader::emit::RayQueries;

    const SMALL: Caps = Caps { builds: 2, bytes: 100, refits: 3 };

    /// #3706: every size the title is told, at prebuild and after a build,
    /// is a multiple of 256, so what the title places after a structure
    /// keeps its alignment, whatever the host's own numbers are.
    #[test]
    fn every_size_told_to_the_title_is_a_multiple_of_256() {
        use super::{PostbuildAnswer, postbuild_answer, told_size};
        for host in [0, 1, 8, 200, 256, 257, 0x1234_5678, 0x1_0000_0008] {
            let told = told_size(host);
            assert!(told >= host.max(256) && told.is_multiple_of(256) && told - host.max(256) < 256, "{host:#x} -> {told:#x}");
            for kind in [0, 3] {
                assert_eq!(postbuild_answer(kind, host), PostbuildAnswer::Size(told), "kind {kind}");
            }
        }
        // A compacted size is never more than the size told at prebuild.
        assert_eq!(postbuild_answer(0, told_size(1000)), PostbuildAnswer::Size(told_size(1000)));
        assert!(matches!(postbuild_answer(2, 0x1234), PostbuildAnswer::Host(_, 16)));
        for kind in [1, 0x10, 7] {
            assert_eq!(postbuild_answer(kind, 0x1234), PostbuildAnswer::Skip);
        }
    }

    fn order(taken: Vec<(u64, u64, BlasJob)>) -> Vec<u64> {
        taken.into_iter().map(|(k, _, _)| k).collect()
    }

    #[test]
    fn waiting_builds_go_oldest_first_and_none_waits_for_ever() {
        let mut budget = Budget::new(SMALL);
        let mut q: Backlog<u64> = Backlog::new();
        for k in 1..=5 {
            q.push(k, k, BlasJob::Build, 10);
        }
        budget.roll(1);
        assert_eq!(order(q.take(&mut budget)), [1, 2]);
        // A newer request for one waiting keeps its first place.
        assert!(!q.push(4, 40, BlasJob::Rehydrate, 10));
        q.push(6, 6, BlasJob::Build, 10);
        assert_eq!(order(q.take(&mut budget)), Vec::<u64>::new(), "the frame's budget is spent");
        budget.roll(2);
        let taken = q.take(&mut budget);
        assert_eq!(taken.iter().map(|t| (t.0, t.1)).collect::<Vec<_>>(), [(3, 3), (4, 40)]);
        budget.roll(3);
        assert_eq!(order(q.take(&mut budget)), [5, 6]);
        assert_eq!(q.len(), 0);
    }

    #[test]
    fn one_build_past_the_byte_cap_still_goes_alone_and_none_passes_it() {
        let mut budget = Budget::new(SMALL);
        let mut q: Backlog<u64> = Backlog::new();
        q.push(1, 1, BlasJob::Build, 10);
        q.push(2, 2, BlasJob::Build, 1_000);
        q.push(3, 3, BlasJob::Build, 1);
        budget.roll(1);
        // 2 does not fit after 1; 3 would, but does not pass it.
        assert_eq!(order(q.take(&mut budget)), [1]);
        budget.roll(2);
        assert_eq!(order(q.take(&mut budget)), [2], "alone in its frame, whatever its size");
        budget.roll(3);
        assert_eq!(order(q.take(&mut budget)), [3]);
    }

    #[test]
    fn refits_have_their_own_budget_and_order() {
        let mut budget = Budget::new(SMALL);
        let mut q: Backlog<u64> = Backlog::new();
        for k in 1..=3 {
            q.push(k, k, BlasJob::Build, 10);
        }
        for k in 10..=14 {
            q.push(k, k, BlasJob::Refit, 0);
        }
        budget.roll(1);
        assert_eq!(order(q.take(&mut budget)), [1, 2, 10, 11, 12]);
        budget.roll(2);
        assert_eq!(order(q.take(&mut budget)), [3, 13, 14]);
        assert_eq!(budget.roll(3), Some((1, 0)));
    }

    #[test]
    fn a_freed_structure_stops_waiting() {
        let mut q: Backlog<u64> = Backlog::new();
        for k in [0x100, 0x200, 0x300] {
            q.push(k, k, BlasJob::Build, 1);
        }
        assert_eq!(q.retain(|k| k != 0x200), 1);
        assert_eq!(q.keys().collect::<Vec<_>>(), [0x100, 0x300]);
        assert!(q.remove(0x100).is_some());
        assert_eq!(q.keys().collect::<Vec<_>>(), [0x300]);
    }

    #[test]
    fn instances_of_a_blas_not_built_yet_are_masked_never_given_its_old_structure() {
        let live = [(0x1000, 0xA000), (0x2000, 0xB000)];
        // 0x2000 has an old structure but its new build waits; 0x3000 has none yet.
        let waiting: HashSet<u64> = [0x2000, 0x3000].into_iter().collect();
        let (table, named) = table_entries(4096, &live, &waiting);
        assert_eq!(remap_lookup(&table, 0x1000), Remap::Host(0xA000));
        assert_eq!(remap_lookup(&table, 0x2000), Remap::NotReady);
        assert_eq!(remap_lookup(&table, 0x3000), Remap::NotReady);
        assert_eq!(remap_lookup(&table, 0x4000), Remap::Missing);
        assert_eq!(named, [0], "the table keeps alive only what it names");
        // Built: named again.
        let (table, _) = table_entries(4096, &live, &HashSet::new());
        assert_eq!(remap_lookup(&table, 0x2000), Remap::Host(0xB000));
    }

    #[test]
    fn the_remap_masks_and_counts_a_blas_not_built_yet_and_compiles() {
        assert!(super::REMAP_HLSL.contains("not_ready = !found;"));
        assert!(super::REMAP_HLSL.contains("g_stats.InterlockedAdd(16, 1, seen)"));
        let code = crate::host::compile(super::REMAP_HLSL, windows::core::s!("remap"), windows::core::s!("cs_5_1"));
        assert!(code.is_ok_and(|c| !c.is_empty()), "REMAP_HLSL compiles");
    }

    #[test]
    fn blas_work_is_cut_into_chunks_by_count_and_bytes_in_order() {
        assert_eq!(chunks(&[], 4, 100), Vec::<std::ops::Range<usize>>::new());
        assert_eq!(chunks(&[1; 10], 4, 100), [0..4, 4..8, 8..10]);
        assert_eq!(chunks(&[60, 60, 30, 10, 500, 1], 4, 100), [0..1, 1..4, 4..5, 5..6]);
    }

    #[test]
    fn positions_not_finite_or_past_1e10_become_nan_and_others_stay() {
        assert_eq!(FAR_BITS, 1e10f32.to_bits(), "the bound is 1e10");
        let kept = [[0.0, -0.0, 1.0], [1e10, -1e10, 5e9], [f32::MIN_POSITIVE, -3.5, 123_456.78]];
        for p in kept {
            assert_eq!(sane_position(p).map(f32::to_bits), p.map(f32::to_bits), "{p:?} kept as is");
        }
        let far = f32::from_bits(FAR_BITS + 1);
        for p in [[f32::INFINITY, 0.0, 0.0], [0.0, f32::NEG_INFINITY, 0.0], [0.0, 0.0, f32::NAN], [far, 0.0, 0.0], [0.0, -far, 0.0], [1.0, 2.0, -3e38]] {
            let s = sane_position(p);
            assert!(s.iter().all(|c| c.to_bits() == NAN_BITS), "{p:?} becomes NaN (an inactive triangle), got {s:?}");
        }
    }

    #[test]
    fn triangles_naming_a_vertex_past_the_count_become_0_0_0_in_their_place() {
        assert_eq!(sane_triangle([0, 1, 2], 3), [0, 1, 2]);
        assert_eq!(sane_triangle([2, 2, 2], 3), [2, 2, 2]);
        assert_eq!(sane_triangle([0, 1, 3], 3), [0, 0, 0], "one index at the count");
        assert_eq!(sane_triangle([u32::MAX, 0, 1], 3), [0, 0, 0]);
        assert_eq!(sane_triangle([0, 0, 0], 0), [0, 0, 0], "no vertex: degenerate");
        // A buffer keeps one triangle per triangle: `PrimitiveIndex` stays.
        let ib = [0u32, 1, 2, 7, 1, 2, 3, 4, 5];
        let out: Vec<[u32; 3]> = ib.chunks(3).map(|t| sane_triangle([t[0], t[1], t[2]], 6)).collect();
        assert_eq!(out, [[0, 1, 2], [0, 0, 0], [3, 4, 5]]);
    }

    #[test]
    fn the_card_copies_follow_the_cpu_rules_and_compile() {
        assert!(SANITIZE_HLSL.contains("0x501502F9u"), "copy_vb compares FAR_BITS");
        assert!(SANITIZE_HLSL.contains("0x7FC00000u"), "copy_vb writes NAN_BITS");
        assert!(SANITIZE_HLSL.contains("tri.x >= limit || tri.y >= limit || tri.z >= limit"));
        for entry in [windows::core::s!("clamp_ib"), windows::core::s!("copy_vb")] {
            let code = crate::host::compile(SANITIZE_HLSL, entry, windows::core::s!("cs_5_1"));
            assert!(code.is_ok_and(|c| !c.is_empty()), "SANITIZE_HLSL compiles");
        }
    }

    #[test]
    fn a_lease_is_never_handed_out_twice_while_held_and_is_reused_once_given_back() {
        let mut pool: LeasePool<u32> = LeasePool::new();
        assert_eq!(LeasePool::<u32>::bucket(1), LEASE_MIN);
        assert_eq!(LeasePool::<u32>::bucket(LEASE_MIN + 1), LEASE_MIN * 2);
        assert_eq!(LeasePool::<u32>::bucket(3 << 20), 4 << 20);
        let b = LeasePool::<u32>::bucket(1 << 20);
        // Two builds in flight (two lists): neither finds a spare, both make
        // their own.
        assert_eq!(pool.take(b), None);
        assert_eq!(pool.take(b), None);
        // The first list is reset: its piece is the next build's.
        assert_eq!(pool.give(b, 1), None);
        assert_eq!(pool.take(LeasePool::<u32>::bucket(2 << 20)), None, "another size: not that piece");
        assert_eq!(pool.take(b), Some(1));
        assert_eq!(pool.take(b), None, "taken: not handed out again");
        // Past the spare bound a piece given back is let go.
        let big = LEASE_SPARE / 2;
        assert_eq!(pool.give(big, 2), None);
        assert_eq!(pool.give(big, 3), None);
        assert_eq!(pool.give(b, 4), Some(4), "over the spare bound: let go");
        assert_eq!(pool.free_bytes, LEASE_SPARE);
        assert!(pool.take(big).is_some());
        assert_eq!(pool.free_bytes, big);
    }

    #[test]
    fn a_program_is_counted_by_how_many_of_its_loops_were_lifted() {
        let q = |found: [u16; 2], lifted: [u16; 2]| RayQueries { found, lifted, ..Default::default() };
        assert_eq!(lift_class(&RayQueries::default()), None, "no traversal loop: not counted");
        assert_eq!(lift_class(&q([2, 3], [2, 3])), Some(0), "all lifted");
        assert_eq!(lift_class(&q([2, 3], [1, 3])), Some(1), "partly");
        assert_eq!(lift_class(&q([0, 4], [0, 0])), Some(2), "none: the software walk");
    }

    // --- BLAS budget, least recently used out (#3706) ---

    use super::{BlasLru, BlasMemory, Ledger, LiveBlas, OwnedBuild, OwnedGeometry, blas_budget, marked};

    fn blas(dest: u64, flags: u32) -> OwnedBuild {
        OwnedBuild {
            dest_va: dest,
            source_va: dest,
            is_tlas: false,
            is_rehydrate: false,
            flags,
            num_descs: 1,
            instance_descs_va: 0,
            geometries: vec![OwnedGeometry::Aabbs { flags: 0, count: 1, start_address: 0x1000, stride: 24 }],
            postbuild: vec![(0x2000, 0)],
        }
    }

    fn live(keys: &[u64]) -> Vec<LiveBlas> {
        keys.iter().map(|&k| LiveBlas { keys: vec![k], bytes: 100 }).collect()
    }

    fn keys_of(live: &[LiveBlas], picked: Vec<usize>) -> Vec<u64> {
        picked.into_iter().map(|i| live[i].keys[0]).collect()
    }

    #[test]
    fn the_budget_is_a_tenth_of_the_cards_capped_at_1_5_gb() {
        assert_eq!(blas_budget(0), 256 << 20, "unknown: the least");
        assert_eq!(blas_budget(10_000 << 20), 1000 << 20);
        assert_eq!(blas_budget(22_000 << 20), 1536 << 20, "RTX 4090: capped");
    }

    /// Nothing is judged on a frame whose TLASes have not come back: a BLAS
    /// a TLAS in flight may name stays, however old its last known use.
    #[test]
    fn a_blas_a_tlas_in_flight_may_name_is_never_evicted() {
        let mut lru = BlasLru::new(100);
        lru.asked(&blas(0xA, 0), 5);
        let l = live(&[0xA]);
        let stamp = lru.submit(10);
        assert!(lru.victims(300, &l, 1, 8, |_| false).is_empty(), "the TLAS of frame 10 is in flight");
        // It came back naming 0xA: used at 10.
        lru.complete(stamp, [0xA]);
        let stamp2 = lru.submit(100);
        assert!(lru.victims(300, &l, 1, 8, |_| false).is_empty(), "horizon 100: used at 10, kept 100 frames");
        lru.complete(stamp2, []);
        assert_eq!(keys_of(&l, lru.victims(300, &l, 1, 8, |_| false)), vec![0xA], "all back, unused since 10");
        // One whose list was never reset stops holding the judgement back.
        let mut lru = BlasLru::new(100);
        lru.asked(&blas(0xA, 0), 5);
        let _lost = lru.submit(10);
        assert!(lru.victims(500, &l, 1, 8, |_| false).is_empty());
        assert_eq!(lru.victims(10 + super::FEEDBACK_LOST_FRAMES, &l, 1, 8, |_| false).len(), 1);
    }

    #[test]
    fn the_least_recently_named_go_first_and_only_as_many_as_needed() {
        let mut lru = BlasLru::new(10);
        for (k, f) in [(0xA, 50), (0xB, 20), (0xC, 30), (0xD, 95)] {
            lru.asked(&blas(k, 0), f);
        }
        let l = live(&[0xA, 0xB, 0xC, 0xD]);
        assert_eq!(keys_of(&l, lru.victims(100, &l, 250, 8, |_| false)), vec![0xB, 0xC, 0xA], "oldest first; 0xD too recent");
        assert_eq!(keys_of(&l, lru.victims(100, &l, 150, 8, |_| false)), vec![0xB, 0xC], "enough bytes");
        assert_eq!(keys_of(&l, lru.victims(100, &l, 1000, 1, |_| false)), vec![0xB], "at most one");
        assert_eq!(keys_of(&l, lru.victims(100, &l, 1000, 8, |k| k == 0xB)), vec![0xC, 0xA], "one waiting stays");
        // A mark of use moves one to the back.
        let s = lru.submit(95);
        lru.complete(s, [0xB]);
        assert_eq!(keys_of(&l, lru.victims(100, &l, 1000, 8, |_| false)), vec![0xC, 0xA]);
        // One with no request to build it from again never goes.
        let mut l2 = live(&[0xE]);
        l2[0].keys.push(0xC);
        assert!(lru.victims(100, &l2, 1000, 8, |_| false).is_empty(), "0xE has no request");
    }

    /// Bytes stay counted (pinned) while the lookup table, a TLAS or a list
    /// in flight holds them, and freed only once the last holder is let go
    /// past its fence.
    #[test]
    fn memory_is_counted_freed_only_past_the_last_fence() {
        let ledger: &'static Ledger = Box::leak(Box::default());
        let memory = std::sync::Arc::new(BlasMemory::new(4096, ledger));
        let in_tlas = memory.clone();
        assert_eq!(ledger.alive.load(super::Ordering::Relaxed), 4096);
        memory.evicted.store(true, super::Ordering::Relaxed);
        // Out of the lookup table: retired with its buffer (here, a list of
        // what waits for the fences).
        let mut retired = vec![memory];
        drop(in_tlas);
        assert_eq!(ledger.freed.load(super::Ordering::Relaxed), 0, "still retired, under a fence");
        assert_eq!(ledger.alive.load(super::Ordering::Relaxed), 4096);
        retired.clear();
        assert_eq!(ledger.alive.load(super::Ordering::Relaxed), 0);
        assert_eq!(ledger.freed.load(super::Ordering::Relaxed), 4096);
        assert_eq!(ledger.freed_evicted.load(super::Ordering::Relaxed), 4096);
        // The other way round: the fence passes first, a TLAS holds it on.
        let memory = std::sync::Arc::new(BlasMemory::new(512, ledger));
        let in_tlas = memory.clone();
        drop(memory);
        assert_eq!(ledger.freed.load(super::Ordering::Relaxed), 4096, "the TLAS still holds it");
        drop(in_tlas);
        assert_eq!(ledger.freed.load(super::Ordering::Relaxed), 4096 + 512);
        assert_eq!(ledger.freed_evicted.load(super::Ordering::Relaxed), 4096, "not evicted");
    }

    #[test]
    fn an_evicted_blas_named_again_is_built_again_from_the_titles_last_request() {
        let update = super::D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0 as u32;
        let mut lru = BlasLru::new(10);
        lru.asked(&blas(0xA, 0), 1);
        // A refit later: its geometries are the newest.
        let mut refit = blas(0xA, update | 4);
        refit.geometries = vec![OwnedGeometry::Aabbs { flags: 0, count: 2, start_address: 0x3000, stride: 24 }];
        lru.asked(&refit, 2);
        lru.evict(0xA);
        assert!(lru.take_wanted().is_empty(), "not named");
        // The card marks the slot of 0xA (the table lists it masked).
        let slots = [0, 0xA, 0xB, 0];
        let s = lru.submit(50);
        lru.complete(s, marked(&[0, s, s.wrapping_sub(1), s], s, &slots));
        let wanted = lru.take_wanted();
        assert_eq!(wanted.len(), 1);
        let (key, r) = &wanted[0];
        assert_eq!(*key, 0xA);
        assert_eq!(r.flags, 4, "a full build, not an update");
        assert_eq!(r.source_va, 0);
        assert!(r.postbuild.is_empty(), "the title reads no postbuild of ours");
        assert!(matches!(r.geometries[0], OwnedGeometry::Aabbs { count: 2, start_address: 0x3000, .. }));
        assert!(lru.rebuilding.contains(&0xA));
        // Its build goes through the frame's budget like any other.
        let mut backlog = Backlog::new();
        backlog.push(*key, r.clone(), BlasJob::Build, 48);
        let mut budget = Budget::new(SMALL);
        budget.roll(51);
        assert_eq!(backlog.take(&mut budget).len(), 1);
        // The title asking for it itself first replaces what was evicted.
        lru.evict(0xA);
        lru.asked(&blas(0xA, 0), 60);
        let s = lru.submit(61);
        lru.complete(s, [0xA]);
        assert!(lru.take_wanted().is_empty(), "the title's own build, nothing to build again");
        // Freed by the title: forgotten.
        lru.evict(0xA);
        lru.forget(|k| k == 0xA);
        let s = lru.submit(70);
        lru.complete(s, [0xA]);
        assert!(lru.take_wanted().is_empty());
    }

    #[test]
    fn a_copy_is_built_again_from_its_sources_request() {
        let mut lru = BlasLru::new(10);
        lru.asked(&blas(0xA, 0), 1);
        lru.copied(0xC, 0xA, 2);
        lru.evict(0xC);
        let s = lru.submit(3);
        lru.complete(s, [0xC]);
        let wanted = lru.take_wanted();
        assert_eq!(wanted.len(), 1);
        assert_eq!(wanted[0].1.dest_va, 0xC);
    }

    #[test]
    fn refit_updates_recipe_in_place_without_reallocating_and_wanted_set_deduplicates() {
        let allow_update =
            super::D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE.0 as u32;
        let perform_update =
            super::D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0 as u32;
        let fast_trace =
            super::D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE.0 as u32;
        let allow_compaction =
            super::D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION.0 as u32;

        let tri_geom = |vb: u64, ib: u64, xform: u64| OwnedGeometry::Triangles {
            flags: 1,
            transform3x4: xform,
            index_format: 42,
            vertex_format: 6,
            index_count: 36,
            vertex_count: 24,
            index_buffer: ib,
            vertex_buffer: vb,
            vertex_stride: 12,
        };

        let mut lru = BlasLru::new(10);
        let mut initial = blas(0xA000, allow_update | fast_trace);
        initial.num_descs = 2;
        initial.geometries = vec![
            tri_geom(0x10_0000, 0x20_0000, 0),
            tri_geom(0x11_0000, 0x21_0000, 0x30_0000),
        ];
        lru.asked(&initial, 10);
        let ptr_before = lru.recipes[&0xA000].geometries.as_ptr();

        // Matching-count refit updates scalar fields and geometry buffers in-place
        // without reallocating `geometries`, stripping `PERFORM_UPDATE` while keeping
        // non-update flags, `source_va == 0`, and `postbuild.is_empty()`.
        let mut refit = blas(0xA000, perform_update | allow_update | allow_compaction);
        refit.source_va = 0xA000;
        refit.num_descs = 2;
        refit.geometries = vec![
            tri_geom(0x12_0000, 0x20_0000, 0),
            tri_geom(0x13_0000, 0x21_0000, 0x31_0000),
        ];
        refit.postbuild = vec![(0x90_0000, 0)];
        lru.asked(&refit, 11);

        let updated = &lru.recipes[&0xA000];
        assert_eq!(updated.geometries.as_ptr(), ptr_before, "in-place update must not reallocate");
        assert_eq!(updated.flags, allow_update | allow_compaction);
        assert_eq!(updated.source_va, 0);
        assert!(updated.postbuild.is_empty());
        assert_eq!(lru.last[&0xA000], 11);
        match updated.geometries[1] {
            OwnedGeometry::Triangles { vertex_buffer, transform3x4, .. } => {
                assert_eq!((vertex_buffer, transform3x4), (0x13_0000, 0x31_0000));
            }
            _ => panic!("expected triangle geometry"),
        }

        // Changing geometry count falls back cleanly to replacing the geometry slice.
        let mut count_changed = blas(0xA000, perform_update | allow_update);
        count_changed.num_descs = 1;
        count_changed.geometries = vec![tri_geom(0x14_0000, 0x20_0000, 0)];
        lru.asked(&count_changed, 12);
        assert_eq!(lru.recipes[&0xA000].geometries.len(), 1);

        // `wanted_set` deduplicates across repeated marks, `forget`, and `take_wanted`.
        for k in [0xB000, 0xC000] {
            lru.asked(&blas(k, 0), 12);
        }
        for k in [0xA000, 0xB000, 0xC000] {
            lru.evict(k);
        }
        let s1 = lru.submit(20);
        let s2 = lru.submit(21);
        lru.complete(s1, [0xA000, 0xB000, 0xA000]);
        lru.complete(s2, [0xB000, 0xC000, 0xA000]);
        assert_eq!(lru.wanted, vec![0xA000, 0xB000, 0xC000]);
        assert_eq!(lru.wanted_set.len(), 3);

        // Forgetting a freed range drops it from both `wanted` and `wanted_set`.
        lru.forget(|k| k == 0xB000);
        assert_eq!(lru.wanted, vec![0xA000, 0xC000]);
        assert!(!lru.wanted_set.contains(&0xB000));

        let taken = lru.take_wanted();
        assert_eq!(
            taken.iter().map(|(k, _)| *k).collect::<Vec<_>>(),
            vec![0xA000, 0xC000]
        );
        assert!(lru.wanted.is_empty() && lru.wanted_set.is_empty());

        // While `rebuilding`, marks do not re-queue; once built and evicted again, they do.
        let s3 = lru.submit(22);
        lru.complete(s3, [0xA000]);
        assert!(lru.wanted.is_empty() && lru.wanted_set.is_empty());
        lru.rebuilding.remove(&0xA000);
        lru.evict(0xA000);
        let s4 = lru.submit(23);
        lru.complete(s4, [0xA000, 0xA000]);
        assert_eq!(lru.wanted, vec![0xA000]);
        assert_eq!(lru.wanted_set.len(), 1);
    }

    #[test]
    fn backlog_lazy_remove_reinsertion_and_compaction_preserve_fifo_order() {
        let mut q: Backlog<u64> = Backlog::new();
        for k in 1..=4 {
            assert!(q.push(k, k * 10, BlasJob::Build, 10));
        }

        // Lazy removal drops `2` in O(1); re-inserting `2` gets a fresh sequence
        // number at the back rather than reviving its stale front slot.
        assert_eq!(q.remove(2), Some((20, BlasJob::Build, 10)));
        assert!(!q.contains(2));
        assert_eq!(q.len(), 3);
        assert!(q.push(2, 200, BlasJob::Build, 10));

        // Replacing an already-waiting key keeps its original FIFO slot and `seq`.
        assert!(!q.push(3, 300, BlasJob::Rehydrate, 10));
        assert_eq!(q.keys().collect::<Vec<_>>(), vec![1, 3, 4, 2]);

        // Churning transient keys triggers periodic `order` compaction while
        // preserving exact FIFO order for the surviving items.
        for transient in 1000..1200 {
            assert!(q.push(transient, transient, BlasJob::Build, 10));
            assert_eq!(q.remove(transient), Some((transient, BlasJob::Build, 10)));
        }
        assert!(
            q.order.len() <= q.len() * 2 + 65,
            "stale entries must be compacted: order={} live={}",
            q.order.len(),
            q.len()
        );
        assert_eq!(q.keys().collect::<Vec<_>>(), vec![1, 3, 4, 2]);

        let mut budget = Budget::new(Caps { builds: 8, bytes: 1000, refits: 8 });
        budget.roll(1);
        let drained: Vec<(u64, u64, BlasJob)> = q.take(&mut budget);
        assert_eq!(
            drained,
            vec![
                (1, 10, BlasJob::Build),
                (3, 300, BlasJob::Rehydrate),
                (4, 40, BlasJob::Build),
                (2, 200, BlasJob::Build),
            ]
        );
        assert!(q.is_empty() && q.order.is_empty());
    }

    #[test]
    fn clamped_ib_cache_evicts_least_recently_used_and_invalidates_ranges() {
        use super::{ClampedIb, ClampedIbCache, ClampedIbKey, ClampedIbReady, Ordering};
        use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize};
        use std::sync::{Arc, Weak};

        struct CountedBuf(Arc<AtomicUsize>);
        impl Drop for CountedBuf {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }

        let dropped = Arc::new(AtomicUsize::new(0));
        let make_entry = |gpu_va: u64, bytes: u64, frame: u64| {
            Arc::new(ClampedIb {
                buffer: CountedBuf(dropped.clone()),
                gpu_va,
                bytes,
                shadow: Weak::new(),
                ready: AtomicBool::new(false),
                last_frame: AtomicU64::new(frame),
            })
        };

        // `ClampedIbReady` flips `ready` once its command-list holder drops.
        let probe = make_entry(0x5000, 256, 1);
        assert!(!probe.ready.load(Ordering::Acquire));
        drop(ClampedIbReady(probe.clone()));
        assert!(probe.ready.load(Ordering::Acquire));
        drop(probe);
        assert_eq!(dropped.load(Ordering::Relaxed), 1);

        // Byte-budget trim: budget = 1024 (75% target = 768), max_entries = 16.
        let mut cache: ClampedIbCache<CountedBuf> = ClampedIbCache::default();
        let k = |va: u64| -> ClampedIbKey { (va, 36, 42, 24) };
        for (va, frame) in [(0x1000, 10), (0x2000, 30), (0x3000, 20), (0x4000, 40)] {
            assert!(cache.insert(k(va), make_entry(va, 256, frame), 1024, 16).is_empty());
        }
        assert_eq!(cache.total_bytes, 1024);

        // Replacing an existing key updates `total_bytes` without double counting.
        let replaced = cache.insert(k(0x2000), make_entry(0x2000, 256, 35), 1024, 16);
        assert_eq!(replaced.len(), 1);
        assert_eq!(cache.total_bytes, 1024);
        drop(replaced);
        assert_eq!(dropped.load(Ordering::Relaxed), 2);

        // Inserting a 5th 256-byte entry pushes `total_bytes` to 1280 > 1024,
        // evicting oldest frames (`0x1000` at 10, then `0x3000` at 20) to reach 768.
        let trimmed = cache.insert(k(0x5000), make_entry(0x5000, 256, 1), 1024, 16);
        assert_eq!(trimmed.len(), 2);
        assert_eq!(cache.total_bytes, 768);
        assert!(!cache.map.contains_key(&k(0x1000)));
        assert!(!cache.map.contains_key(&k(0x3000)));
        assert!(cache.map.contains_key(&k(0x5000)), "newly inserted entry stays");
        drop(trimmed);
        assert_eq!(dropped.load(Ordering::Relaxed), 4);

        // `remove_if_same` ignores a stale `Arc` if a newer entry replaced it.
        let stale_ref = make_entry(0x2000, 256, 1);
        assert!(cache.remove_if_same(&k(0x2000), &stale_ref).is_none());
        let live_ref = cache.map[&k(0x2000)].clone();
        let gone = cache.remove_if_same(&k(0x2000), &live_ref);
        assert!(gone.is_some());
        assert_eq!(cache.total_bytes, 512);
        drop(stale_ref);
        drop(live_ref);
        drop(gone);

        // Entry-count cap: `max_entries = 4` (75% target = 3).
        for (va, frame) in [(0x6000, 50), (0x7000, 60), (0x8000, 70)] {
            let _ = cache.insert(k(va), make_entry(va, 64, frame), 64 << 20, 4);
        }
        assert_eq!(cache.map.len(), 3);
        assert!(!cache.map.contains_key(&k(0x5000)), "oldest frame (1) evicted at entry cap");
        assert!(!cache.map.contains_key(&k(0x4000)), "second-oldest frame (40) evicted at entry cap");

        // Range invalidation evicts `[0x6000, 0x7800)` and preserves `0x8000`.
        let freed = cache.invalidate_range(0x6000, 0x7800);
        assert_eq!(freed.len(), 2);
        assert_eq!(cache.map.len(), 1);
        assert_eq!(cache.total_bytes, 64);
        assert!(cache.map.contains_key(&k(0x8000)));
    }

    #[test]
    fn sanitize_pso_suppresses_redundant_root_signature_and_pso_binds() {
        use super::SanitizePso;

        let mut state = SanitizePso::default();
        assert_eq!(state, SanitizePso::None);

        // First dispatch in a batch binds both the shared root signature and `ClampIb`.
        assert_eq!(state.transition(SanitizePso::ClampIb), (true, true));
        // Consecutive `ClampIb` dispatches bind neither.
        assert_eq!(state.transition(SanitizePso::ClampIb), (false, false));
        // Switching to `CopyVb` keeps the root signature and binds only the new PSO.
        assert_eq!(state.transition(SanitizePso::CopyVb), (false, true));
        // Consecutive `CopyVb` dispatches bind neither.
        assert_eq!(state.transition(SanitizePso::CopyVb), (false, false));
        // Switching back to `ClampIb` binds only `ClampIb`.
        assert_eq!(state.transition(SanitizePso::ClampIb), (false, true));

        // A new batch starts from `None` and binds both again.
        let mut next_batch = SanitizePso::default();
        assert_eq!(next_batch.transition(SanitizePso::CopyVb), (true, true));
    }

    #[test]
    fn meshlet_decode_bounds_vertex_index_reach_before_querying_memory() {
        const MEM_COMMIT: u32 = 0x1000;
        const MEM_RESERVE: u32 = 0x2000;
        const MEM_RELEASE: u32 = 0x8000;
        const PAGE_NOACCESS: u32 = 0x01;
        const PAGE_READWRITE: u32 = 0x04;
        unsafe extern "system" {
            fn VirtualAlloc(addr: *mut std::ffi::c_void, size: usize, alloc_type: u32, protect: u32) -> *mut u8;
            fn VirtualFree(addr: *mut std::ffi::c_void, size: usize, free_type: u32) -> i32;
        }

        // Reserve 64 KiB, commit only the first 4 KiB page, and place a synthetic
        // 1-meshlet, 2-triangle buffer 48 bytes before the uncommitted boundary.
        // SAFETY: isolated process virtual allocation freed below.
        let base = unsafe { VirtualAlloc(std::ptr::null_mut(), 64 * 1024, MEM_RESERVE, PAGE_NOACCESS) };
        assert!(!base.is_null());
        // SAFETY: committing the first 4 KiB page of `base`.
        let page = unsafe { VirtualAlloc(base.cast(), 4096, MEM_COMMIT, PAGE_READWRITE) };
        assert!(!page.is_null());

        // Layout (46 bytes total, placed at offset 4096 - 48 = 4048):
        //   [0..12]  header: num_meshlets = 1, num_packed_tris = 2, pad = 0
        //   [12..28] meshlet 0 header: m0 = 0, m1 = 1 (`base_vi = 1`), m2 = 0, m3 = 0
        //   [28..36] 2 packed triangles:
        //              tri 0: locs (0, 1, 2) in meshlet 0 -> vi[1..=3] = (10, 20, 30)
        //              tri 1: locs (1, 2, 3) in meshlet 0 -> vi[2..=4] = (20, 30, 40)
        //   [36..46] 5 u16 vertex indices `[99, 10, 20, 30, 40]` (2 bytes before uncommitted page)
        let ib_off = 4096 - 48;
        let pack_tri = |i0: u32, i1: u32, i2: u32, m: u32| i0 | (i1 << 7) | (i2 << 14) | (m << 21);
        // SAFETY: `ib_off..ib_off + 46` lies inside the committed 4 KiB page.
        unsafe {
            let p = page.add(ib_off);
            let words: [u32; 9] = [
                1,
                2,
                0,
                0,
                1,
                0,
                0,
                pack_tri(0, 1, 2, 0),
                pack_tri(1, 2, 3, 0),
            ];
            std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), p, 36);
            let vis: [u16; 5] = [99, 10, 20, 30, 40];
            std::ptr::copy_nonoverlapping(vis.as_ptr().cast::<u8>(), p.add(36), 10);
        }

        let ib_va = (page as u64) + (ib_off as u64);
        let mut stage = Vec::new();
        let (off, out_icount) =
            super::decode_title_meshlet_ib(ib_va, 6, 64, false, &mut stage).expect("meshlet decode");
        assert_eq!((off, out_icount), (0, 6));
        let decoded: Vec<u16> = stage
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(decoded, vec![10, 20, 30, 20, 30, 40]);

        // If a triangle reaches into the uncommitted page (`loc = 20`), only that
        // triangle degenerates to `(0, 0, 0)` while valid triangles still decode.
        // SAFETY: `ib_off + 32..ib_off + 36` lies inside the committed 4 KiB page.
        unsafe {
            page.add(ib_off + 32)
                .cast::<u32>()
                .write_unaligned(pack_tri(1, 2, 20, 0));
        }
        stage.clear();
        let (_, out_icount_oob) =
            super::decode_title_meshlet_ib(ib_va, 6, 64, true, &mut stage).expect("partial meshlet decode");
        assert_eq!(out_icount_oob, 6);
        let decoded_oob: Vec<u16> = stage
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(decoded_oob, vec![30, 20, 10, 0, 0, 0]);

        // SAFETY: `base` was reserved by `VirtualAlloc`.
        unsafe {
            VirtualFree(base.cast(), 0, MEM_RELEASE);
        }
    }

    #[test]
    fn blas_slab_pool_suballocates_coalesces_and_retires_empty_slabs() {
        use super::BlasPoolInner;

        let mut pool: BlasPoolInner<u32> = BlasPoolInner::new(1024, 1);
        assert!(pool.try_take(256, 0, 0).0.is_none());

        // Add slab 0 (id=10, va=0x10000) and slice three 256/512-byte BLASes.
        let (s0, off0, b0, va0) = pool.add_and_take(10, 0x1_0000, 256);
        assert_eq!((s0, off0, b0, va0), (0, 0, 10, 0x1_0000));
        let (s1, off1, b1, va1) = pool.try_take(256, 0, 0).0.unwrap();
        assert_eq!((s1, off1, b1, va1), (0, 256, 10, 0x1_0100));
        let (s2, off2, b2, va2) = pool.try_take(512, 0, 0).0.unwrap();
        assert_eq!((s2, off2, b2, va2), (0, 512, 10, 0x1_0200));
        assert!(pool.try_take(256, 0, 0).0.is_none(), "slab 0 full");

        // Quarantine off1 and off0 until t=2000 and sub=50.
        pool.give(0, 256, 256, 2000, 50);
        pool.give(0, 0, 256, 2000, 50);
        // Must NOT reuse before BOTH time and GPU submission pass!
        assert!(pool.try_take(256, 1999, 50).0.is_none(), "still resting on time");
        assert!(pool.try_take(256, 2000, 49).0.is_none(), "still resting on GPU fence");
        // Once both pass, off0 and off1 coalesce back to [0..512).
        let (found, retired) = pool.try_take(512, 2000, 50);
        assert!(retired.is_empty());
        assert_eq!(found.unwrap().1, 0, "coalesced 512-byte hole reused after quarantine");

        // Add slab 1 (id=20) and slab 2 (id=30); reclaiming slab 1 keeps 1 spare,
        // reclaiming slab 2 retires the excess empty slab buffer.
        let (idx1, _, _, _) = pool.add_and_take(20, 0x2_0000, 512);
        let (idx2, _, _, _) = pool.add_and_take(30, 0x3_0000, 512);
        pool.give(idx1, 0, 512, 4000, 60);
        pool.give(idx2, 0, 512, 4000, 60);
        assert!(pool.reclaim(3999, 60).is_empty(), "empty slabs stay quarantined");
        assert_eq!(pool.reclaim(4000, 60), vec![30], "excess empty slab retired after quarantine");
    }

    #[test]
    fn blas_budget_share_scales_and_clamps() {
        use super::blas_budget_with_share;

        assert_eq!(blas_budget_with_share(10_000 << 20, 10), 1000 << 20);
        assert_eq!(blas_budget_with_share(10_000 << 20, 14), 1400 << 20);
        assert_eq!(blas_budget_with_share(12_000 << 20, 20), 1536 << 20, "capped at BLAS_BUDGET_MOST");
        assert_eq!(blas_budget_with_share(1000 << 20, 10), 256 << 20, "floored at BLAS_BUDGET_LEAST");
    }

    #[test]
    fn lru_range_probe_and_forget_range_remove_only_matching_keys() {
        use super::{BlasLru, OwnedBuild};

        let build = |va: u64| OwnedBuild {
            dest_va: va,
            source_va: 0,
            is_tlas: false,
            is_rehydrate: false,
            flags: 0,
            num_descs: 0,
            instance_descs_va: 0,
            geometries: Vec::new(),
            postbuild: Vec::new(),
        };

        let mut lru = BlasLru::new(10);
        lru.asked(&build(0x1000), 1);
        lru.asked(&build(0x2000), 1);
        lru.asked(&build(0x3000), 1);
        lru.evict(0x2000);
        assert!(!lru.has_in_range(0x100, 0x1000));
        assert!(lru.has_in_range(0x1F00, 0x2100));
        lru.forget_range(0x1F00, 0x2100);
        assert!(!lru.has_in_range(0x1F00, 0x2100));
        assert!(lru.has_in_range(0x1000, 0x1001));
        assert!(lru.has_in_range(0x3000, 0x3001));
    }
}
