//! Physical-page aliasing for transient render targets, depth buffers, and UAV
//! textures (`VICTORY_ALIAS_TARGETS=1`).
//!
//! Xbox Series X fits all transient render-graph targets (G-buffers, shadow
//! maps, compute scratch UAVs) inside a single 710 MiB physical page pool
//! (`XMemAllocatePhysicalPages` + `XMemMapPhysicalPages`), aliasing non-overlapping
//! pass lifetimes onto the same 64 KiB physical pages across distinct VAs.
//!
//! Without aliasing, each transient VA allocates an independent host
//! `CreateCommittedResource`, inflating 710 MiB to 1.5–3.1 GiB of local VRAM.
//! On D3D12 Heap Tier 2 + Tiled Resources Tier 2+ GPUs (all modern NVIDIA GPUs),
//! this module backs aliased transient targets with `CreateReservedResource`
//! mapped 1:1 onto lazy 16 MiB Tier-2 `ID3D12Heap` chunks indexed by the title's
//! physical `(section, page_index)`, matching console VRAM usage while emitting
//! D3D12 aliasing barriers on write transitions.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex};

use windows::Win32::Graphics::Direct3D12::*;

use crate::host::Host;
use crate::resource::HostTexture;

/// Standard D3D12 tiled-resource tile size (matches Xbox 64 KiB physical pages).
const TILE_BYTES: u64 = 64 << 10;
/// Tiles per lazy heap chunk (16 MiB).
const CHUNK_TILES: u32 = 256;
const CHUNK_BYTES: u64 = CHUNK_TILES as u64 * TILE_BYTES;
/// Overflow tiles per private chunk (4 MiB) for minor PC vs console pitch padding.
const OVERFLOW_CHUNK_TILES: u32 = 64;
const MAX_OVERFLOW_TILES: usize = 32;
/// Ignore giant streaming pools (> 2 GiB); only alias transient target pools.
const MAX_SECTION_BYTES: u64 = 2 << 30;

/// Stats: aliased textures created, virtual bytes saved (sum of their nominal sizes),
/// physical heap bytes allocated, overflow tiles used, fallback count.
static STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
const ST_COUNT: usize = 0;
const ST_VIRTUAL: usize = 1;
const ST_PHYSICAL: usize = 2;
const ST_OVERFLOW: usize = 3;
const ST_FALLBACK: usize = 4;

/// Whether physical-page transient RT aliasing is enabled (off by default on
/// desktop GPUs due to reflection/glass/white-out glitches #1889/#1976/#2139;
/// `VICTORY_ALIAS_TARGETS=1` enables for tight 8 GB cards).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ALIAS_TARGETS").is_some_and(|v| v == "1"))
}

/// Physical local VRAM bytes currently held by aliased RT heap chunks.
pub(crate) fn allocated_bytes() -> u64 {
    STATS[ST_PHYSICAL].load(Ordering::Relaxed)
}

/// Hardware support: `(heap_tier_2, tiled_tier)`.
fn tiers(device: &ID3D12Device) -> (bool, i32) {
    static TIERS: std::sync::OnceLock<(bool, i32)> = std::sync::OnceLock::new();
    *TIERS.get_or_init(|| {
        let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        // SAFETY: plain capability query into struct of matching size.
        let ok = unsafe {
            device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS,
                (&raw mut opts).cast(),
                std::mem::size_of_val(&opts) as u32,
            )
        }
        .is_ok();
        let heap2 = ok && opts.ResourceHeapTier.0 >= D3D12_RESOURCE_HEAP_TIER_2.0;
        let tiled = if ok { opts.TiledResourcesTier.0 } else { 0 };
        tracing::info!(
            enabled = on(),
            heap_tier = opts.ResourceHeapTier.0,
            tiled_tier = tiled,
            supported = heap2 && tiled >= D3D12_TILED_RESOURCES_TIER_2.0,
            "physical-page transient RT aliasing (VICTORY_ALIAS_TARGETS=0: off)"
        );
        (heap2, tiled)
    })
}

struct HeapChunk {
    heap: ID3D12Heap,
}

// SAFETY: `ID3D12Heap` is free-threaded in D3D12.
unsafe impl Send for HeapChunk {}

struct OverflowPool {
    heaps: Vec<ID3D12Heap>,
    next_tile: u32,
}

// SAFETY: `ID3D12Heap` is free-threaded in D3D12.
unsafe impl Send for OverflowPool {}

/// Coalesced physical page intervals `[start, end)` within a single title section.
#[derive(Clone, Debug, PartialEq, Eq)]
struct ExtentRanges {
    section: usize,
    ranges: Vec<(u32, u32)>,
}

impl ExtentRanges {
    fn from_pages(section: usize, pages: &[u32]) -> Self {
        let mut sorted = pages.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        let mut ranges: Vec<(u32, u32)> = Vec::new();
        for p in sorted {
            let end = p.saturating_add(1);
            match ranges.last_mut() {
                Some(last) if last.1 == p => last.1 = end,
                _ => ranges.push((p, end)),
            }
        }
        Self { section, ranges }
    }

    fn overlaps(&self, other: &Self) -> bool {
        if self.section != other.section {
            return false;
        }
        let (mut i, mut j) = (0usize, 0usize);
        while i < self.ranges.len() && j < other.ranges.len() {
            let (a0, a1) = self.ranges[i];
            let (b0, b1) = other.ranges[j];
            if a0 < b1 && b0 < a1 {
                return true;
            }
            if a1 <= b0 {
                i += 1;
            } else {
                j += 1;
            }
        }
        false
    }
}

/// Physical-page extent of an aliased reserved texture plus strong references to
/// its backing Tier-2 heaps so they outlive the texture even if the title frees
/// the section first.
#[derive(Clone)]
pub(crate) struct AliasExtent {
    inner: ExtentRanges,
    _heaps: Vec<ID3D12Heap>,
}

// SAFETY: `ID3D12Heap` is free-threaded in D3D12 and references are only held for lifetime.
unsafe impl Send for AliasExtent {}
// SAFETY: as above.
unsafe impl Sync for AliasExtent {}

impl AliasExtent {
    /// Returns whether two aliased resources share at least one physical tile
    /// in the same title section.
    pub(crate) fn overlaps(&self, other: &Self) -> bool {
        self.inner.overlaps(&other.inner)
    }
}

#[derive(Default)]
struct OwnerTable {
    sections: HashMap<usize, Vec<u64>>,
}

impl OwnerTable {
    fn check_takeover(&self, extent: &ExtentRanges, serial: u64) -> bool {
        let Some(pages) = self.sections.get(&extent.section) else {
            return false;
        };
        extent.ranges.iter().any(|&(start, end)| {
            let lo = (start as usize).min(pages.len());
            let hi = (end as usize).min(pages.len());
            pages[lo..hi].iter().any(|&owner| owner != 0 && owner != serial)
        })
    }

    fn set_owner(&mut self, extent: &ExtentRanges, serial: u64) {
        let max_end = extent.ranges.iter().map(|&(_, end)| end as usize).max().unwrap_or(0);
        let pages = self.sections.entry(extent.section).or_default();
        if pages.len() < max_end {
            pages.resize(max_end, 0);
        }
        for &(start, end) in &extent.ranges {
            pages[start as usize..end as usize].fill(serial);
        }
    }

    fn remove_section(&mut self, section: usize) {
        self.sections.remove(&section);
    }
}

static OWNERS: LazyLock<Mutex<OwnerTable>> = LazyLock::new(Default::default);

/// Returns whether any physical tile in `extent` was last used on the queue by
/// a different aliased resource (`serial`).
pub(crate) fn check_takeover(extent: &AliasExtent, serial: u64) -> bool {
    OWNERS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .check_takeover(&extent.inner, serial)
}

/// Records `serial` as the current GPU-timeline owner of every tile in `extent`.
pub(crate) fn set_owner(extent: &AliasExtent, serial: u64) {
    OWNERS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .set_owner(&extent.inner, serial);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SequenceOutcome {
    SameActive,
    Takeover,
    FirstForPages,
}

fn classify_sequence_use<'a>(
    order: impl DoubleEndedIterator<Item = (usize, &'a ExtentRanges)>,
    key: usize,
    extent: &ExtentRanges,
) -> SequenceOutcome {
    for (prev_key, prev_extent) in order.rev() {
        if prev_key == key {
            return SequenceOutcome::SameActive;
        }
        if prev_extent.overlaps(extent) {
            return SequenceOutcome::Takeover;
        }
    }
    SequenceOutcome::FirstForPages
}

/// Per-command-list order of aliased RT uses: separates initial entry uses
/// (whose cross-list aliasing is resolved at submission in `prelude`) from
/// intra-list takeovers over overlapping tiles.
#[derive(Default)]
pub(crate) struct ListAliases {
    entry: Vec<(Arc<HostTexture>, bool)>,
    order: Vec<Arc<HostTexture>>,
}

impl ListAliases {
    pub(crate) fn clear(&mut self) {
        self.entry.clear();
        self.order.clear();
    }

    /// Records a use of `copy` in recording order. Returns `true` iff `copy`
    /// takes over overlapping tiles from a different active alias earlier in
    /// the same list.
    pub(crate) fn record_use(&mut self, copy: &Arc<HostTexture>, is_write: bool) -> bool {
        let key = Arc::as_ptr(copy) as usize;
        let Some(extent) = copy.alias_extent.as_ref() else {
            return false;
        };
        let outcome = classify_sequence_use(
            self.order.iter().filter_map(|prev| {
                prev.alias_extent.as_ref().map(|e| (Arc::as_ptr(prev) as usize, &e.inner))
            }),
            key,
            &extent.inner,
        );
        match outcome {
            SequenceOutcome::SameActive => false,
            SequenceOutcome::Takeover => {
                self.order.push(copy.clone());
                true
            }
            SequenceOutcome::FirstForPages => {
                self.entry.push((copy.clone(), is_write));
                self.order.push(copy.clone());
                false
            }
        }
    }

    pub(crate) fn entry(&self) -> &[(Arc<HostTexture>, bool)] {
        &self.entry
    }

    pub(crate) fn order(&self) -> &[Arc<HostTexture>] {
        &self.order
    }
}

#[derive(Default)]
struct State {
    /// `section_handle -> (chunk_idx -> 16 MiB Tier-2 ID3D12Heap)`.
    sections: HashMap<usize, HashMap<u32, HeapChunk>>,
    overflow: Option<OverflowPool>,
}

static STATE: LazyLock<Mutex<State>> = LazyLock::new(Default::default);

/// Releases all heap chunks backing `section` when the title frees it.
pub(crate) fn section_gone(section: usize) {
    OWNERS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove_section(section);
    let removed = {
        let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
        st.sections.remove(&section)
    };
    if let Some(chunks) = removed {
        let bytes = chunks.len() as u64 * CHUNK_BYTES;
        STATS[ST_PHYSICAL].fetch_sub(bytes, Ordering::Relaxed);
        crate::host::retire(chunks);
    }
}

fn create_tier2_heap(device: &ID3D12Device, size: u64) -> Option<ID3D12Heap> {
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: size,
        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
        Alignment: 0,
        // Tier 2: allows Color RT, Depth-Stencil, UAV, and SRV textures to alias
        // the exact same 64 KiB physical tiles.
        Flags: D3D12_HEAP_FLAG_NONE | crate::host::not_resident(),
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain heap creation.
    if let Err(e) = unsafe { device.CreateHeap(&desc, &mut heap) } {
        crate::residency::allocation_error(&e);
        tracing::warn!(error = %e, size_mb = size >> 20, "alias_rt: failed to create Tier-2 heap chunk");
        return None;
    }
    let heap = heap?;
    if let Err(e) = crate::host::resident(device, &heap).and_then(|()| crate::host::mapped(device)) {
        tracing::warn!(error = %e, "alias_rt: heap chunk failed residency");
        return None;
    }
    crate::host::name(&heap, || format!("aliased RT physical chunk ({} MiB)", size >> 20));
    Some(heap)
}

/// Ensures every chunk needed by `pages` exists and returns `(chunk_idx -> ID3D12Heap)`.
fn ensure_chunks(
    device: &ID3D12Device,
    section: usize,
    pages: &[u32],
) -> Option<HashMap<u32, ID3D12Heap>> {
    let mut needed: Vec<u32> = pages.iter().map(|&p| p / CHUNK_TILES).collect();
    needed.sort_unstable();
    needed.dedup();
    let mut out = HashMap::with_capacity(needed.len());
    let mut missing = Vec::new();
    {
        let st = STATE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(sec) = st.sections.get(&section) {
            for &c in &needed {
                if let Some(chunk) = sec.get(&c) {
                    out.insert(c, chunk.heap.clone());
                } else {
                    missing.push(c);
                }
            }
        } else {
            missing = needed;
        }
    }
    if missing.is_empty() {
        return Some(out);
    }
    // Create missing heaps outside the lock so residency waits don't block other threads.
    let mut created = Vec::with_capacity(missing.len());
    for c in missing {
        let heap = create_tier2_heap(device, CHUNK_BYTES)?;
        created.push((c, heap));
    }
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let sec = st.sections.entry(section).or_default();
    let mut added_bytes = 0u64;
    for (c, heap) in created {
        if let Some(existing) = sec.get(&c) {
            out.insert(c, existing.heap.clone());
        } else {
            out.insert(c, heap.clone());
            sec.insert(c, HeapChunk { heap });
            added_bytes += CHUNK_BYTES;
        }
    }
    drop(st);
    if added_bytes > 0 {
        STATS[ST_PHYSICAL].fetch_add(added_bytes, Ordering::Relaxed);
    }
    Some(out)
}

/// Allocates `count` non-aliased overflow tiles (for minor NVIDIA vs console pitch padding).
fn take_overflow_tiles(device: &ID3D12Device, count: usize) -> Option<Vec<(usize, ID3D12Heap, u32)>> {
    if count == 0 {
        return Some(Vec::new());
    }
    let mut out = Vec::with_capacity(count);
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let pool = st.overflow.get_or_insert_with(|| OverflowPool { heaps: Vec::new(), next_tile: OVERFLOW_CHUNK_TILES });
    for _ in 0..count {
        if pool.next_tile >= OVERFLOW_CHUNK_TILES {
            let heap = create_tier2_heap(device, u64::from(OVERFLOW_CHUNK_TILES) * TILE_BYTES)?;
            STATS[ST_PHYSICAL].fetch_add(u64::from(OVERFLOW_CHUNK_TILES) * TILE_BYTES, Ordering::Relaxed);
            pool.heaps.push(heap);
            pool.next_tile = 0;
        }
        let heap_idx = pool.heaps.len() - 1;
        let heap = pool.heaps[heap_idx].clone();
        out.push((heap_idx, heap, pool.next_tile));
        pool.next_tile += 1;
    }
    STATS[ST_OVERFLOW].fetch_add(count as u64, Ordering::Relaxed);
    Some(out)
}

#[derive(Clone)]
struct TileTarget {
    heap_key: usize,
    heap: ID3D12Heap,
    tile: u32,
}

/// Coalesces consecutive tile indices inside a single heap into `(start_tile, count)` runs.
fn coalesce_runs(tiles: &[u32]) -> Vec<(u32, u32)> {
    let mut runs: Vec<(u32, u32)> = Vec::new();
    for &t in tiles {
        match runs.last_mut() {
            Some(last) if last.0 + last.1 == t => last.1 += 1,
            _ => runs.push((t, 1)),
        }
    }
    runs
}

/// Attempts to create a reserved D3D12 texture in `D3D12_RESOURCE_STATE_COMMON`
/// backed by the exact physical-page heap tiles aliased by
/// `address..address+xbox_bytes`, along with its physical [`AliasExtent`].
/// Returns `None` to fall back cleanly to `CreateCommittedResource`.
pub(crate) fn try_create(
    host: &Host,
    desc: &D3D12_RESOURCE_DESC,
    clear: Option<&D3D12_CLEAR_VALUE>,
    address: usize,
    xbox_bytes: u64,
) -> Option<(ID3D12Resource, AliasExtent)> {
    if !on() || address == 0 || xbox_bytes < TILE_BYTES || desc.SampleDesc.Count > 1 {
        return None;
    }
    let (heap2, tiled_tier) = tiers(&host.device);
    if !heap2 || tiled_tier < D3D12_TILED_RESOURCES_TIER_2.0 {
        return None;
    }
    match desc.Dimension {
        D3D12_RESOURCE_DIMENSION_TEXTURE2D => {}
        D3D12_RESOURCE_DIMENSION_TEXTURE3D if tiled_tier >= D3D12_TILED_RESOURCES_TIER_3.0 => {}
        _ => return None,
    }
    let (section, section_bytes, pages) = crate::inplace::aliased_section_pages(address, xbox_bytes as usize)?;
    if section_bytes == 0 || section_bytes > MAX_SECTION_BYTES || pages.is_empty() {
        return None;
    }
    let mut d = *desc;
    d.Layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE;
    d.Alignment = 0;
    let mut texture: Option<ID3D12Resource> = None;
    // SAFETY: plain reserved resource creation in COMMON state with valid description and optional clear value.
    let made = unsafe {
        host.device.CreateReservedResource(
            &d,
            D3D12_RESOURCE_STATE_COMMON,
            clear.map(|c| c as *const D3D12_CLEAR_VALUE),
            &mut texture,
        )
    };
    if made.is_err() {
        STATS[ST_FALLBACK].fetch_add(1, Ordering::Relaxed);
        return None;
    }
    let texture = texture?;

    // Query resolved resource dimensions (handles `MipLevels == 0`) and subresource tile layout.
    // SAFETY: valid live reserved texture.
    let actual = unsafe { texture.GetDesc() };
    let mips = u32::from(actual.MipLevels.max(1));
    let slices = if actual.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        1
    } else {
        u32::from(actual.DepthOrArraySize.max(1))
    };
    let subresource_count = mips * slices;
    let mut total_tiles = 0u32;
    let mut packed = D3D12_PACKED_MIP_INFO::default();
    let mut tile_shape = D3D12_TILE_SHAPE::default();
    let mut num_sub = subresource_count;
    let mut tilings = vec![D3D12_SUBRESOURCE_TILING::default(); subresource_count as usize];
    // SAFETY: valid live reserved texture and properly sized output slice.
    unsafe {
        host.device.GetResourceTiling(
            &texture,
            Some(&mut total_tiles),
            Some(&mut packed),
            Some(&mut tile_shape),
            Some(&mut num_sub),
            0,
            tilings.as_mut_ptr(),
        );
    }
    if total_tiles == 0
        || num_sub != subresource_count
        || u32::from(packed.NumStandardMips) + u32::from(packed.NumPackedMips) != mips
    {
        STATS[ST_FALLBACK].fetch_add(1, Ordering::Relaxed);
        return None;
    }
    let total = total_tiles as usize;
    let overflow_needed = total.saturating_sub(pages.len());
    if overflow_needed > MAX_OVERFLOW_TILES {
        STATS[ST_FALLBACK].fetch_add(1, Ordering::Relaxed);
        tracing::debug!(
            total_tiles,
            xbox_pages = pages.len(),
            width = actual.Width,
            height = actual.Height,
            format = actual.Format.0,
            "alias_rt: tile count exceeds xbox pages by >32, falling back to committed"
        );
        return None;
    }
    let mapped_pages = &pages[..total.min(pages.len())];
    let chunks = ensure_chunks(&host.device, section, mapped_pages)?;
    let overflow = take_overflow_tiles(&host.device, overflow_needed)?;
    let mut targets: Vec<TileTarget> = Vec::with_capacity(total);
    let mut heaps: Vec<ID3D12Heap> = chunks.values().cloned().collect();
    let mut last_overflow_key = usize::MAX;
    for &p in mapped_pages {
        let c = p / CHUNK_TILES;
        let h = chunks.get(&c)?;
        targets.push(TileTarget { heap_key: c as usize, heap: h.clone(), tile: p % CHUNK_TILES });
    }
    for (heap_idx, h, tile) in overflow {
        let key = usize::MAX - heap_idx - 1;
        if key != last_overflow_key {
            heaps.push(h.clone());
            last_overflow_key = key;
        }
        targets.push(TileTarget { heap_key: key, heap: h, tile });
    }

    // Build per-subresource tile mapping commands (standard mips + optional packed tail).
    struct SubPlan {
        subresource: u32,
        w: u32,
        h: u32,
        packed: bool,
        start_tile: usize,
        count: usize,
    }
    let mut plans: Vec<SubPlan> = Vec::new();
    let mut cursor = 0usize;
    let std_mips = u32::from(packed.NumStandardMips);
    for slice in 0..slices {
        for mip in 0..std_mips.min(mips) {
            let sub = slice * mips + mip;
            let Some(t) = tilings.get(sub as usize) else {
                STATS[ST_FALLBACK].fetch_add(1, Ordering::Relaxed);
                return None;
            };
            let cnt = (t.WidthInTiles * u32::from(t.HeightInTiles) * u32::from(t.DepthInTiles)) as usize;
            if cnt > 0 && t.StartTileIndexInOverallResource != D3D12_PACKED_TILE {
                let start = t.StartTileIndexInOverallResource as usize;
                if start + cnt > total {
                    STATS[ST_FALLBACK].fetch_add(1, Ordering::Relaxed);
                    return None;
                }
                plans.push(SubPlan {
                    subresource: sub,
                    w: t.WidthInTiles.max(1),
                    h: u32::from(t.HeightInTiles).max(1),
                    packed: false,
                    start_tile: start,
                    count: cnt,
                });
                cursor = cursor.max(start + cnt);
            }
        }
        if packed.NumTilesForPackedMips > 0 && std_mips < mips {
            let sub = slice * mips + std_mips;
            let cnt = packed.NumTilesForPackedMips as usize;
            // For arrayed textures, each slice's packed tail sits right after its standard mips.
            let start = if slices == 1 {
                packed.StartTileIndexInOverallResource as usize
            } else {
                cursor
            };
            if start + cnt > total {
                STATS[ST_FALLBACK].fetch_add(1, Ordering::Relaxed);
                return None;
            }
            plans.push(SubPlan {
                subresource: sub,
                w: cnt as u32,
                h: 1,
                packed: true,
                start_tile: start,
                count: cnt,
            });
            cursor = cursor.max(start + cnt);
        }
    }
    if plans.is_empty() || plans.iter().map(|p| p.count).sum::<usize>() != total {
        STATS[ST_FALLBACK].fetch_add(1, Ordering::Relaxed);
        return None;
    }

    // Execute UpdateTileMappings synchronously on the dedicated COPY queue so
    // page-table entries are committed before any recording/direct queue touches `texture`.
    let mapped = crate::host::with_copy_queue_sync(&host.device, |queue| {
        for plan in &plans {
            let mut off = 0usize;
            while off < plan.count {
                let first = &targets[plan.start_tile + off];
                let key = first.heap_key;
                let mut span = 1usize;
                while off + span < plan.count && targets[plan.start_tile + off + span].heap_key == key {
                    span += 1;
                }
                let tile_indices: Vec<u32> = (0..span).map(|k| targets[plan.start_tile + off + k].tile).collect();
                let runs = coalesce_runs(&tile_indices);
                let flags = vec![D3D12_TILE_RANGE_FLAG_NONE; runs.len()];
                let starts: Vec<u32> = runs.iter().map(|r| r.0).collect();
                let counts: Vec<u32> = runs.iter().map(|r| r.1).collect();
                let (x, y, z) = if plan.packed {
                    (off as u32, 0, 0)
                } else {
                    let o = off as u32;
                    let wh = plan.w * plan.h;
                    (o % plan.w, (o / plan.w) % plan.h, o / wh)
                };
                let coord = D3D12_TILED_RESOURCE_COORDINATE {
                    X: x,
                    Y: y,
                    Z: z,
                    Subresource: plan.subresource,
                };
                let region = D3D12_TILE_REGION_SIZE {
                    NumTiles: span as u32,
                    UseBox: false.into(),
                    ..Default::default()
                };
                // SAFETY: live reserved texture, live Tier-2 heap chunk, valid coordinate and runs summing to `span`.
                unsafe {
                    queue.UpdateTileMappings(
                        &texture,
                        1,
                        Some(&raw const coord),
                        Some(&raw const region),
                        &first.heap,
                        runs.len() as u32,
                        Some(flags.as_ptr()),
                        Some(starts.as_ptr()),
                        Some(counts.as_ptr()),
                        D3D12_TILE_MAPPING_FLAG_NONE,
                    );
                }
                off += span;
            }
        }
    });
    if let Err(e) = mapped {
        tracing::warn!(error = %e, "alias_rt: UpdateTileMappings failed, falling back to committed");
        STATS[ST_FALLBACK].fetch_add(1, Ordering::Relaxed);
        return None;
    }

    let n = STATS[ST_COUNT].fetch_add(1, Ordering::Relaxed) + 1;
    let virt = STATS[ST_VIRTUAL].fetch_add(u64::from(total_tiles) * TILE_BYTES, Ordering::Relaxed)
        + u64::from(total_tiles) * TILE_BYTES;
    let phys = STATS[ST_PHYSICAL].load(Ordering::Relaxed);
    if n == 1 || n.is_power_of_two() || n.is_multiple_of(50) {
        tracing::info!(
            aliased_rts = n,
            virtual_mb = virt >> 20,
            physical_mb = phys >> 20,
            saved_mb = virt.saturating_sub(phys) >> 20,
            overflow_tiles = STATS[ST_OVERFLOW].load(Ordering::Relaxed),
            fallbacks = STATS[ST_FALLBACK].load(Ordering::Relaxed),
            "physical-page transient RT aliasing active"
        );
    }
    Some((texture, AliasExtent { inner: ExtentRanges::from_pages(section, mapped_pages), _heaps: heaps }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coalesce_runs_merges_contiguous_tile_ranges() {
        assert_eq!(coalesce_runs(&[]), vec![]);
        assert_eq!(coalesce_runs(&[5]), vec![(5, 1)]);
        assert_eq!(coalesce_runs(&[0, 1, 2, 10, 11, 3, 4]), vec![(0, 3), (10, 2), (3, 2)]);
        assert_eq!(coalesce_runs(&[7, 7, 8]), vec![(7, 1), (7, 2)]);
    }

    #[test]
    fn extent_ranges_merge_and_detect_overlap() {
        let a = ExtentRanges::from_pages(1, &[3, 1, 2, 2, 0]);
        assert_eq!(a.ranges, vec![(0, 4)]);

        let adjacent = ExtentRanges::from_pages(1, &[4, 5]);
        assert_eq!(adjacent.ranges, vec![(4, 6)]);
        assert!(!a.overlaps(&adjacent));
        assert!(!adjacent.overlaps(&a));

        let partial = ExtentRanges::from_pages(1, &[3, 4, 5]);
        assert!(a.overlaps(&partial));
        assert!(partial.overlaps(&a));

        let other_section = ExtentRanges::from_pages(2, &[0, 1, 2, 3]);
        assert!(!a.overlaps(&other_section));
    }

    #[test]
    fn list_sequence_tracks_entry_disjointness_and_intra_list_takeovers() {
        let rt_a = ExtentRanges::from_pages(1, &[0, 1, 2, 3]);
        let rt_mrt = ExtentRanges::from_pages(1, &[4, 5, 6, 7]);
        let rt_b = ExtentRanges::from_pages(1, &[0, 1, 2, 3]);
        let rt_c = ExtentRanges::from_pages(1, &[0, 1]);
        let rt_a2 = ExtentRanges::from_pages(1, &[2, 3]);

        let mut order: Vec<(usize, &ExtentRanges)> = Vec::new();
        let mut record = |key: usize, ext: &'static ExtentRanges| -> (SequenceOutcome, bool) {
            let outcome = classify_sequence_use(order.iter().copied(), key, ext);
            match outcome {
                SequenceOutcome::SameActive => (outcome, false),
                SequenceOutcome::Takeover => {
                    order.push((key, ext));
                    (outcome, true)
                }
                SequenceOutcome::FirstForPages => {
                    order.push((key, ext));
                    (outcome, false)
                }
            }
        };

        let rt_a: &'static ExtentRanges = Box::leak(Box::new(rt_a));
        let rt_mrt: &'static ExtentRanges = Box::leak(Box::new(rt_mrt));
        let rt_b: &'static ExtentRanges = Box::leak(Box::new(rt_b));
        let rt_c: &'static ExtentRanges = Box::leak(Box::new(rt_c));
        let rt_a2: &'static ExtentRanges = Box::leak(Box::new(rt_a2));

        // Disjoint MRT targets are both initial entries without intra-list takeover.
        assert_eq!(record(1, rt_a), (SequenceOutcome::FirstForPages, false));
        assert_eq!(record(2, rt_mrt), (SequenceOutcome::FirstForPages, false));

        // Same active target RT -> SRV -> RT does not trigger false takeover.
        assert_eq!(record(1, rt_a), (SequenceOutcome::SameActive, false));

        // Overlapping alias B takes over from A cleanly.
        assert_eq!(record(3, rt_b), (SequenceOutcome::Takeover, true));
        // B -> SRV -> B while active does not false-trigger takeover/discard.
        assert_eq!(record(3, rt_b), (SequenceOutcome::SameActive, false));

        // Ping-pong back to A after B triggers takeover on A.
        assert_eq!(record(1, rt_a), (SequenceOutcome::Takeover, true));

        // Partial overlap: C covers [0,2) then A2 covers [2,4) which still overlaps A[0,4).
        assert_eq!(record(4, rt_c), (SequenceOutcome::Takeover, true));
        assert_eq!(record(5, rt_a2), (SequenceOutcome::Takeover, true));
    }

    #[test]
    fn owner_table_distinguishes_cross_list_takeover_from_incremental_continuation() {
        let mut table = OwnerTable::default();
        let a = ExtentRanges::from_pages(10, &[0, 1, 2, 3]);
        let b_overlap = ExtentRanges::from_pages(10, &[2, 3, 4, 5]);
        let c_disjoint = ExtentRanges::from_pages(10, &[6, 7]);

        assert!(!table.check_takeover(&a, 100));
        table.set_owner(&a, 100);

        // Incremental rendering to the same resource across lists is NOT a takeover.
        assert!(!table.check_takeover(&a, 100));
        // Overlapping pages used by a different serial ARE a takeover.
        assert!(table.check_takeover(&b_overlap, 200));
        // Disjoint pages in the same section remain unowned.
        assert!(!table.check_takeover(&c_disjoint, 300));

        table.set_owner(&b_overlap, 200);
        // Pages [2,4) are now owned by 200, so returning to `a` triggers takeover.
        assert!(table.check_takeover(&a, 100));

        table.remove_section(10);
        assert!(!table.check_takeover(&a, 100));
    }

    #[test]
    fn aliased_reserved_rt_takeover_with_discard_reads_clean_pixels() {
        use windows::core::Interface;
        use windows::Win32::Foundation::CloseHandle;
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_SAMPLE_DESC,
        };
        use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};

        // SAFETY: self-contained D3D12 test exercising reserved Tier-2 aliasing + DiscardResource.
        unsafe {
            let mut device: Option<ID3D12Device> = None;
            if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).is_err() {
                return;
            }
            let Some(device) = device else { return };
            let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
            if device
                .CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS,
                    (&raw mut opts).cast(),
                    std::mem::size_of_val(&opts) as u32,
                )
                .is_err()
                || opts.ResourceHeapTier.0 < D3D12_RESOURCE_HEAP_TIER_2.0
                || opts.TiledResourcesTier.0 < D3D12_TILED_RESOURCES_TIER_2.0
            {
                return;
            }

            let rt_desc = |format| D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 256,
                Height: 256,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                ..Default::default()
            };
            let mut tex_a: Option<ID3D12Resource> = None;
            let mut tex_b: Option<ID3D12Resource> = None;
            device
                .CreateReservedResource(
                    &rt_desc(DXGI_FORMAT_R8G8B8A8_UNORM),
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut tex_a,
                )
                .expect("CreateReservedResource A");
            device
                .CreateReservedResource(
                    &rt_desc(DXGI_FORMAT_R16G16B16A16_FLOAT),
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut tex_b,
                )
                .expect("CreateReservedResource B");
            let tex_a = tex_a.unwrap();
            let tex_b = tex_b.unwrap();

            let mut tiles_a = 0u32;
            let mut tiles_b = 0u32;
            device.GetResourceTiling(&tex_a, Some(&mut tiles_a), None, None, None, 0, std::ptr::null_mut());
            device.GetResourceTiling(&tex_b, Some(&mut tiles_b), None, None, None, 0, std::ptr::null_mut());
            let heap_tiles = tiles_a.max(tiles_b);
            assert!(heap_tiles > 0);

            let heap_desc = D3D12_HEAP_DESC {
                SizeInBytes: u64::from(heap_tiles) * TILE_BYTES,
                Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                Alignment: 0,
                Flags: D3D12_HEAP_FLAG_NONE,
            };
            let mut heap: Option<ID3D12Heap> = None;
            device.CreateHeap(&heap_desc, &mut heap).expect("CreateHeap Tier-2");
            let heap = heap.unwrap();

            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .expect("CreateCommandQueue");
            let allocator: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("allocator");
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).expect("list");

            let map_linear = |tex: &ID3D12Resource, count: u32| {
                let coord = D3D12_TILED_RESOURCE_COORDINATE::default();
                let region = D3D12_TILE_REGION_SIZE { NumTiles: count, ..Default::default() };
                let flag = D3D12_TILE_RANGE_FLAG_NONE;
                let start = 0u32;
                queue.UpdateTileMappings(
                    tex,
                    1,
                    Some(&coord),
                    Some(&region),
                    &heap,
                    1,
                    Some(&flag),
                    Some(&start),
                    Some(&count),
                    D3D12_TILE_MAPPING_FLAG_NONE,
                );
            };
            map_linear(&tex_a, tiles_a);
            map_linear(&tex_b, tiles_b);

            let rtv_heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    NumDescriptors: 2,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                    NodeMask: 0,
                })
                .expect("RTV heap");
            let inc = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV) as usize;
            let rtv_a = rtv_heap.GetCPUDescriptorHandleForHeapStart();
            let rtv_b = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: rtv_a.ptr + inc };
            device.CreateRenderTargetView(&tex_a, None, rtv_a);
            device.CreateRenderTargetView(&tex_b, None, rtv_b);

            let desc_b = tex_b.GetDesc();
            let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
            let mut rb_bytes = 0u64;
            device.GetCopyableFootprints(&desc_b, 0, 1, 0, Some(&mut fp), None, None, Some(&mut rb_bytes));

            let mut readback: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: rb_bytes,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .expect("readback buffer");
            let readback = readback.unwrap();

            let trans = |res: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES| {
                D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                            pResource: std::mem::ManuallyDrop::new(Some(res.clone())),
                            Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                            StateBefore: before,
                            StateAfter: after,
                        }),
                    },
                }
            };
            let alias_after = |res: &ID3D12Resource| D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                        pResourceBefore: std::mem::ManuallyDrop::new(None),
                        pResourceAfter: std::mem::ManuallyDrop::new(Some(res.clone())),
                    }),
                },
            };

            // Activate & clear A -> retire A -> Aliasing + Transition + DiscardResource on B -> clear & copy B.
            list.ResourceBarrier(&[
                alias_after(&tex_a),
                trans(&tex_a, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_RENDER_TARGET),
            ]);
            list.DiscardResource(&tex_a, None);
            list.ClearRenderTargetView(rtv_a, &[1.0, 0.0, 1.0, 1.0], None);

            list.ResourceBarrier(&[trans(&tex_a, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COMMON)]);
            list.ResourceBarrier(&[
                alias_after(&tex_b),
                trans(&tex_b, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_RENDER_TARGET),
            ]);
            list.DiscardResource(&tex_b, None);
            list.ClearRenderTargetView(rtv_b, &[0.25, 0.5, 0.75, 1.0], None);
            list.ResourceBarrier(&[trans(&tex_b, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE)]);

            let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::ManuallyDrop::new(Some(readback.clone())),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp },
            };
            let src_loc = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::ManuallyDrop::new(Some(tex_b.clone())),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            list.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None);
            list.ResourceBarrier(&[trans(&tex_b, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON)]);
            list.Close().expect("list Close");

            let exec: ID3D12CommandList = list.cast().unwrap();
            queue.ExecuteCommandLists(&[Some(exec)]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
            let event = CreateEventW(None, false, false, None).expect("event");
            queue.Signal(&fence, 1).expect("Signal");
            if fence.GetCompletedValue() < 1 {
                fence.SetEventOnCompletion(1, event).expect("SetEventOnCompletion");
                WaitForSingleObject(event, INFINITE);
            }
            let _ = CloseHandle(event);

            let mut ptr = std::ptr::null_mut();
            let range = D3D12_RANGE { Begin: 0, End: rb_bytes as usize };
            readback.Map(0, Some(&range), Some(&mut ptr)).expect("Map");
            let pixels = std::slice::from_raw_parts(ptr.cast::<u16>(), 4);
            assert_eq!(pixels, &[0x3400, 0x3800, 0x3a00, 0x3c00]);
            readback.Unmap(0, None);
        }
    }
}
