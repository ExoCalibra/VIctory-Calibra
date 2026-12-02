//! Lock-free D3D12 per-pipeline and per-layer GPU timestamp profiler
//! (`VICTORY_CARD_METER=1`; off by default, zero overhead when off).
//!
//! Resolves the #1 blind spot identified across the multi-agent architecture
//! and performance audits: splits the GPU queue execution timeline into
//! **(a) title graphics/mesh/compute pipelines** (top 20 ranked by GPU `ms/frame`
//! every `VICTORY_CARD_METER_FRAMES`, default `600`) and **(b) synthetic
//! compatibility-layer GPU passes** (`[layer:card_compare]`,
//! `[layer:card_sync_rehash]`, `[layer:hwrt]`).
//!
//! Recording threads (`VICTORY_THIN` workers and the submit thread) claim slots
//! via a single `AtomicUsize` cursor + `AtomicU64` CAS with zero mutexes and
//! zero string formatting on the hot path.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_QUERY_HEAP_DESC, D3D12_QUERY_HEAP_TYPE_TIMESTAMP, D3D12_QUERY_TYPE_TIMESTAMP,
    ID3D12GraphicsCommandList, ID3D12QueryHeap, ID3D12Resource,
};

use crate::host::{Host, host};

/// Number of `(begin, end)` timestamp query pairs in the lock-free ring
/// (`65,536` pairs = `131,072` timestamps = `1 MiB` persistently mapped buffer,
/// holding ~10 heavy frames of 6,000+ draws/dispatches in flight simultaneously).
const PAIRS: usize = 65_536;

/// Sentinel written into mapped timestamp slots before GPU `ResolveQueryData`
/// overwrites them with 64-bit hardware ticks.
const UNRESOLVED: u64 = u64::MAX;

/// Slot reservation marker while a command list is between `begin` and `end`.
const RESERVED: u64 = u64::MAX;

const TAG_LAYER_CARD_COMPARE: u64 = 1;
const TAG_LAYER_CARD_SYNC_REHASH: u64 = 2;
const TAG_LAYER_HWRT: u64 = 3;
const TAG_PIPELINE_BIT: u64 = 1u64 << 32;

/// Identifies a GPU pass or title pipeline without allocating on the hot path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MeterKey {
    /// Title graphics/mesh/compute pipeline identified by [`crate::pipeline::meter_id`].
    Pipeline(u32),
    /// Post-submission `CARD_COMPARE` compute dispatches & UAV barriers.
    LayerCardCompare,
    /// Pre-submission `card_before` buffer uploads & hash/rehash dispatches.
    LayerCardSyncRehash,
    /// Hardware ray-tracing BLAS/TLAS acceleration structure builds/refits.
    LayerHwrt,
}

impl MeterKey {
    #[inline]
    pub(crate) fn encode(self) -> u64 {
        match self {
            MeterKey::Pipeline(id) => TAG_PIPELINE_BIT | u64::from(id),
            MeterKey::LayerCardCompare => TAG_LAYER_CARD_COMPARE,
            MeterKey::LayerCardSyncRehash => TAG_LAYER_CARD_SYNC_REHASH,
            MeterKey::LayerHwrt => TAG_LAYER_HWRT,
        }
    }
}

/// Active timestamp query pair opened on a command list.
pub(crate) struct Span {
    idx: u32,
    encoded_key: u64,
}

struct Meter {
    heap: ID3D12QueryHeap,
    buffer: ID3D12Resource,
    /// Persistently mapped `*mut u64` of length `2 * PAIRS`.
    back: usize,
    cursor: AtomicUsize,
    /// Monotonic cursor up to which `ResolveQueryData` has been recorded.
    resolved_cursor: AtomicUsize,
    /// `0` = free, `RESERVED` = recording, else encoded [`MeterKey`].
    slot_keys: Box<[AtomicU64]>,
    /// Frame number when the slot was claimed, used to reclaim slots from
    /// discarded/unsubmitted command lists after 180 frames.
    slot_frames: Box<[AtomicU64]>,
    dropped: AtomicU64,
}

// SAFETY: `ID3D12QueryHeap` and `ID3D12Resource` are free-threaded COM objects;
// each slot in `back` is accessed strictly according to `slot_keys` Acquire/Release
// state transitions.
unsafe impl Send for Meter {}
// SAFETY: as above.
unsafe impl Sync for Meter {}

static ENABLED: OnceLock<bool> = OnceLock::new();
static WINDOW_FRAMES: OnceLock<u64> = OnceLock::new();
static SAMPLE_EVERY: OnceLock<u64> = OnceLock::new();
static METER: OnceLock<Option<Meter>> = OnceLock::new();

#[derive(Default)]
struct HarvestState {
    started_frame: Option<u64>,
    sampled_frames: u64,
    accum: HashMap<u64, (u64, u64)>,
}

static HARVEST: Mutex<Option<HarvestState>> = Mutex::new(None);

/// Fast-path check whether `VICTORY_CARD_METER=1` is enabled.
#[inline]
pub(crate) fn on() -> bool {
    *ENABLED.get_or_init(|| std::env::var_os("VICTORY_CARD_METER").is_some_and(|v| v == "1"))
}

fn sample_every_frames() -> u64 {
    *SAMPLE_EVERY.get_or_init(|| {
        std::env::var("VICTORY_CARD_METER_EVERY")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&n| n >= 1)
            .unwrap_or(8)
    })
}

fn report_every_frames() -> u64 {
    *WINDOW_FRAMES.get_or_init(|| {
        std::env::var("VICTORY_CARD_METER_FRAMES")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&n| n >= 30)
            .unwrap_or(600)
    })
}

fn get() -> Option<&'static Meter> {
    if !on() {
        return None;
    }
    METER
        .get_or_init(|| {
            let h = host()?;
            match make_meter(h) {
                Ok(m) => {
                    tracing::info!(
                        pairs = PAIRS,
                        every_frames = report_every_frames(),
                        "card meter enabled: recording per-pipeline & synthetic-layer GPU timestamps (VICTORY_CARD_METER=1)"
                    );
                    Some(m)
                }
                Err(e) => {
                    tracing::warn!(error = %e, "VICTORY_CARD_METER=1 could not create D3D12 timestamp query heap");
                    None
                }
            }
        })
        .as_ref()
}

fn make_meter(h: &Host) -> windows::core::Result<Meter> {
    let bytes = (2 * PAIRS * size_of::<u64>()) as u64;
    let Some((buffer, back)) = h.shared_buffer_own(bytes) else {
        return Err(windows::core::Error::from(
            windows::Win32::Foundation::E_OUTOFMEMORY,
        ));
    };
    crate::host::name(&buffer, || "cardmeter timestamp readback".into());
    // SAFETY: `back` points to `bytes` of writable CPU-mapped memory; initialize
    // every u64 slot to `UNRESOLVED` (`0xFF..FF`).
    unsafe {
        std::ptr::write_bytes(back, 0xFF, bytes as usize);
    }
    let mut heap: Option<ID3D12QueryHeap> = None;
    // SAFETY: valid `D3D12_QUERY_HEAP_DESC` on a live `ID3D12Device`.
    unsafe {
        h.device.CreateQueryHeap(
            &D3D12_QUERY_HEAP_DESC {
                Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                Count: (2 * PAIRS) as u32,
                NodeMask: 0,
            },
            &mut heap,
        )?;
    }
    let heap = heap.ok_or_else(windows::core::Error::empty)?;
    let slot_keys: Vec<AtomicU64> = (0..PAIRS).map(|_| AtomicU64::new(0)).collect();
    let slot_frames: Vec<AtomicU64> = (0..PAIRS).map(|_| AtomicU64::new(0)).collect();
    Ok(Meter {
        heap,
        buffer,
        back: back as usize,
        cursor: AtomicUsize::new(0),
        resolved_cursor: AtomicUsize::new(0),
        slot_keys: slot_keys.into_boxed_slice(),
        slot_frames: slot_frames.into_boxed_slice(),
        dropped: AtomicU64::new(0),
    })
}

/// Opens a GPU timestamp bracket on `list` when `VICTORY_CARD_METER=1` is active.
#[inline]
pub(crate) fn begin(list: &ID3D12GraphicsCommandList, key: MeterKey) -> Option<Span> {
    if !on() {
        return None;
    }
    begin_slow(list, key)
}

#[cold]
fn begin_slow(list: &ID3D12GraphicsCommandList, key: MeterKey) -> Option<Span> {
    let encoded_key = key.encode();
    if encoded_key == 0 {
        return None;
    }
    let frame = crate::frame::current();
    let every = sample_every_frames();
    if every > 1 && !frame.is_multiple_of(every) {
        return None;
    }
    let meter = get()?;
    for _ in 0..4 {
        let idx = meter.cursor.fetch_add(1, Ordering::Relaxed) & (PAIRS - 1);
        if meter.slot_keys[idx]
            .compare_exchange(0, RESERVED, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            meter.slot_frames[idx].store(frame, Ordering::Relaxed);
            let base_ptr = meter.back as *mut u64;
            // SAFETY: exclusive ownership of `2 * idx` and `2 * idx + 1` while
            // `slot_keys[idx] == RESERVED`.
            unsafe {
                base_ptr.add(2 * idx).write_volatile(UNRESOLVED);
                base_ptr.add(2 * idx + 1).write_volatile(UNRESOLVED);
                list.EndQuery(&meter.heap, D3D12_QUERY_TYPE_TIMESTAMP, (2 * idx) as u32);
            }
            return Some(Span {
                idx: idx as u32,
                encoded_key,
            });
        }
    }
    meter.dropped.fetch_add(1, Ordering::Relaxed);
    None
}

/// Closes a GPU timestamp bracket opened by [`begin`] and resolves both timestamps
/// into the persistently mapped readback buffer.
#[inline]
pub(crate) fn end(list: &ID3D12GraphicsCommandList, span: Option<Span>) {
    if let Some(span) = span {
        end_slow(list, span);
    }
}

#[cold]
fn end_slow(list: &ID3D12GraphicsCommandList, span: Span) {
    let Some(meter) = get() else {
        return;
    };
    let q1 = 2 * span.idx + 1;
    // SAFETY: `list` is open on the caller thread and `q1` belongs exclusively
    // to `span`. `ResolveQueryData` is batched once per frame in `resolve_on`
    // instead of inline per draw (inline resolve caused ~6,500 WFI drains/frame).
    unsafe {
        list.EndQuery(&meter.heap, D3D12_QUERY_TYPE_TIMESTAMP, q1);
    }
    meter.slot_keys[span.idx as usize].store(span.encoded_key, Ordering::Release);
}

/// Records a single batched `ResolveQueryData` (at most 2 calls on ring wrap)
/// on the Direct-queue present list for all timestamp pairs claimed since the
/// last resolve.
#[inline]
pub(crate) fn resolve_on(list: &ID3D12GraphicsCommandList) {
    if !on() {
        return;
    }
    resolve_on_slow(list);
}

#[cold]
fn resolve_on_slow(list: &ID3D12GraphicsCommandList) {
    let Some(meter) = get() else {
        return;
    };
    let cur = meter.cursor.load(Ordering::Acquire);
    let prev = meter.resolved_cursor.swap(cur, Ordering::AcqRel);
    let delta = cur.wrapping_sub(prev);
    if delta == 0 {
        return;
    }
    let count = delta.min(PAIRS);
    let start_pair = prev & (PAIRS - 1);
    let first_pairs = count.min(PAIRS - start_pair);
    let second_pairs = count - first_pairs;
    // SAFETY: `list` is open on the Direct queue and `meter.buffer` holds `2 * PAIRS * 8` bytes.
    unsafe {
        let q_start = (2 * start_pair) as u32;
        let q_count = (2 * first_pairs) as u32;
        list.ResolveQueryData(
            &meter.heap,
            D3D12_QUERY_TYPE_TIMESTAMP,
            q_start,
            q_count,
            &meter.buffer,
            u64::from(q_start) * 8,
        );
        if second_pairs > 0 {
            list.ResolveQueryData(
                &meter.heap,
                D3D12_QUERY_TYPE_TIMESTAMP,
                0,
                (2 * second_pairs) as u32,
                &meter.buffer,
                0,
            );
        }
    }
}

/// Harvests resolved GPU timestamps once per presented frame and logs a ranked
/// GPU pass breakdown every `VICTORY_CARD_METER_FRAMES` frames (default `600`).
pub(crate) fn on_frame(h: &Host, frame: u64) {
    if !on() {
        return;
    }
    on_frame_slow(h, frame);
}

#[cold]
fn on_frame_slow(h: &Host, frame: u64) {
    let Some(meter) = get() else {
        return;
    };
    let Some(freq) = h.timestamp_frequency() else {
        return;
    };
    let mut guard = HARVEST.lock().unwrap_or_else(|e| e.into_inner());
    let state = guard.get_or_insert_with(HarvestState::default);
    let start_frame = *state.started_frame.get_or_insert(frame);
    let every = sample_every_frames();
    if every == 1 || frame.is_multiple_of(every) {
        state.sampled_frames = state.sampled_frames.saturating_add(1);
    }
    let base_ptr = meter.back as *mut u64;

    for idx in 0..PAIRS {
        let key = meter.slot_keys[idx].load(Ordering::Acquire);
        if key == 0 {
            continue;
        }
        if key == RESERVED {
            let born = meter.slot_frames[idx].load(Ordering::Relaxed);
            if frame.saturating_sub(born) > 180 {
                let _ = meter.slot_keys[idx].compare_exchange(
                    RESERVED,
                    0,
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                );
            }
            continue;
        }
        // SAFETY: `key` was published with `Release` after `ResolveQueryData` was
        // recorded; reading volatile u64 words observes `UNRESOLVED` until the GPU
        // finishes writing both timestamps.
        let (t0, t1) = unsafe {
            (
                base_ptr.add(2 * idx).read_volatile(),
                base_ptr.add(2 * idx + 1).read_volatile(),
            )
        };
        if t0 != UNRESOLVED && t1 != UNRESOLVED {
            let ticks = t1.saturating_sub(t0);
            let entry = state.accum.entry(key).or_insert((0, 0));
            entry.0 = entry.0.saturating_add(ticks);
            entry.1 = entry.1.saturating_add(1);
            // SAFETY: reset before releasing `slot_keys[idx]` back to `0`.
            unsafe {
                base_ptr.add(2 * idx).write_volatile(UNRESOLVED);
                base_ptr.add(2 * idx + 1).write_volatile(UNRESOLVED);
            }
            meter.slot_keys[idx].store(0, Ordering::Release);
        } else {
            let born = meter.slot_frames[idx].load(Ordering::Relaxed);
            if frame.saturating_sub(born) > 180 {
                meter.slot_keys[idx].store(0, Ordering::Release);
            }
        }
    }

    let elapsed_frames = frame.saturating_sub(start_frame);
    let window = report_every_frames();
    if elapsed_frames < window {
        return;
    }

    let frames_f = state.sampled_frames.max(1) as f64;
    let ms_per_tick = 1_000.0 / (freq as f64);
    let mut title_ticks = 0u64;
    let mut title_calls = 0u64;
    let mut compare_ticks = 0u64;
    let mut sync_ticks = 0u64;
    let mut hwrt_ticks = 0u64;
    let mut pipelines: Vec<(u32, u64, u64)> = Vec::new();

    for (&key, &(ticks, calls)) in &state.accum {
        if key & TAG_PIPELINE_BIT != 0 {
            title_ticks = title_ticks.saturating_add(ticks);
            title_calls = title_calls.saturating_add(calls);
            pipelines.push(((key & 0xffff_ffff) as u32, ticks, calls));
        } else {
            match key {
                TAG_LAYER_CARD_COMPARE => compare_ticks = compare_ticks.saturating_add(ticks),
                TAG_LAYER_CARD_SYNC_REHASH => sync_ticks = sync_ticks.saturating_add(ticks),
                TAG_LAYER_HWRT => hwrt_ticks = hwrt_ticks.saturating_add(ticks),
                _ => {}
            }
        }
    }

    pipelines.sort_unstable_by_key(|a| std::cmp::Reverse(a.1));
    let layer_ticks = compare_ticks
        .saturating_add(sync_ticks)
        .saturating_add(hwrt_ticks);
    let dropped = meter.dropped.swap(0, Ordering::Relaxed);

    let top_lines: Vec<String> = pipelines
        .iter()
        .take(20)
        .enumerate()
        .map(|(i, &(id, ticks, calls))| {
            let ms_f = (ticks as f64 * ms_per_tick) / frames_f;
            let calls_f = calls as f64 / frames_f;
            let label = crate::pipeline::meter_name(id);
            format!("#{:02} {ms_f:.2}ms ({calls_f:.1}/f) {label}", i + 1)
        })
        .collect();

    tracing::info!(
        frames = elapsed_frames,
        title_ms = format_args!("{:.2}", (title_ticks as f64 * ms_per_tick) / frames_f),
        title_calls_per_f = format_args!("{:.1}", title_calls as f64 / frames_f),
        layer_ms = format_args!("{:.2}", (layer_ticks as f64 * ms_per_tick) / frames_f),
        card_compare_ms = format_args!("{:.2}", (compare_ticks as f64 * ms_per_tick) / frames_f),
        card_sync_rehash_ms = format_args!("{:.2}", (sync_ticks as f64 * ms_per_tick) / frames_f),
        hwrt_build_ms = format_args!("{:.2}", (hwrt_ticks as f64 * ms_per_tick) / frames_f),
        dropped_spans = dropped,
        top20 = %top_lines.join(" | "),
        "card meter GPU pass breakdown (VICTORY_CARD_METER=1)"
    );

    state.accum.clear();
    state.sampled_frames = 0;
    state.started_frame = Some(frame);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn meter_keys_encode_disjoint_non_zero_tags() {
        let compare = MeterKey::LayerCardCompare.encode();
        let sync = MeterKey::LayerCardSyncRehash.encode();
        let hwrt = MeterKey::LayerHwrt.encode();
        let p0 = MeterKey::Pipeline(0).encode();
        let p42 = MeterKey::Pipeline(42).encode();
        for k in [compare, sync, hwrt, p0, p42] {
            assert_ne!(k, 0);
            assert_ne!(k, RESERVED);
        }
        assert_ne!(compare, sync);
        assert_ne!(sync, hwrt);
        assert_ne!(p0, p42);
        assert_eq!(p42 & !TAG_PIPELINE_BIT, 42);
    }
}
