//! Lazy on-demand GPU-owned memory (`VICTORY_GPU_OWNED=1`; off by default).
//!
//! Ported from `readmet3xt-lab/foxhound#283` (GPL-3.0-or-later), with added
//! `Deferred::clear`, `HostList::untouched`, and memory-unmap/buffer-release
//! cleanup hooks.
//!
//! Instead of eagerly hashing, comparing, fetching over PCIe, and merging
//! GPU-written VRAM ranges back into title memory after every submission,
//! full 64 KiB blocks written by shaders are marked `PAGE_NOACCESS` and left
//! resident on the card. If the title's CPU never reads a block (the common
//! case for GPU-only buffers), steady-state re-ownership costs zero syscalls,
//! zero GPU hash/compare passes, and zero PCIe readback traffic.
//!
//! If any CPU thread reads or writes a `GPU_OWNED` block, the vectored
//! exception handler ([`crate::watch`]) routes the fault to [`fault`], which:
//! 1. waits if the owning submission has not yet signaled its fence (`Pending`)
//!    or if another thread is already pulling the same block (`Pulling`);
//! 2. waits for the owning submission's main-queue fence to complete;
//! 3. copies just that 64 KiB block from VRAM (`Shadow::buffer`) into a
//!    persistently mapped 64 KiB readback buffer on a dedicated copy queue;
//! 4. restores `PAGE_READWRITE`, copies the fresh GPU bytes into title memory,
//!    notifies [`crate::watch`] (`landing` on read, `wrote` on write), and only
//!    then removes the block from the table and wakes any waiting threads.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex, OnceLock};

use windows::Win32::Foundation::{CloseHandle, HANDLE};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE_COPY, D3D12_COMMAND_QUEUE_DESC, D3D12_FENCE_FLAG_NONE,
    D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_READBACK, D3D12_RANGE,
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_STATE_COPY_DEST,
    D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12CommandAllocator, ID3D12CommandList,
    ID3D12CommandQueue, ID3D12Device, ID3D12Fence, ID3D12GraphicsCommandList, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::core::Interface;
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE,
    VirtualProtect, VirtualQuery,
};

use crate::shadow::Shadow;

/// Block granularity matching [`crate::watch`] (`64 KiB`).
pub(crate) const BLOCK: usize = 1 << 16;

/// Whether `VICTORY_GPU_OWNED=1` is enabled (off by default).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_GPU_OWNED").is_some_and(|v| v == "1"))
}

/// Minimum shadow size in bytes eligible for GPU ownership
/// (`VICTORY_GPU_OWNED_MIN_KB`, default 0: all carded shadows with at least
/// one interior 64 KiB block).
pub(crate) fn min_bytes() -> u64 {
    static MIN: OnceLock<u64> = OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("VICTORY_GPU_OWNED_MIN_KB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(0)
            << 10
    })
}

/// Fast-path count of currently tracked `GPU_OWNED` blocks. When zero, the VEH
/// handler returns in one atomic load without acquiring any lock.
static OWNED_COUNT: AtomicU64 = AtomicU64::new(0);

/// Lock-free ring of blocks recently restored to `PAGE_READWRITE` by a pull or
/// unreserve, so a sibling thread that trapped into VEH on the same
/// `PAGE_NOACCESS` block just nanoseconds before removal still resumes cleanly.
const RECENT_LEN: usize = 64;
static RECENT_BLOCKS: [AtomicUsize; RECENT_LEN] = [const { AtomicUsize::new(0) }; RECENT_LEN];
static RECENT_HEAD: AtomicUsize = AtomicUsize::new(0);

#[inline]
fn note_restored(block: usize) {
    let idx = RECENT_HEAD.fetch_add(1, Ordering::Relaxed) & (RECENT_LEN - 1);
    RECENT_BLOCKS[idx].store(block, Ordering::Release);
}

#[inline]
fn was_recently_restored(block: usize, at: usize) -> bool {
    if block == 0 || RECENT_HEAD.load(Ordering::Acquire) == 0 {
        return false;
    }
    if !RECENT_BLOCKS
        .iter()
        .any(|slot| slot.load(Ordering::Acquire) == block)
    {
        return false;
    }
    let mut info = std::mem::MaybeUninit::<MEMORY_BASIC_INFORMATION>::uninit();
    // SAFETY: valid `VirtualQuery` of `at`.
    let n = unsafe { VirtualQuery(at as *const _, info.as_mut_ptr(), size_of::<MEMORY_BASIC_INFORMATION>()) };
    if n == 0 {
        return false;
    }
    // SAFETY: `VirtualQuery` succeeded and populated `info`.
    let info = unsafe { info.assume_init() };
    info.State == MEM_COMMIT && matches!(info.Protect, PAGE_READWRITE | PAGE_READONLY)
}

/// Telemetry counters: `[claimed_blocks, steady_reclaims, pulls, pull_us, bytes_saved]`.
pub(crate) static STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Whether any 64 KiB block is currently GPU-owned.
#[inline]
pub(crate) fn active() -> bool {
    OWNED_COUNT.load(Ordering::Acquire) != 0
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    /// Reserved before `ExecuteCommandLists` / `Signal`; faulting threads wait
    /// until [`ReserveGuard::publish`] provides the signaled fence value.
    Pending(u64),
    /// Submission has been signaled on the main queue with `fence`.
    Ready { fence: u64 },
    /// A faulting thread is currently pulling this block from VRAM and copying
    /// it into title memory; other faulting threads wait on [`COND`].
    Pulling,
}

struct Entry {
    shadow: Arc<Shadow>,
    shadow_ptr: usize,
    offset: u64,
    state: State,
}

struct Table {
    next_token: u64,
    blocks: HashMap<usize, Entry>,
}

impl Table {
    fn new() -> Self {
        Self {
            next_token: 1,
            blocks: HashMap::new(),
        }
    }
}

static TABLE: LazyLock<Mutex<Table>> = LazyLock::new(|| Mutex::new(Table::new()));
static COND: Condvar = Condvar::new();

/// RAII reservation of `GPU_OWNED` blocks for a submission in flight.
///
/// [`ReserveGuard::publish`] must be called strictly **after** the submission's
/// `queue.Signal(&fence, fence_value)` succeeds. If the guard is dropped
/// without `publish` (e.g., on an early return or error), all pending blocks
/// reserved by this token are restored to `PAGE_READWRITE` and any waiting
/// faulting threads are woken so no deadlock can occur.
pub(crate) struct ReserveGuard {
    token: u64,
    blocks: Vec<usize>,
    published: bool,
}

impl ReserveGuard {
    /// Publishes the signaled `fence` for all blocks still pending under this
    /// reservation and wakes any CPU thread waiting on them.
    pub(crate) fn publish(mut self, fence: u64) {
        self.published = true;
        if self.blocks.is_empty() {
            return;
        }
        let mut table = TABLE.lock().unwrap_or_else(|e| e.into_inner());
        for &block in &self.blocks {
            if let Some(entry) = table.blocks.get_mut(&block)
                && entry.state == State::Pending(self.token)
            {
                entry.state = State::Ready { fence };
            }
        }
        drop(table);
        COND.notify_all();
    }
}

impl Drop for ReserveGuard {
    fn drop(&mut self) {
        if self.published || self.blocks.is_empty() {
            return;
        }
        let mut table = TABLE.lock().unwrap_or_else(|e| e.into_inner());
        let mut removed = 0u64;
        for &block in &self.blocks {
            if table
                .blocks
                .get(&block)
                .is_some_and(|e| e.state == State::Pending(self.token))
            {
                table.blocks.remove(&block);
                removed += 1;
                let mut old = 0u32;
                // SAFETY: `block * BLOCK` was protected by `reserve` with
                // `PAGE_NOACCESS`; restoring `PAGE_READWRITE` unblocks waiters.
                unsafe {
                    VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READWRITE, &mut old);
                }
                note_restored(block);
            }
        }
        if removed != 0 {
            OWNED_COUNT.fetch_sub(removed, Ordering::Release);
        }
        drop(table);
        COND.notify_all();
    }
}

/// Computes the interior 64 KiB block range `[first_block, end_block)` that
/// lies completely inside both `[addr, addr + len)` and the shadow's span
/// `[shadow_start, shadow_start + shadow_len)`.
pub(crate) fn interior_blocks(
    shadow_start: u64,
    shadow_len: u64,
    addr: usize,
    len: usize,
) -> (usize, usize) {
    let s_lo = shadow_start as usize;
    let s_hi = (shadow_start + shadow_len) as usize;
    let lo = addr.max(s_lo);
    let hi = addr.saturating_add(len).min(s_hi);
    if lo >= hi {
        return (0, 0);
    }
    let first = lo.div_ceil(BLOCK);
    let end = hi / BLOCK;
    if first >= end { (0, 0) } else { (first, end) }
}

/// Reserves all interior 64 KiB blocks of `writes` as `Pending` and protects
/// newly claimed blocks with `PAGE_NOACCESS`.
///
/// Blocks already owned by the GPU are updated in place without a
/// `VirtualProtect` syscall (zero-syscall steady state).
pub(crate) fn reserve(writes: &[(Arc<Shadow>, usize, usize)]) -> ReserveGuard {
    if writes.is_empty() {
        return ReserveGuard {
            token: 0,
            blocks: Vec::new(),
            published: true,
        };
    }
    let mut table = TABLE.lock().unwrap_or_else(|e| e.into_inner());
    let token = table.next_token;
    table.next_token = table.next_token.wrapping_add(1).max(1);
    let mut reserved = Vec::new();
    let mut newly_claimed = 0u64;
    let mut steady_reclaims = 0u64;

    for (shadow, addr, len) in writes {
        let (s_start, s_len) = shadow.span();
        let (first, end) = interior_blocks(s_start, s_len, *addr, *len);
        let shadow_ptr = Arc::as_ptr(shadow) as usize;
        for block in first..end {
            // Wait if another thread is currently pulling this block so we
            // never race its `VirtualProtect` + `copy_nonoverlapping`.
            while table
                .blocks
                .get(&block)
                .is_some_and(|e| e.state == State::Pulling)
            {
                table = COND.wait(table).unwrap_or_else(|e| e.into_inner());
            }
            let offset = (block * BLOCK) as u64 - s_start;
            if let Some(entry) = table.blocks.get_mut(&block) {
                // Already `PAGE_NOACCESS`: zero-syscall steady-state reclaim.
                entry.shadow = shadow.clone();
                entry.shadow_ptr = shadow_ptr;
                entry.offset = offset;
                entry.state = State::Pending(token);
                reserved.push(block);
                steady_reclaims += 1;
                continue;
            }
            let mut old = 0u32;
            // SAFETY: `block * BLOCK..block * BLOCK + BLOCK` lies inside the
            // title's mapped shadow span; if the OS reports an unexpected
            // protection we immediately restore it and skip GPU ownership.
            let ok = unsafe {
                VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_NOACCESS, &mut old) != 0
            };
            if !ok {
                continue;
            }
            if !matches!(old, PAGE_READWRITE | PAGE_READONLY | PAGE_NOACCESS) {
                // SAFETY: restore unexpected original protection untouched.
                unsafe {
                    VirtualProtect((block * BLOCK) as *const _, BLOCK, old, &mut old);
                }
                continue;
            }
            table.blocks.insert(
                block,
                Entry {
                    shadow: shadow.clone(),
                    shadow_ptr,
                    offset,
                    state: State::Pending(token),
                },
            );
            reserved.push(block);
            newly_claimed += 1;
        }
    }

    if newly_claimed != 0 {
        OWNED_COUNT.fetch_add(newly_claimed, Ordering::Release);
        STATS[0].fetch_add(newly_claimed, Ordering::Relaxed);
    }
    if steady_reclaims != 0 {
        STATS[1].fetch_add(steady_reclaims, Ordering::Relaxed);
    }
    let total = newly_claimed + steady_reclaims;
    if total != 0 {
        STATS[4].fetch_add(total * BLOCK as u64, Ordering::Relaxed);
    }
    ReserveGuard {
        token,
        blocks: reserved,
        published: false,
    }
}

/// Returns `true` if `block` is currently GPU-owned by `shadow_ptr` (so that
/// shadow's refresh path can skip it without triggering a false readback).
pub(crate) fn owns_block_for(block: usize, shadow_ptr: usize) -> bool {
    if !active() {
        return false;
    }
    let table = TABLE.lock().unwrap_or_else(|e| e.into_inner());
    table
        .blocks
        .get(&block)
        .is_some_and(|e| e.shadow_ptr == shadow_ptr)
}

/// Releases any `GPU_OWNED` blocks overlapping `[start, start + len)` (e.g.
/// when title memory is unmapped/remapped or a buffer is torn down), restoring
/// `PAGE_READWRITE`.
pub(crate) fn release_range(start: usize, len: usize) {
    if !active() || len == 0 {
        return;
    }
    let first = start / BLOCK;
    let end = start.saturating_add(len).div_ceil(BLOCK);
    let mut table = TABLE.lock().unwrap_or_else(|e| e.into_inner());
    let mut removed = 0u64;
    for block in first..end {
        while table
            .blocks
            .get(&block)
            .is_some_and(|e| e.state == State::Pulling)
        {
            table = COND.wait(table).unwrap_or_else(|e| e.into_inner());
        }
        if table.blocks.remove(&block).is_some() {
            removed += 1;
            let mut old = 0u32;
            // SAFETY: restores protection on a block we marked `PAGE_NOACCESS`.
            unsafe {
                VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READWRITE, &mut old);
            }
            note_restored(block);
        }
    }
    if removed != 0 {
        OWNED_COUNT.fetch_sub(removed, Ordering::Release);
    }
    drop(table);
    COND.notify_all();
}

/// Dedicated on-demand 64 KiB VRAM→CPU readback engine.
struct Puller {
    queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    readback: ID3D12Resource,
    mapped: *const u8,
    fence: ID3D12Fence,
    fence_val: u64,
    pull_event: HANDLE,
    main_fence: ID3D12Fence,
    main_event: HANDLE,
}

// SAFETY: `Puller` is always accessed exclusively behind `PULLER: Mutex<...>`,
// and all D3D12 COM objects and Win32 events are thread-safe to use from any
// thread under mutual exclusion.
unsafe impl Send for Puller {}

impl Drop for Puller {
    fn drop(&mut self) {
        // SAFETY: events were created by `CreateEventW` in `Puller::new`.
        unsafe {
            let _ = CloseHandle(self.pull_event);
            let _ = CloseHandle(self.main_event);
        }
    }
}

impl Puller {
    fn new(
        device: &ID3D12Device,
        fallback_queue: &ID3D12CommandQueue,
        main_fence: &ID3D12Fence,
    ) -> Option<Self> {
        let copy_desc = D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_COPY,
            ..Default::default()
        };
        // SAFETY: valid D3D12 device and descriptors.
        let (queue, list_type) = unsafe {
            match device.CreateCommandQueue::<ID3D12CommandQueue>(&copy_desc) {
                Ok(q) => (q, D3D12_COMMAND_LIST_TYPE_COPY),
                Err(_) => (fallback_queue.clone(), fallback_queue.GetDesc().Type),
            }
        };
        // SAFETY: valid device and command list type.
        let allocator: ID3D12CommandAllocator =
            unsafe { device.CreateCommandAllocator(list_type).ok()? };
        // SAFETY: valid device, list type, and allocator.
        let list: ID3D12GraphicsCommandList =
            unsafe { device.CreateCommandList(0, list_type, &allocator, None).ok()? };
        // SAFETY: freshly created command list is open and must be closed before first Reset.
        unsafe { list.Close().ok()? };

        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: BLOCK as u64,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: valid readback buffer creation.
        unsafe {
            device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .ok()?;
        }
        let readback = readback?;
        let mut mapped = std::ptr::null_mut();
        // SAFETY: persistently mapping a `D3D12_HEAP_TYPE_READBACK` buffer.
        unsafe {
            readback.Map(0, None, Some(&mut mapped)).ok()?;
        }
        // SAFETY: valid fence and Win32 events.
        let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()? };
        let pull_event = unsafe { CreateEventW(None, false, false, None).ok()? };
        let main_event = unsafe { CreateEventW(None, false, false, None).ok()? };
        Some(Self {
            queue,
            allocator,
            list,
            readback,
            mapped: mapped.cast::<u8>().cast_const(),
            fence,
            fence_val: 0,
            pull_event,
            main_fence: main_fence.clone(),
            main_event,
        })
    }

    /// Waits for `main_fence >= target_fence`, then copies `BLOCK` bytes from
    /// `src` at `src_offset` into `dst_title` (caller must have already made
    /// `dst_title` writable).
    fn pull_block(
        &mut self,
        src: &ID3D12Resource,
        src_offset: u64,
        target_fence: u64,
        dst_title: *mut u8,
    ) -> bool {
        // SAFETY: `main_fence` and `main_event` are valid; `self` is behind `PULLER` mutex.
        unsafe {
            if self.main_fence.GetCompletedValue() < target_fence {
                if self
                    .main_fence
                    .SetEventOnCompletion(target_fence, self.main_event)
                    .is_err()
                {
                    return false;
                }
                WaitForSingleObject(self.main_event, INFINITE);
            }
            if self.allocator.Reset().is_err() {
                return false;
            }
            if self.list.Reset(&self.allocator, None).is_err() {
                return false;
            }
            self.list
                .CopyBufferRegion(&self.readback, 0, src, src_offset, BLOCK as u64);
            if self.list.Close().is_err() {
                return false;
            }
            let Ok(cmd) = self.list.cast::<ID3D12CommandList>() else {
                return false;
            };
            self.queue.ExecuteCommandLists(&[Some(cmd)]);
            self.fence_val += 1;
            if self.queue.Signal(&self.fence, self.fence_val).is_err() {
                return false;
            }
            if self
                .fence
                .SetEventOnCompletion(self.fence_val, self.pull_event)
                .is_err()
            {
                return false;
            }
            WaitForSingleObject(self.pull_event, INFINITE);
            // Invalidate CPU cache for the readback range before copying.
            let _ = self.readback.Map(
                0,
                Some(&D3D12_RANGE {
                    Begin: 0,
                    End: BLOCK,
                }),
                None,
            );
            std::ptr::copy_nonoverlapping(self.mapped, dst_title, BLOCK);
        }
        true
    }
}

static PULLER: Mutex<Option<Puller>> = Mutex::new(None);

fn with_puller<R>(f: impl FnOnce(&mut Puller) -> R) -> Option<R> {
    let mut guard = PULLER.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        let host = crate::host::host()?;
        let (queue, fence) = host.main_queue_and_fence();
        *guard = Puller::new(&host.device, queue, fence);
    }
    guard.as_mut().map(f)
}

/// VEH entry point for `EXCEPTION_ACCESS_VIOLATION` on a `GPU_OWNED` block.
///
/// Returns `true` if `at` belonged to a `GPU_OWNED` block and has been pulled
/// back to title memory (`EXCEPTION_CONTINUE_EXECUTION`); returns `false`
/// immediately if `at` is not GPU-owned.
pub(crate) fn fault(at: usize, is_write: bool) -> bool {
    let block = at / BLOCK;
    if !active() {
        return was_recently_restored(block, at);
    }
    let (shadow, offset, fence) = {
        let mut table = TABLE.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            let Some(entry) = table.blocks.get_mut(&block) else {
                drop(table);
                return was_recently_restored(block, at);
            };
            match entry.state {
                State::Pending(_) => {
                    table = COND.wait(table).unwrap_or_else(|e| e.into_inner());
                }
                State::Pulling => {
                    table = COND.wait(table).unwrap_or_else(|e| e.into_inner());
                    // Once the pulling thread completes, the block has been
                    // removed and restored to `PAGE_READWRITE`.
                    if !table.blocks.contains_key(&block) {
                        return true;
                    }
                }
                State::Ready { fence } => {
                    let shadow = entry.shadow.clone();
                    let offset = entry.offset;
                    entry.state = State::Pulling;
                    break (shadow, offset, fence);
                }
            }
        }
    };

    let started = std::time::Instant::now();
    let block_addr = block * BLOCK;
    let mut old = 0u32;
    // SAFETY: `block_addr..block_addr + BLOCK` was protected by `reserve` with
    // `PAGE_NOACCESS`; restoring `PAGE_READWRITE` allows `pull_block` to copy
    // the fresh GPU bytes into title memory. Other threads faulting this block
    // remain parked on `State::Pulling` until we finish copying below.
    unsafe {
        VirtualProtect(block_addr as *const _, BLOCK, PAGE_READWRITE, &mut old);
    }
    let _pulled = with_puller(|p| {
        p.pull_block(&shadow.buffer, offset, fence, block_addr as *mut u8)
    });
    if is_write {
        crate::watch::wrote(block_addr, BLOCK);
    } else {
        crate::watch::landing(block_addr, BLOCK);
    }

    // Remove the block strictly AFTER `copy_nonoverlapping` has completed so
    // parked waiters never observe stale bytes.
    note_restored(block);
    let mut table = TABLE.lock().unwrap_or_else(|e| e.into_inner());
    if table.blocks.remove(&block).is_some() {
        OWNED_COUNT.fetch_sub(1, Ordering::Release);
    }
    drop(table);
    COND.notify_all();

    STATS[2].fetch_add(1, Ordering::Relaxed);
    STATS[3].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_HEAP_TYPE_UPLOAD,
        D3D12_RESOURCE_STATE_GENERIC_READ,
    };
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, VirtualAlloc, VirtualFree};

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    struct TitleMem {
        ptr: *mut u8,
        len: usize,
    }

    // SAFETY: exclusive ownership of a `VirtualAlloc` region used in tests.
    unsafe impl Send for TitleMem {}
    unsafe impl Sync for TitleMem {}

    impl TitleMem {
        fn new(len: usize) -> Self {
            // SAFETY: allocates a fresh `PAGE_READWRITE` 64 KiB-aligned region.
            let ptr = unsafe {
                VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
            } as *mut u8;
            assert!(!ptr.is_null(), "VirtualAlloc failed");
            assert_eq!(ptr as usize % BLOCK, 0);
            Self { ptr, len }
        }

        fn addr(&self) -> usize {
            self.ptr as usize
        }
    }

    impl Drop for TitleMem {
        fn drop(&mut self) {
            release_range(self.addr(), self.len);
            // SAFETY: frees the `VirtualAlloc` region.
            unsafe {
                VirtualFree(self.ptr.cast(), 0, MEM_RELEASE);
            }
        }
    }

    /// Uploads `bytes` into `shadow.buffer` at `offset` on `host.queue` and
    /// signals `host.fence` with a fresh fence value.
    fn gpu_write_shadow(
        host: &crate::host::Host,
        shadow: &Shadow,
        offset: u64,
        bytes: &[u8],
    ) -> u64 {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_UPLOAD,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes.len() as u64,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut upload: Option<ID3D12Resource> = None;
        // SAFETY: valid upload resource creation and copy.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    None,
                    &mut upload,
                )
                .unwrap();
            let upload = upload.unwrap();
            let mut ptr = std::ptr::null_mut();
            upload.Map(0, None, Some(&mut ptr)).unwrap();
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.cast::<u8>(), bytes.len());
            upload.Unmap(0, None);

            let alloc: ID3D12CommandAllocator = host
                .device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .unwrap();
            let list: ID3D12GraphicsCommandList = host
                .device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                .unwrap();
            list.CopyBufferRegion(&shadow.buffer, offset, &upload, 0, bytes.len() as u64);
            list.Close().unwrap();
            let (queue, fence) = host.main_queue_and_fence();
            let cmd = list.cast::<ID3D12CommandList>().unwrap();
            queue.ExecuteCommandLists(&[Some(cmd)]);
            let next = fence.GetCompletedValue().max(10_000) + 1;
            queue.Signal(fence, next).unwrap();
            // Keep upload/alloc/list alive until GPU completes copy.
            let ev = CreateEventW(None, false, false, None).unwrap();
            fence.SetEventOnCompletion(next, ev).unwrap();
            WaitForSingleObject(ev, INFINITE);
            let _ = CloseHandle(ev);
            next
        }
    }

    #[test]
    fn gpu_owned_read_and_mixed_write_faults_pull_exact_gpu_bytes() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        crate::watch::install();
        let Some(host) = crate::host::host() else {
            eprintln!("no D3D12 host device; skipped");
            return;
        };
        let mem = TitleMem::new(2 * BLOCK);
        // SAFETY: `mem` is valid for `2 * BLOCK` bytes.
        unsafe {
            std::ptr::write_bytes(mem.ptr, 0x11, 2 * BLOCK);
        }
        let Some(shadow) = Shadow::for_gpu_owned_test(&host.device, mem.addr() as u64, (2 * BLOCK) as u64)
        else {
            eprintln!("shadow creation failed; skipped");
            return;
        };

        // GPU writes 0xA5 into block 0, 0x5A into block 1.
        let mut pattern = vec![0xA5u8; BLOCK];
        pattern.extend(std::iter::repeat_n(0x5Au8, BLOCK));
        let guard = reserve(&[(shadow.clone(), mem.addr(), 2 * BLOCK)]);
        let fence = gpu_write_shadow(host, &shadow, 0, &pattern);
        guard.publish(fence);
        assert!(owns_block_for(mem.addr() / BLOCK, Arc::as_ptr(&shadow) as usize));
        assert!(owns_block_for(
            mem.addr() / BLOCK + 1,
            Arc::as_ptr(&shadow) as usize
        ));

        // 1. CPU read fault on block 0 must pull exact 0xA5 bytes from VRAM.
        // SAFETY: VEH intercepts `PAGE_NOACCESS`, pulls from VRAM, and resumes.
        let b0 = unsafe { std::slice::from_raw_parts(mem.ptr, BLOCK) };
        assert!(b0.iter().all(|&b| b == 0xA5), "block 0 read mismatch");
        assert!(!owns_block_for(mem.addr() / BLOCK, Arc::as_ptr(&shadow) as usize));
        // Block 1 was never touched and must still stay GPU-owned!
        assert!(owns_block_for(
            mem.addr() / BLOCK + 1,
            Arc::as_ptr(&shadow) as usize
        ));

        // 2. CPU write fault to the second half of block 1 must pull 0x5A
        // first so the first half of block 1 is NOT clobbered!
        // SAFETY: VEH intercepts write fault, pulls 0x5A, then lets write land.
        unsafe {
            std::ptr::write_volatile(mem.ptr.add(BLOCK + 32_768), 0xEE);
        }
        // SAFETY: block 1 is now `PAGE_READWRITE`.
        let b1 = unsafe { std::slice::from_raw_parts(mem.ptr.add(BLOCK), BLOCK) };
        assert!(b1[..32_768].iter().all(|&b| b == 0x5A));
        assert_eq!(b1[32_768], 0xEE);
        assert!(b1[32_769..].iter().all(|&b| b == 0x5A));
    }

    #[test]
    fn gpu_owned_concurrent_threads_and_pending_publish_stress() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        crate::watch::install();
        let Some(host) = crate::host::host() else {
            eprintln!("no D3D12 host device; skipped");
            return;
        };
        const THREADS: usize = 8;
        const ROUNDS: usize = 30;
        let mem = Arc::new(TitleMem::new(BLOCK));
        let Some(shadow) = Shadow::for_gpu_owned_test(&host.device, mem.addr() as u64, BLOCK as u64) else {
            eprintln!("shadow creation failed; skipped");
            return;
        };

        for round in 0..ROUNDS {
            let expected = (round as u8).wrapping_mul(37).wrapping_add(1);
            let pattern = vec![expected; BLOCK];
            let guard = reserve(&[(shadow.clone(), mem.addr(), BLOCK)]);
            let barrier = Arc::new(Barrier::new(THREADS + 1));

            std::thread::scope(|s| {
                for tid in 0..THREADS {
                    let mem = mem.clone();
                    let barrier = barrier.clone();
                    s.spawn(move || {
                        barrier.wait();
                        let off = (tid * 4096) % BLOCK;
                        // SAFETY: VEH waits on `Pending` / `Pulling` and pulls fresh bytes.
                        let v = unsafe { std::ptr::read_volatile(mem.ptr.add(off)) };
                        assert_eq!(v, expected, "round {round} tid {tid} observed stale byte");
                    });
                }
                // Release all 8 reader threads BEFORE `publish` so they hit `Pending`!
                barrier.wait();
                let fence = gpu_write_shadow(host, &shadow, 0, &pattern);
                guard.publish(fence);
            });
        }
    }

    #[test]
    fn gpu_owned_abort_unreserves_without_deadlock() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        crate::watch::install();
        let Some(host) = crate::host::host() else {
            eprintln!("no D3D12 host device; skipped");
            return;
        };
        let mem = Arc::new(TitleMem::new(BLOCK));
        // SAFETY: valid region.
        unsafe {
            std::ptr::write_bytes(mem.ptr, 0x77, BLOCK);
        }
        let Some(shadow) = Shadow::for_gpu_owned_test(&host.device, mem.addr() as u64, BLOCK as u64) else {
            eprintln!("shadow creation failed; skipped");
            return;
        };
        let guard = reserve(&[(shadow.clone(), mem.addr(), BLOCK)]);
        let barrier = Arc::new(Barrier::new(2));
        let reader_mem = mem.clone();
        let reader_bar = barrier.clone();
        let handle = std::thread::spawn(move || {
            reader_bar.wait();
            // SAFETY: faults `Pending`, wakes when `guard` drops, reads 0x77.
            unsafe { std::ptr::read_volatile(reader_mem.ptr) }
        });
        barrier.wait();
        std::thread::sleep(std::time::Duration::from_millis(2));
        drop(guard);
        assert_eq!(handle.join().unwrap(), 0x77);
        assert!(!owns_block_for(mem.addr() / BLOCK, Arc::as_ptr(&shadow) as usize));
    }

    /// Live D3D12 benchmark comparing Eager Full Readback vs `VICTORY_GPU_OWNED=1`
    /// on 64 MiB/frame of GPU-written VRAM buffers with a 0.3% CPU readback rate.
    ///
    /// Run with:
    /// `cargo test --release --locked -p victory-gpu -- gpu_owned_rtx_benchmark --ignored --nocapture`
    #[test]
    #[ignore]
    fn gpu_owned_rtx_benchmark() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        crate::watch::install();
        let Some(host) = crate::host::host() else {
            eprintln!("no D3D12 host device; skipped");
            return;
        };
        const TOTAL_MB: usize = 64;
        const TOTAL_BYTES: usize = TOTAL_MB << 20;
        const BLOCKS: usize = TOTAL_BYTES / BLOCK; // 1024 blocks
        const FRAMES: usize = 60;
        // 0.3% CPU readback rate -> ~3 blocks per frame
        const CPU_READ_BLOCKS: usize = 3;

        let mem = TitleMem::new(TOTAL_BYTES);
        let shadow = Shadow::for_gpu_owned_test(&host.device, mem.addr() as u64, TOTAL_BYTES as u64)
            .expect("shadow");

        // 1. Eager copy-back baseline: read back all 64 MiB over PCIe + copy into title memory.
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: TOTAL_BYTES as u64,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let eager_ms = unsafe {
            let mut rb: Option<ID3D12Resource> = None;
            host.device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut rb,
                )
                .unwrap();
            let rb = rb.unwrap();
            let mut rb_ptr = std::ptr::null_mut();
            rb.Map(0, None, Some(&mut rb_ptr)).unwrap();
            let copy_desc = D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COPY,
                ..Default::default()
            };
            let q: ID3D12CommandQueue = host.device.CreateCommandQueue(&copy_desc).unwrap();
            let alloc: ID3D12CommandAllocator = host
                .device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)
                .unwrap();
            let list: ID3D12GraphicsCommandList = host
                .device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &alloc, None)
                .unwrap();
            list.Close().unwrap();
            let fence: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let ev = CreateEventW(None, false, false, None).unwrap();

            let t0 = std::time::Instant::now();
            for f in 1..=FRAMES as u64 {
                alloc.Reset().unwrap();
                list.Reset(&alloc, None).unwrap();
                list.CopyBufferRegion(&rb, 0, &shadow.buffer, 0, TOTAL_BYTES as u64);
                list.Close().unwrap();
                let cmd = list.cast::<ID3D12CommandList>().unwrap();
                q.ExecuteCommandLists(&[Some(cmd)]);
                q.Signal(&fence, f).unwrap();
                fence.SetEventOnCompletion(f, ev).unwrap();
                WaitForSingleObject(ev, INFINITE);
                std::ptr::copy_nonoverlapping(rb_ptr.cast::<u8>(), mem.ptr, TOTAL_BYTES);
            }
            let elapsed = t0.elapsed().as_secs_f64() * 1000.0 / FRAMES as f64;
            let _ = CloseHandle(ev);
            elapsed
        };

        // 2. VICTORY_GPU_OWNED=1: reserve + publish all 64 MiB (1024 blocks), CPU reads 3 blocks/frame (0.3%).
        let (_, main_fence) = host.main_queue_and_fence();
        // SAFETY: query completed fence value.
        let completed = unsafe { main_fence.GetCompletedValue() };
        let t1 = std::time::Instant::now();
        for f in 0..FRAMES {
            let guard = reserve(&[(shadow.clone(), mem.addr(), TOTAL_BYTES)]);
            guard.publish(completed);
            for k in 0..CPU_READ_BLOCKS {
                let b = (f * CPU_READ_BLOCKS + k) % BLOCKS;
                // SAFETY: triggers on-demand 64 KiB VEH pull.
                let _ = unsafe { std::ptr::read_volatile(mem.ptr.add(b * BLOCK)) };
            }
        }
        let owned_ms = t1.elapsed().as_secs_f64() * 1000.0 / FRAMES as f64;
        release_range(mem.addr(), TOTAL_BYTES);

        let speedup = eager_ms / owned_ms.max(0.001);
        eprintln!(
            "GPU_OWNED benchmark ({TOTAL_MB} MiB/frame, 0.3% CPU readback, {FRAMES} frames):\n  \
             Eager copy-back: {eager_ms:.3} ms/frame ({TOTAL_MB} MiB/frame PCIe)\n  \
             GPU_OWNED lazy:  {owned_ms:.3} ms/frame ({:.2} MiB/frame PCIe)\n  \
             Speedup:         {speedup:.1}x",
            (CPU_READ_BLOCKS * BLOCK) as f64 / (1024.0 * 1024.0),
        );
    }
}
