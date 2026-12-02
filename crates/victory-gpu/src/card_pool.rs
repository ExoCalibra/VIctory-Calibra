//! Small device-local buffers placed together (`VICTORY_CARD_POOL`, on by
//! default; `0` disables).
//!
//! Ported from lobomfz/VIctory-xmem (`card_pool.rs`, PR #110), with automatic
//! empty-heap trimming so transient boot spikes do not pin unused 4 MiB heaps
//! in VRAM.
//!
//! Every committed resource `Host::uav_buffer` makes receives a full driver
//! allocation granularity in VRAM (often 64–256 KiB even for 256-byte indirect
//! budget buffers) plus a separate WDDM allocation handle. Small buffers of
//! [`MOST`] bytes or less (64 KiB shadow copies, indirect batch scratch,
//! 256-byte indirect budgets, piece-hash buffers) are placed in shared 4 MiB
//! device-local heaps at 64 KiB slots instead.
//!
//! The pool keeps one COM reference to each placed buffer. When that reference
//! is the last one (`crate::host::references(buffer) <= 1`), no live copy,
//! command list, or in-flight submission holds the buffer, so [`Pool::reclaim`]
//! safely returns its slots to the pool and drops empty 4 MiB heaps beyond
//! [`SPARE_BLOCKS`].

use std::collections::HashMap;
use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::Interface;

/// Bytes of one heap.
const BLOCK: u64 = 4 << 20;
/// Bytes of one slot: a buffer's placement alignment.
const SLOT: u64 = 64 << 10;
/// Slots in a block: one bit each in [`Block::used`].
const SLOTS: u32 = (BLOCK / SLOT) as u32;
/// The largest buffer placed here (four slots = 256 KiB).
pub(crate) const MOST: u64 = 256 << 10;
/// Empty 4 MiB heaps retained to absorb burst allocations without thrashing
/// `CreateHeap` while still returning larger idle spikes to Windows.
const SPARE_BLOCKS: usize = 2;
/// Free slots are looked for among buffers nothing holds at most this often,
/// unless there is no room without them.
const RECLAIM_EVERY: std::time::Duration = std::time::Duration::from_secs(1);

struct Block {
    heap: ID3D12Heap,
    used: u64,
}

#[derive(Default)]
struct Pool {
    /// `None`: an empty 4 MiB heap released back to D3D12, slot reusable.
    blocks: Vec<Option<Block>>,
    /// Each buffer placed (by raw pointer), the pool's own reference to it,
    /// its block index, first slot and slot count.
    live: HashMap<usize, (ID3D12Resource, usize, u32, u32)>,
    reclaimed: Option<std::time::Instant>,
}

static POOL: Mutex<Option<Pool>> = Mutex::new(None);

/// Whether small buffers are placed here (`VICTORY_CARD_POOL=0`: no).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_POOL").is_none_or(|v| v != "0"))
}

/// The bits of `n` slots from `first`.
fn mask(first: u32, n: u32) -> u64 {
    (if n >= 64 { u64::MAX } else { (1u64 << n) - 1 }) << first
}

impl Pool {
    /// The slots of buffers only the pool holds any more are free again, and
    /// completely empty 4 MiB heaps beyond [`SPARE_BLOCKS`] are returned to D3D12
    /// via fence-gated retirement outside the pool lock.
    fn reclaim(&mut self, retired: &mut Vec<ID3D12Heap>) {
        self.reclaimed = Some(std::time::Instant::now());
        let blocks = &mut self.blocks;
        self.live.retain(|_, (buffer, block, first, n)| {
            if crate::host::references(buffer) <= 1 {
                if let Some(b) = blocks[*block].as_mut() {
                    b.used &= !mask(*first, *n);
                }
                false
            } else {
                true
            }
        });
        let mut empty = 0usize;
        for slot in &mut self.blocks {
            if slot.as_ref().is_some_and(|b| b.used == 0) {
                empty += 1;
                if empty > SPARE_BLOCKS
                    && let Some(b) = slot.take()
                {
                    retired.push(b.heap);
                }
            }
        }
    }

    /// A block and its first slot of `n` free ones in a row, preferring
    /// partially filled blocks before opening an empty spare block.
    fn room(&self, n: u32) -> Option<(usize, u32)> {
        let mut empty_fallback = None;
        for (b, slot) in self.blocks.iter().enumerate() {
            let Some(block) = slot.as_ref() else { continue };
            if block.used == 0 {
                if empty_fallback.is_none() {
                    empty_fallback = Some((b, 0));
                }
                continue;
            }
            if let Some(first) = (0..=SLOTS - n).find(|&first| block.used & mask(first, n) == 0) {
                return Some((b, first));
            }
        }
        empty_fallback
    }

    /// Room for `n` slots: in a block there, else after a reclaim, else in a
    /// new block.
    fn place(&mut self, device: &ID3D12Device, n: u32, retired: &mut Vec<ID3D12Heap>) -> Option<(usize, u32)> {
        if self.reclaimed.is_none_or(|t| t.elapsed() >= RECLAIM_EVERY) {
            self.reclaim(retired);
        }
        if let Some(at) = self.room(n) {
            return Some(at);
        }
        self.reclaim(retired);
        if let Some(at) = self.room(n) {
            return Some(at);
        }
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: BLOCK,
            Properties: D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            Alignment: D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain creation of a device-local heap.
        if let Err(e) = unsafe { device.CreateHeap(&desc, &mut heap) } {
            tracing::warn!(error = %e, "no heap for small buffers; committed ones are made");
            return None;
        }
        let heap = heap?;
        let idx = match self.blocks.iter().position(Option::is_none) {
            Some(i) => {
                crate::host::name(&heap, || format!("card_pool heap #{i} (4 MiB)"));
                self.blocks[i] = Some(Block { heap, used: 0 });
                i
            }
            None => {
                let i = self.blocks.len();
                crate::host::name(&heap, || format!("card_pool heap #{i} (4 MiB)"));
                self.blocks.push(Some(Block { heap, used: 0 }));
                i
            }
        };
        let live_blocks = self.blocks.iter().flatten().count();
        if live_blocks % 16 == 1 {
            let used: u64 = self
                .blocks
                .iter()
                .flatten()
                .map(|b| u64::from(b.used.count_ones()) * SLOT)
                .sum();
            tracing::info!(
                blocks = live_blocks,
                mb = (live_blocks as u64 * BLOCK) >> 20,
                used_mb = used >> 20,
                buffers = self.live.len(),
                "small device-local buffers: a heap more (VICTORY_CARD_POOL)"
            );
        }
        Some((idx, 0))
    }
}

fn retire_heaps(retired: Vec<ID3D12Heap>) {
    if cfg!(test) {
        drop(retired);
    } else {
        for heap in retired {
            crate::host::retire(heap);
        }
    }
}

/// Periodic reclaim called from the 1-second pool sweep so idle 4 MiB heaps
/// return to D3D12 even when no new small UAV buffer is being allocated.
pub(crate) fn trim() {
    if !on() {
        return;
    }
    let mut retired = Vec::new();
    {
        let Ok(mut guard) = POOL.try_lock() else {
            return;
        };
        if let Some(pool) = guard.as_mut() {
            pool.reclaim(&mut retired);
        }
    }
    retire_heaps(retired);
}

/// A buffer of `size` bytes in the card's own memory that shaders may write
/// and indirect execution may read, starting in the common state (as
/// `Host::uav_buffer` makes one), placed in a shared heap; `None` if it is
/// too big for the pool, the pool is off, or the heap or the buffer could
/// not be made (the caller then makes a committed one).
pub(crate) fn buffer(device: &ID3D12Device, size: u64) -> Option<ID3D12Resource> {
    if !on() || size == 0 || size > MOST {
        return None;
    }
    let n = size.div_ceil(SLOT) as u32;
    let mut retired = Vec::new();
    let out = (|| {
        let mut guard = POOL.lock().unwrap_or_else(|e| e.into_inner());
        let pool = guard.get_or_insert_with(Pool::default);
        let (block, first) = pool.place(device, n, &mut retired)?;
        let heap = &pool.blocks[block].as_ref()?.heap;
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: a buffer at a 64 KiB multiple of a buffer heap, inside it, over
        // slots no live buffer has.
        let made = unsafe {
            device.CreatePlacedResource(
                heap,
                u64::from(first) * SLOT,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut buffer,
            )
        };
        if let Err(e) = made {
            tracing::warn!(error = %e, size, "no placed small buffer; a committed one is made");
            return None;
        }
        let buffer = buffer?;
        crate::host::name(&buffer, || format!("card_pool uav {size}B b{block}s{first}"));
        if let Some(b) = pool.blocks[block].as_mut() {
            b.used |= mask(first, n);
        }
        pool.live
            .insert(buffer.as_raw() as usize, (buffer.clone(), block, first, n));
        Some(buffer)
    })();
    retire_heaps(retired);
    out
}

/// Live blocks retained, and the bytes of the slots in use.
#[cfg(test)]
fn census() -> (usize, u64) {
    let guard = POOL.lock().unwrap_or_else(|e| e.into_inner());
    guard.as_ref().map_or((0, 0), |p| {
        (
            p.blocks.iter().flatten().count(),
            p.blocks
                .iter()
                .flatten()
                .map(|b| u64::from(b.used.count_ones()) * SLOT)
                .sum(),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn masks_cover_the_slots_asked() {
        assert_eq!(mask(0, 1), 1);
        assert_eq!(mask(3, 2), 0b11000);
        assert_eq!(mask(0, 64), u64::MAX);
        assert_eq!(mask(60, 4), 0xf << 60);
    }

    #[test]
    fn room_finds_runs_of_free_slots() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let mut pool = Pool::default();
        assert_eq!(pool.room(1), None, "no blocks");
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: BLOCK,
            Properties: D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            Alignment: D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        };
        let mut heap: Option<ID3D12Heap> = None;
        unsafe { host.device.CreateHeap(&desc, &mut heap) }.unwrap();
        pool.blocks.push(Some(Block {
            heap: heap.unwrap(),
            used: 0b1011,
        }));
        assert_eq!(pool.room(1), Some((0, 2)));
        assert_eq!(pool.room(2), Some((0, 4)));
        pool.blocks[0].as_mut().unwrap().used = u64::MAX >> 1;
        assert_eq!(pool.room(1), Some((0, 63)));
        assert_eq!(pool.room(2), None);
    }

    /// A slot is placed again only once nothing but the pool holds the buffer
    /// that was there, and empty 4 MiB blocks past `SPARE_BLOCKS` are dropped.
    #[test]
    fn a_slot_is_taken_again_only_when_nothing_holds_its_buffer() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let at = |r: &ID3D12Resource| unsafe { r.GetGPUVirtualAddress() };
        let held = buffer(&host.device, 64 << 10).expect("placed");
        let place = at(&held);
        let others: Vec<_> = (0..260)
            .map(|_| buffer(&host.device, 256).expect("placed"))
            .collect();
        assert!(
            others.iter().all(|o| at(o) != place),
            "a held buffer's slot is not given out"
        );
        let (blocks_before, _) = census();
        assert!(blocks_before >= 4, "261 buffers span at least 5 4-MiB blocks");
        drop(others);
        drop(held);
        trim();
        let (blocks_after, used_after) = census();
        assert!(used_after < 200 * SLOT, "dropped buffers' slots are free again");
        assert!(
            blocks_after <= SPARE_BLOCKS + 1,
            "empty 4 MiB heaps past SPARE_BLOCKS are released (had {blocks_before}, kept {blocks_after})"
        );
    }
}
