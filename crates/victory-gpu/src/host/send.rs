//! What goes up to copies in the card's memory goes up as it was when its
//! submission was prepared (`VICTORY_SEND_OWN`, on by default; `0`: as
//! before).
//!
//! The sends were copies out of the copies' CPU sides, which the card makes
//! when it comes to the submission. By then later submissions are prepared
//! (two frames of them with `VICTORY_RELAY`), and their refreshes have
//! written the same CPU sides: the earlier submission's shaders then read a
//! later one's bytes. For what the title's CPU writes that is as on the
//! console (it does not write what the card still reads). But the title's
//! own buffer copies are commands in its lists, and those are done by us
//! when a submission is prepared: "a value to a buffer, a draw that reads
//! it" in one submission and the same with another value in the next is
//! ordinary, and both draws read the second value.
//!
//! So each submission's bytes are taken out of the CPU sides into memory of
//! the submission's own when they are taken from the dirty lists, and the
//! card copies them from there. Runs of a few words, which a refresh that
//! sends only what changed makes many of, go as pairs of offset and value,
//! stored by one dispatch per copy; the others as a copy each.

use super::*;
use crate::shadow::Shadow;

pub(super) fn own() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_OWN").is_none_or(|v| v != "0"))
}

/// Runs up to this many bytes go as pairs.
const SHORT: usize = 256;

/// Whether a run of `len` bytes at offset `at` of a copy goes as pairs.
fn short(at: usize, len: usize) -> bool {
    len <= SHORT && at.is_multiple_of(4) && len.is_multiple_of(4)
}

/// Whether a run of `len` bytes at offset `at` of a copy in the card's memory
/// is no copy command of its own, but pairs of one dispatch.
pub(crate) fn goes_as_words(at: usize, len: usize) -> bool {
    own() && short(at, len)
}

/// Whether the title's bytes that go in under flights' writes
/// (`Shadow::merge_under_writes`) go in by whole words
/// (`VICTORY_UNDER_WORDS=0`: by the bytes that changed, as before).
///
/// By bytes nearly every run (a float's three low bytes) was a copy command
/// of its own, and a submission with more than 4,096 of them stood until the
/// flights had landed: 4 to 14 ms of a steady frame (session play-1125-0203:
/// "more changed runs than a submission sends up"), for some 20 KB. Whole
/// words are pairs of one dispatch, and are not counted.
///
/// A word is taken to be the title's or the shaders', not shared: where the
/// title changed a byte of a word of which a flight's shader writes another
/// byte, that byte is as it was before the flight. The landing rests on the
/// same ([`crate::shadow::exact_back`]).
pub(crate) fn words_under() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| own() && std::env::var_os("VICTORY_UNDER_WORDS").is_none_or(|v| v != "0"))
}

const SCATTER: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), UAV(u0)"
cbuffer Part : register(b0) { uint at; uint count; };
ByteAddressBuffer pairs : register(t0);
RWByteAddressBuffer card : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= count) return;
    uint2 p = pairs.Load2(at + id.x * 8u);
    card.Store(p.x, p.y);
}
"#;

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

fn pass(host: &Host) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let code = compile(SCATTER, windows::core::s!("main"), windows::core::s!("cs_5_1")).ok()?;
        // SAFETY: the code lives through the calls; the root signature is
        // inside it.
        unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code).ok()?;
            let pso: ID3D12PipelineState = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
                .ok()?;
            name(&pso, || "victory: changed words sent to the card".into());
            Some(Pass { root, pso })
        }
    })
    .as_ref()
}

/// Memory a submission's sends come from, mapped.
pub(super) struct Memory {
    buffer: ID3D12Resource,
    data: usize,
    size: u64,
    /// While a submission has it, not the spares: the bytes its request
    /// needed, at the size made for it ([`IN_USE`]).
    lent: Option<u64>,
}

// SAFETY: a D3D12 object (free-threaded) and its mapping, with one owner.
unsafe impl Send for Memory {}

impl Drop for Memory {
    fn drop(&mut self) {
        if let Some(need) = self.lent {
            IN_USE.back(self.size, need);
        }
    }
}

/// What submissions that have run gave back.
static SPARE: Mutex<Vec<Memory>> = Mutex::new(Vec::new());

/// The least send memory made ([`made_for`]).
const LEAST: u64 = 8 << 20;

/// Send memory is made by doubles from [`LEAST`] up to this, and past it in
/// steps of it up to [`BIG`] ([`made_for`]).
const STEP: u64 = 64 << 20;

/// Send memory past this is made at its own size and let go as soon as its
/// submission has run, never kept ([`give_back`]).
const BIG: u64 = 256 << 20;

/// Size classes of send memory, by doubles from [`LEAST`]: 8 MiB up to
/// 2 GiB, and the last for every one larger.
const CLASSES: usize = 10;

/// The class of `size` bytes of send memory: one not a double (made in
/// [`STEP`]s, or at its own size) is of the double below it.
fn class(size: u64) -> usize {
    ((size.max(LEAST).ilog2() - LEAST.ilog2()) as usize).min(CLASSES - 1)
}

/// What submissions have of send memory now, and the most they had at once
/// since the sweep before ([`InUse::roll`]).
struct InUse {
    now: [std::sync::atomic::AtomicU32; CLASSES],
    most: [std::sync::atomic::AtomicU32; CLASSES],
    need_now: std::sync::atomic::AtomicU64,
    need_most: std::sync::atomic::AtomicU64,
}

impl InUse {
    const fn new() -> Self {
        Self {
            now: [const { std::sync::atomic::AtomicU32::new(0) }; CLASSES],
            most: [const { std::sync::atomic::AtomicU32::new(0) }; CLASSES],
            need_now: std::sync::atomic::AtomicU64::new(0),
            need_most: std::sync::atomic::AtomicU64::new(0),
        }
    }

    fn lend(&self, size: u64, need: u64) {
        let class = class(size);
        let now = self.now[class].fetch_add(1, Ordering::Relaxed) + 1;
        self.most[class].fetch_max(now, Ordering::Relaxed);
        let need = self.need_now.fetch_add(need, Ordering::Relaxed) + need;
        self.need_most.fetch_max(need, Ordering::Relaxed);
    }

    fn back(&self, size: u64, need: u64) {
        let _ = self.now[class(size)].fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1));
        let _ = self.need_now.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| Some(n.saturating_sub(need)));
    }

    fn roll(&self) -> Sweep {
        let out = self.need_now.load(Ordering::Relaxed);
        Sweep {
            most: std::array::from_fn(|class| self.most[class].swap(self.now[class].load(Ordering::Relaxed), Ordering::Relaxed)),
            need: self.need_most.swap(out, Ordering::Relaxed),
            out,
        }
    }
}

static IN_USE: InUse = InUse::new();

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Sweep {
    most: [u32; CLASSES],
    need: u64,
    out: u64,
}

static SEEN: Mutex<std::collections::VecDeque<Sweep>> = Mutex::new(std::collections::VecDeque::new());

/// For how many sweeps (once a second) send memory in use is remembered
/// (`VICTORY_SEND_KEEP_SECONDS`, 10 by default).
fn keep_sweeps() -> usize {
    static SWEEPS: OnceLock<usize> = OnceLock::new();
    *SWEEPS.get_or_init(|| {
        std::env::var("VICTORY_SEND_KEEP_SECONDS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(10).min(600)
    })
}

/// Since the last sweep: send memory made, its bytes; let go, its bytes.
static CHURN: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Once a sweep, under pressure or not: remembers what submissions had in use
/// at once since the sweep before for [`trim`].
pub(super) fn tick() {
    let sweep = IN_USE.roll();
    remember(&mut SEEN.lock().unwrap_or_else(|e| e.into_inner()), sweep, keep_sweeps());
    let [made, made_bytes, gone, gone_bytes] = std::array::from_fn(|i| CHURN[i].swap(0, Ordering::Relaxed));
    if made + gone > 0 {
        let spare: u64 = SPARE.lock().unwrap_or_else(|e| e.into_inner()).iter().map(|m| m.size).sum();
        tracing::info!(
            made,
            made_mib = made_bytes >> 20,
            let_go = gone,
            let_go_mib = gone_bytes >> 20,
            spare_mib = spare >> 20,
            needed_at_once_mib = sweep.need >> 20,
            "submission send memory since the last sweep (VICTORY_SEND_OWN)"
        );
    }
}

fn remember(seen: &mut std::collections::VecDeque<Sweep>, sweep: Sweep, sweeps: usize) {
    seen.push_back(sweep);
    while seen.len() > sweeps {
        seen.pop_front();
    }
}

fn wanted(seen: &std::collections::VecDeque<Sweep>) -> [u32; CLASSES] {
    seen.iter().fold([0; CLASSES], |most, sweep| std::array::from_fn(|class| most[class].max(sweep.most[class])))
}

const HOT_FLOOR: u64 = 16 << 20;
const ROOMY: u64 = 8 << 30;

fn room(cap: u64, free: u64) -> u64 {
    (u128::from(cap) * u128::from(free.min(ROOMY)) / u128::from(ROOMY)) as u64
}

/// At most this much is kept (of the card's memory, with [`on_card`]).
fn kept() -> u64 {
    match (on_card(), crate::residency::limited_host_ram()) {
        (true, true) => 64 << 20,
        (true, false) => 256 << 20,
        (false, true) => 128 << 20,
        (false, false) => 768 << 20,
    }
}

/// Under host memory pressure the spares go down to what submissions used
/// lately ([`trim_line`]), releasing extras on a background thread ([`let_go`]).
pub(super) fn trim() {
    let critical = crate::residency::critical_commit();
    let free = if critical { 0 } else { crate::residency::physical_free() };
    let line = trim_line(critical, &SEEN.lock().unwrap_or_else(|e| e.into_inner()), free, kept());
    let going: Vec<Memory> = {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        let sizes: Vec<u64> = spare.iter().map(|m| m.size).collect();
        let (stay, going): (Vec<_>, Vec<_>) =
            std::mem::take(&mut *spare).into_iter().zip(staying(&sizes, &line)).partition(|(_, stays)| *stays);
        *spare = stay.into_iter().map(|(m, _)| m).collect();
        going.into_iter().map(|(m, _)| m).collect()
    };
    let_go(going);
    if critical {
        SPARE_PLANS.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }
}

#[derive(Debug, PartialEq)]
struct Line {
    wanted: [u32; CLASSES],
    need: u64,
    floor: u64,
    room: u64,
}

fn trim_line(critical: bool, seen: &std::collections::VecDeque<Sweep>, free: u64, cap: u64) -> Line {
    if critical {
        return Line { wanted: [0; CLASSES], need: 0, floor: 0, room: 0 };
    }
    let Some(last) = seen.back() else {
        return Line { wanted: [0; CLASSES], need: 0, floor: HOT_FLOOR, room: 0 };
    };
    let busiest = seen.iter().map(|sweep| sweep.need).max().unwrap_or(0);
    Line { wanted: wanted(seen), need: busiest.saturating_sub(last.out), floor: HOT_FLOOR, room: room(cap, free) }
}

fn staying(sizes: &[u64], line: &Line) -> Vec<bool> {
    let mut stay = vec![false; sizes.len()];
    let mut order: Vec<usize> = (0..sizes.len()).collect();
    order.sort_by_key(|&i| (class(sizes[i]), std::cmp::Reverse(sizes[i])));
    let mut left = line.wanted;
    let mut kept = 0u64;
    for &i in &order {
        let class = class(sizes[i]);
        if left[class] > 0 {
            left[class] -= 1;
            stay[i] = true;
            kept += sizes[i];
        }
    }
    order.sort_by_key(|&i| sizes[i]);
    for &i in &order {
        if !stay[i] && (kept < line.need || kept + sizes[i] <= line.floor) {
            stay[i] = true;
            kept += sizes[i];
        }
    }
    let mut beyond = 0u64;
    for &i in &order {
        if !stay[i] && beyond + sizes[i] <= line.room {
            stay[i] = true;
            beyond += sizes[i];
        }
    }
    stay
}

/// Lets spares go on a thread of their own so the submitting thread does not
/// stall while the driver unmaps and frees each upload buffer.
fn let_go(going: Vec<Memory>) {
    if going.is_empty() {
        return;
    }
    CHURN[2].fetch_add(going.len() as u64, Ordering::Relaxed);
    CHURN[3].fetch_add(going.iter().map(|m| m.size).sum(), Ordering::Relaxed);
    static FREE: OnceLock<Option<std::sync::mpsc::Sender<Vec<Memory>>>> = OnceLock::new();
    let free = FREE.get_or_init(|| {
        let (send, gone) = std::sync::mpsc::channel::<Vec<Memory>>();
        std::thread::Builder::new()
            .name("victory-send-free".into())
            .spawn(move || {
                for going in gone {
                    drop(going);
                }
            })
            .ok()
            .map(|_| send)
    });
    match free {
        Some(send) => {
            if let Err(back) = send.send(going) {
                drop(back.0);
            }
        }
        None => drop(going),
    }
}

/// Whether the memory lies in the card's memory, written by the CPU through
/// the bus (`VICTORY_SEND_BAR=1`): the copies on the card's drawing queue, which
/// nothing overlaps, then cross no bus. In a captured frame they took 5.4 ms of
/// the card's 30 (342 copies), and take 0.4 this way; but filling it takes the
/// submitting thread 8-9 ms a frame instead of 3 (73-93 MB, run card-3 against
/// card-1), so it is a loss while the card waits for that thread: off by
/// default.
fn on_card() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_BAR").is_some_and(|v| v == "1"))
}

/// Whether submission send buffers use CPU write-back (`L0`) memory instead of
/// write-combined upload memory (`VICTORY_SEND_WB=1`; off by default). Large
/// send buffers (16–64 MiB) can evict hotter CPU working sets from L3 when
/// write-back cached, so write-combined upload memory remains the default.
fn writeback() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_WB").is_some_and(|v| v == "1"))
}

fn fit(sizes: impl Iterator<Item = u64>, size: u64) -> Option<usize> {
    sizes.enumerate().filter(|&(_, s)| s >= size).min_by_key(|&(_, s)| s).map(|(i, _)| i)
}

/// The size send memory for `size` bytes is made at: by doubles up to
/// [`STEP`], in steps of it up to [`BIG`], and past that at its own size
/// (in 64 KiB steps), since it is not kept.
fn made_for(size: u64) -> u64 {
    let size = size.max(LEAST);
    if size <= STEP {
        size.next_power_of_two()
    } else if size <= BIG {
        size.next_multiple_of(STEP)
    } else {
        size.next_multiple_of(64 << 10)
    }
}

fn memory(host: &Host, size: u64) -> Option<Memory> {
    let need = made_for(size);
    let taken = {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        fit(spare.iter().map(|m| m.size), size).map(|i| spare.swap_remove(i))
    };
    let mut memory = match taken {
        Some(memory) => memory,
        None => {
            let size = need;
            let mapped = if on_card() { host.mapped_card_buffer(size, false) } else { None };
            let (buffer, data) = match mapped {
                Some(made) => made,
                None => {
                    let (b, d, _) = host.upload_buffer_maybe_wb(size, writeback())?;
                    (b, d)
                }
            };
            name(&buffer, || "bytes a submission sends up".into());
            CHURN[0].fetch_add(1, Ordering::Relaxed);
            CHURN[1].fetch_add(size, Ordering::Relaxed);
            Memory {
                buffer,
                data: data as usize,
                size,
                lent: None,
            }
        }
    };
    if memory.size <= BIG {
        IN_USE.lend(memory.size, need);
        memory.lent = Some(need);
    }
    Some(memory)
}

/// The submission has run.
pub(super) fn give_back(mut memory: Memory) {
    if let Some(need) = memory.lent.take() {
        IN_USE.back(memory.size, need);
    }
    if memory.size > BIG {
        let_go(vec![memory]);
        return;
    }
    let most = kept();
    let mut going = Vec::new();
    {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        spare.push(memory);
        spare.sort_by_key(|m| std::cmp::Reverse(m.size));
        let mut bytes: u64 = spare.iter().map(|m| m.size).sum();
        while bytes > most && !spare.is_empty() {
            let gone = spare.remove(0);
            bytes -= gone.size;
            going.push(gone);
        }
    }
    let_go(going);
}

/// Since the last frame-rate line: bytes copied, runs copied, words stored,
/// microseconds of taking them out of the CPU sides.
pub(super) static STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// One copy's sends: slice bounds in [`PlanBuffers::runs`] (offset in the
/// copy, in the memory, bytes), and its pairs (where in the memory, how many).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Copy {
    runs_start: usize,
    runs_len: usize,
    pairs: (u64, u32),
}

const MAX_SPARE_PLANS: usize = 4;
const MAX_SPARE_COPIES: usize = 4096;
const MAX_SPARE_RUNS: usize = 16_384;
const MAX_SCRATCH_CAP: usize = 16_384;
const MAX_BARRIER_SCRATCH_CAP: usize = 4096;

/// Recycled flattened plan buffers (`copies` + contiguous `runs`, PR #2587).
static SPARE_PLANS: Mutex<Vec<(Vec<Copy>, Vec<(usize, u64, usize)>)>> = Mutex::new(Vec::new());

#[derive(Default)]
struct PlanBuffers {
    copies: Vec<Copy>,
    runs: Vec<(usize, u64, usize)>,
}

impl PlanBuffers {
    fn take() -> Self {
        let (mut copies, mut runs) = SPARE_PLANS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop()
            .unwrap_or_default();
        copies.clear();
        runs.clear();
        Self { copies, runs }
    }

    #[inline]
    fn copy_runs(&self, copy: &Copy) -> &[(usize, u64, usize)] {
        &self.runs[copy.runs_start..copy.runs_start + copy.runs_len]
    }
}

impl Drop for PlanBuffers {
    fn drop(&mut self) {
        if self.copies.capacity() == 0 && self.runs.capacity() == 0 {
            return;
        }
        self.copies.clear();
        self.runs.clear();
        if self.copies.capacity() > MAX_SPARE_COPIES {
            self.copies = Vec::new();
        }
        if self.runs.capacity() > MAX_SPARE_RUNS {
            self.runs = Vec::new();
        }
        if self.copies.capacity() == 0 && self.runs.capacity() == 0 {
            return;
        }
        let mut spare = SPARE_PLANS.lock().unwrap_or_else(|e| e.into_inner());
        if spare.len() < MAX_SPARE_PLANS {
            spare.push((std::mem::take(&mut self.copies), std::mem::take(&mut self.runs)));
        }
    }
}

#[derive(Default)]
struct TakeScratch {
    chunk_plans: Vec<(usize, usize, usize, u64)>,
    moves: Vec<(usize, usize, usize)>,
    pieces: Vec<(usize, usize, usize)>,
    tasks: Vec<(usize, usize)>,
}

impl TakeScratch {
    fn reset(&mut self) {
        self.chunk_plans.clear();
        self.moves.clear();
        self.pieces.clear();
        self.tasks.clear();
        if self.chunk_plans.capacity() > MAX_SCRATCH_CAP {
            self.chunk_plans = Vec::new();
        }
        if self.moves.capacity() > MAX_SCRATCH_CAP {
            self.moves = Vec::new();
        }
        if self.pieces.capacity() > MAX_SCRATCH_CAP {
            self.pieces = Vec::new();
        }
        if self.tasks.capacity() > MAX_SCRATCH_CAP {
            self.tasks = Vec::new();
        }
    }
}

#[derive(Default)]
struct RecordScratch {
    first: Vec<D3D12_RESOURCE_BARRIER>,
    last: Vec<D3D12_RESOURCE_BARRIER>,
}

impl RecordScratch {
    fn reset(&mut self) {
        self.first.clear();
        self.last.clear();
        if self.first.capacity() > MAX_BARRIER_SCRATCH_CAP {
            self.first = Vec::new();
        }
        if self.last.capacity() > MAX_BARRIER_SCRATCH_CAP {
            self.last = Vec::new();
        }
    }
}

thread_local! {
    static TAKE_SCRATCH: std::cell::RefCell<TakeScratch> = std::cell::RefCell::new(TakeScratch::default());
    static RECORD_SCRATCH: std::cell::RefCell<RecordScratch> = std::cell::RefCell::new(RecordScratch::default());
}

/// Where a submission's bytes are taken to.
pub(super) struct Own {
    memory: Memory,
    plan: PlanBuffers,
    used: u64,
}

/// Runs whose pairs are one piece of work.
const RUNS_AT_A_TIME: usize = 4096;

/// Target byte size per parallel copy task into upload memory.
const COPY_TASK_BYTES: usize = 128 << 10;
/// Minimum total long-run copy bytes to parallelize when there is no scatter work.
const PARALLEL_COPY_MIN_BYTES: u64 = 256 << 10;
/// Minimum number of long runs to parallelize even when each is small.
const PARALLEL_COPY_MIN_RUNS: usize = 64;
/// Minimum bytes for the many-small-runs path to create at least two tasks.
const PARALLEL_COPY_SMALL_BYTES: u64 = COPY_TASK_BYTES as u64 + 1;

fn parallel_copy_work(moves: usize, total_run_bytes: u64, scatter: bool) -> bool {
    moves > 0
        && (scatter
            || total_run_bytes >= PARALLEL_COPY_MIN_BYTES
            || (moves >= PARALLEL_COPY_MIN_RUNS && total_run_bytes >= PARALLEL_COPY_SMALL_BYTES))
}

/// Slices large copy runs into [`COPY_TASK_BYTES`] pieces and packs smaller runs
/// into contiguous task ranges `(piece_start, piece_end)` of ~[`COPY_TASK_BYTES`]
/// into reusable buffers so parallel workers fill upload memory with zero per-submit churn.
fn pack_copy_tasks_into(
    moves: &[(usize, usize, usize)],
    pieces: &mut Vec<(usize, usize, usize)>,
    tasks: &mut Vec<(usize, usize)>,
) {
    pieces.clear();
    tasks.clear();
    pieces.reserve(moves.len());
    let mut task_start = 0usize;
    let mut task_bytes = 0usize;
    for &(mut from, mut to, mut len) in moves {
        while len > COPY_TASK_BYTES {
            if task_bytes > 0 {
                tasks.push((task_start, pieces.len()));
                task_start = pieces.len();
                task_bytes = 0;
            }
            pieces.push((from, to, COPY_TASK_BYTES));
            tasks.push((task_start, pieces.len()));
            task_start = pieces.len();
            from += COPY_TASK_BYTES;
            to += COPY_TASK_BYTES;
            len -= COPY_TASK_BYTES;
        }
        if len > 0 {
            if task_bytes > 0 && task_bytes + len > COPY_TASK_BYTES {
                tasks.push((task_start, pieces.len()));
                task_start = pieces.len();
                task_bytes = 0;
            }
            pieces.push((from, to, len));
            task_bytes += len;
        }
    }
    if task_start < pieces.len() {
        tasks.push((task_start, pieces.len()));
    }
}

#[cfg(test)]
fn pack_copy_tasks(moves: &[(usize, usize, usize)]) -> (Vec<(usize, usize, usize)>, Vec<(usize, usize)>) {
    let mut pieces = Vec::new();
    let mut tasks = Vec::new();
    pack_copy_tasks_into(moves, &mut pieces, &mut tasks);
    (pieces, tasks)
}

/// Takes what `dirty` sends up out of the CPU sides.
pub(super) fn take(host: &Host, dirty: &[(std::sync::Arc<Shadow>, crate::shadow::DirtyRanges)]) -> Option<Own> {
    let began = std::time::Instant::now();
    pass(host)?;
    // Runs of whole words of the copy: only those are pairs. (A byte beside
    // them in a word may be the card's.)
    let short = |&(a, b): &(usize, usize)| short(a, b - a);
    let mut plan = PlanBuffers::take();
    plan.copies.reserve(dirty.len());
    TAKE_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        scratch.reset();
        let mut at = 0u64;
        let mut total_run_bytes = 0u64;
        let mut total_moves = 0usize;
        let mut total_pair_words = 0u64;
        for (dirty_idx, (_, ranges)) in dirty.iter().enumerate() {
            let runs_start = plan.runs.len();
            let mut words = 0usize;
            let mut chunk_start = 0usize;
            let mut chunk_words = 0usize;
            let mut chunk_rel_words = 0usize;
            for (idx, &(a, b)) in ranges.iter().enumerate() {
                let len = b - a;
                if short(&(a, b)) {
                    let w = len / 4;
                    words += w;
                    chunk_words += w;
                } else {
                    plan.runs.push((a, at, len));
                    at += (len as u64).next_multiple_of(16);
                    total_run_bytes += len as u64;
                }
                if idx + 1 - chunk_start == RUNS_AT_A_TIME || idx + 1 == ranges.len() {
                    if chunk_words > 0 {
                        scratch.chunk_plans.push((dirty_idx, chunk_start, idx + 1, (chunk_rel_words * 8) as u64));
                        chunk_rel_words += chunk_words;
                        chunk_words = 0;
                    }
                    chunk_start = idx + 1;
                }
            }
            let runs_len = plan.runs.len() - runs_start;
            total_moves += runs_len;
            total_pair_words += words as u64;
            plan.copies.push(Copy {
                runs_start,
                runs_len,
                pairs: (at, words as u32),
            });
            at += (words as u64 * 8).next_multiple_of(16);
        }
        if at == 0 {
            return None;
        }
        let memory = memory(host, at)?;
        scratch.moves.reserve(total_moves);
        for ((shadow, _), copy) in dirty.iter().zip(&plan.copies) {
            let runs = plan.copy_runs(copy);
            if !runs.is_empty() {
                let from = shadow.card_data() as usize;
                scratch
                    .moves
                    .extend(runs.iter().map(|&(a, to, n)| (from + a, memory.data + to as usize, n)));
            }
        }
        let work: Vec<(usize, &[(usize, usize)], usize)> = scratch
            .chunk_plans
            .iter()
            .map(|&(dirty_idx, start, end, rel_bytes)| {
                let (shadow, ranges) = &dirty[dirty_idx];
                let from = shadow.card_data() as usize;
                let to = memory.data + plan.copies[dirty_idx].pairs.0 as usize + rel_bytes as usize;
                (from, &ranges[start..end], to)
            })
            .collect();
        let run_scatter = |i: usize| {
            let (from, ranges, to) = work[i];
            let mut to = to as *mut [u32; 2];
            for &(a, b) in ranges.iter().filter(|r| short(r)) {
                for offset in (a..b).step_by(4) {
                    // SAFETY: inside the copy's mapping (its CPU side, which
                    // the thread that asked, and waits, alone writes in these
                    // ranges) and inside the memory, which has room for every
                    // pair, a piece of work's behind the last one's.
                    unsafe {
                        let word = ((from + offset) as *const u32).read_unaligned();
                        to.write([offset as u32, word]);
                        to = to.add(1);
                    }
                }
            }
        };
        let moves_len = scratch.moves.len();
        let parallelize_copies = parallel_copy_work(moves_len, total_run_bytes, !work.is_empty());
        if parallelize_copies {
            let TakeScratch { moves, pieces, tasks, .. } = &mut *scratch;
            pack_copy_tasks_into(moves, pieces, tasks);
            let n_scatter = work.len();
            let total_tasks = n_scatter + tasks.len();
            let copy_pieces = pieces.as_slice();
            let copy_tasks = tasks.as_slice();
            let one = |i: usize| {
                if i < n_scatter {
                    run_scatter(i);
                } else {
                    let (lo, hi) = copy_tasks[i - n_scatter];
                    for &(from, to, len) in &copy_pieces[lo..hi] {
                        // SAFETY: disjoint non-overlapping destination slices in
                        // `memory.data` and read-only CPU-side source mappings.
                        unsafe { std::ptr::copy_nonoverlapping(from as *const u8, to as *mut u8, len) };
                    }
                }
            };
            if total_tasks > 1 {
                crate::land::each_under(total_tasks, &one);
            } else if total_tasks == 1 {
                one(0);
            }
        } else {
            if !work.is_empty() {
                if work.len() > 1 {
                    crate::land::each_under(work.len(), &run_scatter);
                } else {
                    run_scatter(0);
                }
            }
            for &(from, to, len) in &scratch.moves {
                // SAFETY: inside the CPU-side mapping and `memory.data`.
                unsafe { std::ptr::copy_nonoverlapping(from as *const u8, to as *mut u8, len) };
            }
        }
        STATS[0].fetch_add(total_run_bytes, Ordering::Relaxed);
        STATS[1].fetch_add(moves_len as u64, Ordering::Relaxed);
        STATS[2].fetch_add(total_pair_words, Ordering::Relaxed);
        STATS[3].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
        Some(Own { memory, plan, used: at })
    })
}

impl Own {
    /// Used extent, including the packed scatter pairs, for the copy queue.
    pub(super) fn source(&self) -> (&ID3D12Resource, u64) {
        (&self.memory.buffer, self.used)
    }

    /// Records the sends into `list`; the copies that `looked` says are in
    /// `COPY_DEST`, the others in the common state. Those with a "before" are
    /// left readable by compute shaders.
    ///
    /// # Safety
    /// An open list of ours, whose compute state is set anew behind this.
    pub(super) unsafe fn record(
        &self,
        host: &Host,
        list: &ID3D12GraphicsCommandList,
        dirty: &[(std::sync::Arc<Shadow>, crate::shadow::DirtyRanges)],
        looked: impl Fn(&Shadow) -> bool,
        from: Option<&ID3D12Resource>,
    ) {
        let source = from.unwrap_or(&self.memory.buffer);
        let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        let write = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let dest = D3D12_RESOURCE_STATE_COPY_DEST;
        RECORD_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            scratch.reset();
            let RecordScratch { first, last } = &mut *scratch;
            let mut any_pairs = false;
            for ((shadow, _), copy) in dirty.iter().zip(&self.plan.copies) {
                let runs = self.plan.copy_runs(copy);
                for &(a, from, n) in runs {
                    // SAFETY: the caller's; live buffers, ranges inside them.
                    unsafe { list.CopyBufferRegion(&shadow.buffer, a as u64, source, from, n as u64) };
                }
                let mut state = (looked(shadow) || !runs.is_empty()).then_some(dest);
                if copy.pairs.1 > 0 {
                    any_pairs = true;
                    if let Some(was) = state {
                        first.push(transition(&shadow.buffer, was, write));
                    }
                    state = Some(write);
                }
                let hashed = shadow.card_has_before();
                if let Some(was) = state
                    && hashed
                    && (!runs.is_empty() || copy.pairs.1 > 0)
                {
                    last.push(transition(&shadow.buffer, was, read));
                }
            }
            // SAFETY: the caller's; live objects.
            unsafe {
                if !first.is_empty() {
                    list.ResourceBarrier(first);
                }
                if any_pairs
                    && let Some(pass) = pass(host)
                {
                    list.SetComputeRootSignature(&pass.root);
                    list.SetPipelineState(&pass.pso);
                    list.SetComputeRootShaderResourceView(1, source.GetGPUVirtualAddress());
                    for ((shadow, _), copy) in dirty.iter().zip(&self.plan.copies).filter(|(_, c)| c.pairs.1 > 0) {
                        list.SetComputeRootUnorderedAccessView(2, shadow.buffer_gpu());
                        const MOST: u32 = 64 * D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
                        let (at, words) = copy.pairs;
                        let mut done = 0;
                        while done < words {
                            let n = (words - done).min(MOST);
                            let constants = [at as u32 + done * 8, n];
                            list.SetComputeRoot32BitConstants(0, 2, constants.as_ptr().cast(), 0);
                            list.Dispatch(n.div_ceil(64), 1, 1);
                            done += n;
                        }
                    }
                }
                if !last.is_empty() {
                    list.ResourceBarrier(last);
                }
            }
        });
    }

    /// The memory, to be kept until the submission has run.
    pub(super) fn memory(self) -> Memory {
        self.memory
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;

    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    const CAP: u64 = 768 * MIB;

    fn line(wanted: [u32; CLASSES], need: u64, room: u64) -> Line {
        Line { wanted, need, floor: HOT_FLOOR, room }
    }

    fn trimmed(spare: Vec<u64>, line: &Line) -> Vec<u64> {
        let stay = staying(&spare, line);
        spare.into_iter().zip(stay).filter(|&(_, stays)| stays).map(|(size, _)| size).collect()
    }

    fn sweep(need: u64, out: u64, most: &[(u64, u32)]) -> Sweep {
        let mut sweep = Sweep { need, out, ..Sweep::default() };
        for &(size, n) in most {
            sweep.most[class(size)] = n;
        }
        sweep
    }

    fn one_of_each(sizes: &[u64]) -> [u32; CLASSES] {
        let mut wanted = [0; CLASSES];
        for &size in sizes {
            wanted[class(size)] = 1;
        }
        wanted
    }

    #[test]
    fn send_memory_classes_are_doubles_from_8_mib() {
        assert_eq!(class(0), 0);
        assert_eq!(class(LEAST), 0);
        assert_eq!(class(16 * MIB - 1), 0);
        assert_eq!(class(16 * MIB), 1);
        assert_eq!(class(64 * MIB), 3);
        assert_eq!(class(192 * MIB), class(128 * MIB));
        assert_eq!(class(2 * GIB), CLASSES - 2);
        assert_eq!(class(4 * GIB), CLASSES - 1);
        assert_eq!(class(u64::MAX), CLASSES - 1);
        assert_eq!(fit([64 * MIB, 16 * MIB, 32 * MIB].into_iter(), 12 * MIB), Some(1));
        assert_eq!(fit([8 * MIB].into_iter(), 12 * MIB), None);
    }

    #[test]
    fn send_memory_is_made_by_doubles_then_in_steps_then_at_its_own_size() {
        assert_eq!(made_for(1), LEAST);
        assert_eq!(made_for(30 * MIB), 32 * MIB);
        assert_eq!(made_for(STEP), STEP);
        assert_eq!(made_for(STEP + 1), 2 * STEP);
        assert_eq!(made_for(100 * MIB), 128 * MIB);
        assert_eq!(made_for(BIG), BIG);
        assert_eq!(made_for(257 * MIB), 257 * MIB);
        assert_eq!(made_for(257 * MIB + 1), 257 * MIB + (64 << 10));
        assert_eq!(made_for(2112 * MIB), 2112 * MIB);
        assert!(made_for(2 * GIB + 1) < 4 * GIB);
        for size in [65 * MIB, 200 * MIB + 1, BIG - 1] {
            assert!(made_for(size) >= size && made_for(size) - size < STEP, "{size}");
        }
    }

    #[test]
    fn in_use_counts_the_most_at_once_between_sweeps() {
        let used = InUse::new();
        used.lend(32 * MIB, 32 * MIB);
        used.lend(32 * MIB, 32 * MIB);
        used.lend(128 * MIB, 8 * MIB);
        used.back(32 * MIB, 32 * MIB);
        used.back(32 * MIB, 32 * MIB);
        used.lend(32 * MIB, 32 * MIB);
        assert_eq!(used.roll(), sweep(72 * MIB, 40 * MIB, &[(32 * MIB, 2), (128 * MIB, 1)]));
        assert_eq!(used.roll(), sweep(40 * MIB, 40 * MIB, &[(32 * MIB, 1), (128 * MIB, 1)]));
        used.back(32 * MIB, 32 * MIB);
        used.back(128 * MIB, 8 * MIB);
        used.back(128 * MIB, 8 * MIB);
        assert_eq!(used.roll(), sweep(40 * MIB, 0, &[(32 * MIB, 1), (128 * MIB, 1)]));
        assert_eq!(used.roll(), Sweep::default());
    }

    #[test]
    fn a_trim_keeps_what_was_in_use_lately_whatever_ram_is_free() {
        let mut wanted = [0; CLASSES];
        wanted[class(64 * MIB)] = 1;
        wanted[class(32 * MIB)] = 1;
        wanted[class(8 * MIB)] = 1;
        let sizes = [32 * MIB, 64 * MIB, 8 * MIB, 32 * MIB, 16 * MIB, 8 * MIB];
        assert_eq!(staying(&sizes, &line(wanted, 0, 0)), [true, true, true, false, false, false]);
        let small = one_of_each(&[8 * MIB]);
        assert_eq!(staying(&[16 * MIB, 8 * MIB, 8 * MIB], &line(small, 0, 0)), [false, true, true]);
        assert_eq!(staying(&[128 * MIB, 192 * MIB], &line(one_of_each(&[128 * MIB]), 0, 0)), [false, true]);
        let seen: VecDeque<_> = [sweep(32 * MIB, 0, &[(32 * MIB, 1)])].into_iter().collect();
        assert!(trimmed(vec![32 * MIB, 8 * MIB], &trim_line(true, &seen, 16 * GIB, CAP)).is_empty());
        assert_eq!(trimmed(vec![32 * MIB, 8 * MIB], &trim_line(false, &seen, 0, CAP)), [32 * MIB]);
        assert_eq!(trimmed(vec![32 * MIB, 8 * MIB], &trim_line(false, &seen, 16 * GIB, CAP)), [32 * MIB, 8 * MIB]);
    }

    #[test]
    fn parallel_copy_threshold_requires_multiple_tasks() {
        assert!(!parallel_copy_work(PARALLEL_COPY_MIN_RUNS, COPY_TASK_BYTES as u64, false));
        assert!(parallel_copy_work(PARALLEL_COPY_MIN_RUNS, PARALLEL_COPY_SMALL_BYTES, false));
        assert!(!parallel_copy_work(PARALLEL_COPY_MIN_RUNS - 1, PARALLEL_COPY_SMALL_BYTES, false));
        assert!(parallel_copy_work(1, PARALLEL_COPY_MIN_BYTES, false));
        assert!(parallel_copy_work(1, 0, true));
    }

    #[test]
    fn pack_copy_tasks_splits_large_and_groups_small() {
        let moves = vec![
            (0x1000, 0x2000, 4096),
            (0x3000, 0x4000, 8192),
            (0x10_0000, 0x20_0000, COPY_TASK_BYTES * 2 + 5000),
            (0x90_0000, 0xa0_0000, 1024),
        ];
        let (pieces, tasks) = pack_copy_tasks(&moves);
        assert!(tasks.len() >= 3);
        let mut covered = 0usize;
        let mut reconstructed = Vec::new();
        for &(lo, hi) in &tasks {
            assert!(lo < hi);
            assert_eq!(lo, covered);
            covered = hi;
            for &p in &pieces[lo..hi] {
                reconstructed.push(p);
            }
        }
        assert_eq!(covered, pieces.len());
        let expected_bytes: usize = moves.iter().map(|m| m.2).sum();
        let actual_bytes: usize = reconstructed.iter().map(|m| m.2).sum();
        assert_eq!(actual_bytes, expected_bytes);
        // Verify contiguous reconstruction of the large split move
        assert_eq!(reconstructed[2], (0x10_0000, 0x20_0000, COPY_TASK_BYTES));
        assert_eq!(reconstructed[3], (0x10_0000 + COPY_TASK_BYTES, 0x20_0000 + COPY_TASK_BYTES, COPY_TASK_BYTES));
        assert_eq!(reconstructed[4], (0x10_0000 + COPY_TASK_BYTES * 2, 0x20_0000 + COPY_TASK_BYTES * 2, 5000));
    }

    #[test]
    fn pack_copy_tasks_handles_empty_exact_and_zero_length() {
        let (pieces, tasks) = pack_copy_tasks(&[]);
        assert!(pieces.is_empty());
        assert!(tasks.is_empty());

        let (pieces, tasks) = pack_copy_tasks(&[(0x1000, 0x2000, 0), (0x3000, 0x4000, 0)]);
        assert!(pieces.is_empty());
        assert!(tasks.is_empty());

        let (pieces, tasks) = pack_copy_tasks(&[
            (0x1000, 0x2000, 0),
            (0x10_0000, 0x20_0000, COPY_TASK_BYTES),
            (0x30_0000, 0x40_0000, 0),
        ]);
        assert_eq!(pieces, vec![(0x10_0000, 0x20_0000, COPY_TASK_BYTES)]);
        assert_eq!(tasks, vec![(0, 1)]);
    }
}
