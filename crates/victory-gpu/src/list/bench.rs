//! What translating the title's list calls costs: a gameplay frame's worth of
//! them (about 6,000 draws in 200 lists, as the play logs of 2026-11-28 show)
//! made by eight threads of ours through the list methods the translating
//! threads call (`VICTORY_THIN`), with the title's own pipelines (those an
//! earlier run drew with, from the cache folder's `known-pipelines.bin`), a
//! view heap whose tables hold textures, buffers and constants shared by all
//! threads, vertex and index buffers in title memory, render targets and a
//! depth target. Only the translation is timed: each frame's lists are then
//! submitted, untimed, so textures are uploaded once as in a run
//! (`VICTORY_BENCH_SUBMIT=0`: not).
//!
//! Ignored by default (it needs an earlier run's cache folder). Run it with
//!
//! ```text
//! VICTORY_BENCH_CACHE=<folder with pipelines\ and shaders\> \
//!   cargo test --release -p victory-gpu --lib list::bench -- --ignored --nocapture --test-threads=1
//! ```
//!
//! `VICTORY_BENCH_CACHE` is copied from nowhere: give a copy of the cache
//! folder (its `shaders` folder is written to). `VICTORY_BENCH_FRAMES` (30),
//! `VICTORY_BENCH_THREADS` (8), `VICTORY_BENCH_PIPELINES` (160): sizes.
//! `VICTORY_BENCH_PROFILE=1`: the translating threads are sampled every
//! quarter millisecond and the functions they were in are printed.
//! `VICTORY_BENCH_AB=<switch>[,<switch>..]`: those switches of `toggled!`
//! are turned off and on frame by frame, and the median on/off ratio of
//! the frame pairs is printed.

use super::*;
use crate::draw::{IndexView, VertexView};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use victory_shader::{ResourceType, RootType};
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

/// Lists a thread records in a frame, and draws in a list: 8 × 25 lists of
/// 30 draws, 6,000 draws a frame.
const LISTS: usize = 25;
const DRAWS: usize = 30;
/// Draws with one pipeline before the next of the list's pass.
const RUN: usize = 6;
/// Textures, meshes, and tables per pipeline and slot.
const TEXTURES: usize = 4000;
const MESHES: usize = 3000;
const MATERIALS: usize = 12;
const BUFFERS: usize = 512;

/// Whether each frame's lists run on the card after it
/// (`VICTORY_BENCH_SUBMIT=0`: not).
fn submit() -> bool {
    std::env::var_os("VICTORY_BENCH_SUBMIT").is_none_or(|v| v != "0")
}

fn env(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

/// xorshift64*.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    /// One of `n`, the first ones far more often (a few textures and meshes
    /// are everywhere, most are in a few places).
    fn skewed(&mut self, n: usize) -> usize {
        ((self.unit().powi(3) * n as f64) as usize).min(n - 1)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// A pipeline and what its draws set.
struct Pipe {
    this: This,
    /// Root slot and the tables to pick from.
    tables: Vec<(u32, Vec<u64>)>,
    /// Root slot and dwords of its constants.
    constants: Vec<(u32, u32)>,
    /// Root slots of root views.
    views: Vec<u32>,
    /// Vertex buffer slots read.
    vertex_slots: u32,
}

/// Room in a descriptor heap, handed out in order.
struct Room {
    start: u64,
    end: u64,
    at: u64,
}

impl Room {
    fn new(heap: This, count: u64) -> Room {
        let h = crate::descriptor::heap(heap);
        let step = if h.samplers() { 16 } else { 32 };
        Room { start: h.start, end: h.start + step * count, at: h.start }
    }
    fn take(&mut self, bytes: u64) -> Option<u64> {
        let at = self.at;
        (at + bytes <= self.end).then(|| {
            self.at += bytes.next_multiple_of(32);
            at
        })
    }
}

/// Everything the threads share.
struct World {
    heaps: [This; 2],
    pipes: Vec<Pipe>,
    meshes: Vec<([VertexView; 4], IndexView)>,
    /// Root views point into it.
    ring: u64,
}

// SAFETY: the title objects named live as long as the process, and the
// translating threads share them as the title's threads do.
unsafe impl Sync for World {}
// SAFETY: as above; each thread records its own lists.
unsafe impl Send for Lists {}
unsafe impl Sync for Lists {}

fn buffer_address(buffer: This) -> u64 {
    crate::resource::buffer_bytes(buffer).map(|(p, _)| p as u64).expect("a buffer")
}

fn build(cache: &std::path::Path, most: usize) -> World {
    crate::pipeline::known::use_translations(cache.join("shaders"));
    let pipelines = cache.join("pipelines");
    let keys: HashSet<String> = std::fs::read_to_string(pipelines.join("early-pipelines.txt"))
        .unwrap_or_default()
        .lines()
        .map(|l| l.trim().to_owned())
        .filter(|l| l.len() == 32)
        .collect();
    let began = std::time::Instant::now();
    let made = crate::pipeline::known::bench_pipelines(&pipelines, &keys, most, |p| {
        !p.compute && !p.mesh && p.stages.len() == 2
    });
    eprintln!("bench: {} title pipelines of {} drawn with made in {:.1} s", made.len(), keys.len(), began.elapsed().as_secs_f64());
    assert!(!made.is_empty(), "no pipelines: VICTORY_BENCH_CACHE must hold an earlier run's cache folder");

    let views = crate::descriptor::test_heap(0, 1 << 20, true);
    let samplers = crate::descriptor::test_heap(1, 2048, true);
    let mut rooms = [Room::new(views, 1 << 20), Room::new(samplers, 2048)];
    let textures: Vec<This> = (0..TEXTURES).map(|i| crate::resource::test_texture(64 << (i % 3), 64, 28, 0)).collect();
    // Most of the title's textures are views of memory it placed them in
    // (device 0x230): as many again, 64 KiB apart in one stretch.
    let placed_memory = buffer_address(crate::resource::test_buffer(TEXTURES as u64 * (64 << 10)));
    let placed = |i: usize| {
        let width = 64u32 << (i % 3);
        let mut resource = [0u32; 14];
        resource[0] = 3;
        resource[4] = width;
        resource[6] = 64;
        resource[7] = 1 | 1 << 16;
        resource[8] = 28;
        resource[9] = 1;
        let address = placed_memory + i as u64 * (64 << 10);
        let mut view = [0u32; 16];
        view[..6].copy_from_slice(&[28, 4, 0x1688, 0, 0, 1]);
        view[10] = address as u32;
        view[11] = (address >> 32) as u32;
        (resource, view)
    };
    let storage: Vec<This> = (0..64).map(|_| crate::resource::test_texture(256, 256, 28, 4)).collect();
    // Buffers of 256 KiB: views of them, vertices and indices.
    let datas: Vec<This> = (0..BUFFERS).map(|_| crate::resource::test_buffer(256 << 10)).collect();
    let constants = crate::resource::test_buffer(16 << 20);
    let ring = crate::resource::test_buffer(4 << 20);
    let constants_at = buffer_address(constants);
    let mut rng = Rng(0x1234_5678_9abc_def1);
    // The samplers' tables: a few, shared.
    let sampler_desc = |i: u32| {
        let mut d = [0u32; 13];
        d[0] = [0x15, 0x55, 0x0][i as usize % 3];
        d[1..4].copy_from_slice(&[1 + i % 3; 3]);
        d[5] = 1;
        d[12] = f32::MAX.to_bits();
        d
    };
    let mut pipes = Vec::new();
    for &this in &made {
        let p = crate::pipeline::host_pipeline(this).expect("made above");
        let mut by_slot: HashMap<u8, Vec<victory_shader::UsedResource>> = HashMap::new();
        let mut constants_of: HashMap<u8, u32> = HashMap::new();
        let mut views_of = Vec::new();
        for stage in &p.stages {
            let t = stage.translated();
            for u in t.used.iter().filter(|u| u.root == RootType::Table) {
                let entries = by_slot.entry(u.slot).or_default();
                if !entries.iter().any(|e| e.table_offset_dwords == u.table_offset_dwords) {
                    entries.push(*u);
                }
            }
            for u in &t.host.user_data {
                if u.root == RootType::Constants {
                    let n = constants_of.entry(u.slot).or_default();
                    *n = (*n).max(u.dword + 1);
                }
            }
            for &(slot, _) in stage.root_cbvs.iter().chain(&stage.root_srvs).chain(&stage.root_uavs) {
                use victory_shader::emit::{SLOT_FAULTS, SLOT_MEMORY, SLOT_STRIDES, SLOT_TABLE_STRIDES};
                if ![SLOT_FAULTS, SLOT_MEMORY, SLOT_STRIDES, SLOT_TABLE_STRIDES].contains(&slot) && !views_of.contains(&u32::from(slot)) {
                    views_of.push(u32::from(slot));
                }
            }
        }
        let mut tables = Vec::new();
        for (slot, entries) in by_slot {
            let sampling = entries.iter().all(|e| e.kind == ResourceType::Sampler);
            let room = &mut rooms[usize::from(sampling)];
            let bytes = entries.iter().map(|e| e.table_offset_dwords).max().unwrap_or(0) as u64 * 4 + 32;
            let mut made = Vec::new();
            for m in 0..if sampling { 2 } else { MATERIALS } {
                let Some(base) = room.take(bytes) else { break };
                for e in &entries {
                    let handle = base + u64::from(e.table_offset_dwords) * 4;
                    let null = std::ptr::null();
                    match (e.kind, e.dwords) {
                        (ResourceType::Sampler, _) => crate::descriptor::create_sampler(null, &sampler_desc(m as u32), handle),
                        (ResourceType::Cbv, _) => {
                            let at = constants_at + rng.below(16 << 12) as u64 * 256;
                            crate::descriptor::create_cbv(null, &[at as u32, (at >> 32) as u32, 256, 0], handle);
                        }
                        (ResourceType::Srv, 4) => {
                            let first = rng.below(12 << 10) as u32 * 4;
                            let desc = [39, 1, 0x1688, 0, first, 0, 4096, 0, 1, 0];
                            crate::descriptor::create_srv(null, datas[rng.skewed(BUFFERS)], &desc, handle);
                        }
                        (ResourceType::Srv, _) if rng.unit() < 0.75 => {
                            let (resource, view) = placed(rng.skewed(TEXTURES));
                            crate::descriptor::create_placed_srv(null, &resource, &view, handle);
                        }
                        (ResourceType::Srv, _) => {
                            crate::descriptor::create_srv(null, textures[rng.skewed(TEXTURES)], std::ptr::null(), handle);
                        }
                        (ResourceType::Uav, 4) => {
                            let first = rng.below(12 << 10) as u32 * 4;
                            let desc = [39, 1, first, 0, 4096, 0, 0, 0, 1, 0];
                            crate::descriptor::create_uav(null, datas[rng.skewed(BUFFERS)], null, &desc, handle);
                        }
                        (ResourceType::Uav, _) => {
                            crate::descriptor::create_uav(null, storage[rng.below(storage.len())], null, std::ptr::null(), handle);
                        }
                        _ => {}
                    }
                }
                made.push(base);
            }
            if !made.is_empty() {
                tables.push((u32::from(slot), made));
            }
        }
        tables.sort_unstable_by_key(|t| t.0);
        let mut constants: Vec<(u32, u32)> = constants_of.into_iter().map(|(s, n)| (u32::from(s), n)).collect();
        constants.sort_unstable();
        pipes.push(Pipe { this, tables, constants, views: views_of, vertex_slots: p.slots });
    }
    let meshes = (0..MESHES as u64)
        .map(|i| {
            let buffer = buffer_address(datas[i as usize % BUFFERS]);
            let at = buffer + (i / BUFFERS as u64 % 8) * 20480;
            let mut views = [VertexView::default(); 4];
            for (s, v) in views.iter_mut().enumerate() {
                *v = VertexView::new(at + s as u64 * 4096, 4096, 16);
            }
            let index = IndexView::new(at + 16384, 4096, 57);
            (views, index)
        })
        .collect();
    let tables: usize = pipes.iter().map(|p| p.tables.iter().map(|t| t.1.len()).sum::<usize>()).sum();
    eprintln!("bench: {tables} tables, {} of the view heap's slots used", (rooms[0].at - rooms[0].start) / 32);
    World { heaps: [views, samplers], pipes, meshes, ring: buffer_address(ring) }
}

/// A thread's lists and targets.
struct Lists {
    allocator: This,
    lists: Vec<This>,
    targets: [u64; 2],
    depth: u64,
}

fn lists() -> Lists {
    let null = std::ptr::null();
    let mut allocator = null;
    assert_eq!(create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator), S_OK);
    let lists = (0..LISTS)
        .map(|_| {
            let mut list = null;
            assert_eq!(create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list), S_OK);
            close(list);
            list
        })
        .collect();
    let rtvs = crate::descriptor::test_heap(2, 2, false);
    let dsvs = crate::descriptor::test_heap(3, 1, false);
    let start = |h: This| crate::descriptor::heap(h).start;
    let targets = [start(rtvs), start(rtvs) + 128];
    for &t in &targets {
        crate::descriptor::create_rtv(null, crate::resource::test_texture(1280, 720, 28, 1), std::ptr::null(), t);
    }
    let depth = start(dsvs);
    crate::descriptor::create_dsv(null, crate::resource::test_texture(1280, 720, 40, 2), std::ptr::null(), depth);
    Lists { allocator, lists, targets, depth }
}

/// One frame of a thread's lists; the calls made.
fn frame(world: &World, mine: &Lists, rng: &mut Rng) -> u64 {
    let mut calls = 0u64;
    let viewport = D3D12_VIEWPORT { TopLeftX: 0.0, TopLeftY: 0.0, Width: 1280.0, Height: 720.0, MinDepth: 0.0, MaxDepth: 1.0 };
    let scissor = RECT { left: 0, top: 0, right: 1280, bottom: 720 };
    let mut values = [0u32; 64];
    for &list in &mine.lists {
        reset(list, mine.allocator, std::ptr::null());
        state::heaps(list, 2, world.heaps.as_ptr());
        state::targets(list, 2, mine.targets.as_ptr(), 0, &mine.depth);
        state::viewports(list, 1, &viewport);
        state::scissors(list, 1, &scissor);
        state::topology(list, 4);
        calls += 6;
        // The list's pass: a few pipelines, each for a run of draws.
        let pass: Vec<&Pipe> = (0..DRAWS.div_ceil(RUN)).map(|_| &world.pipes[rng.skewed(world.pipes.len())]).collect();
        for d in 0..DRAWS {
            let p = pass[d / RUN];
            let first = d % RUN == 0;
            if first {
                state::set_pipeline(list, p.this);
                calls += 1;
            }
            for (slot, tables) in &p.tables {
                if first || rng.unit() < 0.7 {
                    state::graphics_table(list, *slot, tables[rng.skewed(tables.len())]);
                    calls += 1;
                }
            }
            for &(slot, n) in &p.constants {
                values.iter_mut().take(n as usize).for_each(|v| *v = rng.next() as u32);
                state::graphics_constants(list, slot, n.min(64), values.as_ptr(), 0);
                calls += 1;
            }
            for &slot in &p.views {
                state::graphics_view(list, slot, world.ring + rng.below(4096) as u64 * 256);
                calls += 1;
            }
            if first || rng.unit() < 0.8 {
                let (vertex, index) = &world.meshes[rng.skewed(world.meshes.len())];
                let n = 32 - p.vertex_slots.leading_zeros();
                if n > 0 {
                    state::vertex_buffers(list, 0, n.min(4), vertex.as_ptr());
                    calls += 1;
                }
                state::index_buffer(list, index);
                calls += 1;
            }
            state::draw_indexed(list, 192, 1, 0, 0, 0);
            calls += 1;
        }
        close(list);
        calls += 1;
    }
    calls
}

fn set_pipeline_of(list: This, pipeline: This) {
    super::set_pipeline(list, pipeline);
}

mod state {
    pub(super) use super::super::state::*;
    pub(super) use super::set_pipeline_of as set_pipeline;
}

/// Medians of the frames' times, and the calls a frame.
#[derive(Clone, Copy)]
struct Measured {
    frame_ms: f64,
    /// The threads' time translating (waits for locks included), and the
    /// processor cycles they spent (not).
    cpu_ms: f64,
    cycles: f64,
    calls: u64,
}

/// The cycles this thread has run so far.
fn cycles() -> u64 {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn QueryThreadCycleTime(thread: *mut std::ffi::c_void, cycles: *mut u64) -> i32;
    }
    let mut n = 0u64;
    // SAFETY: this thread's own pseudo handle.
    unsafe { QueryThreadCycleTime(windows_sys::Win32::System::Threading::GetCurrentThread(), &mut n) };
    n
}

/// Whether the switches `VICTORY_BENCH_AB` names are on in frame `f` after
/// the warm-up: off and on in turn, pairs of frames in either order.
fn ab_side(f: usize) -> bool {
    let (pair, second) = (f / 2, f % 2 == 1);
    second != (pair % 2 == 1)
}

/// Each frame measured: (wall ms, thread ms, cycles, calls, side).
type Frames = Vec<(f64, f64, f64, u64, bool)>;

fn run(world: &World, threads: usize, frames: usize, warm: usize, profile: Option<&profile::Sampler>) -> Frames {
    let ab = std::env::var_os("VICTORY_BENCH_AB").is_some();
    let mut measured = Vec::new();
    let all: Vec<Lists> = (0..threads).map(|_| lists()).collect();
    let mut rngs: Vec<Rng> = (0..threads).map(|t| Rng(0x9e37_79b9_7f4a_7c15 ^ ((t as u64 + 1) * 0x1000_0001))).collect();
    for f in 0..warm + frames {
        let side = ab && ab_side(f.saturating_sub(warm));
        crate::switch::set_bench_bits(if side { u32::MAX } else { 0 });
        let began = std::time::Instant::now();
        let busy = AtomicU64::new(0);
        let ran = AtomicU64::new(0);
        let made = AtomicU64::new(0);
        std::thread::scope(|s| {
            for (mine, rng) in all.iter().zip(rngs.iter_mut()) {
                let (busy, made, ran) = (&busy, &made, &ran);
                std::thread::Builder::new()
                    .name("victory-list-bench".into())
                    .spawn_scoped(s, move || {
                        let _sampled = profile.filter(|_| f >= warm).map(|p| p.sample_this());
                        let (t, c) = (std::time::Instant::now(), cycles());
                        made.fetch_add(frame(world, mine, rng), Ordering::Relaxed);
                        ran.fetch_add(cycles() - c, Ordering::Relaxed);
                        busy.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    })
                    .unwrap();
            }
        });
        let wall = began.elapsed().as_secs_f64() * 1e3;
        // What the frame recorded runs (untimed): textures are uploaded once,
        // as in a run, and the dynamic slots come back.
        if submit() {
            let host = crate::host::host().expect("checked");
            for mine in &all {
                let runs: Vec<&crate::host::HostList> = mine.lists.iter().filter_map(|&l| host_list(l)).collect();
                host.execute(&runs);
            }
        }
        crate::frame::test_advance();
        if f >= warm {
            let busy = busy.load(Ordering::Relaxed) as f64 / 1e6;
            measured.push((wall, busy, ran.load(Ordering::Relaxed) as f64, made.load(Ordering::Relaxed), side));
        }
    }
    measured
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// The medians of the frames of one side.
fn summed(frames: &Frames, side: Option<bool>) -> Measured {
    let of: Vec<_> = frames.iter().filter(|f| side.is_none_or(|s| f.4 == s)).collect();
    Measured {
        frame_ms: median(of.iter().map(|f| f.0).collect()),
        cpu_ms: median(of.iter().map(|f| f.1).collect()),
        cycles: median(of.iter().map(|f| f.2).collect()),
        calls: of.first().map_or(0, |f| f.3),
    }
}

fn result(label: &str, m: Measured) {
    eprintln!(
        "BENCH_RESULT{label} ns_per_call={:.1} cycles_per_call={:.0} cpu_ms={:.2} frame_ms={:.2} calls={}",
        m.cpu_ms * 1e6 / m.calls as f64,
        m.cycles / m.calls as f64,
        m.cpu_ms,
        m.frame_ms,
        m.calls
    );
}

#[test]
#[ignore = "needs an earlier run's cache folder (VICTORY_BENCH_CACHE)"]
fn a_frame_of_list_calls_on_eight_threads() {
    let Some(cache) = std::env::var_os("VICTORY_BENCH_CACHE").map(PathBuf::from) else {
        eprintln!("bench: VICTORY_BENCH_CACHE is not set; skipped");
        return;
    };
    if crate::host::host().is_none() {
        eprintln!("bench: no host GPU; skipped");
        return;
    }
    let world = build(&cache, env("VICTORY_BENCH_PIPELINES", 160));
    let threads = env("VICTORY_BENCH_THREADS", 8);
    let frames = env("VICTORY_BENCH_FRAMES", 30);
    let sampler = (std::env::var_os("VICTORY_BENCH_PROFILE").is_some_and(|v| v == "1")).then(profile::Sampler::start);
    let measured = run(&world, threads, frames, 10, sampler.as_ref());
    if std::env::var_os("VICTORY_BENCH_AB").is_some() {
        // Each pair of frames, on against off: the median of the ratios.
        let ratio = |k: usize| {
            let pairs: Vec<f64> = measured
                .chunks_exact(2)
                .map(|p| {
                    let (off, on) = if p[0].4 { (&p[1], &p[0]) } else { (&p[0], &p[1]) };
                    let at = |f: &(f64, f64, f64, u64, bool)| [f.0, f.1, f.2][k] / f.3 as f64;
                    at(on) / at(off)
                })
                .collect();
            median(pairs)
        };
        result("_OFF", summed(&measured, Some(false)));
        result("_ON", summed(&measured, Some(true)));
        eprintln!(
            "BENCH_AB pairs={} on/off: thread time {:.3}, cycles {:.3}, wall {:.3}",
            measured.len() / 2,
            ratio(1),
            ratio(2),
            ratio(0)
        );
    }
    let m = summed(&measured, None);
    eprintln!(
        "bench: {} calls a frame on {threads} threads, median of {frames} frames: {:.2} ms a frame, {:.1} ms of CPU, {:.0} ns a call",
        m.calls,
        m.frame_ms,
        m.cpu_ms,
        m.cpu_ms * 1e6 / m.calls as f64
    );
    result("", m);
    if let Some(s) = sampler {
        s.report();
    }
}

/// A sampling profiler of the bench's own threads: each is suspended every
/// quarter millisecond, its stack walked, and the functions (inlined ones
/// too) counted.
mod profile {
    use std::collections::HashMap;
    use std::sync::Mutex;
    use std::os::windows::ffi::OsStrExt;
    use std::sync::atomic::{AtomicBool, Ordering};
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::System::Diagnostics::Debug::*;
    use windows_sys::Win32::System::Threading::*;

    const DEPTH: usize = 48;

    #[repr(C, align(16))]
    struct Aligned(CONTEXT);

    pub(super) struct Sampler {
        threads: std::sync::Arc<Mutex<Vec<(u32, usize)>>>,
        stacks: std::sync::Arc<Mutex<Vec<[u64; DEPTH]>>>,
        stop: std::sync::Arc<AtomicBool>,
        thread: Option<std::thread::JoinHandle<()>>,
    }

    pub(super) struct Sampled(std::sync::Arc<Mutex<Vec<(u32, usize)>>>, u32);

    impl Drop for Sampled {
        fn drop(&mut self) {
            let mut threads = self.0.lock().unwrap();
            if let Some(i) = threads.iter().position(|t| t.0 == self.1) {
                let (_, handle) = threads.swap_remove(i);
                // SAFETY: opened by `sample_this`.
                unsafe { CloseHandle(handle as HANDLE) };
            }
        }
    }

    impl Sampler {
        pub(super) fn start() -> Sampler {
            let threads = std::sync::Arc::new(Mutex::new(Vec::<(u32, usize)>::new()));
            let stacks = std::sync::Arc::new(Mutex::new(Vec::with_capacity(1 << 20)));
            let stop = std::sync::Arc::new(AtomicBool::new(false));
            let (t, k, s) = (threads.clone(), stacks.clone(), stop.clone());
            let thread = std::thread::spawn(move || {
                let mut frames = vec![[0u64; DEPTH]; 64];
                while !s.load(Ordering::Relaxed) {
                    let mut n = 0;
                    {
                        let threads = t.lock().unwrap();
                        for &(_, handle) in threads.iter() {
                            if n < frames.len() && walk(handle as HANDLE, &mut frames[n]) {
                                n += 1;
                            }
                        }
                    }
                    k.lock().unwrap().extend_from_slice(&frames[..n]);
                    std::thread::sleep(std::time::Duration::from_micros(250));
                }
            });
            Sampler { threads, stacks, stop, thread: Some(thread) }
        }

        /// This thread is sampled until the result is dropped.
        pub(super) fn sample_this(&self) -> Sampled {
            // SAFETY: plain thread calls.
            let (id, handle) = unsafe {
                let id = GetCurrentThreadId();
                (id, OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, 0, id))
            };
            self.threads.lock().unwrap().push((id, handle as usize));
            Sampled(self.threads.clone(), id)
        }

        pub(super) fn report(mut self) {
            self.stop.store(true, Ordering::Relaxed);
            if let Some(t) = self.thread.take() {
                let _ = t.join();
            }
            let stacks = std::mem::take(&mut *self.stacks.lock().unwrap());
            let names = Names::new();
            let mut inclusive: HashMap<String, u64> = HashMap::new();
            let mut own: HashMap<String, u64> = HashMap::new();
            let mut lines: HashMap<String, u64> = HashMap::new();
            let mut cache: HashMap<u64, Vec<(String, String)>> = HashMap::new();
            for stack in &stacks {
                let mut seen: Vec<String> = Vec::new();
                for (depth, &pc) in stack.iter().take_while(|&&pc| pc != 0).enumerate() {
                    // (Return addresses: the call is just before.)
                    let at = if depth == 0 { pc } else { pc - 1 };
                    let frames = cache.entry(at).or_insert_with(|| names.of(at));
                    for (i, (name, line)) in frames.iter().enumerate() {
                        if depth == 0 && i == 0 {
                            *own.entry(name.clone()).or_default() += 1;
                            *lines.entry(line.clone()).or_default() += 1;
                        }
                        if !seen.contains(name) {
                            seen.push(name.clone());
                            *inclusive.entry(name.clone()).or_default() += 1;
                        }
                    }
                }
            }
            let total = stacks.len().max(1) as f64;
            let print = |what: &str, map: &HashMap<String, u64>, n: usize| {
                let mut v: Vec<_> = map.iter().collect();
                v.sort_by(|a, b| b.1.cmp(a.1));
                eprintln!("profile: {what} ({} samples)", stacks.len());
                for (name, count) in v.into_iter().take(n) {
                    eprintln!("  {:5.1}%  {name}", *count as f64 * 100.0 / total);
                }
            };
            print("inclusive", &inclusive, 90);
            print("self", &own, 40);
            print("self, by line", &lines, 40);
        }
    }

    /// The stack of `thread` into `out` (zeros after its end).
    fn walk(thread: HANDLE, out: &mut [u64; DEPTH]) -> bool {
        out.fill(0);
        // SAFETY: a thread of this process; nothing here allocates or takes
        // a lock it may hold while it is suspended.
        unsafe {
            if SuspendThread(thread) == u32::MAX {
                return false;
            }
            let mut context = Aligned(std::mem::zeroed());
            context.0.ContextFlags = CONTEXT_FULL_AMD64;
            let mut ok = GetThreadContext(thread, &mut context.0) != 0;
            if ok {
                for slot in out.iter_mut() {
                    let pc = context.0.Rip;
                    if pc == 0 {
                        break;
                    }
                    *slot = pc;
                    let mut base = 0u64;
                    let entry = RtlLookupFunctionEntry(pc, &mut base, std::ptr::null_mut());
                    if entry.is_null() {
                        // A leaf: the return address is on top of the stack.
                        context.0.Rip = (context.0.Rsp as *const u64).read();
                        context.0.Rsp += 8;
                    } else {
                        let mut data = std::ptr::null_mut();
                        let mut frame = 0u64;
                        RtlVirtualUnwind(0, base, pc, entry, &mut context.0, &mut data, &mut frame, std::ptr::null_mut());
                    }
                }
            } else {
                ok = false;
            }
            ResumeThread(thread);
            ok
        }
    }

    /// Names of code addresses (dbghelp), with the functions inlined there.
    struct Names(HANDLE);

    impl Names {
        fn new() -> Names {
            // SAFETY: plain dbghelp calls on this process.
            unsafe {
                let process = GetCurrentProcess();
                SymSetOptions(SYMOPT_UNDNAME | SYMOPT_DEFERRED_LOADS | SYMOPT_LOAD_LINES);
                // (The test's own symbols lie beside it.)
                let dir: Vec<u16> = std::env::current_exe()
                    .ok()
                    .and_then(|e| e.parent().map(|d| d.as_os_str().to_owned()))
                    .unwrap_or_default()
                    .encode_wide()
                    .chain([0])
                    .collect();
                SymInitializeW(process, dir.as_ptr(), 1);
                Names(process)
            }
        }

        /// Innermost first: (function, file:line).
        fn of(&self, at: u64) -> Vec<(String, String)> {
            let mut out = Vec::new();
            // SAFETY: dbghelp calls with room as they ask.
            unsafe {
                let inlined = SymAddrIncludeInlineTrace(self.0, at);
                let mut context = 0u32;
                let mut index = 0u32;
                if inlined > 0 && SymQueryInlineTrace(self.0, at, 0, at, at, &mut context, &mut index) != 0 {
                    for i in 0..inlined {
                        out.push(self.named(at, Some(context + i)));
                    }
                }
                out.push(self.named(at, None));
            }
            out
        }

        unsafe fn named(&self, at: u64, inline: Option<u32>) -> (String, String) {
            #[repr(C)]
            struct Symbol {
                info: SYMBOL_INFO,
                rest: [u8; 1024],
            }
            // SAFETY: as `of`.
            unsafe {
                let mut s: Symbol = std::mem::zeroed();
                s.info.SizeOfStruct = size_of::<SYMBOL_INFO>() as u32;
                s.info.MaxNameLen = 1024;
                let mut displacement = 0u64;
                let found = match inline {
                    Some(c) => SymFromInlineContext(self.0, at, c, &mut displacement, &mut s.info),
                    None => SymFromAddr(self.0, at, &mut displacement, &mut s.info),
                } != 0;
                let name = if found {
                    let bytes = std::slice::from_raw_parts(s.info.Name.as_ptr().cast::<u8>(), s.info.NameLen as usize);
                    short(&String::from_utf8_lossy(bytes))
                } else {
                    format!("{at:#x}")
                };
                let mut line: IMAGEHLP_LINE64 = std::mem::zeroed();
                line.SizeOfStruct = size_of::<IMAGEHLP_LINE64>() as u32;
                let mut d = 0u32;
                let has = match inline {
                    Some(c) => SymGetLineFromInlineContext(self.0, at, c, 0, &mut d, &mut line),
                    None => SymGetLineFromAddr64(self.0, at, &mut d, &mut line),
                } != 0;
                let place = if has && !line.FileName.is_null() {
                    let file = std::ffi::CStr::from_ptr(line.FileName.cast()).to_string_lossy();
                    let file = file.rsplit(['\\', '/']).take(2).collect::<Vec<_>>();
                    format!("{}/{}:{}", file.get(1).copied().unwrap_or(""), file[0], line.LineNumber)
                } else {
                    name.clone()
                };
                (name, place)
            }
        }
    }

    /// A name without its crate hash.
    fn short(name: &str) -> String {
        let name = name.strip_prefix("victory_gpu::").unwrap_or(name);
        match name.rfind("::h") {
            Some(i) if name[i + 3..].chars().all(|c| c.is_ascii_hexdigit()) => name[..i].to_owned(),
            _ => name.to_owned(),
        }
    }
}
