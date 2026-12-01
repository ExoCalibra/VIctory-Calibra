# VIctory-Calibra

**CPU-wall, NVIDIA RTX (12 GB / Wave32), water reflection, and Keyboard & Mouse optimization fork of [VIctory](https://github.com/Marvisak/VIctory) / [VIctory-NVIDIA](https://github.com/trustno1-coder/VIctory-NVIDIA) / [foxhound](https://github.com/readmet3xt-lab/foxhound).**

> **Clean-room & asset policy:** This repository contains **no game files, code, shaders, or copyrighted assets**. You must supply your own legally obtained dump of the Xbox Series title build (`game_scarlett_master.exe`). Not affiliated with or endorsed by the title's developer/publisher, Microsoft, NVIDIA, or AMD. See [docs/asset-policy.md](docs/asset-policy.md).

---

## Highlights — What VIctory-Calibra Adds

Built, profiled, and verified on **Windows 11 · AMD Ryzen 7 7800X3D (8C/16T) · NVIDIA GeForce RTX 3080 Ti 12 GB (SM 6.8, Wave32) · 64 GB RAM**, focusing on the real bottlenecks measured in gameplay logs rather than guesswork.

### 1. CPU-Wall Optimization Pack
On modern RTX GPUs, the host GPU spends most of the frame idle while the single-threaded async submission thread (`queue::behind`) and parallel command-list translators (`VICTORY_THIN`) cap frame rate. VIctory-Calibra attacks each measured hot spot directly:

- **Allocator & Link-Time Optimization**
  - **`mimalloc 0.1.52`** as the global allocator (eliminates Windows heap lock contention across thin threads, submit thread, and pipeline workers).
  - **`lto = "fat"`** (`codegen-units = 1`, `target-cpu=x86-64-v3`) for cross-crate hot-path inlining.
- **Lock-Free Buffer Refreshes & Write Watch**
  - **3-level lock-free `PageEpochs` + `VICTORY_WATCH_FAST_JOURNAL=1`** (`#3382`, `#4757`): replaces `BTreeMap` walks and dead `Journal::written` inserts with O(1) atomic page-epoch lookups/swaps (`collect_range`, `any_after`, `all_within`, `swap`) and waiter-gated `ASKING` condvar wakeups.
  - **Configurable sparse write-watch gap (`#4571`, `VICTORY_ASK_ONCE_GAP_KB`, default `8192` KiB) & lock-free `opened_for_writing` (`#4027`, `VICTORY_COPY_OPEN_UNLOCKED`):** keeps `VICTORY_ASK_FIRST` / `sync_heaps` waits low (`~0.5 ms`) by default while supporting tighter sparse gaps for A/B testing, and removes guards-lock waits on title writes.
  - **Lock-free `Shadow::copied` + 64-slot `VICTORY_RANGE_MEMO`** (`#3818`): per-page `AtomicU64` copy epochs with SeqLock `ranged` + 64-slot range memo, stopping repeated re-reads of unchanged sub-64 KiB ranges from large heap/vertex/constant buffers.
  - **Zero-alloc refresh & submit coalescing**: generation-cached `watch::ahead` snapshot (`#4532`), byte-balanced 128 KiB parallel `Batch::fill()` + range-filtered `CARDED` (`#4757`, `VICTORY_COPIES_FILLS_FAST=1`), fast no-op `Batch::add` / `flush` skip (`#4774`, `VICTORY_FLUSH_FAST_NOOP=1` + `_V2=1`), lock-free `AskedFirst` spin + largest-first texture refresh ordering (`Broadside-RT#41`), cached `wide_threads()`, pre-reserved `does_of`, thread-local `MERGE_WAS` scratch (`foxhound@f00857a4`, `Leslie@53bcfc6e`/`e74aa92d`), O(1) declared-buffer identity index (`#4394`), in-place `join_ranges` + `pending_refresh_spans` (`#2665`), pre-joined `Flight.written` (`#3958`), cross-list contiguous `Batch::join_copy` (`#2512`), view-memory `GetWriteWatch` skip (`#2745`), empty-journal `copy_stale` fast exit (`#4294`), coalesced pending-gap watches (`#2656`), and **`VICTORY_GUARD_FIRST`** (`#4247`).
- **GPU Priority, Batched Card Compares, Indirect Fast Path, Relay Landing & Sweeps**
  - **High-priority D3D12 queues & GPU process scheduling (`Marvisak#3921`):** elevates both direct and Streamline proxy queues (`VICTORY_QUEUE_HIGH=1`) and requests high process GPU scheduling priority (`VICTORY_GPU_PRIO=1`).
  - **Batched card compare compute shader (`foxhound@40b7f157`, `VICTORY_CARD_BATCH=1`) + single-record indirect fast path (`Marvisak#3913`) + hash read-once (`#4677`):** collapses dozens of per-buffer `CARD_COMPARE` dispatches + barriers into one batched compute dispatch via a 2 MiB job ring, skips `GroupMemoryBarrierWithGroupSync` + `groupshared` traffic on 1-record indirect clamps, and avoids double-reading prior hashes in `sync()`.
  - **`VICTORY_LAZY_COMPARE_MB=64` & `VICTORY_LAZY_NARROW=1`** (`f7cc776d`): compares large heaps (e.g., 174 MB constants heap) only on recently written/swept pieces instead of whole-buffer scans on every submission, and narrows `card_steps` / `late_blocked` waits to those pieces.
  - **Fast relay, landing & opt-in lazy GPU-owned memory:** `VICTORY_RELAY_COPY=1` async DMA copy-queue fetches (with `VICTORY_LAND_CAPTURE` kept opt-in/off after A/B logs showed DMA copy-queue is ~10.5 ms faster on RTX 3080 Ti), 8-byte word-skipping `mask_runs` (`klbf-lab@2637248a`), parallel disjoint `texback::land_batch` + `RwLock` `TICKETS` (`#4682`), 4× AVX2 unrolled `safecopy::differ` (`#4648`), zero-alloc in-place `land::ordered` (`#4006`), batched `constant_slots_batch` (`c2ed6561`), 64-stripe `Shadow::merging` (`c2ed6561`), zero-churn `send::take` & `card_before` (`#2587`), batched landing notes + lock-free view bounds (`#3480`), deferred command-list recycling (`#4109`), relay `bury()` offload (`#3482`), and opt-in **`VICTORY_GPU_OWNED=1`** (`foxhound#283`, default off: lazy on-demand 64 KiB VEH puller for GPU-only VRAM buffers).
  - **Opt-in even present pacing (`#4635`, `VICTORY_PRESENT_PACE=0` in launcher):** off-thread smoothed present pacing (opt-in via `-More @{VICTORY_PRESENT_PACE='1'}` so low-FPS heavy scenes avoid extra 26–38 ms present holds; automatically bypassed when DLSS/FSR Frame Gen or a Streamline/FidelityFX proxy swap chain is active).
  - **Driving streaming, textures, XMem & DirectStorage:** single-CCD DirectStorage tuning (`#4639`) + non-blocking staging scheduler (`#2332`, `VICTORY_DSTORAGE_STAGING_NEXT=1`), room-aware `VICTORY_TEXTURE_FAST_QUEUE=1` (`#4756`) + hot-sampled missing-texture priority & early-wake held slots (`#2608`, `#3832`), pressure-only sampled eviction (`#4580`, `VICTORY_SAMPLED_EVICT=pressure`), race-safe `slot_evict_aside` backoff (`#4465`), lazy `texture_widest_free()` pool scan skip (`#4768`), cold new guarded textures (`#4509`) + per-frame blind-hash dedup (`foxhound#287`), configurable hash cadence + page-mixed turn spread (`VICTORY_TEXTURE_HASH_EVERY=64`, `VICTORY_TEXTURE_TURN_SPREAD=1`, `#4530`, `#1712`), configurable 64 KiB buffer store refill (`#4644`: `VICTORY_AHEAD_CARD_PCT=70`, `VICTORY_BUFFERS_KEPT=1024`, `VICTORY_AHEAD_NORMAL=0`), XMem placeholder coalescing (`#4760`), single-lock `VICTORY_MAP_ONCE=1` page-mapping copies (`#3850`), skipping untouched `PageRange` spans in `land_before_remap` (`#3277`), off-thread race-safe slot eviction (`VICTORY_SLOT_EVICT_ASIDE=1`, `#3750`), soft texture budget + 512 MB VRAM reserve (`VICTORY_TEXTURE_SOFT_MB=4096`), gated at-rest sweeps (`#4226`, `VICTORY_SWEEP_PRESSED_MS=3000`), and off-thread send/detile pool trimming (`#3994`, `#2633`).
- **Command-List Translation, Barriers & SIMD Asset Unpacking**
  - **16-way sharded `RETIRED` + 256-item per-thread retire batching** (`#3565`): eliminates global retirement mutex contention across all `VICTORY_THIN` translator threads.
  - **Cached `ID3D12GraphicsCommandList1`/`2`/`4`/`6`/`7` interfaces on `HostList`:** removes per-call COM `QueryInterface` + `Release` overhead from `DispatchMesh`, `OMSetDepthBounds`, `WriteBufferImmediate`, hardware RT BVH builds, and placed-copy barriers.
  - **Table/Wait/Barrier elimination**: `VICTORY_TABLE_SAME=1`, `VICTORY_QUIET_WAITS=1`, `VICTORY_WAIT_SHARE=1`, `VICTORY_UAV_FOLD=1`, batched `QueueFlusher` (`#2529`), zero-alloc `Few<_, 8>` `set_targets` (`#2554`), fast `AddressHash` `ListMap` (`#2510`), `update_changed_records::<32/16>` (`#3038`), per-thread `VICTORY_SHAPE_CACHE` (`#2804`), and `VICTORY_ROOT_SAME` / `VICTORY_ROOT_TAILS`.
  - **SIMD media & asset paths**: **Zen 4 AVX-512 BCPack** vector payload rounds (adapted from `#3798`) with thread-local reusable BC6H/BC7 history rings (`#4148`), **4× axis-split XOR texture detiling** (`#2543`), **band-tiled wide non-XOR texture detiling** (`#4545`), **AVX2 real-FFT audio DSP convolution** (`#4433`), and Series S HUD-less composite fast path (`#4282`).

### 2. Shader-Compile Stutter & Freeze Elimination
- **Per-PSO `Completion` condvar (`foxhound#236`) & `warm.rs` `park_timeout` watchdog (`foxhound#98`):** eliminates global `DONE` thundering-herd wakeups across waiting title threads when unrelated PSOs finish compiling, and exits `victory warm` subprocess watchdogs instantly without sleeping 500 ms per chunk.
- **Worker-offloaded compute PSOs (`VICTORY_PIPELINE_COMPUTE_WAIT_MS=100`, `VICTORY_PIPELINE_COMPUTE_WAIT_ONCE_MS=100`):** non-screen compute pipelines queue onto the `WAITED` worker lane with a shared per-frame budget and per-pipeline cumulative cap instead of compiling inline on `VICTORY_THIN` recording threads — eliminating 3–8.4 s cold DXR/material compute freezes (`title_wait_present` max reduced `-88%`) while fast compute passes and cached loads finish on frame 1 and `scene_input` passes (e.g., face blend shapes) retain the dedicated screen-worker lane.
- **`WAITED` worker priority lane** (`#4255` concept): pipelines that a live frame is actively blocked on jump ahead of background `REQUESTED`/`EARLY` compiles and run at `THREAD_PRIORITY_NORMAL`.
- **`VICTORY_PIPELINE_WAIT_ONCE_MS=50`** (`#3819`, scoped safely to non-screen draw pipelines): caps cold non-screen draw waits to 50 ms once per run so newly encountered driving shaders never stall a frame for half a second, while screen and lighting-bake passes still wait in full.
- **8C/16T worker tuning:** caps gameplay pipeline workers to `6` (`12` during offline `-Preload`) alongside `VICTORY_JOIN_PARTS=8` and `VICTORY_PASSES_HOT=1` so background compiles do not starve active rendering threads.

### 3. Visual Accuracy — Water Reflections, Hair PSO Fix & Accelerated DXR 1.1 HWRT
- **Sea-Surface Water Reflection Pack:** bit-exact Wave64-in-Wave32 folding (`fold.rs`), exact 32-lane reductions (`#2261`, `#1773`), `TextureCubeArray` + `0x403` metadata, dword address alignment & fixed-trip loop fixes (`#2522`, `#2421`, `#2387`, `#3871`/`#3896`), ambient specular stand-in (`#3580`), and **surgical `VICTORY_WAVE_FOLDED_SKIP`** so light reflection/denoiser shaders run bit-exact while giant 128–680 KB shadow/irradiance/volumetrics shaders avoid 30–41s NVIDIA PSO compile stalls and register spilling.
- **NVIDIA Hair Strand PSO Fix (`abdef332` / `10ada1f3`):** keeps `legacyF16ToF32` GVN reuse block-local and prevents LICM hoisting of `FDivArcp`, fixing `E_OUTOFMEMORY` (`0x8007000E`) PSO rejections on `CS_InterpolateStrands` (0 refused PSOs).
- **Accelerated DXR 1.1 Hardware Ray Tracing (`#3706`, `#4144`, `#4759`):** toggleable from `F1 > HARDWARE RAY TRACING` (`VICTORY_HW_RT=1`, off by default), featuring `ClampedIbCache` for static index buffers, `SanitizePso` state deduplication, O(1) `BlasLru` & `Backlog`, bounded `VirtualQuery` in meshlet IB / quant24 VB decode, shared per-list TLAS remap upload, lock-free per-`State` cached TLAS root SRV resolution, explicit `Shadow::gpu_writes_back` for DXR postbuild queries, and alias-safe `VICTORY_HWRT_WC_NO_BACK=1` writeback protection.

### 4. Native Keyboard & Mouse + PC Keycap Prompts
- **Playable KBM & 1:1 Mouse Aiming:** native keyboard/mouse input layer in `victory.toml` (`[controls]`), including dual-feed right-stick vehicle/car-hijack support (`516a0fe0`).
- **PC Keycap Prompts (`#3433`):** in-game button prompts show your actual PC keys and update dynamically when rebound.
- **Live Controls Overlay (`F2`):** inspect and rebind on-foot & vehicle keys, adjust mouse sensitivity / stick deadzone / curve, and save directly to `victory.toml` (`F8` toggles vehicle auto-center).

### 5. 12 GB RTX VRAM Budget & Built-In Overlays
- Tuned for 12 GB NVIDIA cards (`VICTORY_TEXTURE_ROOM_PERCENT=76`, `VICTORY_SLOT_EVICT=1`, `VICTORY_ALLOCATOR_TRIM=1`, `VICTORY_BUDGET_PACK=1`, `VICTORY_WAIT_RESIDENT=textures`, `VICTORY_ALIAS_TARGETS=0`, `VICTORY_DYNAMIC_SLOTS=393216`) — stays well inside dedicated VRAM with 0 MB shared spillover.
- **In-Game Hotkeys:**
  - **`F1`** — Settings menu (DLSS, FSR 3 / DLSS Frame Gen, Console profile, FPS Cap, Hardware RT, Preload Shaders)
  - **`F2`** — Controls layout & live KBM/mouse rebinding
  - **`F3`** — Live FPS, frame time, draws, CPU/GPU, and VRAM stats panel
  - **`F4`** — Live system explainer overlay (`#3842` accuracy fix)
  - **`F8`** — Toggle vehicle camera auto-center

---

## Quick Start (Build & Run)

### Requirements
- **OS:** Windows 10 (with D3D12 Agility SDK 6.6+) or Windows 11 (x64)
- **CPU:** x86-64 with AVX2 (Ryzen 7000/9000 X3D or modern Intel recommended)
- **RAM:** 32 GB+ recommended (64 GB ideal)
- **Storage:** **NVMe SSD strongly recommended** for both the game dump and `VICTORY_CACHE_DIR` (putting the shader/pipeline cache on a mechanical HDD causes severe compile and streaming stutters)
- **GPU:** NVIDIA GeForce RTX (12 GB+ recommended) with a recent driver
- **Build tools:** [Rust](https://rustup.rs) (1.89+) and [Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) ("Desktop development with C++")

### Setup
```powershell
git clone https://github.com/ExoCalibra/VIctory-Calibra.git
cd VIctory-Calibra

# 1. Configure paths & KBM bindings (edit game_dir / cache_dir to fast NVMe paths outside this repo)
copy victory.example.toml victory.toml

# 2. Optional: fetch NVIDIA Streamline (DLSS) and/or AMD FidelityFX (FSR 3 Frame Gen for RTX 20/30)
.\Get-NVIDIA-DLSS.cmd
.\Get-AMD-FSR.cmd

# 3. Build optimized release binary (mimalloc + fat LTO)
cargo build --release --locked -p victory

# 4. Launch (Series X 1440p + DLSS Quality by default; add -SeriesS for 720p internal)
powershell -ExecutionPolicy Bypass -File scripts\play-foxhound.ps1 -Exe 'F:\Path\To\game_scarlett_master.exe' -Build release -Res 1440 -Dlss quality
```

### Recommended Performance & Stutter Tips
1. **Keep `VICTORY_CACHE_DIR` on an NVMe SSD**, never a spinning HDD.
2. **Add Windows Defender folder exclusions** for your game directory and your `VICTORY_CACHE_DIR` (avoids real-time AV scans on thousands of shader cache reads/writes).
3. **Preload shaders once after updating builds:** pass `-Preload` to `scripts\play-foxhound.ps1` (or click `PRELOAD SHADERS` in the `F1` menu) so PSOs compile ahead of gameplay into `host-pipelines.bin`.
4. **Frame Generation on RTX 20 / 30 cards:** NVIDIA DLSS Super Resolution works on all RTX cards, and **AMD FSR 3 Frame Generation (2x)** can be enabled via `F1` (`FRAME GEN TYPE = FSR`, `FRAME GENERATION = 2X`, `FPS CAP = UNLIMITED`) once native FPS is comfortably above ~28–30 FPS.
5. **Windows Core Isolation (VBS / Memory Integrity):** because the emulator relies heavily on `GetWriteWatch`, `VirtualProtect`, and memory-mapped I/O, running with VBS enabled incurs an OS-level ~5–15% CPU overhead on Windows 11.

---

## Launcher Options (`scripts\play-foxhound.ps1`)

| Option | Effect |
| --- | --- |
| *(default)* | Series X profile, 2560x1440 output, DLSS Quality, uncapped FPS |
| `-SeriesS` | Series S profile (720p internal with DLSS Quality — lower GPU/VRAM load) |
| `-Res 1440` / `1080to1440` / `4k` | Output / scene resolution on Series X |
| `-Dlss off` / `dlaa` / `quality` / `balanced` / `performance` | Select DLSS Super Resolution mode (or title's built-in upscaler) |
| `-FrameGen` / `-FgType auto\|dlss\|fsr` | Enable DLSS Frame Gen (RTX 40/50) or AMD FSR 3 2x Frame Gen (RTX 20/30/40/50) |
| `-Fps <n>` | Set frame rate cap (`1000` = unlimited) |
| `-Preload` | Pre-translate shaders and warm `host-pipelines.bin` before starting the game |
| `-More @{VICTORY_X='0'}` | Override or A/B-test any runtime switch |

### Runtime Optimization Switches (All Toggleable for A/B Testing)

| Switch | Default | Purpose |
| --- | --- | --- |
| `VICTORY_GUARD_FIRST` | `1` (on) | Pre-guard contiguous view blocks once per flush (`0` disables) |
| `VICTORY_RANGE_MEMO` | `1` (on) | 64-slot per-buffer range memo for sub-64 KiB refreshes (`0` disables) |
| `VICTORY_SHAPE_CACHE` | `1` (on) | Per-thread placed-view shape cache across `VICTORY_THIN` (`0` disables) |
| `VICTORY_ROOT_SAME` | `1` (on) | Per-epoch root SRV/CBV lookup cache (`0` disables) |
| `VICTORY_ROOT_TAILS` | `1` (on) | Per-epoch root SRV tail-refresh deduplication (`0` disables) |
| `VICTORY_TABLE_SAME` | `1` (in launcher) | Skip identical descriptor-table rebinds within a draw stream (`0` disables) |
| `VICTORY_QUIET_WAITS` / `VICTORY_WAIT_SHARE` | `1` (in launcher) | Skip redundant sync waits and share quiet-list wait state across `VICTORY_THIN` |
| `VICTORY_UAV_FOLD` | `1` (in launcher) | Fold consecutive UAV barriers on the same resource (`0` disables) |
| `VICTORY_LAZY_COMPARE_MB` / `VICTORY_LAZY_NARROW` | `64` / `1` | Incremental compare & narrowed `card_steps` waits for large card-backed heaps |
| `VICTORY_COPIES_FILLS_FAST` / `VICTORY_WATCH_FAST_JOURNAL` | `1` (in launcher) | Byte-balanced parallel `Batch::fill()`, range-filtered `CARDED`, lock-free `PageEpochs::swap` |
| `VICTORY_FLUSH_FAST_NOOP` / `_V2` | `1` (in launcher) | Per-submission snapshot & early no-op skip in `Batch::add` / `Batch::flush` (`0` disables) |
| `VICTORY_QUEUE_HIGH` / `VICTORY_GPU_PRIO` | `1` (default on) | High-priority D3D12 direct/proxy queues & process GPU scheduling priority (`0` disables) |
| `VICTORY_CARD_BATCH` | `1` (default on) | Batched `CARD_COMPARE_BATCH` compute shader via 2 MiB job ring (`0` disables) |
| `VICTORY_GPU_OWNED` | `0` (opt-in) | Experimental lazy on-demand 64 KiB VEH puller for GPU-written VRAM buffers (`-More @{VICTORY_GPU_OWNED='1'}`) |
| `VICTORY_DSTORAGE_STAGING_NEXT` | `1` (in launcher) | Non-blocking DirectStorage staging scheduler releasing staging right after disk read (`0` disables) |
| `VICTORY_SAMPLED_EVICT` | `pressure` (in launcher) | Evicts indexed textures only at ≥95% VRAM & 1800 cold frames when `VICTORY_SAMPLED_MARKS=1` is enabled |
| `VICTORY_HW_RT` / `VICTORY_HWRT_WC_NO_BACK` / `VICTORY_HW_RT_EVICT` | `0` / `1` / `1` | Opt-in DXR 1.1 hardware ray tracing (`F1 > HARDWARE RAY TRACING`), alias-safe WC writeback, and buffer-drop BLAS eviction |
| `VICTORY_ASK_ONCE_GAP_KB` / `VICTORY_COPY_OPEN_UNLOCKED` | `8192` / `1` | Write-watch kept-asking gap (8 MiB default; `512` for sparse tests) and lock-free `opened_for_writing` |
| `VICTORY_PRESENT_PACE` | `0` (in launcher) | Opt-in off-thread even present pacing (`1` enables; auto-bypassed when FG/proxy active) |
| `VICTORY_AHEAD_CARD_PCT` / `VICTORY_BUFFERS_KEPT` | `70` / `1024` | 64 KiB pre-allocated card buffer store cap (stays below the 76% texture room line) |
| `VICTORY_LAND_CAPTURE` | `0` (opt-in) | In-submission card-copy capture (off by default because `VICTORY_RELAY_COPY=1` DMA copy queue is faster) |
| `VICTORY_MAP_ONCE` | `1` (in launcher) | Single-lock page-mapping copies + gathered descriptor invalidation notes |
| `VICTORY_SLOT_EVICT_ASIDE` | `1` (in launcher) | Off-thread race-safe texture slot eviction scan (`0` runs on submit thread) |
| `VICTORY_TEXTURE_SOFT_MB` / `VICTORY_SWEEP_PRESSED_MS` | `4096` / `3000` | Soft idle texture sweep line (never refuses uploads) and pressed-sweep interval |
| `VICTORY_TEXTURE_HASH_EVERY` / `VICTORY_TEXTURE_TURN_SPREAD` / `_FAST_QUEUE` | `64` / `1` / `1` | Guarded texture blind-check cadence, turn spread, fresh-first queue & 48 KiB fingerprint reject |
| `VICTORY_PIPELINE_WAIT_ONCE_MS` | `50` (in launcher) | Cumulative lifetime wait cap per cold non-screen draw pipeline (`0` disables) |
| `VICTORY_PIPELINE_COMPUTE_WAIT_MS` / `_ONCE_MS` | `100` / `100` | Shared per-frame & per-pipeline wait caps for worker-offloaded compute PSOs |
| `VICTORY_PIPELINE_WORKERS` | `6` play / `12` preload | Background PSO compiler thread count |
| `VICTORY_WAVE_FOLDED_SKIP` | Heavy shader list | Keeps light reflection shaders bit-exact while avoiding >30s NVIDIA compiles on giant shaders |

---

## Documentation
- [docs/README-foxhound.md](docs/README-foxhound.md) — Base foxhound architecture, warm-up, and switches
- [docs/architecture.md](docs/architecture.md) — Crate and subsystem overview
- [docs/findings.md](docs/findings.md) — Measurements and engineering notes
- [docs/dlss.md](docs/dlss.md) — NVIDIA Streamline DLSS & Frame Generation
- [docs/fork-ray-tracing.md](docs/fork-ray-tracing.md) — Ray tracing and ambient lighting stand-ins
- [docs/windows-memory.md](docs/windows-memory.md) — Memory and VRAM troubleshooting
- [docs/asset-policy.md](docs/asset-policy.md) — Clean-room repository policy (`cargo xtask policy`)

---

## Credits
Built on top of the collective engineering of the VIctory ecosystem (full git history preserved):
- **[VIctory](https://github.com/Marvisak/VIctory)** (Marvisak & contributors) — loader, HLE runtime, D3D12.X backend, and RDNA2→DXIL shader translator
- **[foxhound](https://github.com/readmet3xt-lab/foxhound)** (readmet3xt-lab) — Series X 1440p base, Streamline DLSS/FG, ambient GI/reflection stand-ins, and async submission architecture
- **[VIctory-NVIDIA](https://github.com/trustno1-coder/VIctory-NVIDIA)** (trustno1-coder & PR contributors) — NVIDIA RTX rendering/memory fixes, F1/F3 overlays, and upstream performance PRs integrated here (`#1712`, `#2510`, `#2512`, `#2529`, `#2543`, `#2554`, `#2587`, `#2633`, `#2656`, `#2665`, `#2745`, `#2804`, `#2856`, `#3038`, `#3277`, `#3382`, `#3480`, `#3482`, `#3498`, `#3565`, `#3706`, `#3750`, `#3798`, `#3818`, `#3819`, `#3850`, `#3958`, `#3994`, `#4006`, `#4027`, `#4109`, `#4144`, `#4226`, `#4247`, `#4255`, `#4282`, `#4294`, `#4394`, `#4433`, `#4509`, `#4530`, `#4532`, `#4545`, `#4571`, `#4635`, `#4639`, `#4644`, `#4648`, `#4756`, `#4757`, `#4759`, `#4760`, `c2ed6561`)
- **[fxceless/victory-fork](https://github.com/fxceless/victory-fork)**, **[avatarmanz/VIctory-7900XTX](https://github.com/avatarmanz/VIctory-7900XTX)**, **[codec-d/cool_fox](https://github.com/codec-d/cool_fox)**, **[DexNom/VIctory](https://github.com/DexNom/VIctory)**, and **[Belobug/VIctory-Belobug-AMD](https://github.com/Belobug/VIctory-Belobug-AMD)**
- **mimalloc** (Microsoft, MIT license) — global allocator

## License
GPL-3.0-or-later, matching VIctory and foxhound. See [LICENSE](LICENSE) and [docs/asset-policy.md](docs/asset-policy.md).
