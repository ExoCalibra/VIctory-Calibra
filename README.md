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
  - **3-level lock-free `PageEpochs`** (`#3382`): replaces `BTreeMap` walks under `JOURNAL` with O(1) atomic page-epoch lookups (`collect_range`, `any_after`, `all_within`) and waiter-gated `ASKING` condvar wakeups.
  - **Lock-free `Shadow::copied` + 64-slot `VICTORY_RANGE_MEMO`** (`#3818`): per-page `AtomicU64` copy epochs with SeqLock `ranged` + 64-slot range memo, stopping repeated re-reads of unchanged sub-64 KiB ranges from large heap/vertex/constant buffers.
  - **Empty-journal `copy_stale` fast exit** (`#4294`), **coalesced pending-gap watches** (`#2656`), and **`ASK_FIRST` span reuse** (avoids scanning every command list twice per submission).
  - **`VICTORY_GUARD_FIRST`** (`#4247`): pre-guards contiguous unguarded view-memory blocks once on the submitting thread before parallel fan-out, eliminating global `guards()` mutex contention across worker threads.
- **Card Steps, Card Copies & Relay Landing**
  - **Batched `constant_slots_batch`** (`c2ed6561`): replaces thousands of per-slot `SHADER_HEAPS` lock acquisitions and `GetGPUVirtualAddress()` COM calls in `card_steps` with one lock per worker and one COM call.
  - **64-stripe `Shadow::merging`** (`c2ed6561`): page-striped `RwLock` array so parallel relay landings and under-write merges do not block each other on one giant buffer lock.
  - **Zero-churn `send::take` & `card_before`** (`#2587`): flattened `PlanBuffers` recycled via `SPARE_PLANS`, thread-local `TakeScratch` / `RecordScratch`, and zero-clone `normalized_ranges` fast path.
  - **Relay offload** (`#3482`): moves deferred D3D12 COM drops (`bury`) off the relay landing thread onto `late_helper` and reuses `card_steps` deferred vector capacity.
- **Command-List Translation & Fast Asset Unpacking**
  - **Per-thread `VICTORY_SHAPE_CACHE`** (`#2804`): 1,024-entry direct-mapped cache of append-only placed-view shapes per thread, cutting `VIEW_SHAPES` `RwLock` contention across `VICTORY_THIN` translators.
  - **Per-epoch `VICTORY_ROOT_SAME` & `VICTORY_ROOT_TAILS`**: skips redundant root SRV/CBV lookups and already-covered buffer-tail refreshes within a list epoch.
  - **Strip-streaming branchless BCPack decoder**: faster BC1–BC7 texture decompression with exact BC7 dictionary (`f9de61c5`) and BC2/lane-termination (`b5327115`) parity fixes.

### 2. Shader-Compile Stutter Reduction
- **`WAITED` worker priority lane** (`#4255` concept): pipelines that a live frame is actively blocked on jump ahead of background `REQUESTED`/`EARLY` compiles and run at `THREAD_PRIORITY_NORMAL`.
- **`VICTORY_PIPELINE_WAIT_ONCE_MS=500`** (`#3819`, scoped safely to non-screen draw pipelines): prevents slow cold draw pipelines from re-burning the 500 ms frame wait budget on every consecutive frame, while screen and lighting-bake passes still wait in full.
- **8C/16T worker tuning:** caps gameplay pipeline workers to `6` (`12` during offline `-Preload`) alongside `VICTORY_JOIN_PARTS=8` and `VICTORY_PASSES_HOT=1` so background compiles do not starve active rendering threads.

### 3. Visual Accuracy — Water Reflections, Hair PSO Fix & Opt-In DXR 1.1 HWRT
- **Sea-Surface Water Reflection Pack:** bit-exact Wave64-in-Wave32 folding (`fold.rs`), exact 32-lane reductions (`#2261`, `#1773`), `TextureCubeArray` + `0x403` metadata, dword address alignment & fixed-trip loop fixes (`#2522`, `#2421`, `#2387`, `#3871`/`#3896`), ambient specular stand-in (`#3580`), and **surgical `VICTORY_WAVE_FOLDED_SKIP`** so light reflection/denoiser shaders run bit-exact while giant 128–680 KB shadow/irradiance/volumetrics shaders avoid 30–41s NVIDIA PSO compile stalls and register spilling.
- **NVIDIA Hair Strand PSO Fix (`abdef332` / `10ada1f3`):** keeps `legacyF16ToF32` GVN reuse block-local and prevents LICM hoisting of `FDivArcp`, fixing `E_OUTOFMEMORY` (`0x8007000E`) PSO rejections on `CS_InterpolateStrands` (0 refused PSOs).
- **Opt-In DXR 1.1 Hardware Ray Tracing (`#3706`):** toggleable from `F1 > HARDWARE RAY TRACING` (`VICTORY_HW_RT=1`, off by default).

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
| `VICTORY_PIPELINE_WAIT_ONCE_MS` | `500` (in launcher) | Cumulative lifetime wait cap per cold non-screen draw pipeline (`0` disables) |
| `VICTORY_PIPELINE_WORKERS` | `6` play / `12` preload | Background PSO compiler thread count |
| `VICTORY_WAVE_FOLDED_SKIP` | Heavy shader list | Keeps light reflection shaders bit-exact while avoiding >30s NVIDIA compiles on giant shaders |
| `VICTORY_HW_RT` | `0` (off) | Opt-in DXR 1.1 hardware ray tracing (`F1 > HARDWARE RAY TRACING`) |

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
- **[VIctory-NVIDIA](https://github.com/trustno1-coder/VIctory-NVIDIA)** (trustno1-coder & PR contributors) — NVIDIA RTX rendering/memory fixes, F1/F3 overlays, and upstream performance PRs integrated here (`#2587`, `#2656`, `#2804`, `#3382`, `#3482`, `#3706`, `#3818`, `#3819`, `#4247`, `#4255`, `#4294`, `c2ed6561`)
- **[fxceless/victory-fork](https://github.com/fxceless/victory-fork)**, **[avatarmanz/VIctory-7900XTX](https://github.com/avatarmanz/VIctory-7900XTX)**, **[codec-d/cool_fox](https://github.com/codec-d/cool_fox)**, **[DexNom/VIctory](https://github.com/DexNom/VIctory)**, and **[Belobug/VIctory-Belobug-AMD](https://github.com/Belobug/VIctory-Belobug-AMD)**
- **mimalloc** (Microsoft, MIT license) — global allocator

## License
GPL-3.0-or-later, matching VIctory and foxhound. See [LICENSE](LICENSE) and [docs/asset-policy.md](docs/asset-policy.md).
