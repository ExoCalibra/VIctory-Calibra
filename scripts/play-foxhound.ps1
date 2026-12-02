# Starts your own copy of the title on foxhound with the settings tested on an RTX 4070 SUPER (Series X profile,
# 2560x1440 output, DLSS Quality when NVIDIA Streamline is set up).
#
#   .\scripts\play-foxhound.ps1 -Exe 'D:\MyDump\game_scarlett_master.exe'
#   .\scripts\play-foxhound.ps1 -Exe ... -Dlss off            the title's own upscaling, no DLSS
#   .\scripts\play-foxhound.ps1 -Exe ... -Dlss balanced -FrameGen
#   .\scripts\play-foxhound.ps1 -Exe ... -SeriesS             Series S profile (1280x720 inside, faster, softer)
#   .\scripts\play-foxhound.ps1 -Exe ... -Build diag          diagnostics build (slower; captures, timelines)
#   .\scripts\play-foxhound.ps1 -Exe ... -More @{VICTORY_AMBIENT_SPECULAR='0'}   add or override switches
#
# In the game, F1 opens a settings menu (arrow keys pick and change, Enter does it). What it saves goes to
# victory-settings.txt in the repository's folder and is applied here at every start, over the options above;
# delete that file to go back to them.
#
# Build first (README). Run from a normal window, not as administrator. Each run writes a log to
# %LOCALAPPDATA%\victory\logs. Every VICTORY_... switch is described in a comment where the code reads it.
param(
    [Parameter(Mandatory)][string]$Exe,
    [ValidateSet('diag', 'diag-fast', 'release')][string]$Build = 'release',
    [switch]$SeriesS,
    # 1440: output and scene 2560x1440 (Series X, the image is patched); 1080to1440: scene 1920x1080 upscaled by
    # the title; 4k: the stock Series X output (3840x2160).
    [ValidateSet('1440', '1080to1440', '4k')][string]$Res = '1440',
    # DLSS Super Resolution in place of the title's upscaling; needs NVIDIA Streamline (README).
    [ValidateSet('off', 'dlaa', 'quality', 'balanced', 'performance', 'ultraperformance')][string]$Dlss = 'quality',
    # DLSS Frame Generation (RTX 40 or later, hardware-accelerated GPU scheduling on); needs DLSS.
    [switch]$FrameGen,
    # Frames shown for each one rendered with -FrameGen: 2 to 6 (more than 2 needs an RTX 50; the layer asks the
    # driver how many this card does and gives no more).
    [ValidateRange(2, 6)][int]$FrameGenX = 2,
    # Frame generation is made ready at every start with Streamline, on or off, so that the F1 menu switches it
    # and changes its amount while playing. Only with -FrameGenReady now: ready but off, Streamline's swap chain
    # held this PC's frames at 14 a second (20 without), so frame generation off is off unless asked.
    [switch]$FrameGenReady,
    # (The default now; still taken.)
    [switch]$NoFrameGenReady,
    # Which frame generation: auto (DLSS Frame Generation where it runs, else AMD's FSR 3), dlss, or fsr (FSR 3
    # even on an RTX 40/50; 2X only). FSR 3 needs AMD's FidelityFX DLLs (VICTORY_FIDELITYFX_DIR, else
    # amd-sdk\FidelityFX\bin here, where Get-AMD-FSR.cmd puts them) and, on Series X, DLSS for the upscaling (the title's own takes Series S sizes).
    [ValidateSet('auto', 'dlss', 'fsr')][string]$FgType = 'auto',
    # Frames begin every 1/Fps s whatever the title asks (it asks 1/30). 1000, the default: no cap, a frame
    # begins as soon as the last is done. 30: the title's own rate.
    [ValidateRange(1, 1000)][int]$Fps = 1000,
    # -Fps also gives the title its own frame rate (VICTORY_FRAME_INTERVAL_MS), so that its simulation steps by the
    # time that passed: with only our clock faster, each frame still moved game time 1/30 s and above 30 fps the game
    # ran fast. -FixedStep: our clock alone (VICTORY_FRAME_INTERVAL_US), as before.
    [switch]$FixedStep,
    # Every shader and the loading pipelines made first (`victory preload`), then the game; the F1 menu's
    # PRELOAD SHADERS starts this again with it.
    [switch]$Preload,
    [hashtable]$More = @{}
)
$repo = Split-Path $PSScriptRoot -Parent
# The F1 menu's "PRELOAD SHADERS" restarts this with -Preload (and VICTORY_PRELOAD=1, read here before the
# switches below are cleared).
$preload = $Preload -or $env:VICTORY_PRELOAD -eq '1'
# What the F1 menu saved: its own choices (VICTORY_MENU_...) stand in for this script's options, and its
# switches go over the settings below. An empty value unsets a switch.
$menuFile = Join-Path $repo 'victory-settings.txt'
$menu = [ordered]@{}
if (Test-Path -LiteralPath $menuFile) {
    foreach ($line in Get-Content -LiteralPath $menuFile) {
        if ($line -match '^\s*(VICTORY_[A-Z0-9_]+)\s*=(.*)$') { $menu[$Matches[1]] = $Matches[2].Trim() }
    }
}
$fpsWanted = $Fps
if ($menu.Contains('VICTORY_MENU_CONSOLE')) { $SeriesS = $menu['VICTORY_MENU_CONSOLE'] -eq 'series-s' }
if ($menu['VICTORY_MENU_RES'] -in '1440', '1080to1440', '4k') { $Res = $menu['VICTORY_MENU_RES'] }
if ($menu['VICTORY_MENU_DLSS'] -in 'off', 'dlaa', 'quality', 'balanced', 'performance', 'ultraperformance') { $Dlss = $menu['VICTORY_MENU_DLSS'] }
$sSizes = [ordered]@{'1080' = 'dlaa'; '720' = 'quality'; '626' = 'balanced'; '540' = 'performance'; '360' = 'ultraperformance'}
$sRes = if ($menu['VICTORY_MENU_S_RES'] -and $sSizes.Contains($menu['VICTORY_MENU_S_RES'])) { $menu['VICTORY_MENU_S_RES'] }
        elseif ($sSizes.Values -contains $Dlss) { ($sSizes.GetEnumerator() | Where-Object Value -eq $Dlss | Select-Object -First 1).Key }
        else { '720' }
if ($SeriesS -and $Dlss -ne 'off' -and $sSizes.Contains($sRes)) { $Dlss = $sSizes[$sRes] }
$timesWanted = $FrameGenX
if ($menu.Contains('VICTORY_MENU_FRAMEGEN')) {
    # 0: off; 2 to 6: that many frames shown for each one rendered (1, from an older file: 2).
    $FrameGen = $menu['VICTORY_MENU_FRAMEGEN'] -match '^[1-6]$'
    if ($menu['VICTORY_MENU_FRAMEGEN'] -match '^[2-6]$') { $timesWanted = [int]$menu['VICTORY_MENU_FRAMEGEN'] }
}
if ($menu['VICTORY_MENU_FG_TYPE'] -in 'auto', 'dlss', 'fsr') { $FgType = $menu['VICTORY_MENU_FG_TYPE'] }
if ($menu['VICTORY_MENU_FPS'] -match '^\d+$' -and [int]$menu['VICTORY_MENU_FPS'] -ge 1 -and [int]$menu['VICTORY_MENU_FPS'] -le 1000) { $fpsWanted = [int]$menu['VICTORY_MENU_FPS'] }
$settings = @{
    # Submission and copy machinery (wide chunking, coalesced joins, hot helpers, indirect merge & wait-spin)
    # Note: VICTORY_LAND_CAPTURE stays opt-in (off) because VICTORY_RELAY_COPY=1 already fetches via async DMA copy
    # queue (~3.3 ms); enabling in-submission capture regressed relay_landing +6.5 ms and sub_card_copies +3.9 ms.
    VICTORY_THIN = '1'; VICTORY_JOIN_PARTS = '8'; VICTORY_JOIN_LISTS = '96'
    VICTORY_RELAY = '2'; VICTORY_RELAY_COPY = '1'; VICTORY_WIDE_BACK = '1'
    VICTORY_CARD_REHASH_RUNS = '1'; VICTORY_JOIN_COPIES = '1'; VICTORY_CARD_STEPS = '2'
    # Wave 3 submit & write-watch speedups (#4757, #4644): byte-balanced parallel fills, range-filtered CARDED,
    # lock-free PageEpochs::swap journal; keep ahead card-buffer refill at 70% (below the 76% texture room line)
    # and below-normal priority so it never pushes 12 GB VRAM into !room or competes with frame threads.
    # VICTORY_PRESENT_PACE stays off by default to avoid 26-38 ms present holds at 15-20 fps (-More opts in).
    VICTORY_COPIES_FILLS_FAST = '1'; VICTORY_WATCH_FAST_JOURNAL = '1'
    VICTORY_FLUSH_FAST_NOOP = '1'; VICTORY_FLUSH_FAST_NOOP_V2 = '1'
    VICTORY_DSTORAGE_STAGING_NEXT = '1'
    VICTORY_AHEAD_CARD_PCT = '70'; VICTORY_BUFFERS_KEPT = '1024'; VICTORY_AHEAD_NORMAL = '0'
    VICTORY_PRESENT_PACE = '0'
    # Driving CPU/submit stack: skip identical tables, quiet/shared waits, UAV barrier folding,
    # lazy compare & narrow card_steps for large heaps, single-lock MAP_ONCE, deferred list recycle
    VICTORY_TABLE_SAME = '1'; VICTORY_QUIET_WAITS = '1'; VICTORY_WAIT_SHARE = '1'; VICTORY_UAV_FOLD = '0'
    VICTORY_D3D12_DRED = 'faults'; VICTORY_TEXTURE_FIRST_UPLOAD_WINDOW_MB = '128'
    VICTORY_LAZY_COMPARE_MB = '32'; VICTORY_LAZY_NARROW = '1'
    VICTORY_MAP_ONCE = '1'; VICTORY_DEFER_LIST_RECYCLE = '1'
    # Not VICTORY_CARD_AWAKE (a compute job kept running between submissions): slower in the game, 17.4 fps against
    # 19.0 on an RTX 4070 Ti SUPER, and it held a menu back (#771). -More @{VICTORY_CARD_AWAKE='1'} turns it on.
    # Do NOT map windows or WC buffers directly via ReBAR GPU_UPLOAD (`VICTORY_WINDOWS_BAR_MB` / `VICTORY_WC_BAR`):
    # CPU reads of write-combined PCIe BAR memory during snapshots/landing drop to ~100 MB/s (80 ms snapshots,
    # 188 ms landing -> 4.6 fps, same PCIe BAR trap VIctory-xmem fixed in PR #93).
    # Keep VICTORY_CARD_WINDOWS_MB unset on 12 GB cards (matches play.rs / Darner): reserving 768 MB of VRAM for
    # loose windows on top of HEAP_TWIN (+174 MB untracked) + HW_RT pushed VRAM to 9.85/9.97 GB -> 0x887A0006.
    VICTORY_CARD_BUFFERS_MIN_KB = '256'; VICTORY_RESIDENCY_HIGH = '1'
    VICTORY_INDIRECT_WINDOW = '1'; VICTORY_INDIRECT_BATCH = '2'; VICTORY_INDIRECT_MERGE = '0'
    # Wave 5 Stage 3 GPU/VRAM defaults: small UAV buffer pool (4 MiB placed heaps), 1-group LDS
    # prefix-sum indirect clamp scan, and wide 1024-job / 8-source indirect clamp tables.
    # RT preset (VICTORY_RT_PRESET), world LOD scale (VICTORY_LOD_SCALE), and small-object cull
    # (VICTORY_SMALL_CULL) are exposed directly in the F1 menu; VICTORY_HDR=1, VICTORY_GLASS_SSR=1,
    # and VICTORY_TITLE_QUALITY stay opt-in via -More or victory-settings.txt.
    VICTORY_CARD_POOL = '1'; VICTORY_CLAMP_SCAN = '1'; VICTORY_INDIRECT_BATCH_WIDE = '1'
    VICTORY_UPLOAD_AHEAD = '1'; VICTORY_SHOW_AFTER = '1'; VICTORY_MAP_THREADS = '1'
    VICTORY_WIDE_CHUNK = '64'; VICTORY_ASK_FIRST = '1'; VICTORY_WAIT_SPIN = '250'
    VICTORY_TEXSPK_PASS_MS = '8'; VICTORY_PASSES_HOT = '1'; VICTORY_HELPER_PRIORITY = '1'; VICTORY_SPARE_SCALE = '1'
    # Wave 5 Stage 2 CPU/streaming/HWRT tuning: merge solo command-list submits, cross-queue wait borrow,
    # texture pool compaction, 32-slot streaming ring & 2x texture job caps, oldest/costliest-first
    # DirectStorage ordering with exact worker wakeups, and 10% HWRT BLAS budget share (~1.08 GB on 12 GB,
    # keeping ~1.9 GB VRAM headroom for driver + DLSS + TLAS so long sessions never hit 95%+ OOM).
    VICTORY_TITLE_SUBMIT_MERGE = '1'; VICTORY_JOIN_BORROW = '1'
    VICTORY_POOL_MOVE = '1'; VICTORY_POOL_MOVE_MB = '256'
    VICTORY_TITLE_STREAM_RING = '32'; VICTORY_TITLE_TEX_JOB_CAPS = '2'
    VICTORY_DSTORAGE_ORDER = 'oldest'; VICTORY_DSTORAGE_WAKE = 'one'
    VICTORY_HWRT_BLAS_SHARE_PCT = '10'; VICTORY_HWRT_LEASE_SPARE_MB = '64'
    VICTORY_CARD_ROOM_CAP_MB = '128'
    # Wait residency on texture heaps/textures only (eliminates ~30 s of synchronous buffer MakeResident stalls)
    VICTORY_WAIT_RESIDENT = 'textures'
    # Shader writes into big write-combined & non-coherent copies stay on the card (also under HW_RT=1: Darner #214
    # proved async write-back of WC skinned vertex/cloth memory causes 1-frame vertex explosions; HwRtManager::emit_postbuild
    # still reaches CPU explicitly via Shadow::gpu_writes_back).
    VICTORY_WC_NO_BACK = '1'; VICTORY_WC_NO_BACK_MIN_KB = '1024'
    VICTORY_HWRT_WC_NO_BACK = '2'; VICTORY_NONCOHERENT_NO_BACK = '1'
    # The title's page-mapping copies kept without Windows views (no cutscene freezes at scene cuts)
    VICTORY_SOFT_VIEWS = 'copies'
    # Textures: keep 12 GB VRAM safely below DXGI budget while avoiding transient RT aliasing glitches (#1889/#1976/#2139)
    # 78% room line accounts for HEAP_TWIN's untracked 174 MB ReBAR heap + HW_RT BLAS headroom.
    VICTORY_ALIAS_TARGETS = '0'
    VICTORY_TEXTURE_POOL = '1'; VICTORY_RIPE_BLOCKS = '2'; VICTORY_TEXTURE_NO_WAIT = '1'; VICTORY_TEXTURE_CATCHUP = '0'
    VICTORY_TEXTURE_STAGE_MS = '12'; VICTORY_LEVELS_ON_DEMAND = '0'; VICTORY_TEXTURE_ROOM_PERCENT = '78'
    VICTORY_TEXTURE_SOFT_MB = '4096'; VICTORY_TEXTURE_KEEP_FREE_MB = '512'; VICTORY_SWEEP_PRESSED_MS = '3000'
    VICTORY_TEXTURE_HASH_EVERY = '64'; VICTORY_TEXTURE_TURN_SPREAD = '1'; VICTORY_TEXTURE_FAST_QUEUE = '1'
    VICTORY_PRELUDE_UPLOADS = '1'; VICTORY_SHOW_NEW_LATER = '1'; VICTORY_POOL_SMALL = '0'; VICTORY_TABLED_REREAD = '1'
    VICTORY_QUEUE_HOST_TEXTURES = '0'
    # Descriptor heaps' records (8-page batches = -5 ms vs SYNC_FINE=1; 393K dynamic slots stops area-streaming draw drops)
    VICTORY_HEAP_SYNC_FIRST = '1'; VICTORY_SYNC_IN_PLACE = '1'; VICTORY_SPANS_QUICK = '1'; VICTORY_SYNC_FINE = '0'
    VICTORY_HEAP_SYNC_AT_SUBMIT = '1'; VICTORY_DYNAMIC_SLOTS = '393216'
    # Light without the title's ray tracing, plus diffuse probe seam smoothing (#2138).
    # Leave VICTORY_RT_SKIP_DEAD off by default so CS_RaytraceVBuffer* does not leave stale
    # reflection VBuffer state behind on water/glass (`-More @{VICTORY_RT_SKIP_DEAD='1'}` opts in).
    VICTORY_AMBIENT = '0.8'; VICTORY_AMBIENT_AIR = '1.5'; VICTORY_AMBIENT_SPECULAR = '1'; VICTORY_AMBIENT_PROBE_EDGES = '1'
    # Pixel programs keep the console's early depth test; exact Wave32 runs first (#2261/#1773),
    # light reflection/denoiser shaders (24-69 VGPRs) fold bit-exact, while giant 128-680 KB /
    # >126-VGPR shadow, irradiance, particle, and volumetrics shaders stay unfolded so NVIDIA
    # avoids 30-41s PSO compile stalls and >255-register VRAM spilling.
    VICTORY_EARLY_DEPTH = '1'
    VICTORY_WAVE_FOLDED_SKIP = 'CS_ShadowRenderTiled,CS_IrradianceCache_Shade,CS_IrradianceCache_IntegrateIrradianceSH,CS_TransmissionVolumetrics,CS_UpdateParticles,lightAtlas,CS_CollisionRaytraced,CS_DefragHeap_ComputeRelocations'
    # Left out: the face-relocation compute and the heat-haze pass
    VICTORY_LEAVE_OUT = '02384a60fda6f2d0,731a39171b568298'
    # Pipelines the title makes are written down; waited-on pipelines jump to the front;
    # cap live-gameplay workers to 6 on 8C/16T so thin-list & submit threads are not starved
    # (12 during offline -Preload), cap non-screen cold draw waits to 50 ms, and bound
    # non-screen compute waits to 100 ms shared/once so giant cold RT compute shaders compile
    # on workers instead of freezing frames for 3-8 seconds.
    VICTORY_PIPELINE_BOOK = '1'; VICTORY_PIPELINE_NOW_FIRST = '1'
    VICTORY_PIPELINE_WORKERS = if ($preload) { '12' } else { '6' }
    VICTORY_PIPELINE_WAIT_ONCE_MS = '50'
    VICTORY_PIPELINE_COMPUTE_WAIT_MS = '100'; VICTORY_PIPELINE_COMPUTE_WAIT_ONCE_MS = '100'
    # Memory stack (skornuta): unused texture slots given back off-thread, old allocators taken anew, small buffers packed.
    # VICTORY_SAMPLED_EVICT=pressure activates safely only if VICTORY_SAMPLED_MARKS=1 is opted into (does not alter shader cache).
    VICTORY_SLOT_EVICT = '1'; VICTORY_SLOT_EVICT_ASIDE = '1'; VICTORY_SAMPLED_EVICT = '0'
    VICTORY_ALLOCATOR_TRIM = '1'
    VICTORY_BUDGET_PACK = '1'
    # Calibra Wave 5.2 Darner cherry-picks: ReBAR GPU_UPLOAD graphics heap twin, 256B aligned CBVs, frame-flag write suppression
    VICTORY_HEAP_TWIN = '1'; VICTORY_CBV_ALIGN = '1'; VICTORY_WRITE_SITES = 'auto'
}
if (-not $SeriesS) {
    if ($Res -eq '1440') { $settings.VICTORY_NATIVE_1440P = '1' }
    elseif ($Res -eq '1080to1440') { $settings.VICTORY_RENDER_1080P = '1' }
}
if ($Dlss -ne 'off') {
    # NVIDIA's files: where VICTORY_STREAMLINE_DIR says, else where Get-NVIDIA-DLSS.cmd puts them.
    $sl = if ($env:VICTORY_STREAMLINE_DIR) { $env:VICTORY_STREAMLINE_DIR } else { Join-Path $repo 'nvidia-sdk\Streamline\bin\x64' }
    if (Test-Path (Join-Path $sl 'sl.interposer.dll')) {
        # Absolute: the title is started from the repository's folder, where a relative path is not found.
        $sl = (Resolve-Path -LiteralPath $sl).ProviderPath
        $settings.VICTORY_DLSS = '1'; $settings.VICTORY_DLSS_MODE = $Dlss; $settings.VICTORY_STREAMLINE_DIR = $sl
        if ($FrameGen) { $settings.VICTORY_FRAMEGEN = '1'; $settings.VICTORY_FRAMEGEN_X = [string]$timesWanted }
        elseif ($FrameGenReady -and -not $NoFrameGenReady) { $settings.VICTORY_FRAMEGEN = '1'; $settings.VICTORY_FRAMEGEN_X = '0' }   # ready, off
        # Frame generation takes 1.5 to 2 GB of the card's memory, which the layer otherwise fills with textures up
        # to nine tenths of its budget (on a 12 GB card it then ran out: no generated frames). On from the start, it
        # is left a fifth of the budget; ready but off, a little less is held back.
        if ($settings.VICTORY_FRAMEGEN -eq '1') {
            $settings.VICTORY_TEXTURE_ROOM_PERCENT = if ($FrameGen -and $timesWanted -gt 2) { '72' } elseif ($FrameGen) { '76' } else { '78' }
            $settings.VICTORY_HWRT_BLAS_SHARE_PCT = '10'
        }
    } else {
        Write-Host "No NVIDIA files in ${sl}: running without DLSS and frame generation. Get-NVIDIA-DLSS.cmd in the"
        Write-Host "repository folder fetches them from NVIDIA once (about 70 MB); VICTORY_STREAMLINE_DIR names another folder."
    }
}
# AMD FSR 3 frame generation: made ready as DLSS Frame Generation is (on, or ready and off for the F1 menu).
# auto: the layer uses it only where DLSS Frame Generation does not run; fsr: DLSS Frame Generation is not asked.
if ($FgType -ne 'dlss' -and ($FrameGen -or ($FrameGenReady -and -not $NoFrameGenReady))) {
    $fx = if ($env:VICTORY_FIDELITYFX_DIR) { $env:VICTORY_FIDELITYFX_DIR } else { Join-Path $repo 'amd-sdk\FidelityFX\bin' }
    if (Test-Path -LiteralPath $fx) { $fx = (Resolve-Path -LiteralPath $fx).ProviderPath }
    # Asked whatever is here: the layer checks the files and the card, and the start's notice (on the picture for
    # its first 30 s, and in this window) says what runs and why not. On Series X without DLSS it stays off: the
    # title's own upscaling, which it needs, takes the Series S sizes only.
    $settings.VICTORY_FSR_FRAMEGEN = '1'; $settings.VICTORY_FIDELITYFX_DIR = $fx
    if (-not (Test-Path (Join-Path $fx 'amd_fidelityfx_framegeneration_dx12.dll'))) {
        Write-Host "No AMD FSR 3 files in ${fx}: Get-AMD-FSR.cmd in the repository's folder fetches them from AMD (about"
        Write-Host '30 MB, once). Needed only on cards without DLSS frame generation, or with FSR 3 chosen in F1.'
    }
    if ($FgType -eq 'fsr') { $settings.Remove('VICTORY_FRAMEGEN') }
    if (-not $settings.VICTORY_FRAMEGEN_X) { $settings.VICTORY_FRAMEGEN_X = if ($FrameGen) { [string]$timesWanted } else { '0' } }
    $settings.VICTORY_TEXTURE_ROOM_PERCENT = if ($FrameGen) { '76' } else { '78' }
    $settings.VICTORY_HWRT_BLAS_SHARE_PCT = '10'
}
if ($FixedStep) { $settings.VICTORY_FRAME_INTERVAL_US = [string][int][math]::Round(1000000 / $fpsWanted) }
elseif ($fpsWanted -ge 1000) {
    # No wait of ours, and the title told 59 (not its "no limit", which halves a per-frame scale of its own):
    # real speed from 15 to 59 rendered frames a second, measured 0.985x at 30-36.
    $settings.VICTORY_FRAME_INTERVAL_MS = '0'; $settings.VICTORY_TITLE_FPS = '59'
}
else { $settings.VICTORY_FRAME_INTERVAL_MS = ([math]::Round(1000 / $fpsWanted, 3)).ToString([Globalization.CultureInfo]::InvariantCulture) }
foreach ($k in $menu.Keys) {
    if ($k -like 'VICTORY_MENU_*') { continue }
    if ($menu[$k]) { $settings[$k] = $menu[$k] } else { $settings.Remove($k) }
}
foreach ($k in $More.Keys) { $settings[$k] = $More[$k] }
$console = if ($SeriesS) { 'series-s' } else { 'series-x' }
# For the menu: what it shows as the current choices, where it saves, and how it starts the game again
# (-More is not carried over a restart from the menu).
$settings.VICTORY_MENU_CONSOLE = $console
$settings.VICTORY_MENU_RES = $Res
$settings.VICTORY_MENU_S_RES = if ($settings.VICTORY_DLSS -eq '1') { $sRes } else { '720' }
$settings.VICTORY_MENU_DLSS = if ($settings.VICTORY_DLSS -eq '1') { $Dlss } else { 'off' }
$settings.VICTORY_MENU_FRAMEGEN = if ($settings.VICTORY_FRAMEGEN -eq '1' -or $settings.VICTORY_FSR_FRAMEGEN -eq '1') { [string]$settings.VICTORY_FRAMEGEN_X } else { '0' }
$settings.VICTORY_MENU_FG_TYPE = $FgType
$settings.VICTORY_MENU_FPS = [string]$fpsWanted
$settings.VICTORY_MENU_FILE = $menuFile
$settings.VICTORY_MENU_PLAY = $MyInvocation.MyCommand.Path
$settings.VICTORY_MENU_ARGS = "-Exe '$($Exe -replace "'", "''")' -Build $Build$(if ($FrameGenReady -and -not $NoFrameGenReady) { ' -FrameGenReady' })$(if ($FixedStep) { ' -FixedStep' })"

$victory = Join-Path $repo "target\$Build\victory.exe"
if (-not (Test-Path $victory)) {
    # Not built yet: built here, once.
    if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) { Write-Host "No $victory, and no cargo to build it with: install Rust (README), then start this again."; exit 1 }
    Write-Host 'Building the layer (a few minutes the first time) ...'
    Push-Location $repo
    try {
        if ($Build -eq 'diag') { cargo build --locked --profile diag -p victory --features diagnostics }
        elseif ($Build -eq 'diag-fast') { cargo build --locked --profile diag-fast -p victory --features diagnostics }
        else { cargo build --release --locked -p victory }
    } finally { Pop-Location }
    if (-not (Test-Path $victory)) { Write-Host "The build did not make $victory."; exit 1 }
}
if (-not (Test-Path -LiteralPath $Exe)) { Write-Host "No $Exe."; exit 1 }
# Absolute before the folder changes below: the title is started from the repository's folder, where a
# relative path would not be found (the check above looks from the folder the launcher was started in).
$Exe = (Resolve-Path -LiteralPath $Exe).ProviderPath
# Switches left over in this window are cleared; path settings stay (victory.toml gives them otherwise).
$paths = 'VICTORY_CONFIG', 'VICTORY_GAME_DIR', 'VICTORY_CACHE_DIR', 'VICTORY_DATA_DIR', 'VICTORY_STREAMLINE_DIR', 'VICTORY_FIDELITYFX_DIR'
Get-ChildItem Env:VICTORY_* -ErrorAction SilentlyContinue | Where-Object { $_.Name -notin $paths } | ForEach-Object { Remove-Item "Env:$($_.Name)" }
foreach ($k in $settings.Keys) { Set-Item "Env:$k" $settings[$k] }

$logs = Join-Path $env:LOCALAPPDATA 'victory\logs'; New-Item -ItemType Directory -Force $logs | Out-Null
$log = Join-Path $logs ('victory-nvidia-{0:yyyyMMdd-HHmmss}.log' -f (Get-Date))
$writer = [IO.StreamWriter]::new($log, $false, [Text.UTF8Encoding]::new($false)); $writer.AutoFlush = $true
$writer.WriteLine("# console=$console build=$Build preload=$preload switches: " + (($settings.GetEnumerator() | Sort-Object Name | ForEach-Object { "$($_.Name)=$($_.Value)" }) -join ' '))
Write-Host "Log: $log"
Push-Location $repo   # victory.toml is read from here
try {
    if ($preload) {
        # With this start's switches (the translations depend on them); its lines go to the log too.
        Write-Host 'Preloading shaders before the game starts. This takes a while (see the lines below).'
        $began = Get-Date
        # (Split-Path -LiteralPath with -Parent: no such parameter set in Windows PowerShell 5.1.)
        & $victory preload ([IO.Path]::GetDirectoryName($Exe)) 2>&1 | ForEach-Object { $line = "$_"; $writer.WriteLine("# preload: $line"); $line }
        $how = if ($LASTEXITCODE -eq 0) { 'done' } else { "ended with code $LASTEXITCODE" }
        $said = 'Preload {0} after {1:N1} min. Starting the game.' -f $how, ((Get-Date) - $began).TotalMinutes
        $writer.WriteLine("# $said"); Write-Host $said
    }
}
finally { Pop-Location }
Push-Location $repo
try { & $victory run $Exe --console $console --execute 2>&1 | ForEach-Object { $line = "$_"; $writer.WriteLine($line); $line } }
finally { Pop-Location; $writer.Dispose() }
# What `victory run` returned: a title that failed is a failed start for whoever called this script.
exit $LASTEXITCODE
