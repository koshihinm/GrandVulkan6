# Starts the title with the settings it is played with on AMD Radeon cards.
#   scripts\play.ps1 -Exe <path of your own copy's game_scarlett_master.exe>
# -Warm         translate the shaders and build the pipelines first (once, and after updates)
# -Console      series-s (default: steadier, less memory) or series-x (needs 32 GB RAM and a 16 GB card)
# -Quality      Auto (by VRAM), High, Medium or Low
# -FidelityFx   folder with AMD's FidelityFX SDK DLLs (amd_fidelityfx_loader_dx12.dll ...): FSR and
#               frame generation; without it the game's own upscaler runs
# -FrameGen     with -FidelityFx: FSR 3 frame generation
# -RayTracing   the title's own ray-traced indirect light (slower)
# -Build        target\release (default) or target\diag
# -More         other settings: -More @{VICTORY_PANEL='0'}
# Run it from a normal window, not as administrator: the driver then keeps its shader cache elsewhere.
param(
    [Parameter(Mandatory)][string]$Exe,
    [switch]$Warm,
    [ValidateSet('series-s', 'series-x')][string]$Console = 'series-s',
    [ValidateSet('Auto', 'High', 'Medium', 'Low')][string]$Quality = 'Auto',
    [string]$FidelityFx = '',
    [switch]$FrameGen,
    [switch]$RayTracing,
    [ValidateSet('diag', 'release')][string]$Build = 'release',
    [hashtable]$More = @{}
)

$root = Resolve-Path (Join-Path $PSScriptRoot '..')
$victory = Join-Path $root "target\$Build\victory.exe"
if (-not (Test-Path $victory)) { Write-Host "No $victory. Build it first: cargo build --locked --release -p victory"; exit 1 }
if (-not (Test-Path $Exe)) { Write-Host "No $Exe."; exit 1 }
$Exe = (Resolve-Path $Exe).Path
$gameDir = Split-Path $Exe

# This PC.
$threads = [Environment]::ProcessorCount
$ramGB = [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB)
$vramGB = 0
try {
    $key = 'HKLM:\SYSTEM\ControlSet001\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}'
    $vram = Get-ChildItem $key -ErrorAction Stop | ForEach-Object {
        (Get-ItemProperty $_.PSPath -Name 'HardwareInformation.qwMemorySize' -ErrorAction SilentlyContinue).'HardwareInformation.qwMemorySize'
    } | Where-Object { $_ } | Measure-Object -Maximum
    $vramGB = [math]::Round($vram.Maximum / 1GB)
} catch {}

# The base every PC starts from.
$s = [ordered]@{
    VICTORY_AMBIENT = 0.75; VICTORY_AMBIENT_AIR = 1.5; VICTORY_AMBIENT_REFLECT = 1.0; VICTORY_SCALAR_SPLITS = 0
    VICTORY_COMPUTE_WAIT_MS = 5000; VICTORY_COMPUTE_LATE_WAIT_MS = 400
    VICTORY_HELPER_PRIORITY = 1; VICTORY_SUBMIT_FRAMES = 2; VICTORY_CARD_STEPS = 2; VICTORY_PLACED_ORDER = 1; VICTORY_FETCH_CHECK = 1
    VICTORY_TEXTURE_NO_WAIT = 1; VICTORY_TEXTURE_LOOK_MS = 350; VICTORY_RELAY = 2; VICTORY_WIDE_BACK = 1; VICTORY_WIDE_SPIN = 100
    VICTORY_CARD_REHASH_RUNS = 1; VICTORY_JOIN_COPIES = 1; VICTORY_JOIN_BARRIERS = 1; VICTORY_UP_QUEUE = 1; VICTORY_INDIRECT_WINDOW = 0
    VICTORY_RELAY_COPY = 1; VICTORY_INDIRECT_BATCH = 1; VICTORY_MAP_THREADS = 1; VICTORY_CARD_AWAKE = 1; VICTORY_SHOW_AFTER = 1
    VICTORY_KEEP_SHOWN = 2; VICTORY_TEXTURE_AWAY_MS = 10000; VICTORY_THIN = 1; VICTORY_THIN_THREADS = 4; VICTORY_LAND_THREADS = 3
    VICTORY_LAND_SKIP = 1; VICTORY_JOIN_PARTS = 16; VICTORY_UPLOAD_AHEAD = 1; VICTORY_HOLES_ONCE = 30; VICTORY_FILE_CACHE = 1
    # GPU writes stay on the card; the CPU's own stores go up dword by dword so they never overwrite
    # what shaders wrote beside them.
    VICTORY_WC_NO_BACK = 1; VICTORY_WC_KEEP_STORES = 1
    VICTORY_CLOSED_PLAN = 1; VICTORY_PORT_JOURNAL = 1; VICTORY_PORT_GUARD = 1; VICTORY_PORT_DESCRIPTORS = 1
    VICTORY_SWEEP_ASYNC = 1; VICTORY_LIBRARY = 1; VICTORY_LIBRARY_STORE_LATER = 1; VICTORY_LIBRARY_SAVE_S = 60; VICTORY_PIPELINE_BOOK = 1
    VICTORY_RESIDENCY = 1; VICTORY_SEGMENT_TIGHT = 92
    VICTORY_SCRATCH_SPARE_MB = 128; VICTORY_SEND_SPARE_MB = 128; VICTORY_WAIT_RESIDENT = 'textures'
    VICTORY_KEEP_FREED = 0; VICTORY_BURY_LAG = 4; VICTORY_MEMORY_MAP = 0
    VICTORY_STAGING_BAR = 0; VICTORY_SEND_BAR = 0
    # A larger descriptor heap, so dense scenes never refuse draws.
    VICTORY_VIEW_HEAP_BITS = 22
    # A driver crash in one hair-shadow shader (RDNA4).
    VICTORY_SKIP_PIPELINES = '240cb516c1af0bc3'
    VICTORY_KBM_PC = 1; VICTORY_PANEL = 1
    # Game buffers used in place on the card instead of copied back every frame; constant views read in place.
    VICTORY_PORT_CONSTANTS = 1; VICTORY_PORT_ALL = 1; VICTORY_CARD_BUFFERS_MIN_MB = 1; VICTORY_WINDOW_KB = 512
    VICTORY_PORT_CBV = 1; VICTORY_FILL_TITLE = 2
    # Freed memory given back at once: steadier frames, lower peak RAM.
    MIMALLOC_PURGE_DELAY = 0; MIMALLOC_ARENA_EAGER_COMMIT = 0
    # Windows in CPU-mapped card memory, capped.
    VICTORY_WINDOWS_BAR_MB = 1024; VICTORY_CARD_WINDOWS_MB = 2560
    # RAM: lean pools on every PC.
    VICTORY_LIST_IDLE_MOST = 128; VICTORY_LIST_IDLE_TRIM_S = 30; VICTORY_LATE_WAIT_LISTS = 128; VICTORY_SNAPSHOT_POOL = 24
    VICTORY_STAGING_MAX_MB = 96; VICTORY_STAGING_IDLE_MS = 1000; VICTORY_WINDOW_IDLE_MS = 2000
    VICTORY_CARD_WINDOW_IDLE_MS = 30000; VICTORY_READ_KEEP_MB = 8
    VICTORY_FRAME_INTERVAL_MS = 33.333; VICTORY_VSYNC = 0; VICTORY_ALLOW_TEARING = 1
    VICTORY_WINDOW_MODE = 'borderless'
}

# Quality by VRAM, leaving headroom under the budget (what does not fit spills into system RAM).
if ($Quality -eq 'Auto') { $Quality = if ($vramGB -ge 16) { 'High' } elseif ($vramGB -ge 12) { 'Medium' } else { 'Low' } }
switch ($Quality) {
    'High'   { $s.VICTORY_TEXTURE_MAX = 1024; $s.VICTORY_CARD_BUFFERS_MB = 512 }
    'Medium' { $s.VICTORY_TEXTURE_MAX = 1024; $s.VICTORY_TEXTURE_ROOM_PERCENT = 75; $s.VICTORY_TEXTURE_KEEP_PERCENT = 60
               $s.VICTORY_CARD_BUFFERS_MB = 1024; $s.VICTORY_CARD_WINDOWS_MB = 768; $s.VICTORY_CARD_WINDOWS_PERCENT = 70
               $s.VICTORY_CARD_ROOM_FOR_TARGETS_MB = 2560 }
    'Low'    { $s.VICTORY_TEXTURE_MAX = 512; $s.VICTORY_TEXTURE_KEEP_PERCENT = 40; $s.VICTORY_TEXTURE_ROOM_PERCENT = 65
               $s.VICTORY_TEXTURE_STAGE_MB = 64; $s.VICTORY_CARD_BUFFERS_MIN_KB = 128; $s.VICTORY_CARD_BUFFERS_MB = 768
               $s.VICTORY_CARD_ROOM_FOR_TARGETS_MB = 2048; $s.VICTORY_SEGMENT_TIGHT = 85; $s.VICTORY_WINDOW_BUDGET_MB = 96
               $s.VICTORY_CARD_WINDOWS_MB = 384; $s.VICTORY_CARD_WINDOWS_PERCENT = 65 }
}
# The game's memory backed by a file on the SSD only under 24 GB of RAM.
$s.VICTORY_FILE_PHYSICAL = if ($ramGB -lt 24) { 1 } else { 0 }
# Threads by core count.
$s.VICTORY_PIPELINE_WORKERS = [math]::Max(2, [math]::Min(6, [int]($threads / 4)))
if ($threads -ge 16) { $s.VICTORY_THIN_THREADS = 8; $s.VICTORY_LAND_THREADS = 4 }
elseif ($threads -ge 12) { $s.VICTORY_THIN_THREADS = 6 }
if ($threads -lt 12) { $s.VICTORY_THIN_THREADS = 4; $s.VICTORY_LAND_THREADS = 2; $s.VICTORY_JOIN_PARTS = 12 }
if ($threads -le 12) { $s.VICTORY_HELPER_PRIORITY = 0; $s.VICTORY_SUBMIT_FRAMES = 1 }

# Upscaler: AMD FidelityFX (FSR, frame generation) needs its SDK DLLs; without them, the game's own.
$ffx = $FidelityFx -and (Test-Path (Join-Path $FidelityFx 'amd_fidelityfx_loader_dx12.dll'))
if ($ffx) {
    $s.VICTORY_FIDELITYFX_DIR = (Resolve-Path $FidelityFx).Path
    $s.VICTORY_FSR_PC = 1; $s.VICTORY_FRAMEGEN_AHEAD = 1; $s.VICTORY_FRAMEGEN_HUDLESS = 1
    # The 4K FSR swaps in a Series X frontend: Series S exits at start with it.
    $s.VICTORY_FSR_4K = if ($Console -eq 'series-x') { 'performance' } else { '0' }
    $s.VICTORY_FIDELITYFX_FRAMEGEN = if ($FrameGen) { 1 } else { 0 }
} else {
    if ($FidelityFx) { Write-Host "No amd_fidelityfx_loader_dx12.dll in $FidelityFx: the game's own upscaler runs." }
    $s.VICTORY_FSR_PC = 0; $s.VICTORY_FSR_4K = '0'; $s.VICTORY_FIDELITYFX_FRAMEGEN = 0
}
if ($RayTracing) { $s.VICTORY_BVH_BUILDER = 1 }
foreach ($k in $More.Keys) { $s[$k] = $More[$k] }

# Only these settings: values inherited from the shell are dropped.
Get-ChildItem env: | Where-Object Name -match '^(VICTORY|MIMALLOC)_' | ForEach-Object { Remove-Item "env:$($_.Name)" }
$env:VICTORY_GAME_DIR = $gameDir
$env:VICTORY_CACHE_DIR = Join-Path $root 'cache'
$env:VICTORY_DATA_DIR = Join-Path $root 'data'
if (-not $s.Contains('VICTORY_LOG')) { $env:VICTORY_LOG = 'info' }
foreach ($k in $s.Keys) { Set-Item "env:$k" ([string]$s[$k]) }

Write-Host "$threads threads, $ramGB GB RAM, $vramGB GB VRAM: $Quality quality, $Console, $(if ($ffx) { 'FidelityFX' } else { "game's own upscaler" })"

if ($Warm) {
    $jobs = [math]::Max(2, [int]($threads * 2 / 3))
    Write-Host 'Translating shaders (skips what is done)...'
    & $victory shaders (Join-Path $gameDir 'shaders.rpf') $Exe
    Write-Host 'Building pipelines (skips what is done)...'
    & $victory warm --jobs $jobs
}

& $victory run --console $Console $Exe --execute
