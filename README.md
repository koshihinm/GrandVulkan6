# VIctory (DX12, AMD)

The VIctory Xbox Series compatibility layer, built for AMD Radeon RDNA2 / RDNA3 / RDNA4 cards on Windows,
with the host Direct3D 12 renderer.

This repository contains no game content. You supply your own copy.

## Requirements

| | Minimum | Recommended |
|---|---|---|
| GPU | AMD RDNA2 (RX 6000) with mesh shaders | RDNA3 (RX 7000) or RDNA4 (RX 9000) |
| VRAM | 8 GB | 16 GB or more |
| RAM | 16 GB, pagefile on an SSD | 32 GB |
| OS | Windows 10 (64-bit) | Windows 11 |
| Driver | Current AMD Adrenalin | Current AMD Adrenalin |

## Build

```
cargo build --locked --release -p victory
```

## Play

The first time, and after every update, let it translate the shaders and build the pipelines:

```
scripts\play.ps1 -Exe "D:\path\to\game_scarlett_master.exe" -Warm
```

Afterwards:

```
scripts\play.ps1 -Exe "D:\path\to\game_scarlett_master.exe"
```

The script reads the PC's threads, RAM and VRAM and picks memory budgets and thread counts to match.

| Option | What it does |
|---|---|
| `-Console series-s` / `series-x` | Console profile. Series S (default) uses less memory and keeps frames steadier; Series X needs 32 GB RAM and a 16 GB card |
| `-Quality Auto/High/Medium/Low` | Texture and memory budgets (Auto: by VRAM) |
| `-FidelityFx <folder>` | Folder holding AMD's FidelityFX SDK DLLs (`amd_fidelityfx_loader_dx12.dll` ...): FSR; without it the game's own upscaler runs |
| `-FrameGen` | With `-FidelityFx`: FSR 3 frame generation |
| `-RayTracing` | The title's ray-traced indirect light (slower) |
| `-More @{NAME='value'}` | Any other switch |

Logs go to the console; add `-More @{VICTORY_LOG_FILE='run.log'}` for a file.

## Troubleshooting

- **Black screen or crash at start:** update the AMD driver and install the Visual C++ 2015-2022 x64 runtime.
- **Stutter in new areas:** run with `-Warm` again.
- **Broken visuals after an update:** delete the `cache` folder and run with `-Warm`.
- **Out of memory / exits mid-game:** `-Console series-s -Quality Low`; keep the pagefile on an SSD and system managed; close other GPU-heavy programs.

## Controls

Keyboard and mouse are on by default (`VICTORY_KBM_PC=0` turns them off). Click in the game window to turn mouse look on.

| Key | Action | Controller |
|---|---|---|
| W A S D | Move | Left stick |
| Mouse | Look (F2 or `~` toggles mouse look; Esc frees the cursor) | Right stick |
| Left mouse | Shoot / attack | RT |
| Right mouse | Aim | LT |
| Middle mouse, C, Caps Lock | Look behind / special | R3 |
| Mouse wheel | Weapon wheel (move the mouse to pick) | LB held |
| Tab | Weapon wheel | LB |
| Shift | Sprint | A |
| Space | Jump / climb / vault | X |
| R | Reload / melee | B |
| F | Enter / exit vehicle | Y |
| Q | Take cover / handbrake | RB |
| Ctrl | Crouch / stealth / horn | L3 |
| E, Right arrow | Interact / talk | D-pad right |
| M, Up arrow | Phone | D-pad up |
| Z, Down arrow | Minimap / character wheel | D-pad down |
| G, Left arrow | Throw / context | D-pad left |
| V | Change camera | View |
| Esc, P | Pause / map | Menu |
| Enter / Backspace | Confirm / back in menus | A / B |
| I J K L | Look (keys) | Right stick |
| F3 | FPS / stats overlay | |
| F11 or Alt+Enter | Borderless fullscreen on/off | |

**In a vehicle** (after F): W / S are gas and brake / reverse, hold right mouse to aim, left mouse shoots, Q is the handbrake. F again to get out.

A controller works as well (Xbox-type; PlayStation controllers through DS4Windows' Xbox emulation).

## Advanced switches

`scripts\play.ps1 -More @{...}` takes extra switches (example: `-More @{VICTORY_MOUSE_SENS='3'; VICTORY_HELPER_PRIORITY='0'}`). They override what the script sets. Useful ones:

| Switch | What it does |
|---|---|
| `VICTORY_MOUSE_SENS=2` | Mouse look speed (2 is the default) |
| `VICTORY_CAR_AIM=RB`, `VICTORY_CAR_FIRE=RT` | Buttons the mouse uses to aim and fire in a vehicle (LB, RB, LT, RT, A, B, X, Y) |
| `VICTORY_HELPER_PRIORITY=0` | Lower priority for the emulator's helper threads (may help audio stutter on 6-8 core CPUs) |
| `VICTORY_CARD_WINDOW_IDLE_MS=30000` | How long unused GPU copies of game memory are kept (lower: less VRAM) |
| `VICTORY_TEXTURE_KEEP_PERCENT=70` | Keep fewer textures in VRAM (40-95) |
| `VICTORY_TEXTURE_MAX=512` | Texture size cap (512 or 1024) |
| `VICTORY_FIDELITYFX_FRAMEGEN=0` / `1` / `4` | Frame generation off / FSR 3 / FSR 4 |
| `VICTORY_FSR_VERSION=3` | FSR 3 instead of FSR 4 |

## Credits

Built on [Marvisak/VIctory](https://github.com/Marvisak/VIctory) and the community forks [RAZDA4A-XEN](https://github.com/crossducking/RAZDA4A-XEN), hazza, LibsMQG/hle-d3d12-amd, VIctory-RX7600 and OP-lite.

## License

GPL-3.0, see [LICENSE](LICENSE). Bundled third-party binaries keep their own licenses (see `third_party/`). Not affiliated with or endorsed by Microsoft or AMD.
