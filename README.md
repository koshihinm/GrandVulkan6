# GrandVulkan6

Runs an Xbox Series title natively on Windows from files the user supplies:
the compatibility layer [VIctory](https://github.com/Marvisak/VIctory) with
this fork's work on top. **The host graphics API is Vulkan, and only Vulkan**:
there is no Direct3D 12 or DXGI code left in the tree.

**This repository contains no game files, code or assets.** You need your own
copy of the game. It is not affiliated with or endorsed by the game's developer
or publisher.

To take upstream's changes:

```powershell
git remote add upstream https://github.com/Marvisak/VIctory.git
git fetch upstream
```

(Upstream's GPU side is Direct3D 12; this tree's is not, so its changes to
`crates/victory-gpu` no longer apply here as they are.)

## Where it stands

The move to Vulkan is in progress. The Direct3D 12 back end, and everything
built on it, was taken out first. Vulkan does not yet draw the title's frames:

| | |
|---|---|
| Loader, runtime services, memory, files, input, audio, streaming | as before (the CPU side did not change) |
| The title's D3D12.X objects (device, queues, lists, heaps, resources, fences, root signatures, pipelines) | made and kept by us, as before |
| Root signatures | serialized and deserialized by us (the host's `d3d12.dll` is no longer used) |
| Host device | **Vulkan** (`crates/victory-gpu/src/vk.rs`): the loader is opened at run time, one graphics and compute queue |
| Presentation | **Vulkan swap chain** on the title's window (or one of ours): one frame shown for each title present |
| The title's draws, dispatches and copies | taken and counted, **not run on the card yet** |
| Shaders | translated from the console's GPU code to DXIL (`victory translate` reports coverage); Vulkan needs SPIR-V, so the translator needs a SPIR-V back end before anything draws |

So a run today goes as far as the title's own frames and shows a black window
at the title's frame rate. The next steps, in order:

1. a SPIR-V back end for `victory-shader` (the IR, structurisation and
   resource tracing in front of it stay as they are);
2. title memory imported into Vulkan (`VK_EXT_external_memory_host`): the
   console's memory is unified, so buffers and textures can be read by the
   card where the title has them;
3. descriptor heaps as descriptor buffers (`VK_EXT_descriptor_buffer`), root
   signatures as pipeline layouts, and the title's fences as timeline
   semaphores;
4. lists recorded into Vulkan command buffers, and the title's presented plane
   shown in place of the black frame.

What was removed with Direct3D 12: the host FidelityFX upscaler and AMD frame
generation, the D3D12 performance work (thin lists, the relay, landings, the
in-place heap, card-side buffer fills, Resizable BAR windows), the frame
capture and replay, `victory warm`, `victory shaders`, the DXIL validator and
the host pipeline checks of `victory translate`, and the measured D3D12
profiles (`scripts\play-rx7600.ps1`, `scripts\bench.ps1`). All of it is in the
history before this change.

## How to run it

You need Windows 10/11 x64, a CPU with AVX2, a GPU with a Vulkan 1.3 driver,
Rust (the toolchain is pinned), the MSVC build tools, and your own dump of the
title.

```powershell
git clone <this repository>
cd GrandVulkan6
copy victory.example.toml victory.toml      # then set your paths, outside this folder
cargo build --locked --release -p victory
scripts\play.ps1 -Exe <path of your copy's executable>
```

Vulkan switches:

| | |
|---|---|
| `VICTORY_VK_ADAPTER=<index>` | the physical device, by its index in the Vulkan loader's list (default: the first discrete one) |
| `VICTORY_VK_VALIDATION=1` | the Khronos validation layer, if it is installed |
| `VICTORY_WINDOW=<width>x<height>` | the size of our window, when the title makes none (default 1920x1080) |

The log names the device (`host Vulkan device ready`) and the swap chain
(`host swap chain ready`). Commands and upstream's own description:
[docs/README-fxceless.md](docs/README-fxceless.md) (written for the Direct3D 12
back end; its GPU parts no longer hold).

## Credits

This is a tree of other people's work with more on top. The history is kept, and
commits taken from elsewhere name the commit and its author.

- **[VIctory](https://github.com/Marvisak/VIctory)** by Marvisak and its
  contributors: the loader, the runtime services, the D3D12.X object model and
  the shader recompiler.
- **[fxceless/victory-fork](https://github.com/fxceless/victory-fork)**: the fork
  this one started from, and the people whose pull requests it carries.
- **[DexNom/VIctory](https://github.com/DexNom/VIctory)**: ray tracing fixes,
  cube gradients, sparse textures.
- **[Belobug/VIctory-Belobug-AMD](https://github.com/Belobug/VIctory-Belobug-AMD)**:
  the ambient light idea, pipeline workers, work by romainhedouin, and the
  renderer ports (the title's 32-bit graphics heap read in place).
- **[codec-d/cool_fox](https://github.com/codec-d/cool_fox)**: the performance
  work merged here (deferred descriptor records, bindless refreshes scoped to
  their heap, textures ahead, residency, pool back-off).
- **[Linox-IDK/LNX-victory](https://github.com/Linox-IDK/LNX-victory)**: the
  two-plane Series S composition, the model this tree's composition follows.
- **[FQY55kai/ZJOU-VICTORY](https://github.com/FQY55kai/ZJOU-VICTORY)**.
- **[myokex/victory-amd](https://github.com/myokex/victory-amd)**: the guard over
  every view of a page (with Spexivus, joroyt and tightfall), and Joshua Odom's
  reads into title memory.
- **Geckomacabre** and **cxy0072019-sketch**: the texture read-back.
- **aroqan178** (VIctory #3163): the console's precompiled pipeline cache
  (device slots 0x1c8 and 0x218) and why it stays declined.
- **[avatarmanz/VIctory-7900XTX](https://github.com/avatarmanz/VIctory-7900XTX)**,
  pull request #329 (Giovanni Fadanelli): the ported picture fixes and the root
  view window, from **YukiRyuu/RYUKI-7900XT** (ryuki), **victory-scarlett**
  (myokex's early depth, Neptune's NaN guard), **zocram4cc** and
  **codec-d/cool_fox**.
- **[XCL](https://github.com/ivall/xcl)** (GPL-2.0-only) was read for how the same
  title behaves under another layer; no code of it is here.

## License

GPL-3.0-or-later, as VIctory. See [LICENSE](LICENSE); the one file that is not
covered is named in [docs/asset-policy.md](docs/asset-policy.md).
