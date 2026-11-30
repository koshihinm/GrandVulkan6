# The Vulkan backend

The host side of `victory-gpu` is Vulkan only. What exists, how to run and
test it, and what comes next.

## Run

```powershell
cargo build --locked --release -p victory
copy <dxil-spirv-c-shared.dll> target\release\    # see "dxil-spirv" below
scripts\play.ps1 -Exe <game exe> -More @{VICTORY_LOG='info'}
```

The log says:

- `host Vulkan device ready`: the device, its memory, whether it can present and
  whether the bindless descriptor features are there (`bindless=true`).
- `host swap chain ready`: the window's swap chain.
- `Vulkan submissions`: what the title's submissions did on the card (clears,
  copies, dispatches run, title memory imported, the clear colours seen), and
  how many draws and dispatches were recorded but not run (yet).
- `a title descriptor heap taken into the Vulkan heap sets`: a heap encoded whole
  the first time it is bound, with how long that took.
- `VICTORY_VK_DISPATCH=0` leaves the title's dispatches out, `VICTORY_VK_DRAW=0`
  its draws and mesh dispatches (if they misbehave). `drawn=` in the submissions
  line counts the draws that ran.
- `a graphics pipeline was refused`: Vulkan refused a pipeline for the target
  formats a draw renders to.
- A lost device logs the pipelines the submission ran, its last dispatches, the
  driver's fault report (`VK_EXT_device_fault`) and the title memory imported,
  and writes up to four pipeline hashes to `vulkan-quarantine.txt`
  (`VICTORY_VK_QUARANTINE`), which the next run leaves out. Delete the file to
  run them again.
- `the presented picture`: whether the texture the title presents has a Vulkan
  image (its size and format); with one, the window shows it.
- `Vulkan pipelines (of those the title bound)`: as the title binds pipelines, how
  many became Vulkan compute pipelines (`compute_made`), how many graphics
  pipelines had every stage converted to SPIR-V (`graphics_converted`), how many
  failed, and the commonest reasons, with what the converter refused or logged
(`no binding for SRV t# space 4294967295` is a heap access: space and register
`u32::MAX`). This is the measure of how far the Vulkan path
  reaches into the title.

## dxil-spirv

The shader translator writes DXIL; Vulkan takes SPIR-V. `dxil-spirv`
(<https://github.com/HansKristian-Work/dxil-spirv>, MIT, the converter vkd3d-proton
uses) converts one to the other. It is loaded at run time:

- Windows: `dxil-spirv-c-shared.dll` beside `victory.exe` (or wherever `LoadLibrary`
  finds it), or the path in `VICTORY_DXIL_SPIRV`;
- Linux (tests): `libdxil-spirv-c-shared.so`, or `VICTORY_DXIL_SPIRV`.

Without it nothing is converted and the log says so once. It is not in the
repository (text only, `docs/asset-policy.md`). To build it on Windows: clone
recursively, then `cmake -S . -B build -DDXIL_SPIRV_CLI=OFF` and build the
`dxil-spirv-c-shared` target. It also cross-builds from Linux with MinGW
(`-DCMAKE_SYSTEM_NAME=Windows`, the `x86_64-w64-mingw32-g++-posix` compilers); the
result needs only `KERNEL32.dll` and `msvcrt.dll`. Rename `libdxil-spirv-c-shared.dll`
to `dxil-spirv-c-shared.dll`, or name it in `VICTORY_DXIL_SPIRV`.

## Pieces

| File | What it does |
|------|--------------|
| `victory-gpu/src/vk_gpu.rs` | the device: Vulkan 1.3 (dynamic rendering, synchronization2), descriptor indexing when offered, one graphics+compute queue; command contexts, shader modules; `Gpu::headless()` for tests |
| `victory-gpu/src/vk.rs` | the title's host: a `Gpu` and the swap chain each title present is shown through |
| `victory-gpu/src/vk_root.rs` | a root signature (or a translated shader's host root signature) as a plan of descriptor sets, one push-constant range and a place for each binding |
| `victory-gpu/src/vk_layout.rs` | that plan as `VkDescriptorSetLayout`s and a `VkPipelineLayout` |
| `victory-shader/src/emit/spirv.rs` | DXIL to SPIR-V through `dxil-spirv`, bindings placed by a `BindingMap` |
| `victory-gpu/src/vk_pipeline.rs` | a translated compute shader as a Vulkan compute pipeline; recording a dispatch |
| `victory-gpu/src/vk_graphics.rs` | graphics pipelines with dynamic rendering |
| `victory-gpu/src/vk_memory.rs` | device memory in 64 MiB blocks with a free list, buffers and images, mapped upload and read-back buffers, staged uploads |
| `victory-gpu/src/vk_resource.rs` | D3D12 formats, resource descriptions and states as Vulkan ones |
| `victory-gpu/src/vk_heap.rs` | the title's view and sampler heaps as update-after-bind sets (one array per descriptor type), at sets 1 and 2 of every pipeline layout; the converter maps heap accesses there |
| `victory-gpu/src/record.rs` | each list call kept as a command, in order, until the list is reset |
| `victory-gpu/src/vk_exec.rs` | each `ExecuteCommandLists` as a Vulkan command buffer: title textures as images (in `GENERAL`), clears, texture copies, barriers; the presented texture's image for the window |
| `victory-gpu/src/vk_import.rs` | title memory imported as Vulkan buffers (`VK_EXT_external_memory_host`): the card reads and writes the title's bytes in place |
| `victory-gpu/src/vk_bind.rs` | the title's shader-visible heaps as the Vulkan heap sets: null by default (`VK_EXT_robustness2`), each slot the title writes encoded from its view (constant buffers and buffer views over imported memory, texture views of the images, samplers) |
| `victory-gpu/src/vk_title.rs` | the title's pipelines, at their first bind, translated, converted and made on a worker thread; the tally in the log |

## Tests

`crates/victory-gpu/tests/vk_headless.rs` runs on a real device with no window (a
software one works: Mesa's lavapipe). It checks the allocator (staged upload, read
back, 500 small buffers), a compute dispatch through the layout code, a triangle
drawn with dynamic rendering and read back, a console compute program taken
through the whole chain (our translator, `dxil-spirv`, a Vulkan pipeline, a
dispatch), and one that stores through a descriptor table, made into a pipeline
over the heap sets.
Without a device, or without `dxil-spirv` for the last one, they print why and pass.

```sh
VICTORY_DXIL_SPIRV=/path/to/libdxil-spirv-c-shared.so cargo test -p victory-gpu --test vk_headless -- --nocapture
```

## Next

In order (`docs/vulkan-descriptor-design.md` has the detail of 1 to 3):

1. Writing the title's descriptors into the heap sets (`vk_heap` has the
   layouts; the converter already maps heap accesses there): its RDNA image and
   buffer descriptors decoded into views of host resources, which needs 2.
2. Title memory on the card: buffers that are the title's memory
   (`VK_EXT_external_memory_host`), and textures uploaded from it.
3. Immutable samplers; stage IO between vertex and pixel stages; graphics
   pipelines from the title's render target formats.
4. Lists recorded into command buffers: draws, dispatches, copies, barriers; the
   title's fences as timeline semaphores.
5. The title's presented plane shown instead of the black frame.
