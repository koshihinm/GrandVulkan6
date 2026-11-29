# Native Vulkan backend (work in progress)

The host side of `victory-gpu` is Direct3D 12. This is the start of a native
Vulkan one, behind the `vulkan-backend` feature of `victory-gpu` and `victory`.
**D3D12 still does all the rendering.** With `VICTORY_BACKEND=vulkan` the host
also creates a Vulkan device, gives each host command list a Vulkan command
buffer and submits them (empty for now): the plumbing, not a picture.

## Build, run, test

```powershell
cargo build --release -p victory --features vulkan-backend
# run it as usual with VICTORY_BACKEND=vulkan in the environment, e.g.
scripts\play-rx7600.ps1 -Exe <game exe> -Build release -Set "VICTORY_BACKEND=vulkan;VICTORY_LOG=info"

cargo check -p victory-gpu --features vulkan-backend
cargo test -p victory-shader spirv
cargo test -p victory-gpu vk_root
```

## Pieces

| File | What it does |
|------|--------------|
| `victory-gpu/src/vk_host.rs` | instance, device (Vulkan 1.3, descriptor indexing), queues, swapchain, command contexts, shader module / layout / pipeline helpers |
| `victory-gpu/src/vk_root.rs` | pure data: a root signature (or a translated shader's host root signature) to a plan of descriptor sets, one push-constant range and a place for each binding |
| `victory-gpu/src/vk_layout.rs` | that plan as `VkDescriptorSetLayout`s and a `VkPipelineLayout` (unbounded ranges are variable-count, partially bound, update-after-bind) |
| `victory-shader/src/emit/spirv.rs` | a translated shader's DXIL to SPIR-V through `dxil-spirv`, loaded at run time; bindings placed by a `BindingMap` |
| `victory-gpu/src/vk_memory.rs` | device memory in 64 MiB blocks with a free list (Vulkan only guarantees 4096 allocations), buffers and images on top, mapped upload/readback buffers, a staging upload |
| `victory-gpu/src/vk_pipeline.rs` | a translated compute shader to a Vulkan compute pipeline, and recording a dispatch |

The chain for one compute shader: host root signature (user data constants,
root CBVs, SRVs, UAVs, as `pipeline/host.rs` declares it for D3D12) -> `vk_root`
plan -> SPIR-V with the bindings that plan says -> layouts -> pipeline.

`dxil-spirv` (<https://github.com/HansKristian-Work/dxil-spirv>) is not built
here. Put its C API library (`dxil-spirv-c-shared.dll`) where `LoadLibrary`
finds it, or name it in `VICTORY_DXIL_SPIRV`.

## Roadmap

The goal is Vulkan only (no D3D12 host, and so no FidelityFX frame generation,
which is DX12). In order:

1. Memory and resources: `vk_memory` (done), then buffers and images the way
   `resource.rs` / `texture.rs` make them for D3D12, format and state mapping.
2. Descriptors: the view heap and tables as bindless Vulkan sets.
3. Compute: real translated shaders dispatched end to end (`vk_pipeline`).
4. Graphics: dynamic rendering + synchronization2, vertex/pixel pipelines,
   stage-IO remapping, draws, indirect draws.
5. Barriers, fences, presentation of the title's frame; then remove D3D12.

## Not done

- Anything that records real work: command lists, resources, barriers, fences,
  descriptor heaps, presentation. Nothing renders through Vulkan.
- Shaders that read descriptor tables or pick descriptors from the view heap
  (SM 6.6 dynamic resources) are refused: their bindings are not in the map.
  The title uses these heavily.
- Graphics pipelines (needs dynamic rendering or render passes, and
  synchronization2, which the device does not enable yet), stage-IO and
  vertex-input remapping, static samplers.
- Descriptor types of SRVs and UAVs come from a guess (`vk_layout`); the
  shader's resource list should decide.
- Every submit creates a fence and waits for it.

## Pitfalls

- `ash` builders are `Copy` and `push_next` takes `self` by value: keep what it
  returns, or the chain is silently dropped (`let _ = x.push_next(..)` does
  nothing).
- Tests that share the `spirv` mock library's counters must hold its lock.


## Verified by execution (software Vulkan)

`crates/victory-gpu/tests/vk_headless.rs` makes a device with no window and runs:
the allocator (staged upload, readback, 500 small buffers), a compute dispatch through
`vk_root` -> `vk_layout` -> set 0 root descriptors, and a triangle drawn with
`vk_graphics` (dynamic rendering, synchronization2, dynamic viewport/scissor) whose pixels
are read back and checked. On a machine with no Vulkan device the tests print and pass.

    cargo test -p victory-gpu --features vulkan-backend --test vk_headless -- --nocapture

`vk_resource` maps D3D12 formats, resource descriptions and resource states to Vulkan
(image/buffer create info, layout + stage + access, barriers). Pure and unit-tested.
Not mapped yet: multisampling, tiled/reserved resources, sampler feedback.
