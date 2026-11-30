# Vulkan descriptors and title memory: what the translated shaders need

Read from `crates/victory-shader/src/emit/mod.rs` and `shader.rs`. This is what the Vulkan
backend has to provide before a title shader can run; none of it exists yet.

## What the shaders expect (as emitted for D3D12 SM 6.6)

1. **User data** at `b0, space 0`: root constants. Done: push constants (`vk_root`).
2. **Root CBV / SRV / UAV** as `b/t/u<i>` in space 1, raw buffers addressed by GPU address.
   Done for compute: set 0, storage/uniform buffers (`vk_pipeline`, `vk_title`).
3. **Immediate samplers** `s<n>`, space 0: Vulkan immutable samplers in the layout. Not done.
4. **Descriptor heaps by index** (`ResourceDescriptorHeap[i]`, `SamplerDescriptorHeap[i]`): the
   index is computed in the shader and keeps the title's descriptor order. Vulkan needs one
   large update-after-bind set per heap, with one binding per descriptor type (sampled image,
   storage image, storage buffer, uniform buffer, texel buffers), each as big as the heap, and
   the shader's heap access turned into "index into the array of the right type". Not done;
   dxil-spirv does this when given a descriptor-heap binding map, which the converter wrapper
   (`emit/spirv.rs`) does not pass yet.
5. **Stride table** `t255` / `t252` (`SLOT_STRIDES`, 2^21 dwords): host-kept, one dword per heap
   slot (bytes per element, integer/signed flags). In Vulkan this is an ordinary storage buffer
   the descriptor writer fills in step with the heap.
6. **Title memory by address** `t<SLOT_MEMORY>`: a directory from console GPU address to a host
   copy, so shaders can chase raw 40-bit pointers (ray-tracing structures). Vulkan route:
   `bufferDeviceAddress`, with the directory holding device addresses. Needs the feature enabled
   in `vk_gpu.rs` and `VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT` + allocate flags in
   `vk_memory`. Not done.
7. **Vertex fetch** is done inside the shader from a root SRV: no Vulkan vertex input needed,
   so graphics pipelines can use empty vertex state (`GraphicsDesc::simple`).

## Order of work

1. Pass heap and sampler-heap maps through `emit/spirv.rs` (check the dxil-spirv C API).
2. `vk_heap.rs`: the update-after-bind sets, write one descriptor by index, fill the stride table.
3. Enable `bufferDeviceAddress`; give `vk_memory` an address-capable allocation path; build the
   title-memory directory.
4. Immutable samplers from `HostShader::static_samplers`.
5. Graphics: stage-IO between vertex and pixel SPIR-V, draw replay from the list code.
6. Barriers, fences, swapchain.

Everything above steps 1-4 can be tested headless on a software device, as `vk_headless.rs` does.
