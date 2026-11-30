//! D3D12.X on host Vulkan.
//!
//! D3D12.X records commands from code inlined into the title, which writes
//! packets into the command list while its put pointer is below a limit and
//! calls the list's method otherwise. Our lists keep the limits at zero, so
//! every command arrives here as a call. The title's GPU addresses are CPU
//! addresses (console memory is unified).
//!
//! The host side is Vulkan only ([`vk`]): it owns the host device, its queue
//! and the swap chain each title present is shown through. The title's draws,
//! dispatches and copies are taken and counted, not yet run on the card: that
//! waits for the shader translator's SPIR-V output.
//!
//! [`device`] is the device object titles create, [`dxgi`] its adapter side,
//! [`resource`] heaps and resources, [`fence`] fences, [`queue`] command
//! queues, [`list`] command allocators and lists, [`descriptor`]
//! descriptor heaps, [`root`] root signatures, [`query`] query heaps,
//! [`signature`] command signatures, [`pipeline`] pipeline states,
//! [`frame`] frame pacing, [`object`] what all console graphics objects
//! share, [`console`] which console model the title sees.

pub mod console;
pub mod descriptor;
pub mod device;
pub mod dxgi;
pub mod fence;
pub mod frame;
pub mod list;
mod memory;
pub mod object;
pub mod pipeline;
pub mod query;
pub mod queue;
mod record;
pub mod resource;
pub mod root;
pub mod signature;
pub mod timeline;
pub mod vk;
mod vk_bind;
mod vk_exec;
pub mod vk_gpu;
pub mod vk_graphics;
pub mod vk_heap;
pub mod vk_import;
pub mod vk_layout;
pub mod vk_memory;
pub mod vk_pipeline;
pub mod vk_resource;
pub mod vk_root;
mod vk_title;





