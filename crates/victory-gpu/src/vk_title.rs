//! The title's pipelines on the host GPU: each pipeline, the first time a
//! list binds it, goes to a worker thread of ours that translates its
//! shaders (`victory_shader::emit::translate`), converts them to SPIR-V
//! (`dxil-spirv`, [`victory_shader::emit::spirv`]) and, for compute
//! pipelines, makes the Vulkan pipeline ([`Gpu::create_compute_from_host_shader`]).
//!
//! Nothing runs them yet (lists are not recorded into Vulkan command
//! buffers): this is the measure of how much of the title the Vulkan path
//! can take, logged as it goes ("Vulkan pipelines" lines, the most common
//! reasons a stage fails first).
//!
//! shortcut: graphics pipelines get their stages converted, not a pipeline:
//! that needs the render target formats and the stage-IO between the
//! stages, which come with recording.
//!
//! `VICTORY_VK_PIPELINES=0` turns it off.

use std::collections::{BTreeMap, HashMap};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex, OnceLock};

use victory_shader::HwStage;
use victory_shader::emit::spirv::{self, Api};
use victory_shader::emit::{HostShader, ROOT_CBV_SPACE, USER_DATA_SPACE};

use crate::pipeline::Shader;
use crate::vk_gpu::Gpu;
use crate::vk_pipeline::{VkCompute, binding_map};
use crate::vk_root::{self, HostRootInput, Visibility};

/// What the worker is given: a pipeline (the title's object) and its
/// shaders, by stage.
struct Job {
    pipeline: usize,
    shaders: Vec<Arc<Shader>>,
}

/// A compute pipeline made for a title pipeline, with the translation it
/// was made from (what fills its root arguments).
pub(crate) struct Compute {
    pub(crate) pipeline: VkCompute,
    pub(crate) host: Arc<HostShader>,
    /// The shader's hash, as the log names it.
    pub(crate) hash: String,
}

/// The compute pipelines made, by the title's pipeline object.
static COMPUTE: Mutex<Option<HashMap<usize, Arc<Compute>>>> = Mutex::new(None);

/// The compute pipeline made for the title's `pipeline`, if it is made.
pub(crate) fn compute(pipeline: usize) -> Option<Arc<Compute>> {
    COMPUTE.lock().unwrap_or_else(|e| e.into_inner()).as_ref()?.get(&pipeline).cloned()
}

/// Registers a compute pipeline made elsewhere (tests).
#[cfg(test)]
pub(crate) fn register(pipeline: usize, compute: Compute) {
    COMPUTE.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).insert(pipeline, Arc::new(compute));
}

/// Hands `shaders`, the title's `pipeline` just bound for the first time,
/// to the worker.
pub(crate) fn bound(pipeline: usize, shaders: &[Arc<Shader>]) {
    static WORKER: OnceLock<Option<Mutex<Sender<Job>>>> = OnceLock::new();
    let worker = WORKER.get_or_init(|| {
        if std::env::var_os("VICTORY_VK_PIPELINES").is_some_and(|v| v == "0") {
            return None;
        }
        let gpu = &crate::vk::host()?.gpu;
        let api = match Api::load() {
            Ok(api) => api,
            Err(e) => {
                tracing::warn!(
                    "{e}: the title's shaders are not converted to SPIR-V (put dxil-spirv-c-shared.dll beside victory.exe, or name it in VICTORY_DXIL_SPIRV)"
                );
                return None;
            }
        };
        let (send, receive) = channel();
        let started = std::thread::Builder::new()
            .name("vulkan pipelines".into())
            .spawn(move || work(gpu, api, receive));
        started.ok().map(|_| Mutex::new(send))
    });
    if let Some(send) = worker {
        let _ = send.lock().unwrap_or_else(|e| e.into_inner()).send(Job { pipeline, shaders: shaders.to_vec() });
    }
}

/// The worker's tallies.
#[derive(Default)]
struct Tally {
    pipelines: u64,
    /// Compute pipelines made.
    compute: u64,
    /// Graphics pipelines all of whose stages converted.
    graphics_converted: u64,
    failed: u64,
    /// Why pipelines failed, by the first stage's reason.
    reasons: BTreeMap<String, u64>,
}

impl Tally {
    fn note(&mut self, result: Result<bool, String>) {
        self.pipelines += 1;
        match result {
            Ok(true) => self.compute += 1,
            Ok(false) => self.graphics_converted += 1,
            Err(why) => {
                self.failed += 1;
                *self.reasons.entry(why).or_default() += 1;
            }
        }
        if self.pipelines.is_power_of_two() || self.pipelines.is_multiple_of(256) {
            let mut reasons: Vec<(&String, &u64)> = self.reasons.iter().collect();
            reasons.sort_by(|a, b| b.1.cmp(a.1));
            let reasons: Vec<String> = reasons.iter().take(4).map(|(why, n)| format!("{n}x {why}")).collect();
            tracing::info!(
                pipelines = self.pipelines,
                compute_made = self.compute,
                graphics_converted = self.graphics_converted,
                failed = self.failed,
                reasons = ?reasons,
                "Vulkan pipelines (of those the title bound)"
            );
        }
    }
}

fn work(gpu: &'static Gpu, api: Api, jobs: Receiver<Job>) {
    // SAFETY: a plain query.
    let limits = unsafe { gpu.instance.get_physical_device_properties(gpu.physical_device) }.limits;
    let heap = crate::vk_heap::layouts(gpu);
    let mut translated: HashMap<String, Result<Arc<HostShader>, String>> = HashMap::new();
    let mut tally = Tally::default();
    while let Ok(job) = jobs.recv() {
        let result = (|| {
            let mut hosts = Vec::new();
            for shader in &job.shaders {
                let host = translated
                    .entry(shader.hash.clone())
                    .or_insert_with(|| {
                        victory_shader::emit::translate(shader.container()).map(Arc::new).map_err(|e| short(&e.to_string()))
                    })
                    .clone()
                    .map_err(|e| format!("{} does not translate: {e}", shader.stage))?;
                hosts.push(host);
            }
            match hosts.as_slice() {
                [only] if matches!(only.stage, HwStage::Cs) => {
                    let compute = gpu
                        .create_compute_from_host_shader(&api, only, false, limits.max_push_constants_size, heap)
                        .map_err(|e| short(&format!("compute: {e}")))?;
                    COMPUTE
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .get_or_insert_with(HashMap::new)
                        .insert(job.pipeline, Arc::new(Compute { pipeline: compute, host: only.clone(), hash: job.shaders[0].hash.clone() }));
                    Ok(true)
                }
                stages => {
                    for host in stages {
                        convert(&api, host, heap.is_some()).map_err(|e| short(&format!("{:?}: {e}", host.stage)))?;
                    }
                    Ok(false)
                }
            }
        })();
        tally.note(result);
    }
}

/// `host`'s SPIR-V, with its root user data as push constants, its root
/// descriptors in set 0 (as a compute pipeline has them) and, with `heap`,
/// its heap accesses in the heaps' sets.
fn convert(api: &Api, host: &HostShader, heap: bool) -> Result<Vec<u32>, String> {
    let input = HostRootInput {
        user_data_dwords: host.user_data_dwords(),
        root_cbvs: &host.root_cbvs,
        root_srvs: &host.root_srvs,
        root_uavs: &host.root_uavs,
    };
    let (params, bindings) = vk_root::host_root(&input, USER_DATA_SPACE, ROOT_CBV_SPACE, Visibility::All);
    let plan = vk_root::plan(&params).map_err(|e| e.to_string())?;
    let mut map = binding_map(&plan, &vk_root::map_bindings(&plan, &bindings), heap.then_some(crate::vk_heap::HEAP));
    if heap && !host.static_samplers.is_empty() {
        map.static_samplers = Some((crate::vk_heap::STATIC_SAMPLER_SET, host.static_samplers.len() as u32));
    }
    spirv::convert(api, &host.dxil, None, Some(&map)).map_err(|e| e.to_string())
}

/// A reason short enough to tally: numbers vary between shaders that fail
/// the same way, so they are left out, but for the register space, the
/// resource kind and the converter's result, which say why.
fn short(why: &str) -> String {
    let mut out = String::with_capacity(why.len().min(200));
    let mut digits = false;
    for c in why.chars().take(240) {
        if c.is_ascii_digit() || (c == '-' && out.ends_with("result ")) {
            let kept = ["space ", "kind ", "result ", "result -"].iter().any(|k| out.ends_with(k));
            if kept || (digits && !out.ends_with('#')) {
                out.push(c);
            } else if !digits {
                out.push('#');
            }
            digits = true;
        } else {
            digits = false;
            out.push(c);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{Tally, short};

    #[test]
    fn reasons_are_tallied_without_their_numbers() {
        assert_eq!(short("register 12 in space 3"), "register # in space 3");
        assert_eq!(short("(result -3): no binding for SRV t17 space 4 (kind 2)"), "(result -3): no binding for SRV t# space 4 (kind 2)");
        let mut t = Tally::default();
        t.note(Ok(true));
        t.note(Ok(false));
        t.note(Err(short("no binding for t7")));
        t.note(Err(short("no binding for t9")));
        assert_eq!((t.pipelines, t.compute, t.graphics_converted, t.failed), (4, 1, 1, 2));
        assert_eq!(t.reasons.get("no binding for t#"), Some(&2));
    }
}
