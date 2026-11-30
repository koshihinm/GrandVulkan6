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

use crate::pipeline::{GraphicsState, Shader};
use crate::vk_gpu::{Gpu, VkShaderModule};
use crate::vk_heap::{HeapLayouts, StaticSamplers};
use crate::vk_layout::{DEFAULT_MAX_UNBOUNDED, PlanLayout};
use crate::vk_pipeline::{VkCompute, binding_map};
use crate::vk_root::{self, HostRootInput, Plan, RangeKind, Visibility};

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

/// One stage of a graphics pipeline: its translation and where its user
/// data begins in the push constants (words).
pub(crate) struct GraphicsStage {
    pub(crate) host: Arc<HostShader>,
    pub(crate) push_offset: u32,
}

/// What a graphics pipeline is made from for the title's graphics
/// pipeline: the shader modules, the layout they share and the title's
/// state; the Vulkan pipelines themselves are made by the formats of the
/// targets a draw renders to ([`Graphics::pipeline`]).
pub(crate) struct Graphics {
    pub(crate) layout: PlanLayout,
    pub(crate) plan: Plan,
    pub(crate) statics: Option<StaticSamplers>,
    modules: Vec<(ash::vk::ShaderStageFlags, VkShaderModule)>,
    /// Each module's SPIR-V, written out if Vulkan refuses a pipeline.
    spirv: Vec<Vec<u32>>,
    pub(crate) stages: Vec<GraphicsStage>,
    /// The root views of every stage (what fills set 0).
    pub(crate) root_cbvs: Vec<u8>,
    pub(crate) root_srvs: Vec<u8>,
    pub(crate) root_uavs: Vec<u8>,
    pub(crate) user_data_dwords: u32,
    pub(crate) state: Arc<GraphicsState>,
    /// Whether it has a mesh stage (drawn with mesh dispatches).
    pub(crate) mesh: bool,
    /// The vertex input: a binding per vertex buffer slot the input layout
    /// reads (strides dynamic), an attribute per vertex stage input.
    pub(crate) vertex_bindings: Vec<ash::vk::VertexInputBindingDescription>,
    vertex_attributes: Vec<ash::vk::VertexInputAttributeDescription>,
    /// The first stage's hash, as the log names it.
    pub(crate) hash: String,
    /// The pipelines made, by target formats; `None` if one was refused.
    made: Mutex<HashMap<(Vec<ash::vk::Format>, ash::vk::Format), Option<ash::vk::Pipeline>>>,
}

impl Graphics {
    /// The pipeline for targets of `colors` and `depth`, made if need be;
    /// `None` if Vulkan refuses it.
    pub(crate) fn pipeline(
        &self,
        gpu: &Gpu,
        colors: &[ash::vk::Format],
        depth: ash::vk::Format,
    ) -> Option<ash::vk::Pipeline> {
        let mut made = self.made.lock().unwrap_or_else(|e| e.into_inner());
        *made.entry((colors.to_vec(), depth)).or_insert_with(|| {
            let stages: Vec<_> = self.modules.iter().map(|(s, m)| (*s, m.handle)).collect();
            let vertex = (&self.vertex_bindings[..], &self.vertex_attributes[..]);
            match gpu.create_title_graphics(
                &stages,
                self.layout.pipeline_layout,
                &self.state,
                vertex,
                colors,
                depth,
            ) {
                Ok(p) => Some(p),
                Err(e) => {
                    let written = self.write_refused(colors, depth);
                    tracing::warn!(
                        pipeline = self.hash,
                        ?colors,
                        ?depth,
                        written,
                        "a graphics pipeline was refused ({e:?})"
                    );
                    None
                }
            }
        })
    }

    /// Writes the refused pipeline's SPIR-V (one file per stage) and its
    /// state to `vulkan-refused` in the working directory (another with
    /// `VICTORY_VK_REFUSED`), at most once per pipeline and 64 in a run;
    /// says where.
    fn write_refused(&self, colors: &[ash::vk::Format], depth: ash::vk::Format) -> String {
        static WRITTEN: Mutex<Vec<String>> = Mutex::new(Vec::new());
        let mut written = WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
        if written.contains(&self.hash) || written.len() >= 64 {
            return String::new();
        }
        written.push(self.hash.clone());
        let dir = std::path::PathBuf::from(
            std::env::var_os("VICTORY_VK_REFUSED").unwrap_or_else(|| "vulkan-refused".into()),
        );
        if std::fs::create_dir_all(&dir).is_err() {
            return String::new();
        }
        for (i, ((stage, _), words)) in self.modules.iter().zip(&self.spirv).enumerate() {
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let _ = std::fs::write(
                dir.join(format!("{}-{i}-{:?}.spv", self.hash, stage)),
                bytes,
            );
        }
        let state = format!(
            "colors {colors:?}\ndepth {depth:?}\nmesh {}\nuser data dwords {}\npush offsets {:?}\n{:#?}\n",
            self.mesh,
            self.user_data_dwords,
            self.stages
                .iter()
                .map(|s| s.push_offset)
                .collect::<Vec<_>>(),
            self.state
        );
        let _ = std::fs::write(dir.join(format!("{}-state.txt", self.hash)), state);
        dir.display().to_string()
    }

    /// Each stage's root input, as one root signature.
    pub(crate) fn root_input(&self) -> HostRootInput<'_> {
        HostRootInput {
            user_data_dwords: self.user_data_dwords,
            root_cbvs: &self.root_cbvs,
            root_srvs: &self.root_srvs,
            root_uavs: &self.root_uavs,
        }
    }
}

/// The graphics pipelines made, by the title's pipeline object.
static GRAPHICS: Mutex<Option<HashMap<usize, Arc<Graphics>>>> = Mutex::new(None);

/// Registers a graphics pipeline made elsewhere (tests).
#[cfg(test)]
pub(crate) fn register_graphics(pipeline: usize, graphics: Graphics) {
    GRAPHICS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(HashMap::new)
        .insert(pipeline, Arc::new(graphics));
}

/// Why the title's pipelines that could not be made were not, by pipeline.
static FAILED: Mutex<Option<HashMap<usize, String>>> = Mutex::new(None);

/// Why the title's `pipeline` could not be made, if it could not.
pub(crate) fn failed(pipeline: usize) -> Option<String> {
    FAILED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()?
        .get(&pipeline)
        .cloned()
}

/// What the graphics pipeline for the title's `pipeline` is made from, if
/// it is made.
pub(crate) fn graphics(pipeline: usize) -> Option<Arc<Graphics>> {
    GRAPHICS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()?
        .get(&pipeline)
        .cloned()
}

/// The compute pipeline made for the title's `pipeline`, if it is made.
pub(crate) fn compute(pipeline: usize) -> Option<Arc<Compute>> {
    COMPUTE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()?
        .get(&pipeline)
        .cloned()
}

/// Registers a compute pipeline made elsewhere (tests).
#[cfg(test)]
pub(crate) fn register(pipeline: usize, compute: Compute) {
    COMPUTE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(HashMap::new)
        .insert(pipeline, Arc::new(compute));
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
        let _ = send.lock().unwrap_or_else(|e| e.into_inner()).send(Job {
            pipeline,
            shaders: shaders.to_vec(),
        });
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
            let reasons: Vec<String> = reasons
                .iter()
                .take(4)
                .map(|(why, n)| format!("{n}x {why}"))
                .collect();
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
    let limits = unsafe {
        gpu.instance
            .get_physical_device_properties(gpu.physical_device)
    }
    .limits;
    let heap = crate::vk_heap::layouts(gpu);
    let mut translated: HashMap<String, Result<Arc<HostShader>, String>> = HashMap::new();
    let mut tally = Tally::default();
    while let Ok(job) = jobs.recv() {
        let result: Result<bool, String> = (|| {
            let mut hosts = Vec::new();
            for shader in &job.shaders {
                let host = translated
                    .entry(shader.hash.clone())
                    .or_insert_with(|| {
                        victory_shader::emit::translate(shader.container())
                            .map(Arc::new)
                            .map_err(|e| short(&e.to_string()))
                    })
                    .clone()
                    .map_err(|e| format!("{} does not translate: {e}", shader.stage))?;
                hosts.push(host);
            }
            match hosts.as_slice() {
                [only] if matches!(only.stage, HwStage::Cs) => {
                    let compute = gpu
                        .create_compute_from_host_shader(
                            &api,
                            only,
                            false,
                            limits.max_push_constants_size,
                            heap,
                        )
                        .map_err(|e| short(&format!("compute: {e}")))?;
                    COMPUTE
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .get_or_insert_with(HashMap::new)
                        .insert(
                            job.pipeline,
                            Arc::new(Compute {
                                pipeline: compute,
                                host: only.clone(),
                                hash: job.shaders[0].hash.clone(),
                            }),
                        );
                    Ok(true)
                }
                stages => {
                    let Some(state) = crate::pipeline::graphics_state(job.pipeline) else {
                        for host in stages {
                            convert(&api, host, heap.is_some())
                                .map_err(|e| short(&format!("{:?}: {e}", host.stage)))?;
                        }
                        return Ok(false);
                    };
                    let made = make_graphics(
                        gpu,
                        &api,
                        stages,
                        state,
                        heap,
                        limits.max_push_constants_size,
                        &job.shaders[0].hash,
                    )?;
                    GRAPHICS
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .get_or_insert_with(HashMap::new)
                        .insert(job.pipeline, Arc::new(made));
                    Ok(false)
                }
            }
        })();
        if let Err(why) = &result {
            FAILED
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get_or_insert_with(HashMap::new)
                .insert(job.pipeline, why.clone());
        }
        tally.note(result);
    }
}

/// The shader modules and layout of a graphics pipeline of the translated
/// `stages` and the title's `state`: one root signature for every stage
/// (the root views of all of them; each stage's user data after the
/// previous stage's in the push constants; their immediate samplers one
/// after another in the immediate samplers' set). The pipeline for the
/// state's own target formats is made too, to find refusals early.
pub(crate) fn make_graphics(
    gpu: &Gpu,
    api: &Api,
    stages: &[Arc<HostShader>],
    state: Arc<GraphicsState>,
    heap: Option<&HeapLayouts>,
    max_push: u32,
    hash: &str,
) -> Result<Graphics, String> {
    use ash::vk::ShaderStageFlags as S;
    let mut flags = Vec::new();
    for host in stages {
        flags.push(match host.stage {
            HwStage::Vs => S::VERTEX,
            HwStage::Ps => S::FRAGMENT,
            HwStage::Ms if gpu.mesh_shaders => S::MESH_EXT,
            HwStage::Ms => return Err("mesh stage without VK_EXT_mesh_shader".into()),
            other => return Err(format!("{other:?} stage")),
        });
    }
    let union = |pick: fn(&HostShader) -> &Vec<u8>| {
        let mut all: Vec<u8> = stages
            .iter()
            .flat_map(|h| pick(h).iter().copied())
            .collect();
        all.sort_unstable();
        all.dedup();
        all
    };
    let (root_cbvs, root_srvs, root_uavs) = (
        union(|h| &h.root_cbvs),
        union(|h| &h.root_srvs),
        union(|h| &h.root_uavs),
    );
    let mut offsets = Vec::new();
    let mut user_data_dwords = 0;
    for host in stages {
        offsets.push(user_data_dwords);
        user_data_dwords += host.user_data_dwords();
    }
    if user_data_dwords * 4 > max_push {
        return Err(format!(
            "user data of {user_data_dwords} dwords is more than the push constants hold"
        ));
    }
    let input = HostRootInput {
        user_data_dwords,
        root_cbvs: &root_cbvs,
        root_srvs: &root_srvs,
        root_uavs: &root_uavs,
    };
    let (params, bindings) =
        vk_root::host_root(&input, USER_DATA_SPACE, ROOT_CBV_SPACE, Visibility::All);
    let plan = vk_root::plan(&params).map_err(|e| e.to_string())?;
    let mapped = vk_root::map_bindings(&plan, &bindings);
    let all_statics: Vec<_> = stages
        .iter()
        .flat_map(|h| h.static_samplers.iter().cloned())
        .collect();
    let statics = match (heap, all_statics.is_empty()) {
        (Some(_), false) => Some(
            gpu.create_static_samplers(&all_statics)
                .map_err(|e| format!("immediate samplers: {e:?}"))?,
        ),
        _ => None,
    };
    let mut modules = Vec::new();
    let mut graphics_stages = Vec::new();
    // The pixel stage last: its inputs take the locations of the outputs of
    // the same semantic in the stage before.
    let mut order: Vec<usize> = (0..stages.len()).collect();
    order.sort_by_key(|&i| stages[i].stage == HwStage::Ps);
    let mut outputs: Option<Vec<spirv::IoLink>> = None;
    let mut vertex_inputs: Vec<spirv::IoLink> = Vec::new();
    let mut converted = Vec::new();
    let mut rectangles = None;
    for i in order {
        let (host, &stage, &offset) = (&stages[i], &flags[i], &offsets[i]);
        let mut map = binding_map(&plan, &mapped, heap.map(|_| crate::vk_heap::HEAP));
        for e in &mut map.entries {
            if e.class == spirv::Class::Cbv && e.space == USER_DATA_SPACE && e.register == 0 {
                e.target = spirv::Target::Push {
                    offset_in_words: offset,
                };
            }
        }
        if statics.is_some() && !host.static_samplers.is_empty() {
            map.static_samplers = Some((
                crate::vk_heap::STATIC_SAMPLER_SET,
                host.static_samplers.len() as u32,
            ));
            // After the samplers of the stages before it.
            map.static_sampler_base = stages[..i]
                .iter()
                .map(|h| h.static_samplers.len() as u32)
                .sum();
        }
        let pixel = host.stage == HwStage::Ps;
        map.record_outputs = !pixel;
        map.record_inputs = host.stage == HwStage::Vs;
        if pixel {
            map.link_inputs = outputs.clone();
        }
        let words = spirv::convert(api, &host.dxil, None, Some(&map))
            .map_err(|e| short(&format!("{:?}: {e}", host.stage)))?;
        if !pixel {
            outputs = Some(spirv::recorded_outputs());
        }
        if host.stage == HwStage::Vs {
            vertex_inputs = spirv::recorded_inputs();
        }
        let module = gpu
            .create_shader_module(&words)
            .map_err(|e| format!("{:?} module: {e:?}", host.stage))?;
        converted.push((
            i,
            stage,
            module,
            words,
            GraphicsStage {
                host: host.clone(),
                push_offset: offset,
            },
        ));
        // A pipeline for the console's rectangle lists (topology type 19):
        // the geometry stage that completes each rectangle from the three
        // vertices the vertex stage made, between it and the pixel stage.
        if host.stage == HwStage::Vs && state.topology == RECTANGLES {
            let ps = stages
                .iter()
                .find(|h| h.stage == HwStage::Ps)
                .map(|h| &h.dxil[..]);
            // Without it (a vertex stage the translator cannot complete
            // rectangles for), each rectangle draws as its one triangle.
            let made = victory_shader::emit::rect_list_gs(&host.dxil, ps)
                .map_err(|e| e.to_string())
                .and_then(|gs| {
                    let map = spirv::BindingMap {
                        record_outputs: true,
                        link_inputs: outputs.clone(),
                        ..Default::default()
                    };
                    let words =
                        spirv::convert(api, &gs, None, Some(&map)).map_err(|e| e.to_string())?;
                    let module = gpu
                        .create_shader_module(&words)
                        .map_err(|e| format!("{e:?}"))?;
                    Ok((module, words, spirv::recorded_outputs()))
                });
            match made {
                Ok((module, words, gs_outputs)) => {
                    outputs = Some(gs_outputs);
                    rectangles = Some((module, words));
                }
                Err(e) => tracing::warn!(
                    pipeline = hash,
                    "no rectangle stage: rectangles draw as triangles ({e})"
                ),
            }
        }
    }
    converted.sort_by_key(|c| c.0);
    let mut spirv_words = Vec::new();
    for (_, stage, module, words, graphics_stage) in converted {
        modules.push((stage, module));
        spirv_words.push(words);
        graphics_stages.push(graphics_stage);
    }
    if let Some((module, words)) = rectangles {
        modules.push((S::GEOMETRY, module));
        spirv_words.push(words);
    }
    let layout = gpu
        .create_layout_from_plan(
            &plan,
            &|b| match b.kind {
                RangeKind::Cbv => ash::vk::DescriptorType::UNIFORM_BUFFER,
                RangeKind::Sampler => ash::vk::DescriptorType::SAMPLER,
                RangeKind::Srv | RangeKind::Uav => ash::vk::DescriptorType::STORAGE_BUFFER,
            },
            gpu.mesh_shaders,
            DEFAULT_MAX_UNBOUNDED,
            max_push,
            heap,
            statics.as_ref().map(|s| s.layout),
        )
        .map_err(|e| format!("layout: {e}"))?;
    let mesh = flags.contains(&S::MESH_EXT);
    let (vertex_bindings, vertex_attributes) = vertex_input(&vertex_inputs, &state.inputs);
    let graphics = Graphics {
        layout,
        plan,
        statics,
        modules,
        spirv: spirv_words,
        stages: graphics_stages,
        root_cbvs,
        root_srvs,
        root_uavs,
        user_data_dwords,
        state,
        mesh,
        vertex_bindings,
        vertex_attributes,
        hash: hash.to_owned(),
        made: Mutex::new(HashMap::new()),
    };
    // The state's own formats, made now.
    let colors: Vec<ash::vk::Format> = graphics
        .state
        .targets
        .iter()
        .map(|&f| crate::vk_resource::format(f).unwrap_or(ash::vk::Format::UNDEFINED))
        .collect();
    let depth = crate::vk_resource::format(graphics.state.depth_format)
        .map_or(ash::vk::Format::UNDEFINED, crate::vk_resource::depth_format);
    if graphics.pipeline(gpu, &colors, depth).is_none() {
        return Err("Vulkan refused the pipeline".into());
    }
    Ok(graphics)
}

/// The pipeline topology type of the console's rectangle lists (draw
/// topology 17): three corners a rectangle.
const RECTANGLES: u32 = 19;

/// The binding the vertex inputs the input layout does not feed read from:
/// a buffer of zeros (stride 0), bound by the executor.
pub(crate) const ZERO_BINDING: u32 = 31;

/// The vertex input of a vertex stage whose `inputs` (semantic, index,
/// location) the input `layout` feeds: an attribute per input at its
/// element's slot (a binding) and offset (elements after the previous one
/// where the layout says so); an input no element feeds reads zeros at
/// [`ZERO_BINDING`].
fn vertex_input(
    inputs: &[spirv::IoLink],
    layout: &[crate::pipeline::InputElement],
) -> (
    Vec<ash::vk::VertexInputBindingDescription>,
    Vec<ash::vk::VertexInputAttributeDescription>,
) {
    use ash::vk;
    // Each element's offset in its slot.
    let mut next: HashMap<u32, u32> = HashMap::new();
    let offsets: Vec<u32> = layout
        .iter()
        .map(|e| {
            let at = next.entry(e.slot).or_insert(0);
            let offset = if e.offset == u32::MAX { *at } else { e.offset };
            let bytes = crate::resource::element(e.format).map_or(4, |(b, _)| b as u32);
            *at = offset + bytes;
            offset
        })
        .collect();
    let mut bindings: Vec<vk::VertexInputBindingDescription> = Vec::new();
    let mut attributes = Vec::new();
    for input in inputs {
        let found = layout.iter().zip(&offsets).find(|(e, _)| {
            e.index == input.index && e.semantic.eq_ignore_ascii_case(&input.semantic)
        });
        let (binding, format, offset, rate) = match found
            .and_then(|(e, &o)| crate::vk_resource::format(e.format).map(|f| (e, f, o)))
        {
            Some((e, format, offset)) => {
                let rate = if e.per_instance {
                    vk::VertexInputRate::INSTANCE
                } else {
                    vk::VertexInputRate::VERTEX
                };
                (e.slot, format, offset, rate)
            }
            None => (
                ZERO_BINDING,
                vk::Format::R32G32B32A32_SFLOAT,
                0,
                vk::VertexInputRate::VERTEX,
            ),
        };
        if !bindings.iter().any(|b| b.binding == binding) {
            bindings.push(vk::VertexInputBindingDescription {
                binding,
                stride: 0,
                input_rate: rate,
            });
        }
        attributes.push(vk::VertexInputAttributeDescription {
            location: input.location,
            binding,
            format,
            offset,
        });
    }
    (bindings, attributes)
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
    let (params, bindings) =
        vk_root::host_root(&input, USER_DATA_SPACE, ROOT_CBV_SPACE, Visibility::All);
    let plan = vk_root::plan(&params).map_err(|e| e.to_string())?;
    let mut map = binding_map(
        &plan,
        &vk_root::map_bindings(&plan, &bindings),
        heap.then_some(crate::vk_heap::HEAP),
    );
    if heap && !host.static_samplers.is_empty() {
        map.static_samplers = Some((
            crate::vk_heap::STATIC_SAMPLER_SET,
            host.static_samplers.len() as u32,
        ));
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
            let kept = ["space ", "kind ", "result ", "result -"]
                .iter()
                .any(|k| out.ends_with(k));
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
    use super::{Tally, ZERO_BINDING, short, vertex_input};
    use crate::pipeline::InputElement;
    use victory_shader::emit::spirv::IoLink;

    /// Vertex inputs take their layout element's slot, format and offset
    /// (appended elements after the previous one in the slot); an input the
    /// layout does not feed reads the zero binding.
    #[test]
    fn vertex_inputs_follow_the_input_layout() {
        let link = |semantic: &str, location| IoLink {
            semantic: semantic.into(),
            index: 0,
            location,
            component: 0,
            flags: 0,
        };
        let element = |semantic: &str, format, offset| InputElement {
            semantic: semantic.into(),
            index: 0,
            format,
            slot: 0,
            offset,
            per_instance: false,
        };
        // POSITION R32G32B32_FLOAT at 0, COLOR R8G8B8A8_UNORM appended (12).
        let layout = [element("POSITION", 6, 0), element("COLOR", 28, u32::MAX)];
        let (bindings, attributes) = vertex_input(
            &[link("position", 0), link("COLOR", 1), link("TEXCOORD", 2)],
            &layout,
        );
        assert_eq!(
            bindings.iter().map(|b| b.binding).collect::<Vec<_>>(),
            [0, ZERO_BINDING]
        );
        let a: Vec<(u32, u32, u32)> = attributes
            .iter()
            .map(|a| (a.location, a.binding, a.offset))
            .collect();
        assert_eq!(a, [(0, 0, 0), (1, 0, 12), (2, ZERO_BINDING, 0)]);
        assert_eq!(attributes[1].format, ash::vk::Format::R8G8B8A8_UNORM);
    }

    #[test]
    fn reasons_are_tallied_without_their_numbers() {
        assert_eq!(short("register 12 in space 3"), "register # in space 3");
        assert_eq!(
            short("(result -3): no binding for SRV t17 space 4 (kind 2)"),
            "(result -3): no binding for SRV t# space 4 (kind 2)"
        );
        let mut t = Tally::default();
        t.note(Ok(true));
        t.note(Ok(false));
        t.note(Err(short("no binding for t7")));
        t.note(Err(short("no binding for t9")));
        assert_eq!(
            (t.pipelines, t.compute, t.graphics_converted, t.failed),
            (4, 1, 1, 2)
        );
        assert_eq!(t.reasons.get("no binding for t#"), Some(&2));
    }
}
