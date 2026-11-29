//! Root signature to Vulkan binding layout planning.
//!
//! This is the first step of translating a D3D12 root signature for the
//! native Vulkan backend: it turns a parsed root signature into a plan of
//! descriptor set layouts, one push-constant range, and the place each root
//! parameter ends up in. It is pure data. It calls neither Vulkan nor
//! Windows, so it builds and tests anywhere; the code that creates the
//! `VkDescriptorSetLayout` / `VkPipelineLayout` objects reads a [`Plan`].
//!
//! Layout decisions:
//!
//! * Set 0 always holds the root descriptors (root CBV, SRV and UAV), one
//!   binding each in parameter order. It is kept even when empty, so that
//!   the tables always start at set 1.
//! * Each descriptor table is its own set: set `1 + n` for the n-th table
//!   in parameter order, one binding per range in range order. An unbounded
//!   range (`UNBOUNDED`) must be the last range of its table and becomes a
//!   variable-count, partially bound binding, which the device features
//!   enabled in `vk_host` allow.
//! * All root constants share one push-constant range, packed in parameter
//!   order. Its stage mask is the union of their visibilities.
//!
//! shortcuts: static samplers are not planned here. The abstract
//! descriptor kinds ([`RangeKind`]) are not yet the Vulkan descriptor types:
//! an SRV or UAV may be a buffer or an image, which only the shader tells,
//! so the pipeline code settles the type per binding from the translated
//! shader. Register and space are carried through for that.

use std::fmt;

/// Vulkan `VkShaderStageFlagBits` values, so a plan converts with no table.
pub const STAGE_VERTEX: u32 = 0x01;
pub const STAGE_TESS_CONTROL: u32 = 0x02;
pub const STAGE_TESS_EVAL: u32 = 0x04;
pub const STAGE_GEOMETRY: u32 = 0x08;
pub const STAGE_FRAGMENT: u32 = 0x10;
pub const STAGE_COMPUTE: u32 = 0x20;
pub const STAGE_TASK: u32 = 0x40;
pub const STAGE_MESH: u32 = 0x80;
/// Every stage a root signature can name.
pub const STAGE_ALL: u32 = 0xff;

/// `stages` without the task and mesh bits unless the device has mesh
/// shaders (`VK_EXT_mesh_shader`): naming them in a layout otherwise is
/// invalid. A mask that ends up empty (a table only mesh stages can see)
/// becomes every stage left, so it is never an invalid empty mask.
pub fn mask_stages(stages: u32, mesh_shaders: bool) -> u32 {
    if mesh_shaders {
        return stages;
    }
    match stages & !(STAGE_TASK | STAGE_MESH) {
        0 => STAGE_VERTEX | STAGE_FRAGMENT | STAGE_COMPUTE,
        masked => masked,
    }
}

/// `D3D12_DESCRIPTOR_RANGE`'s "unbounded" descriptor count.
pub const UNBOUNDED: u32 = u32::MAX;

/// The most DWORDs a root signature may use (D3D12's limit).
pub const MAX_ROOT_DWORDS: u32 = 64;

/// `D3D12_SHADER_VISIBILITY`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Visibility {
    All,
    Vertex,
    Hull,
    Domain,
    Geometry,
    Pixel,
    Amplification,
    Mesh,
}

impl Visibility {
    /// From the raw `D3D12_SHADER_VISIBILITY` value.
    pub fn from_d3d12(value: u32) -> Option<Self> {
        Some(match value {
            0 => Self::All,
            1 => Self::Vertex,
            2 => Self::Hull,
            3 => Self::Domain,
            4 => Self::Geometry,
            5 => Self::Pixel,
            6 => Self::Amplification,
            7 => Self::Mesh,
            _ => return None,
        })
    }

    /// The Vulkan stage mask this visibility stands for.
    pub fn stages(self) -> u32 {
        match self {
            Self::All => STAGE_ALL,
            Self::Vertex => STAGE_VERTEX,
            Self::Hull => STAGE_TESS_CONTROL,
            Self::Domain => STAGE_TESS_EVAL,
            Self::Geometry => STAGE_GEOMETRY,
            Self::Pixel => STAGE_FRAGMENT,
            Self::Amplification => STAGE_TASK,
            Self::Mesh => STAGE_MESH,
        }
    }
}

/// What a descriptor is, as D3D12 names it (`D3D12_DESCRIPTOR_RANGE_TYPE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RangeKind {
    Srv,
    Uav,
    Cbv,
    Sampler,
}

impl RangeKind {
    /// From the raw `D3D12_DESCRIPTOR_RANGE_TYPE` value.
    pub fn from_d3d12(value: u32) -> Option<Self> {
        Some(match value {
            0 => Self::Srv,
            1 => Self::Uav,
            2 => Self::Cbv,
            3 => Self::Sampler,
            _ => return None,
        })
    }
}

/// One range of a descriptor table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Range {
    pub kind: RangeKind,
    /// Descriptor count, or [`UNBOUNDED`].
    pub count: u32,
    pub base_register: u32,
    pub space: u32,
}

/// A root parameter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParamKind {
    Table(Vec<Range>),
    Constants {
        register: u32,
        space: u32,
        dwords: u32,
    },
    Cbv {
        register: u32,
        space: u32,
    },
    Srv {
        register: u32,
        space: u32,
    },
    Uav {
        register: u32,
        space: u32,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Param {
    pub kind: ParamKind,
    pub visibility: Visibility,
}

/// One binding of a set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Binding {
    pub binding: u32,
    pub kind: RangeKind,
    pub count: u32,
    /// Variable-count, partially bound (an unbounded range).
    pub variable: bool,
    pub stages: u32,
    pub base_register: u32,
    pub space: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SetLayout {
    pub set: u32,
    pub bindings: Vec<Binding>,
}

/// The single push-constant range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PushRange {
    pub stages: u32,
    pub offset: u32,
    pub size: u32,
}

/// Where a root parameter lives, by parameter index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Slot {
    /// `dwords` 32-bit values at byte `offset` of the push-constant range.
    PushConstants { offset: u32, dwords: u32 },
    /// A binding of set 0.
    RootDescriptor { set: u32, binding: u32 },
    /// A whole set.
    Table { set: u32 },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    /// Set 0 is the root descriptors (possibly empty); tables follow.
    pub sets: Vec<SetLayout>,
    pub push: Option<PushRange>,
    /// One slot per root parameter, in parameter order.
    pub slots: Vec<Slot>,
}

impl Plan {
    /// Whether the push-constant range fits a device's
    /// `maxPushConstantsSize`. When it does not, the caller keeps the
    /// constants in a buffer instead.
    pub fn fits_push_limit(&self, max_push_constants_size: u32) -> bool {
        self.push
            .is_none_or(|range| range.offset + range.size <= max_push_constants_size)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlanError {
    /// More than [`MAX_ROOT_DWORDS`] DWORDs.
    TooLarge { dwords: u32 },
    /// A table with no ranges.
    EmptyTable { param: usize },
    /// A table range with a zero descriptor count.
    EmptyRange { param: usize, range: usize },
    /// Root constants of zero DWORDs.
    NoConstants { param: usize },
    /// An unbounded range that is not the last of its table.
    UnboundedNotLast { param: usize, range: usize },
    /// Sampler ranges mixed with other kinds in one table, which D3D12
    /// does not allow.
    MixedSamplers { param: usize },
}

impl fmt::Display for PlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooLarge { dwords } => {
                write!(
                    f,
                    "root signature uses {dwords} DWORDs, over {MAX_ROOT_DWORDS}"
                )
            }
            Self::EmptyTable { param } => write!(f, "root parameter {param}: empty table"),
            Self::EmptyRange { param, range } => {
                write!(
                    f,
                    "root parameter {param}: range {range} has no descriptors"
                )
            }
            Self::NoConstants { param } => {
                write!(f, "root parameter {param}: constants of zero DWORDs")
            }
            Self::UnboundedNotLast { param, range } => write!(
                f,
                "root parameter {param}: unbounded range {range} is not the last of its table"
            ),
            Self::MixedSamplers { param } => {
                write!(
                    f,
                    "root parameter {param}: sampler range mixed with other kinds"
                )
            }
        }
    }
}

impl std::error::Error for PlanError {}

/// The DWORDs a root signature costs: a table 1, constants their size, a
/// root descriptor 2.
fn dword_cost(params: &[Param]) -> u32 {
    params
        .iter()
        .map(|p| match &p.kind {
            ParamKind::Table(_) => 1,
            ParamKind::Constants { dwords, .. } => *dwords,
            ParamKind::Cbv { .. } | ParamKind::Srv { .. } | ParamKind::Uav { .. } => 2,
        })
        .fold(0u32, u32::saturating_add)
}

/// Plans the Vulkan layout for `params`.
pub fn plan(params: &[Param]) -> Result<Plan, PlanError> {
    let dwords = dword_cost(params);
    if dwords > MAX_ROOT_DWORDS {
        return Err(PlanError::TooLarge { dwords });
    }

    let mut root_set = SetLayout {
        set: 0,
        bindings: Vec::new(),
    };
    let mut table_sets: Vec<SetLayout> = Vec::new();
    let mut slots = Vec::with_capacity(params.len());
    let mut push_dwords = 0u32;
    let mut push_stages = 0u32;

    for (index, param) in params.iter().enumerate() {
        let stages = param.visibility.stages();
        match &param.kind {
            ParamKind::Constants { dwords, .. } => {
                if *dwords == 0 {
                    return Err(PlanError::NoConstants { param: index });
                }
                slots.push(Slot::PushConstants {
                    offset: push_dwords * 4,
                    dwords: *dwords,
                });
                push_dwords += dwords;
                push_stages |= stages;
            }
            ParamKind::Cbv { register, space }
            | ParamKind::Srv { register, space }
            | ParamKind::Uav { register, space } => {
                let kind = match param.kind {
                    ParamKind::Cbv { .. } => RangeKind::Cbv,
                    ParamKind::Srv { .. } => RangeKind::Srv,
                    _ => RangeKind::Uav,
                };
                let binding = root_set.bindings.len() as u32;
                root_set.bindings.push(Binding {
                    binding,
                    kind,
                    count: 1,
                    variable: false,
                    stages,
                    base_register: *register,
                    space: *space,
                });
                slots.push(Slot::RootDescriptor { set: 0, binding });
            }
            ParamKind::Table(ranges) => {
                if ranges.is_empty() {
                    return Err(PlanError::EmptyTable { param: index });
                }
                let has_sampler = ranges.iter().any(|r| r.kind == RangeKind::Sampler);
                let has_other = ranges.iter().any(|r| r.kind != RangeKind::Sampler);
                if has_sampler && has_other {
                    return Err(PlanError::MixedSamplers { param: index });
                }
                let set = 1 + table_sets.len() as u32;
                let mut bindings = Vec::with_capacity(ranges.len());
                for (n, range) in ranges.iter().enumerate() {
                    if range.count == 0 {
                        return Err(PlanError::EmptyRange {
                            param: index,
                            range: n,
                        });
                    }
                    let unbounded = range.count == UNBOUNDED;
                    if unbounded && n + 1 != ranges.len() {
                        return Err(PlanError::UnboundedNotLast {
                            param: index,
                            range: n,
                        });
                    }
                    bindings.push(Binding {
                        binding: n as u32,
                        kind: range.kind,
                        count: range.count,
                        variable: unbounded,
                        stages,
                        base_register: range.base_register,
                        space: range.space,
                    });
                }
                table_sets.push(SetLayout { set, bindings });
                slots.push(Slot::Table { set });
            }
        }
    }

    let push = (push_dwords > 0).then_some(PushRange {
        stages: push_stages,
        offset: 0,
        size: push_dwords * 4,
    });
    let mut sets = Vec::with_capacity(1 + table_sets.len());
    sets.push(root_set);
    sets.extend(table_sets);
    Ok(Plan { sets, push, slots })
}

/// What a translated shader asks of the host root signature
/// (`victory_shader::emit::HostShader`'s fields of the same names).
#[derive(Clone, Copy, Debug, Default)]
pub struct HostRootInput<'a> {
    /// `user_data_dwords()`: root constants at `b0` in the user-data space.
    pub user_data_dwords: u32,
    pub root_cbvs: &'a [u8],
    pub root_srvs: &'a [u8],
    pub root_uavs: &'a [u8],
}

/// A shader binding and the root parameter that carries it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RootBinding {
    pub class: RangeKind,
    pub space: u32,
    pub register: u32,
    /// Index into the parameters [`host_root`] returned.
    pub param: usize,
}

/// The root parameters of the host root signature a translated shader
/// defines, in the order `pipeline/host.rs` declares them for D3D12: the
/// user data (root constants), then the root CBVs, root SRVs and root UAVs,
/// each at its slot's register in `root_space`.
///
/// shortcut: a root SRV or UAV is always a root descriptor here. D3D12 may
/// make it a one-view table instead (`bounded_root_srvs`) so the view's size
/// bounds the access; Vulkan bounds a buffer binding by its range anyway.
pub fn host_root(
    input: &HostRootInput<'_>,
    user_data_space: u32,
    root_space: u32,
    visibility: Visibility,
) -> (Vec<Param>, Vec<RootBinding>) {
    let mut params = Vec::new();
    let mut bindings = Vec::new();
    if input.user_data_dwords > 0 {
        bindings.push(RootBinding {
            class: RangeKind::Cbv,
            space: user_data_space,
            register: 0,
            param: params.len(),
        });
        params.push(Param {
            kind: ParamKind::Constants {
                register: 0,
                space: user_data_space,
                dwords: input.user_data_dwords,
            },
            visibility,
        });
    }
    let groups: [(RangeKind, &[u8]); 3] = [
        (RangeKind::Cbv, input.root_cbvs),
        (RangeKind::Srv, input.root_srvs),
        (RangeKind::Uav, input.root_uavs),
    ];
    for (class, slots) in groups {
        for &slot in slots {
            let register = u32::from(slot);
            bindings.push(RootBinding {
                class,
                space: root_space,
                register,
                param: params.len(),
            });
            let kind = match class {
                RangeKind::Cbv => ParamKind::Cbv {
                    register,
                    space: root_space,
                },
                RangeKind::Srv => ParamKind::Srv {
                    register,
                    space: root_space,
                },
                _ => ParamKind::Uav {
                    register,
                    space: root_space,
                },
            };
            params.push(Param { kind, visibility });
        }
    }
    (params, bindings)
}

/// Where a binding ends up in Vulkan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    Descriptor { set: u32, binding: u32 },
    Push { offset_in_words: u32 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mapped {
    pub class: RangeKind,
    pub space: u32,
    pub register: u32,
    pub place: Place,
}

/// Places each of `bindings` using the [`Plan`] made from the same
/// parameters. A binding whose parameter is a whole table has no single
/// place and is left out.
pub fn map_bindings(plan: &Plan, bindings: &[RootBinding]) -> Vec<Mapped> {
    bindings
        .iter()
        .filter_map(|b| {
            let place = match *plan.slots.get(b.param)? {
                Slot::PushConstants { offset, .. } => Place::Push {
                    offset_in_words: offset / 4,
                },
                Slot::RootDescriptor { set, binding } => Place::Descriptor { set, binding },
                Slot::Table { .. } => return None,
            };
            Some(Mapped {
                class: b.class,
                space: b.space,
                register: b.register,
                place,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn range(kind: RangeKind, count: u32, base: u32) -> Range {
        Range {
            kind,
            count,
            base_register: base,
            space: 0,
        }
    }

    fn param(kind: ParamKind, visibility: Visibility) -> Param {
        Param { kind, visibility }
    }

    #[test]
    fn empty_signature_keeps_an_empty_root_set() {
        let p = plan(&[]).unwrap();
        assert_eq!(p.sets.len(), 1);
        assert_eq!(p.sets[0].set, 0);
        assert!(p.sets[0].bindings.is_empty());
        assert_eq!(p.push, None);
        assert!(p.slots.is_empty());
    }

    #[test]
    fn constants_pack_into_one_push_range() {
        let p = plan(&[
            param(
                ParamKind::Constants {
                    register: 0,
                    space: 0,
                    dwords: 4,
                },
                Visibility::Vertex,
            ),
            param(
                ParamKind::Constants {
                    register: 1,
                    space: 0,
                    dwords: 2,
                },
                Visibility::Pixel,
            ),
        ])
        .unwrap();
        assert_eq!(
            p.push,
            Some(PushRange {
                stages: STAGE_VERTEX | STAGE_FRAGMENT,
                offset: 0,
                size: 24,
            })
        );
        assert_eq!(
            p.slots,
            vec![
                Slot::PushConstants {
                    offset: 0,
                    dwords: 4
                },
                Slot::PushConstants {
                    offset: 16,
                    dwords: 2
                },
            ]
        );
        assert!(p.fits_push_limit(128));
        assert!(!p.fits_push_limit(16));
    }

    #[test]
    fn root_descriptors_fill_set_zero_in_order() {
        let p = plan(&[
            param(
                ParamKind::Cbv {
                    register: 3,
                    space: 1,
                },
                Visibility::All,
            ),
            param(
                ParamKind::Srv {
                    register: 0,
                    space: 0,
                },
                Visibility::Pixel,
            ),
            param(
                ParamKind::Uav {
                    register: 2,
                    space: 0,
                },
                Visibility::All,
            ),
        ])
        .unwrap();
        let kinds: Vec<_> = p.sets[0].bindings.iter().map(|b| b.kind).collect();
        assert_eq!(kinds, [RangeKind::Cbv, RangeKind::Srv, RangeKind::Uav]);
        assert_eq!(p.sets[0].bindings[0].base_register, 3);
        assert_eq!(p.sets[0].bindings[0].space, 1);
        assert_eq!(p.sets[0].bindings[1].stages, STAGE_FRAGMENT);
        assert_eq!(p.slots[2], Slot::RootDescriptor { set: 0, binding: 2 });
    }

    #[test]
    fn each_table_is_its_own_set_after_set_zero() {
        let p = plan(&[
            param(
                ParamKind::Table(vec![
                    range(RangeKind::Cbv, 2, 0),
                    range(RangeKind::Srv, 8, 0),
                ]),
                Visibility::All,
            ),
            param(
                ParamKind::Table(vec![range(RangeKind::Sampler, 4, 0)]),
                Visibility::Pixel,
            ),
        ])
        .unwrap();
        assert_eq!(p.sets.len(), 3);
        assert_eq!(
            p.slots,
            vec![Slot::Table { set: 1 }, Slot::Table { set: 2 }]
        );
        assert_eq!(p.sets[1].bindings.len(), 2);
        assert_eq!(p.sets[1].bindings[1].binding, 1);
        assert_eq!(p.sets[1].bindings[1].count, 8);
        assert_eq!(p.sets[2].bindings[0].kind, RangeKind::Sampler);
        assert_eq!(p.sets[2].bindings[0].stages, STAGE_FRAGMENT);
    }

    #[test]
    fn unbounded_last_range_is_variable() {
        let p = plan(&[param(
            ParamKind::Table(vec![
                range(RangeKind::Cbv, 1, 0),
                range(RangeKind::Srv, UNBOUNDED, 0),
            ]),
            Visibility::All,
        )])
        .unwrap();
        assert!(!p.sets[1].bindings[0].variable);
        assert!(p.sets[1].bindings[1].variable);
        assert_eq!(p.sets[1].bindings[1].count, UNBOUNDED);
    }

    #[test]
    fn unbounded_range_must_be_last() {
        let e = plan(&[param(
            ParamKind::Table(vec![
                range(RangeKind::Srv, UNBOUNDED, 0),
                range(RangeKind::Cbv, 1, 0),
            ]),
            Visibility::All,
        )])
        .unwrap_err();
        assert_eq!(e, PlanError::UnboundedNotLast { param: 0, range: 0 });
    }

    #[test]
    fn samplers_do_not_mix_with_other_kinds() {
        let e = plan(&[param(
            ParamKind::Table(vec![
                range(RangeKind::Sampler, 1, 0),
                range(RangeKind::Srv, 1, 0),
            ]),
            Visibility::All,
        )])
        .unwrap_err();
        assert_eq!(e, PlanError::MixedSamplers { param: 0 });
    }

    #[test]
    fn degenerate_parameters_are_refused() {
        assert_eq!(
            plan(&[param(ParamKind::Table(vec![]), Visibility::All)]).unwrap_err(),
            PlanError::EmptyTable { param: 0 }
        );
        assert_eq!(
            plan(&[param(
                ParamKind::Table(vec![range(RangeKind::Srv, 0, 0)]),
                Visibility::All
            )])
            .unwrap_err(),
            PlanError::EmptyRange { param: 0, range: 0 }
        );
        assert_eq!(
            plan(&[param(
                ParamKind::Constants {
                    register: 0,
                    space: 0,
                    dwords: 0
                },
                Visibility::All
            )])
            .unwrap_err(),
            PlanError::NoConstants { param: 0 }
        );
    }

    #[test]
    fn root_signature_over_64_dwords_is_refused() {
        let e = plan(&[
            param(
                ParamKind::Constants {
                    register: 0,
                    space: 0,
                    dwords: 63,
                },
                Visibility::All,
            ),
            param(
                ParamKind::Cbv {
                    register: 0,
                    space: 0,
                },
                Visibility::All,
            ),
        ])
        .unwrap_err();
        assert_eq!(e, PlanError::TooLarge { dwords: 65 });
    }

    #[test]
    fn exactly_64_dwords_is_allowed() {
        let p = plan(&[param(
            ParamKind::Constants {
                register: 0,
                space: 0,
                dwords: 64,
            },
            Visibility::All,
        )])
        .unwrap();
        assert_eq!(p.push.unwrap().size, 256);
        assert!(!p.fits_push_limit(128));
    }

    #[test]
    fn host_root_follows_the_d3d12_declaration_order() {
        let input = HostRootInput {
            user_data_dwords: 8,
            root_cbvs: &[2, 4],
            root_srvs: &[255],
            root_uavs: &[1],
        };
        let (params, bindings) = host_root(&input, 0, 1, Visibility::All);
        assert_eq!(params.len(), 5);
        assert_eq!(
            params[0].kind,
            ParamKind::Constants {
                register: 0,
                space: 0,
                dwords: 8
            }
        );
        assert_eq!(
            params[1].kind,
            ParamKind::Cbv {
                register: 2,
                space: 1
            }
        );
        assert_eq!(
            params[2].kind,
            ParamKind::Cbv {
                register: 4,
                space: 1
            }
        );
        assert_eq!(
            params[3].kind,
            ParamKind::Srv {
                register: 255,
                space: 1
            }
        );
        assert_eq!(
            params[4].kind,
            ParamKind::Uav {
                register: 1,
                space: 1
            }
        );
        assert_eq!(bindings.len(), 5);
        assert_eq!(bindings[0].space, 0);
        assert_eq!(bindings[3].class, RangeKind::Srv);
        assert_eq!(bindings[4].param, 4);
    }

    #[test]
    fn host_root_without_user_data_starts_at_the_descriptors() {
        let input = HostRootInput {
            root_cbvs: &[0],
            ..Default::default()
        };
        let (params, bindings) = host_root(&input, 0, 1, Visibility::All);
        assert_eq!(params.len(), 1);
        assert_eq!(bindings[0].param, 0);
        assert_eq!(bindings[0].class, RangeKind::Cbv);
    }

    #[test]
    fn bindings_map_to_push_offsets_and_set_zero_descriptors() {
        let input = HostRootInput {
            user_data_dwords: 4,
            root_cbvs: &[3],
            root_srvs: &[5],
            root_uavs: &[6],
        };
        let (params, bindings) = host_root(&input, 0, 1, Visibility::All);
        let plan = plan(&params).unwrap();
        let mapped = map_bindings(&plan, &bindings);
        assert_eq!(mapped.len(), 4);
        assert_eq!(
            mapped[0],
            Mapped {
                class: RangeKind::Cbv,
                space: 0,
                register: 0,
                place: Place::Push { offset_in_words: 0 }
            }
        );
        assert_eq!(mapped[1].place, Place::Descriptor { set: 0, binding: 0 });
        assert_eq!(mapped[2].place, Place::Descriptor { set: 0, binding: 1 });
        assert_eq!(mapped[3].place, Place::Descriptor { set: 0, binding: 2 });
        assert_eq!(plan.push.unwrap().size, 16);
    }

    #[test]
    fn a_table_binding_has_no_single_place() {
        let plan = plan(&[param(
            ParamKind::Table(vec![range(RangeKind::Srv, 1, 0)]),
            Visibility::All,
        )])
        .unwrap();
        let binding = RootBinding {
            class: RangeKind::Srv,
            space: 1,
            register: 0,
            param: 0,
        };
        assert!(map_bindings(&plan, &[binding]).is_empty());
    }

    #[test]
    fn mask_stages_drops_mesh_bits_without_the_extension() {
        assert_eq!(mask_stages(STAGE_ALL, true), STAGE_ALL);
        assert_eq!(mask_stages(STAGE_ALL, false), 0x3f);
        assert_eq!(mask_stages(STAGE_FRAGMENT, false), STAGE_FRAGMENT);
        assert_eq!(
            mask_stages(STAGE_MESH, false),
            STAGE_VERTEX | STAGE_FRAGMENT | STAGE_COMPUTE
        );
    }

    #[test]
    fn visibility_maps_from_the_raw_values() {
        assert_eq!(Visibility::from_d3d12(0), Some(Visibility::All));
        assert_eq!(Visibility::from_d3d12(5), Some(Visibility::Pixel));
        assert_eq!(Visibility::from_d3d12(7), Some(Visibility::Mesh));
        assert_eq!(Visibility::from_d3d12(8), None);
        assert_eq!(Visibility::Pixel.stages(), STAGE_FRAGMENT);
        assert_eq!(RangeKind::from_d3d12(3), Some(RangeKind::Sampler));
        assert_eq!(RangeKind::from_d3d12(4), None);
    }
}
