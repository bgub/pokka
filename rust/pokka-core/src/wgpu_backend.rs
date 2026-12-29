//! Shared native and browser WebGPU inference. Prefix attention is batched
//! across tokens. Autoregressive frames share a command encoder until a
//! streaming boundary, where EOS is checked before committing vocoder state.

use crate::model::{GenParams, GenStats, PokkaModel, SimpleRng, Timer};
use crate::ops::{LinearWeights, QLinear};
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

mod vocos;
const BATCH: usize = 8;

const WGSL_SHADERS: &str = include_str!("wgpu_backend/shaders/gemv.wgsl");
const WGSL_ELEM_SHADERS: &str = include_str!("wgpu_backend/shaders/elem.wgsl");
const WGSL_RMS_FUSED_SHADER: &str = include_str!("wgpu_backend/shaders/rms_fused.wgsl");
const WGSL_ATTN_SHADERS: &str = include_str!("wgpu_backend/shaders/attn.wgsl");
const WGSL_ALIGN_SHADER: &str = include_str!("wgpu_backend/shaders/align.wgsl");
const WGSL_FLOW_SHADERS: &str = include_str!("wgpu_backend/shaders/flow.wgsl");

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct GemvParams {
    in_dim: u32,
    out_dim: u32,
    n_groups: u32,
    has_bias: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct NormParams {
    dim: u32,
    eps: f32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct AttnParams {
    d_model: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    rope_dims: u32,
    capacity: u32,
    flags: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct FlowOpParams {
    dim: u32,
    mod_offset: u32,
    has_affine: u32,
    eps: f32,
}

#[derive(Clone, Copy)]
enum GpuLinearKind {
    Q4,
    Q8,
    F32,
}

struct GpuLinear {
    kind: GpuLinearKind,
    out_dim: u32,
    params_buf: wgpu::Buffer,
    packed_buf: wgpu::Buffer,
    scales_buf: wgpu::Buffer,
    qbiases_buf: wgpu::Buffer,
    bias_buf: wgpu::Buffer,
}

fn group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buffers: &[&wgpu::Buffer],
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout,
        entries: &buffers
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect::<Vec<_>>(),
    })
}

impl GpuLinear {
    fn bind(
        &self,
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        x: &wgpu::Buffer,
        y: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        group(
            device,
            layout,
            &[
                &self.params_buf,
                x,
                &self.packed_buf,
                &self.scales_buf,
                &self.qbiases_buf,
                &self.bias_buf,
                y,
            ],
        )
    }

    fn upload(device: &wgpu::Device, lin: &QLinear) -> Self {
        let dummy_u32 = [0u32; 1];
        let dummy_f32 = [0.0f32; 1];
        let (kind, n_groups, packed_bytes, scales_slice, qbiases_slice): (
            GpuLinearKind,
            u32,
            &[u8],
            &[f32],
            &[f32],
        ) = match &lin.weights {
            LinearWeights::Q4 {
                packed,
                scales,
                qbiases,
                group_size,
            } => (
                GpuLinearKind::Q4,
                (lin.in_dim / *group_size) as u32,
                packed.as_slice(),
                scales.as_slice(),
                qbiases.as_slice(),
            ),
            LinearWeights::Q8 {
                packed,
                scales,
                qbiases,
                group_size,
            } => (
                GpuLinearKind::Q8,
                (lin.in_dim / *group_size) as u32,
                packed.as_slice(),
                scales.as_slice(),
                qbiases.as_slice(),
            ),
            LinearWeights::F32 { weight } => (
                GpuLinearKind::F32,
                0,
                bytemuck::cast_slice(&dummy_u32),
                weight.as_slice(),
                &dummy_f32,
            ),
        };

        let has_bias = lin.bias.is_some();
        let params = GemvParams {
            in_dim: lin.in_dim as u32,
            out_dim: lin.out_dim as u32,
            n_groups,
            has_bias: u32::from(has_bias),
        };
        let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("gemv_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let packed_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("w_packed"),
            contents: packed_bytes,
            usage: wgpu::BufferUsages::STORAGE,
        });
        let scales_padded: Vec<f32>;
        let scales_bytes = if scales_slice.len() % 4 != 0 {
            scales_padded = scales_slice
                .iter()
                .copied()
                .chain(std::iter::repeat_n(0.0, 4 - scales_slice.len() % 4))
                .collect();
            bytemuck::cast_slice(&scales_padded)
        } else {
            bytemuck::cast_slice(scales_slice)
        };
        let scales_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("w_scales"),
            contents: scales_bytes,
            usage: wgpu::BufferUsages::STORAGE,
        });
        let qbiases_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("w_qbiases"),
            contents: bytemuck::cast_slice(qbiases_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let bias_slice = lin.bias.as_deref().unwrap_or(&dummy_f32);
        let bias_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("w_bias"),
            contents: bytemuck::cast_slice(bias_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });

        Self {
            kind,
            out_dim: lin.out_dim as u32,
            params_buf,
            packed_buf,
            scales_buf,
            qbiases_buf,
            bias_buf,
        }
    }
}

struct GpuLayer {
    norm1_w: wgpu::Buffer,
    norm1_post_w: Option<wgpu::Buffer>,
    in_proj: GpuLinear,
    q_norm_w: wgpu::Buffer,
    k_norm_w: wgpu::Buffer,
    v_res_lam: wgpu::Buffer,
    out_proj: GpuLinear,
    norm2_w: wgpu::Buffer,
    norm2_post_w: Option<wgpu::Buffer>,
    linear1: GpuLinear,
    linear2: GpuLinear,
}

struct GpuFlowBlock {
    in_ln_w: wgpu::Buffer,
    in_ln_b: wgpu::Buffer,
    mlp0: GpuLinear,
    mlp2: GpuLinear,
}

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct AlignHeadParams {
    head: u32,
    accum: u32,
    inv_heads: f32,
    pad0: u32,
}

struct PrebuiltDispatch {
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    wg_x: u32,
    batched: Option<(wgpu::ComputePipeline, u32)>,
}

struct AlignDispatch {
    after_op_idx: usize,
    bind_group: wgpu::BindGroup,
}

pub struct WgpuEngine {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter_name: String,

    step_ops: Vec<PrebuiltDispatch>,
    align_pipeline: wgpu::ComputePipeline,
    align_ops: Vec<AlignDispatch>,
    align_ranges_staging: wgpu::Buffer,
    align_range_buf: wgpu::Buffer,
    align_out: wgpu::Buffer,
    align_readback: wgpu::Buffer,

    // Autoregressive state and batch staging buffers
    prev_buf: wgpu::Buffer,
    noise_buf: wgpu::Buffer,
    next_lat_buf: wgpu::Buffer,
    eos_buf: wgpu::Buffer,
    readback_buf: wgpu::Buffer,
    frames: wgpu::Buffer,
    position: wgpu::Buffer,
    prefix: wgpu::Buffer,
    speaker: PrebuiltDispatch,
    speaker_input: wgpu::Buffer,
    speaker_output: wgpu::Buffer,
    vocoder: Option<vocos::GpuVocos>,
    transformer_end: usize,
    kv_capacity: usize,
}

fn upload_f32(device: &wgpu::Device, data: &[f32]) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("f32_storage"),
        contents: bytemuck::cast_slice(data),
        usage: wgpu::BufferUsages::STORAGE,
    })
}

fn alloc_rw(device: &wgpu::Device, len_f32: usize, extra: wgpu::BufferUsages) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("rw_f32"),
        size: (len_f32.max(1) * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE | extra,
        mapped_at_creation: false,
    })
}

impl WgpuEngine {
    /// Async constructor (works on both native and browser WebGPU!).
    pub async fn new_async(model: &PokkaModel, kv_capacity: usize) -> Result<Self, String> {
        Self::open(model, kv_capacity, false).await
    }

    async fn open(
        model: &PokkaModel,
        kv_capacity: usize,
        hardware_only: bool,
    ) -> Result<Self, String> {
        let instance = wgpu::Instance::default();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .ok_or_else(|| "No WebGPU/GPU adapter found".to_string())?;
        let info = adapter.get_info();
        if hardware_only && info.device_type == wgpu::DeviceType::Cpu {
            return Err("WebGPU adapter is software-only".into());
        }
        let adapter_name = format!("{} ({:?})", info.name, info.backend);
        // Metal reports a conservative family-wide minimum of four lanes.
        // Apple M-series GPUs execute a full 32-lane SIMD group.
        let simd32 = adapter.limits().min_subgroup_size >= 32
            || (info.backend == wgpu::Backend::Metal && info.name.starts_with("Apple M"));

        #[cfg(target_arch = "wasm32")]
        let required_limits = wgpu::Limits::default();
        #[cfg(not(target_arch = "wasm32"))]
        let required_limits = adapter.limits();

        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("pokka_wgpu"),
                    required_features: if simd32 {
                        adapter.features() & wgpu::Features::SUBGROUP
                    } else {
                        wgpu::Features::empty()
                    },
                    required_limits,
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
            .map_err(|e| format!("Failed to request GPU device: {e}"))?;

        Self::from_device(device, queue, adapter_name, model, kv_capacity)
    }

    #[cfg(feature = "wgpu-gpu")]
    pub fn hardware(model: &PokkaModel, kv_capacity: usize) -> Result<Self, String> {
        pollster::block_on(Self::open(model, kv_capacity, true))
    }

    #[cfg(feature = "wgpu-gpu")]
    pub fn new_blocking(model: &PokkaModel, kv_capacity: usize) -> Result<Self, String> {
        pollster::block_on(Self::new_async(model, kv_capacity))
    }

    fn from_device(
        device: wgpu::Device,
        queue: wgpu::Queue,
        adapter_name: String,
        model: &PokkaModel,
        kv_capacity: usize,
    ) -> Result<Self, String> {
        let arch = &model.config.arch;
        if arch.head_dim() != 64 {
            return Err(format!(
                "wgpu backend currently expects head_dim=64, got {}",
                arch.head_dim()
            ));
        }

        let simd = device.features().contains(wgpu::Features::SUBGROUP);
        let reduce = simd.then(|| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("simd_reduce"),
                source: wgpu::ShaderSource::Wgsl(include_str!("wgpu_backend/reduce.wgsl").into()),
            })
        });
        let mod_gemv = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pokka_gemv"),
            source: wgpu::ShaderSource::Wgsl(
                (WGSL_SHADERS.to_owned() + include_str!("wgpu_backend/matmul.wgsl")).into(),
            ),
        });
        let mod_elem = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pokka_elem"),
            source: wgpu::ShaderSource::Wgsl(WGSL_ELEM_SHADERS.into()),
        });
        let mod_rms_fused = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pokka_rms_fused"),
            source: wgpu::ShaderSource::Wgsl(WGSL_RMS_FUSED_SHADER.into()),
        });
        let mod_attn = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pokka_attn"),
            source: wgpu::ShaderSource::Wgsl(WGSL_ATTN_SHADERS.into()),
        });
        let mod_align = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pokka_align"),
            source: wgpu::ShaderSource::Wgsl(WGSL_ALIGN_SHADER.into()),
        });
        let mod_flow = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pokka_flow"),
            source: wgpu::ShaderSource::Wgsl(WGSL_FLOW_SHADERS.into()),
        });

        let u_ty = wgpu::BufferBindingType::Uniform;
        let ro_ty = wgpu::BufferBindingType::Storage { read_only: true };
        let rw_ty = wgpu::BufferBindingType::Storage { read_only: false };
        let make_layout = |label: &str, types: &[wgpu::BufferBindingType]| {
            let entries: Vec<_> = types
                .iter()
                .enumerate()
                .map(|(i, &ty)| wgpu::BindGroupLayoutEntry {
                    binding: i as u32,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                })
                .collect();
            let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries: &entries,
            });
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[&bgl],
                push_constant_ranges: &[],
            });
            (bgl, pl)
        };

        let (bgl_gemv, pl_gemv) =
            make_layout("gemv", &[u_ty, ro_ty, ro_ty, ro_ty, ro_ty, ro_ty, rw_ty]);
        let (bgl_elem, pl_elem) = make_layout("elem", &[u_ty, ro_ty, ro_ty, rw_ty]);
        let (bgl_rms_fused, pl_rms_fused) =
            make_layout("rms_fused", &[u_ty, ro_ty, ro_ty, ro_ty, rw_ty, rw_ty]);
        let (bgl_attn, pl_attn) = make_layout(
            "attn",
            &[
                u_ty, ro_ty, ro_ty, ro_ty, ro_ty, rw_ty, rw_ty, rw_ty, rw_ty, u_ty,
            ],
        );
        let (bgl_align, pl_align) = make_layout(
            "align",
            &[u_ty, ro_ty, ro_ty, ro_ty, u_ty, u_ty, u_ty, rw_ty],
        );
        let (bgl_flow, pl_flow) = make_layout("flow", &[u_ty, ro_ty, ro_ty, ro_ty, ro_ty, rw_ty]);

        let mk_pipe = |module: &wgpu::ShaderModule, layout: &wgpu::PipelineLayout, entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(layout),
                module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions {
                    zero_initialize_workgroup_memory: false,
                    ..Default::default()
                },
                cache: None,
            })
        };

        let p_q4_gemv = mk_pipe(
            reduce.as_ref().unwrap_or(&mod_gemv),
            &pl_gemv,
            if simd { "simd_q4" } else { "q4_gemv" },
        );
        let p_q8_gemv = mk_pipe(
            reduce.as_ref().unwrap_or(&mod_gemv),
            &pl_gemv,
            if simd { "simd_q8" } else { "q8_gemv" },
        );
        let p_f32_gemv = mk_pipe(
            reduce.as_ref().unwrap_or(&mod_gemv),
            &pl_gemv,
            if simd { "simd_dense" } else { "f32_gemv" },
        );
        let p_rms_norm = mk_pipe(&mod_elem, &pl_elem, "rms_norm_op");
        let p_rms_fused = mk_pipe(&mod_rms_fused, &pl_rms_fused, "rms_post_pre");
        let p_swiglu = mk_pipe(&mod_elem, &pl_elem, "swiglu_op");
        let p_add_silu = mk_pipe(&mod_elem, &pl_elem, "add_silu_op");
        let p_residual = mk_pipe(&mod_elem, &pl_elem, "residual");
        let p_add_vec = mk_pipe(&mod_elem, &pl_elem, "add_vec_op");
        let p_kv_update = mk_pipe(&mod_attn, &pl_attn, "kv_update");
        let p_sdpa = mk_pipe(&mod_attn, &pl_attn, "sdpa_step");
        let align_pipeline = mk_pipe(&mod_align, &pl_align, "attend_align");
        let p_ln_mod = mk_pipe(&mod_flow, &pl_flow, "layernorm_mod");
        let p_silu_inplace = mk_pipe(&mod_flow, &pl_flow, "silu_inplace");
        let p_gated_res_add = mk_pipe(&mod_flow, &pl_flow, "gated_res_add");

        let dummy_f32_buf = upload_f32(&device, &[0.0f32; 64]);

        let input_linear = GpuLinear::upload(&device, &model.input_linear);
        let mut layers = Vec::with_capacity(arch.num_layers);
        let mut u_attn_params = Vec::with_capacity(arch.num_layers);
        for layer in &model.transformer.layers {
            let attn = &layer.self_attn;
            let mut flags = 0u32;
            if attn.gated_attn {
                flags |= 1;
            }
            if attn.q_norm.is_some() {
                flags |= 2;
            }
            if attn.v_res_lam.is_some() {
                flags |= 4;
            }
            if attn.return_v {
                flags |= 8;
            }

            let q_norm_w = attn
                .q_norm
                .as_deref()
                .map(|w| upload_f32(&device, w))
                .unwrap_or_else(|| upload_f32(&device, &[1.0; 64]));
            let k_norm_w = attn
                .k_norm
                .as_deref()
                .map(|w| upload_f32(&device, w))
                .unwrap_or_else(|| upload_f32(&device, &[1.0; 64]));
            let v_res_lam = attn
                .v_res_lam
                .as_deref()
                .map(|w| upload_f32(&device, w))
                .unwrap_or_else(|| upload_f32(&device, &[0.0; 16]));

            let ap = AttnParams {
                d_model: arch.d_model as u32,
                num_heads: arch.num_heads as u32,
                num_kv_heads: arch.num_kv_heads as u32,
                head_dim: arch.head_dim() as u32,
                rope_dims: arch.rope_dims() as u32,
                capacity: kv_capacity as u32,
                flags,
                scale: attn.scale,
            };
            let ap_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("attn_params"),
                contents: bytemuck::bytes_of(&ap),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
            u_attn_params.push(ap_buf);

            layers.push(GpuLayer {
                norm1_w: upload_f32(&device, &layer.norm1),
                norm1_post_w: layer.norm1_post.as_deref().map(|w| upload_f32(&device, w)),
                in_proj: GpuLinear::upload(&device, &attn.in_proj),
                q_norm_w,
                k_norm_w,
                v_res_lam,
                out_proj: GpuLinear::upload(&device, &attn.out_proj),
                norm2_w: upload_f32(&device, &layer.norm2),
                norm2_post_w: layer.norm2_post.as_deref().map(|w| upload_f32(&device, w)),
                linear1: GpuLinear::upload(&device, &layer.linear1),
                linear2: GpuLinear::upload(&device, &layer.linear2),
            });
        }

        let out_norm_w = upload_f32(&device, &model.out_norm);
        let z_proj = model.z_proj.as_ref().map(|z| GpuLinear::upload(&device, z));
        let out_eos = GpuLinear::upload(&device, &model.out_eos);

        let fn_net = &model.flow_net;
        let flow_input_proj = GpuLinear::upload(&device, &fn_net.input_proj);
        let flow_cond_embed = GpuLinear::upload(&device, &fn_net.cond_embed);
        let flow_t_const = upload_f32(&device, &fn_net.t_const);
        let flow_fused_adaln = GpuLinear::upload(&device, &fn_net.fused_adaln);
        let flow_final_linear = GpuLinear::upload(&device, &fn_net.final_linear);

        let mut flow_blocks = Vec::with_capacity(fn_net.res_blocks.len());
        let mut u_flow_blk_params = Vec::with_capacity(fn_net.res_blocks.len());
        let c = fn_net.model_channels as u32;
        for (bi, blk) in fn_net.res_blocks.iter().enumerate() {
            flow_blocks.push(GpuFlowBlock {
                in_ln_w: upload_f32(&device, &blk.in_ln_w),
                in_ln_b: upload_f32(&device, &blk.in_ln_b),
                mlp0: GpuLinear::upload(&device, &blk.mlp0),
                mlp2: GpuLinear::upload(&device, &blk.mlp2),
            });
            let fp = FlowOpParams {
                dim: c,
                mod_offset: (bi as u32) * 3 * c,
                has_affine: 1,
                eps: 1e-6,
            };
            u_flow_blk_params.push(
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("flow_blk_params"),
                    contents: bytemuck::bytes_of(&fp),
                    usage: wgpu::BufferUsages::UNIFORM,
                }),
            );
        }
        let u_flow_final_params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("flow_final_params"),
            contents: bytemuck::bytes_of(&FlowOpParams {
                dim: c,
                mod_offset: (fn_net.res_blocks.len() as u32) * 3 * c,
                has_affine: 0,
                eps: 1e-6,
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let d = arch.d_model;
        let kv_dim = arch.num_kv_heads * arch.head_dim();
        let proj_dim = 2 * d + 2 * kv_dim;
        let ff = arch.dim_feedforward;
        let cond_dim = arch.cond_dim();
        let ldim = arch.ldim();
        let fc = fn_net.model_channels;

        let prev_buf = alloc_rw(&device, ldim, wgpu::BufferUsages::COPY_DST);
        let position = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("position"),
            size: 8,
            mapped_at_creation: false,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let rows = kv_capacity.next_multiple_of(32);
        let x_buf = alloc_rw(&device, rows * d, wgpu::BufferUsages::COPY_DST);
        let norm_buf = alloc_rw(&device, rows * d, wgpu::BufferUsages::COPY_SRC);
        let proj_buf = alloc_rw(&device, rows * proj_dim, wgpu::BufferUsages::empty());
        let v0_buf = alloc_rw(&device, rows * kv_dim, wgpu::BufferUsages::empty());
        let attn_out_buf = alloc_rw(&device, rows * d, wgpu::BufferUsages::empty());
        let proj_out_buf = alloc_rw(&device, rows * d, wgpu::BufferUsages::empty());
        let ffn_buf = alloc_rw(&device, rows * 2 * ff, wgpu::BufferUsages::empty());
        let ffn_act_buf = alloc_rw(&device, rows * ff, wgpu::BufferUsages::empty());
        let z_buf = alloc_rw(&device, cond_dim, wgpu::BufferUsages::empty());
        let eos_buf = alloc_rw(&device, 1, wgpu::BufferUsages::COPY_SRC);
        let noise_buf = alloc_rw(&device, ldim, wgpu::BufferUsages::COPY_DST);
        let hf_buf = alloc_rw(&device, fc, wgpu::BufferUsages::empty());
        let yf_buf = alloc_rw(&device, fc, wgpu::BufferUsages::empty());
        let yf_act_buf = alloc_rw(&device, fc, wgpu::BufferUsages::empty());
        let mods_buf = alloc_rw(
            &device,
            fn_net.fused_adaln.out_dim,
            wgpu::BufferUsages::empty(),
        );
        let u_buf = alloc_rw(&device, fc, wgpu::BufferUsages::empty());
        let m1_buf = alloc_rw(&device, fc, wgpu::BufferUsages::empty());
        let m2_buf = alloc_rw(&device, fc, wgpu::BufferUsages::empty());
        let vel_buf = alloc_rw(&device, ldim, wgpu::BufferUsages::empty());
        let next_lat_buf = alloc_rw(&device, ldim, wgpu::BufferUsages::COPY_SRC);
        let frames = alloc_rw(
            &device,
            (ldim + 2) * BATCH,
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        );
        let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("decode_readback"),
            size: ((ldim + 1) * 4 * BATCH) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let align_ranges_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("align_ranges_staging"),
            size: (BATCH * 16) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let align_range_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("align_range_buf"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let align_out = alloc_rw(&device, BATCH * kv_capacity, wgpu::BufferUsages::COPY_SRC);
        let align_readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("align_readback"),
            size: (BATCH * kv_capacity * 4) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let default_heads = crate::align::default_alignment_heads(arch.num_layers, arch.num_heads);
        let mut align_ops: Vec<AlignDispatch> = Vec::with_capacity(default_heads.len());
        let mut align_written_first = false;

        let kv_elems = arch.num_kv_heads * kv_capacity * arch.head_dim();
        let k_caches: Vec<wgpu::Buffer> = (0..arch.num_layers)
            .map(|_| alloc_rw(&device, kv_elems, wgpu::BufferUsages::COPY_DST))
            .collect();
        let v_caches: Vec<wgpu::Buffer> = (0..arch.num_layers)
            .map(|_| alloc_rw(&device, kv_elems, wgpu::BufferUsages::COPY_DST))
            .collect();

        let mk_norm_u = |dim: usize| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("norm_u"),
                contents: bytemuck::bytes_of(&NormParams {
                    dim: dim as u32,
                    eps: 1e-6,
                    pad0: 0,
                    pad1: 0,
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            })
        };
        let u_norm_d = mk_norm_u(d);
        let u_swiglu = mk_norm_u(ff);
        let u_add_silu = mk_norm_u(fc);
        let u_add_lat = mk_norm_u(ldim);

        let matrix_pipelines = [
            mk_pipe(&mod_gemv, &pl_gemv, "q4_mm"),
            mk_pipe(&mod_gemv, &pl_gemv, "q8_mm"),
            mk_pipe(&mod_gemv, &pl_gemv, "dense_mm"),
        ];
        let vectors = [p_q4_gemv, p_q8_gemv, p_f32_gemv];
        let mut step_ops: Vec<PrebuiltDispatch> = Vec::with_capacity(256);
        let project = |lin: &GpuLinear, x: &wgpu::Buffer, y: &wgpu::Buffer| {
            let idx = lin.kind as usize;
            let width = match lin.kind {
                GpuLinearKind::Q4 | GpuLinearKind::Q8 if simd => lin.out_dim,
                GpuLinearKind::Q4 | GpuLinearKind::Q8 => lin.out_dim.div_ceil(4),
                GpuLinearKind::F32 => lin.out_dim,
            };
            PrebuiltDispatch {
                pipeline: vectors[idx].clone(),
                bind_group: lin.bind(&device, &bgl_gemv, x, y),
                wg_x: width,
                batched: Some((matrix_pipelines[idx].clone(), lin.out_dim.div_ceil(32))),
            }
        };
        let push_elem = |ops: &mut Vec<PrebuiltDispatch>,
                         pipeline: &wgpu::ComputePipeline,
                         u: &wgpu::Buffer,
                         src: &wgpu::Buffer,
                         w: &wgpu::Buffer,
                         dst: &wgpu::Buffer,
                         wg_x: u32| {
            let bg = group(&device, &bgl_elem, &[u, src, w, dst]);
            ops.push(PrebuiltDispatch {
                batched: None,
                pipeline: pipeline.clone(),
                bind_group: bg,
                wg_x,
            });
        };
        let push_flow = |ops: &mut Vec<PrebuiltDispatch>,
                         pipeline: &wgpu::ComputePipeline,
                         u: &wgpu::Buffer,
                         x: &wgpu::Buffer,
                         ln_w: &wgpu::Buffer,
                         ln_b: &wgpu::Buffer,
                         mods: &wgpu::Buffer,
                         out: &wgpu::Buffer,
                         wg_x: u32| {
            let bg = group(&device, &bgl_flow, &[u, x, ln_w, ln_b, mods, out]);
            ops.push(PrebuiltDispatch {
                batched: None,
                pipeline: pipeline.clone(),
                bind_group: bg,
                wg_x,
            });
        };

        let push_rms_fused =
            |ops: &mut Vec<PrebuiltDispatch>, post_w: &wgpu::Buffer, next_w: &wgpu::Buffer| {
                let bg = group(
                    &device,
                    &bgl_rms_fused,
                    &[&u_norm_d, &proj_out_buf, post_w, next_w, &x_buf, &norm_buf],
                );
                ops.push(PrebuiltDispatch {
                    batched: None,
                    pipeline: p_rms_fused.clone(),
                    bind_group: bg,
                    wg_x: 1,
                });
            };

        let d_u = d as u32;
        let ff_u = ff as u32;
        let fc_u = fc as u32;
        let ldim_u = ldim as u32;

        // 1. x = input_linear(prev)
        step_ops.push(project(&input_linear, &prev_buf, &x_buf));

        // 2. Transformer layers
        let mut prefill_end = step_ops.len();
        let mut norm_ready = false;
        for (l_idx, layer) in layers.iter().enumerate() {
            if !norm_ready {
                push_elem(
                    &mut step_ops,
                    &p_rms_norm,
                    &u_norm_d,
                    &x_buf,
                    &layer.norm1_w,
                    &norm_buf,
                    1,
                );
            }
            step_ops.push(project(&layer.in_proj, &norm_buf, &proj_buf));

            let attention = group(
                &device,
                &bgl_attn,
                &[
                    &u_attn_params[l_idx],
                    &proj_buf,
                    &layer.q_norm_w,
                    &layer.k_norm_w,
                    &layer.v_res_lam,
                    &v0_buf,
                    &k_caches[l_idx],
                    &v_caches[l_idx],
                    &attn_out_buf,
                    &position,
                ],
            );
            step_ops.push(PrebuiltDispatch {
                batched: None,
                pipeline: p_kv_update.clone(),
                bind_group: attention.clone(),
                wg_x: arch.num_kv_heads as u32,
            });
            // Prefix outputs are discarded; only the final layer's K/V cache is needed.
            if l_idx + 1 == layers.len() {
                prefill_end = step_ops.len();
            }
            step_ops.push(PrebuiltDispatch {
                batched: None,
                pipeline: p_sdpa.clone(),
                bind_group: attention,
                wg_x: arch.num_heads as u32,
            });
            let sdpa_op_idx = step_ops.len() - 1;
            let inv_heads = if default_heads.is_empty() {
                1.0
            } else {
                1.0 / default_heads.len() as f32
            };
            for &(hl, hh) in &default_heads {
                if hl != l_idx {
                    continue;
                }
                let hp = AlignHeadParams {
                    head: hh as u32,
                    accum: u32::from(align_written_first),
                    inv_heads,
                    pad0: 0,
                };
                let hp_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("align_head_params"),
                    contents: bytemuck::bytes_of(&hp),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
                let bg = group(
                    &device,
                    &bgl_align,
                    &[
                        &u_attn_params[l_idx],
                        &proj_buf,
                        &layer.q_norm_w,
                        &k_caches[l_idx],
                        &position,
                        &hp_buf,
                        &align_range_buf,
                        &align_out,
                    ],
                );
                align_ops.push(AlignDispatch {
                    after_op_idx: sdpa_op_idx,
                    bind_group: bg,
                });
                align_written_first = true;
            }

            step_ops.push(project(&layer.out_proj, &attn_out_buf, &proj_out_buf));
            if let Some(np) = &layer.norm1_post_w {
                push_rms_fused(&mut step_ops, np, &layer.norm2_w);
            } else {
                push_elem(
                    &mut step_ops,
                    &p_residual,
                    &u_norm_d,
                    &proj_out_buf,
                    &dummy_f32_buf,
                    &x_buf,
                    d_u.div_ceil(64),
                );
                push_elem(
                    &mut step_ops,
                    &p_rms_norm,
                    &u_norm_d,
                    &x_buf,
                    &layer.norm2_w,
                    &norm_buf,
                    1,
                );
            }

            step_ops.push(project(&layer.linear1, &norm_buf, &ffn_buf));
            push_elem(
                &mut step_ops,
                &p_swiglu,
                &u_swiglu,
                &ffn_buf,
                &dummy_f32_buf,
                &ffn_act_buf,
                ff_u.div_ceil(64),
            );
            step_ops.push(project(&layer.linear2, &ffn_act_buf, &proj_out_buf));
            if let Some(np) = &layer.norm2_post_w {
                let next_w = layers.get(l_idx + 1).map_or(&out_norm_w, |nl| &nl.norm1_w);
                push_rms_fused(&mut step_ops, np, next_w);
                norm_ready = true;
            } else {
                push_elem(
                    &mut step_ops,
                    &p_residual,
                    &u_norm_d,
                    &proj_out_buf,
                    &dummy_f32_buf,
                    &x_buf,
                    d_u.div_ceil(64),
                );
                norm_ready = false;
            }
        }

        let transformer_end = prefill_end;
        // 3. out_norm -> optional z_proj -> out_eos
        if !norm_ready {
            push_elem(
                &mut step_ops,
                &p_rms_norm,
                &u_norm_d,
                &x_buf,
                &out_norm_w,
                &norm_buf,
                1,
            );
        }
        let z_src = if let Some(zp) = &z_proj {
            step_ops.push(project(zp, &norm_buf, &z_buf));
            &z_buf
        } else {
            &norm_buf
        };
        step_ops.push(project(&out_eos, z_src, &eos_buf));

        // 4. Fused 1-step FlowNet
        step_ops.push(project(&flow_input_proj, &noise_buf, &hf_buf));
        step_ops.push(project(&flow_cond_embed, z_src, &yf_buf));
        push_elem(
            &mut step_ops,
            &p_add_silu,
            &u_add_silu,
            &yf_buf,
            &flow_t_const,
            &yf_act_buf,
            fc_u.div_ceil(64),
        );
        step_ops.push(project(&flow_fused_adaln, &yf_act_buf, &mods_buf));

        for (bi, blk) in flow_blocks.iter().enumerate() {
            let u_p = &u_flow_blk_params[bi];
            push_flow(
                &mut step_ops,
                &p_ln_mod,
                u_p,
                &hf_buf,
                &blk.in_ln_w,
                &blk.in_ln_b,
                &mods_buf,
                &u_buf,
                1,
            );
            step_ops.push(project(&blk.mlp0, &u_buf, &m1_buf));
            push_flow(
                &mut step_ops,
                &p_silu_inplace,
                u_p,
                &hf_buf,
                &blk.in_ln_w,
                &blk.in_ln_b,
                &mods_buf,
                &m1_buf,
                fc_u.div_ceil(64),
            );
            step_ops.push(project(&blk.mlp2, &m1_buf, &m2_buf));
            push_flow(
                &mut step_ops,
                &p_gated_res_add,
                u_p,
                &m2_buf,
                &blk.in_ln_w,
                &blk.in_ln_b,
                &mods_buf,
                &hf_buf,
                fc_u.div_ceil(64),
            );
        }
        push_flow(
            &mut step_ops,
            &p_ln_mod,
            &u_flow_final_params,
            &hf_buf,
            &dummy_f32_buf,
            &dummy_f32_buf,
            &mods_buf,
            &u_buf,
            1,
        );
        step_ops.push(project(&flow_final_linear, &u_buf, &vel_buf));
        push_elem(
            &mut step_ops,
            &p_add_vec,
            &u_add_lat,
            &noise_buf,
            &vel_buf,
            &next_lat_buf,
            ldim_u.div_ceil(64),
        );

        // Bind groups retain their buffers. Reuse the normalization scratch
        // for speaker projection before the transformer starts.
        let speaker_input = alloc_rw(&device, rows * ldim, wgpu::BufferUsages::COPY_DST);
        let speaker = project(
            &GpuLinear::upload(&device, &model.speaker_proj),
            &speaker_input,
            &norm_buf,
        );
        let vocoder = vocos::GpuVocos::new(&device, model, &bgl_gemv, &matrix_pipelines);
        Ok(Self {
            vocoder,
            device,
            queue,
            adapter_name,

            step_ops,
            align_pipeline,
            align_ops,
            align_ranges_staging,
            align_range_buf,
            align_out,
            align_readback,
            prev_buf,
            noise_buf,
            next_lat_buf,
            eos_buf,
            readback_buf,
            frames,
            position,
            prefix: x_buf,
            transformer_end,
            kv_capacity,
            speaker,
            speaker_input,
            speaker_output: norm_buf,
        })
    }

    /// Process the bidirectional prefix directly into the resident KV cache.
    /// The first audio BOS is decoded separately at slot "rows".
    fn prefill(
        &self,
        model: &PokkaModel,
        tokens: &[u32],
        voice: &[f32],
        voice_frames: usize,
    ) -> Result<(), String> {
        let arch = &model.config.arch;
        let d = arch.d_model;
        if voice_frames >= self.kv_capacity
            || voice.len() != voice_frames * arch.ldim()
            || tokens.len() + 1 >= self.kv_capacity - voice_frames
        {
            return Err("invalid voice length or prefix exceeds GPU cache capacity".into());
        }
        let rows = 1 + voice_frames + tokens.len();
        let bidirectional = arch.prefix_lm;
        let embeddings: Vec<f32> = tokens
            .iter()
            .flat_map(|&id| {
                let offset = (id as usize).min(model.embed_rows - 1) * d;
                model.embed_weight[offset..offset + d]
                    .iter()
                    .map(|&bits| half::f16::from_bits(bits).to_f32())
            })
            .collect();
        self.queue.write_buffer(
            &self.prefix,
            0,
            bytemuck::cast_slice(&model.bos_before_voice[..d]),
        );
        self.queue.write_buffer(
            &self.prefix,
            ((voice_frames + 1) * d * 4) as u64,
            bytemuck::cast_slice(&embeddings),
        );
        self.queue
            .write_buffer(&self.speaker_input, 0, bytemuck::cast_slice(voice));
        self.queue.write_buffer(
            &self.position,
            0,
            bytemuck::cast_slice(&[0, if bidirectional { rows as u32 } else { 0 }]),
        );
        let mut enc = self.device.create_command_encoder(&Default::default());
        if voice_frames > 0 {
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                self.prefill_op(&mut pass, &self.speaker, voice_frames);
            }
            enc.copy_buffer_to_buffer(
                &self.speaker_output,
                0,
                &self.prefix,
                (d * 4) as u64,
                (voice_frames * d * 4) as u64,
            );
        }
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            for op in &self.step_ops[1..self.transformer_end] {
                self.prefill_op(&mut pass, op, rows);
            }
        }
        self.queue.submit(Some(enc.finish()));
        Ok(())
    }

    fn prefill_op(&self, pass: &mut wgpu::ComputePass, op: &PrebuiltDispatch, rows: usize) {
        let (pipeline, x, y) = if let Some((matrix, width)) = &op.batched {
            (matrix, *width, (rows as u32).div_ceil(32))
        } else {
            (&op.pipeline, op.wg_x, rows as u32)
        };
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &op.bind_group, &[]);
        pass.dispatch_workgroups(x, y, 1);
    }

    // Only EOS decisions cross back to the host on the GPU vocoder path.
    // The CPU vocoder fallback also requests the latent rows.
    async fn decode_batch(
        &self,
        slot: usize,
        noise: &[f32],
        dim: usize,
        output: Option<&wgpu::Buffer>,
        align_text_len: Option<usize>,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let n = noise.len() / dim;
        let stride = ((dim + 1) * 4) as u64;
        let mut input = Vec::<u32>::with_capacity(n * (dim + 2));
        for (i, row) in noise.chunks_exact(dim).enumerate() {
            input.extend([(slot + i) as u32, 0]);
            input.extend_from_slice(bytemuck::cast_slice(row));
        }
        self.queue
            .write_buffer(&self.frames, 0, bytemuck::cast_slice(&input));
        let capture_align = align_text_len.is_some_and(|tl| tl > 0 && !self.align_ops.is_empty());
        let mut enc = self.device.create_command_encoder(&Default::default());
        for i in 0..n as u64 {
            let offset = i * (stride + 4);
            enc.copy_buffer_to_buffer(&self.frames, offset, &self.position, 0, 8);
            enc.copy_buffer_to_buffer(&self.frames, offset + 8, &self.noise_buf, 0, stride - 4);
            if capture_align {
                enc.copy_buffer_to_buffer(
                    &self.align_ranges_staging,
                    i * 16,
                    &self.align_range_buf,
                    0,
                    16,
                );
            }
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                let mut a_cursor = 0usize;
                for (op_idx, op) in self.step_ops.iter().enumerate() {
                    pass.set_pipeline(&op.pipeline);
                    pass.set_bind_group(0, &op.bind_group, &[]);
                    pass.dispatch_workgroups(op.wg_x, 1, 1);
                    if capture_align {
                        while a_cursor < self.align_ops.len()
                            && self.align_ops[a_cursor].after_op_idx == op_idx
                        {
                            pass.set_pipeline(&self.align_pipeline);
                            pass.set_bind_group(0, &self.align_ops[a_cursor].bind_group, &[]);
                            pass.dispatch_workgroups(1, 1, 1);
                            a_cursor += 1;
                        }
                    }
                }
            }
            enc.copy_buffer_to_buffer(&self.next_lat_buf, 0, &self.prev_buf, 0, stride - 4);
            if let Some(latents) = output {
                enc.copy_buffer_to_buffer(
                    &self.next_lat_buf,
                    0,
                    latents,
                    i * (stride - 4),
                    stride - 4,
                );
                enc.copy_buffer_to_buffer(&self.eos_buf, 0, &self.readback_buf, i * 4, 4);
            } else {
                enc.copy_buffer_to_buffer(
                    &self.next_lat_buf,
                    0,
                    &self.readback_buf,
                    i * stride,
                    stride - 4,
                );
                enc.copy_buffer_to_buffer(
                    &self.eos_buf,
                    0,
                    &self.readback_buf,
                    (i + 1) * stride - 4,
                    4,
                );
            }
        }
        if let Some(tl) = align_text_len.filter(|_| capture_align) {
            enc.copy_buffer_to_buffer(
                &self.align_out,
                0,
                &self.align_readback,
                0,
                (n * tl * 4) as u64,
            );
        }
        self.queue.submit(Some(enc.finish()));
        let frames = read_floats(
            &self.device,
            &self.readback_buf,
            if output.is_some() { n } else { n * (dim + 1) },
        )
        .await?;
        let align_rows = if let Some(tl) = align_text_len.filter(|_| capture_align) {
            read_floats(&self.device, &self.align_readback, n * tl).await?
        } else {
            Vec::new()
        };
        Ok((frames, align_rows))
    }
}

async fn read_floats(
    _device: &wgpu::Device,
    buf: &wgpu::Buffer,
    count: usize,
) -> Result<Vec<f32>, String> {
    use std::future::Future;
    use std::pin::Pin;
    use std::sync::{Arc, Mutex};
    use std::task::{Context, Poll, Waker};

    struct MapState {
        done: Option<Result<(), wgpu::BufferAsyncError>>,
        waker: Option<Waker>,
    }
    struct MapFuture(Arc<Mutex<MapState>>);
    impl Future for MapFuture {
        type Output = Result<(), wgpu::BufferAsyncError>;
        fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
            let mut g = self.0.lock().unwrap();
            if let Some(res) = g.done.take() {
                Poll::Ready(res)
            } else {
                g.waker = Some(cx.waker().clone());
                Poll::Pending
            }
        }
    }

    let slice = buf.slice(..(count * 4) as u64);
    let state = Arc::new(Mutex::new(MapState {
        done: None,
        waker: None,
    }));
    let state_cb = state.clone();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let mut g = state_cb.lock().unwrap();
        g.done = Some(res);
        if let Some(w) = g.waker.take() {
            w.wake();
        }
    });
    #[cfg(not(target_arch = "wasm32"))]
    _device.poll(wgpu::Maintain::Wait);

    MapFuture(state)
        .await
        .map_err(|e| format!("GPU map error: {e}"))?;
    let data = slice.get_mapped_range();
    let floats = bytemuck::cast_slice(&data).to_vec();
    drop(data);
    buf.unmap();
    Ok(floats)
}

impl WgpuEngine {
    #[cfg(feature = "wgpu-gpu")]
    #[allow(clippy::too_many_arguments)]
    pub fn stream_tokens_blocking<F: FnMut(&[f32])>(
        &self,
        model: &PokkaModel,
        token_ids: &[u32],
        voice_latents: &[f32],
        voice_frames: usize,
        params: &GenParams,
        noise_override: Option<&[f32]>,
        on_chunk: F,
    ) -> Result<GenStats, String> {
        pollster::block_on(self.stream_tokens_async(
            model,
            token_ids,
            voice_latents,
            voice_frames,
            params,
            noise_override,
            on_chunk,
        ))
    }

    #[cfg(feature = "wgpu-gpu")]
    #[allow(clippy::too_many_arguments)]
    pub fn stream_until<F: FnMut(&[f32]) -> bool>(
        &self,
        model: &PokkaModel,
        token_ids: &[u32],
        voice_latents: &[f32],
        voice_frames: usize,
        params: &GenParams,
        noise_override: Option<&[f32]>,
        on_chunk: F,
    ) -> Result<GenStats, String> {
        self.stream_until_with_attn(
            model,
            token_ids,
            voice_latents,
            voice_frames,
            params,
            noise_override,
            None,
            on_chunk,
        )
    }

    #[cfg(feature = "wgpu-gpu")]
    #[allow(clippy::too_many_arguments)]
    pub fn stream_until_with_attn<F: FnMut(&[f32]) -> bool>(
        &self,
        model: &PokkaModel,
        token_ids: &[u32],
        voice_latents: &[f32],
        voice_frames: usize,
        params: &GenParams,
        noise_override: Option<&[f32]>,
        attn_cap: Option<&mut crate::align::AttentionCapture>,
        on_chunk: F,
    ) -> Result<GenStats, String> {
        pollster::block_on(self.stream_until_with_attn_async(
            model,
            token_ids,
            voice_latents,
            voice_frames,
            params,
            noise_override,
            attn_cap,
            on_chunk,
        ))
    }

    /// Decode up to eight frames per submission, honoring the smaller first
    /// audio window. Discard speculative frames beyond EOS before vocoding.
    #[allow(clippy::too_many_arguments)]
    pub async fn stream_tokens_async<F: FnMut(&[f32])>(
        &self,
        model: &PokkaModel,
        token_ids: &[u32],
        voice_latents: &[f32],
        voice_frames: usize,
        params: &GenParams,
        noise_override: Option<&[f32]>,
        mut on_chunk: F,
    ) -> Result<GenStats, String> {
        self.stream_until_async(
            model,
            token_ids,
            voice_latents,
            voice_frames,
            params,
            noise_override,
            |x| {
                on_chunk(x);
                true
            },
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn stream_until_async<F: FnMut(&[f32]) -> bool>(
        &self,
        model: &PokkaModel,
        token_ids: &[u32],
        voice_latents: &[f32],
        voice_frames: usize,
        params: &GenParams,
        noise_override: Option<&[f32]>,
        on_chunk: F,
    ) -> Result<GenStats, String> {
        self.stream_until_with_attn_async(
            model,
            token_ids,
            voice_latents,
            voice_frames,
            params,
            noise_override,
            None,
            on_chunk,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn stream_until_with_attn_async<F: FnMut(&[f32]) -> bool>(
        &self,
        model: &PokkaModel,
        token_ids: &[u32],
        voice_latents: &[f32],
        voice_frames: usize,
        params: &GenParams,
        noise_override: Option<&[f32]>,
        mut attn_cap: Option<&mut crate::align::AttentionCapture>,
        mut on_chunk: F,
    ) -> Result<GenStats, String> {
        let ldim = model.config.arch.ldim();
        let t_start = Timer::new();
        self.prefill(model, token_ids, voice_latents, voice_frames)?;
        let p_c = 1 + voice_frames + token_ids.len();
        #[cfg(not(target_arch = "wasm32"))]
        self.device.poll(wgpu::Maintain::Wait);
        let prefill_ms = t_start.ms();

        let align_text_len = attn_cap
            .as_deref()
            .filter(|cap| {
                !token_ids.is_empty()
                    && token_ids.len() <= self.kv_capacity
                    && cap.selected_heads().is_some()
            })
            .map(|_| token_ids.len());
        if let Some(tl) = align_text_len {
            let text_start = (1 + voice_frames) as u32;
            let mut ranges = [0u32; BATCH * 4];
            for b in 0..BATCH {
                ranges[b * 4] = text_start;
                ranges[b * 4 + 1] = tl as u32;
                ranges[b * 4 + 2] = b as u32;
                ranges[b * 4 + 3] = 0;
            }
            self.queue.write_buffer(
                &self.align_ranges_staging,
                0,
                bytemuck::cast_slice(&ranges),
            );
        }

        let mut vocos_state = self.vocoder.is_none().then(|| model.vocos.new_state());
        let mut gpu_state = self.vocoder.as_ref().map(|v| (v, v.state()));
        let mut rng = SimpleRng::new(params.seed);
        self.queue
            .write_buffer(&self.prev_buf, 0, bytemuck::cast_slice(&model.bos_emb));
        let mut noise = vec![0.; ldim * BATCH];
        let mut denorm_buf = Vec::new();
        let std_dev = params.temp.max(0.0).sqrt();
        let chunk_sz = params.chunk_frames.max(1);
        let prime_frames = if model.vocos.has_lookahead {
            model.vocos.cfg.lookahead_frames + 1
        } else {
            1
        };

        let mut limit = params.max_steps.min(self.kv_capacity - p_c);
        let max_onset_step = prime_frames + 8;
        let mut speech_started = false;
        let mut steps_done = 0;
        let mut total_samples = 0;
        let mut ttfa_ms = 0.;
        let mut decode_ms = 0.;
        let mut vocos_ms = 0.;
        while steps_done < limit {
            let target = if total_samples == 0 {
                prime_frames
            } else if !speech_started && steps_done < max_onset_step {
                1
            } else {
                chunk_sz
            };
            let n = (limit - steps_done).min(target).min(BATCH);
            let timer = Timer::new();
            crate::gpu_common::fill_noise_batch(
                &mut noise,
                steps_done,
                n,
                ldim,
                &mut rng,
                std_dev,
                noise_override,
            );
            let output = self.vocoder.as_ref().map(|v| &v.latents);
            let (frames, align_rows) = self
                .decode_batch(
                    p_c + steps_done,
                    &noise[..n * ldim],
                    ldim,
                    output,
                    align_text_len,
                )
                .await?;
            let start = steps_done;
            decode_ms += timer.ms();
            for row in frames.chunks_exact(if output.is_some() { 1 } else { ldim + 1 }) {
                if steps_done >= params.min_steps_before_eos
                    && row[row.len() - 1] > params.eos_threshold
                {
                    limit = limit.min(steps_done + params.steps_after_eos.max(1));
                }
                for (i, value) in row[..row.len() - 1].iter().enumerate() {
                    denorm_buf.push(value * model.emb_std[i] + model.emb_mean[i]);
                }
                steps_done += 1;
                if steps_done == limit {
                    break;
                }
            }
            let buffered = steps_done - start;
            if let (Some(cap), Some(tl)) = (attn_cap.as_deref_mut(), align_text_len) {
                if buffered > 0 && align_rows.len() >= buffered * tl {
                    cap.push_rows(&align_rows[..buffered * tl]);
                }
            }
            let timer = Timer::new();
            let pcm = if let Some((gpu, state)) = &mut gpu_state {
                gpu.decode(&self.device, &self.queue, buffered, state, false)
                    .await?
            } else {
                model
                    .vocos
                    .decode_step(&denorm_buf, buffered, vocos_state.as_mut().unwrap())
            };
            denorm_buf.clear();
            vocos_ms += timer.ms();
            if !pcm.is_empty() {
                if !speech_started && crate::model::has_speech_energy(&pcm) {
                    speech_started = true;
                }
                if total_samples == 0 {
                    ttfa_ms = t_start.ms();
                }
                total_samples += pcm.len();
                if !on_chunk(&pcm) {
                    return Ok(GenStats {
                        steps: steps_done,
                        samples: total_samples,
                        prefill_ms,
                        ttfa_ms,
                        total_ms: t_start.ms(),
                        ..Default::default()
                    });
                }
            }
        }
        let timer = Timer::new();
        let tail = if let Some((gpu, state)) = &mut gpu_state {
            gpu.decode(&self.device, &self.queue, 0, state, true)
                .await?
        } else {
            model.vocos.flush(vocos_state.as_mut().unwrap())
        };
        vocos_ms += timer.ms();
        if !tail.is_empty() {
            if total_samples == 0 {
                ttfa_ms = t_start.ms();
            }
            total_samples += tail.len();
            on_chunk(&tail);
        }
        let total_ms = t_start.ms();
        Ok(GenStats {
            steps: steps_done,
            samples: total_samples,
            prefill_ms,
            ttfa_ms,
            total_ms,
            decode_ms_per_step: if steps_done > 0 {
                decode_ms / steps_done as f64
            } else {
                0.0
            },
            vocos_ms_per_step: if steps_done > 0 {
                vocos_ms / steps_done as f64
            } else {
                0.0
            },
        })
    }
}

#[cfg(all(test, feature = "wgpu-gpu"))]
mod tests;
