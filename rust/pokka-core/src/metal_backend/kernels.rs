use crate::gpu_common;
use crate::ops::{LinearWeights, QLinear};
use half::f16;
use metal::*;
use std::cell::Cell;
use std::collections::HashMap;

pub(super) struct Pipelines {
    pub project: ComputePipelineState,
    pub matmul_32x64_q4: ComputePipelineState,
    pub matmul_32x64_q8: ComputePipelineState,
    pub matmul_32x64_f16: ComputePipelineState,
    pub matmul_32x32_q8_gelu: ComputePipelineState,
    pub matmul_32x32_q8_swiglu: ComputePipelineState,
    pub matmul_64x32_q8_swiglu: ComputePipelineState,
    pub matmul_8x32_q8_gelu: ComputePipelineState,
    pub matmul_16x16_q8_res: ComputePipelineState,
    pub matmul_8x16_q8_res: ComputePipelineState,
    pub matmul_64x64_q4: ComputePipelineState,
    pub matmul_64x64_q8: ComputePipelineState,
    pub matmul_64x64_q8_4sg: ComputePipelineState,
    pub matmul_64x64_f16: ComputePipelineState,
    pub q4_mv: ComputePipelineState,
    pub q4_mv_2r: ComputePipelineState,
    pub q4_mv_swiglu: ComputePipelineState,
    pub q8_mv_2r: ComputePipelineState,
    pub q8_mv_2r_16b: ComputePipelineState,
    pub q8_mv_1r: ComputePipelineState,
    pub q8_mv_rms_2r: ComputePipelineState,
    pub q8_mv_small_m: ComputePipelineState,
    pub q8_mv_swiglu: ComputePipelineState,
    pub q8_mv_swiglu_rms: ComputePipelineState,
    pub flow_mv_f16: ComputePipelineState,
    pub flow_mv_f16_2r: ComputePipelineState,
    pub flow_mv_q8_2r: ComputePipelineState,
    pub flow_norm_mv_q8_silu: ComputePipelineState,
    pub flow_norm_mv_f16_silu: ComputePipelineState,
    pub flow_norm_output_finish: ComputePipelineState,
    pub flow_input_f32: ComputePipelineState,
    pub flow_mv: ComputePipelineState,
    pub flow_cond_eos_act: ComputePipelineState,
    pub flow_norm: ComputePipelineState,
    pub flow_output_finish: ComputePipelineState,
    pub rms: ComputePipelineState,
    pub embed_gather: ComputePipelineState,
    pub kv_write: ComputePipelineState,
    pub attend: ComputePipelineState,
    pub attend_decode: ComputePipelineState,
    pub attend_align: ComputePipelineState,
    pub attend_prefill: ComputePipelineState,
    pub swiglu: ComputePipelineState,
    pub pre_conv: ComputePipelineState,
    pub voc_norm: ComputePipelineState,
    pub gelu: ComputePipelineState,
    pub residual: ComputePipelineState,
    pub inverse_fft: ComputePipelineState,
    pub overlap: ComputePipelineState,
}

pub(crate) struct Kernels {
    pub device: Device,
    pub queue: CommandQueue,
    pipelines: HashMap<String, ComputePipelineState>,
    pub(super) pipes: Option<Pipelines>,
}

impl Kernels {
    pub fn new() -> Result<Self, String> {
        let src = concat!(
            include_str!("linear.metal"),
            "\n",
            include_str!("transformer.metal"),
            "\n",
            include_str!("flow.metal"),
            "\n",
            include_str!("vocos.metal")
        );
        let mut k = Self::compile(src)?;
        let get = |name: &str| -> Result<ComputePipelineState, String> {
            k.pipelines
                .get(name)
                .cloned()
                .ok_or_else(|| format!("missing Metal kernel '{name}'"))
        };
        k.pipes = Some(Pipelines {
            project: get("project")?,
            matmul_32x64_q4: get("matmul_32x64_q4")?,
            matmul_32x64_q8: get("matmul_32x64_q8")?,
            matmul_32x64_f16: get("matmul_32x64_f16")?,
            matmul_32x32_q8_gelu: get("matmul_32x32_q8_gelu")?,
            matmul_32x32_q8_swiglu: get("matmul_32x32_q8_swiglu")?,
            matmul_64x32_q8_swiglu: get("matmul_64x32_q8_swiglu")?,
            matmul_8x32_q8_gelu: get("matmul_8x32_q8_gelu")?,
            matmul_16x16_q8_res: get("matmul_16x16_q8_res")?,
            matmul_8x16_q8_res: get("matmul_8x16_q8_res")?,
            matmul_64x64_q4: get("matmul_64x64_q4")?,
            matmul_64x64_q8: get("matmul_64x64_q8")?,
            matmul_64x64_q8_4sg: get("matmul_64x64_q8_4sg")?,
            matmul_64x64_f16: get("matmul_64x64_f16")?,
            q4_mv: get("q4_mv")?,
            q4_mv_2r: get("q4_mv_2r")?,
            q4_mv_swiglu: get("q4_mv_swiglu")?,
            q8_mv_2r: get("q8_mv_2r")?,
            q8_mv_2r_16b: get("q8_mv_2r_16b")?,
            q8_mv_1r: get("q8_mv_1r")?,
            q8_mv_rms_2r: get("q8_mv_rms_2r")?,
            q8_mv_small_m: get("q8_mv_small_m")?,
            q8_mv_swiglu: get("q8_mv_swiglu")?,
            q8_mv_swiglu_rms: get("q8_mv_swiglu_rms")?,
            flow_mv_f16: get("flow_mv_f16")?,
            flow_mv_f16_2r: get("flow_mv_f16_2r")?,
            flow_mv_q8_2r: get("flow_mv_q8_2r")?,
            flow_norm_mv_q8_silu: get("flow_norm_mv_q8_silu")?,
            flow_norm_mv_f16_silu: get("flow_norm_mv_f16_silu")?,
            flow_norm_output_finish: get("flow_norm_output_finish")?,
            flow_input_f32: get("flow_input_f32")?,
            flow_mv: get("flow_mv")?,
            flow_cond_eos_act: get("flow_cond_eos_act")?,
            flow_norm: get("flow_norm")?,
            flow_output_finish: get("flow_output_finish")?,
            rms: get("rms")?,
            embed_gather: get("embed_gather")?,
            kv_write: get("kv_write")?,
            attend: get("attend")?,
            attend_decode: get("attend_decode")?,
            attend_align: get("attend_align")?,
            attend_prefill: get("attend_prefill")?,
            swiglu: get("swiglu")?,
            pre_conv: get("pre_conv")?,
            voc_norm: get("voc_norm")?,
            gelu: get("gelu")?,
            residual: get("residual")?,
            inverse_fft: get("inverse_fft")?,
            overlap: get("overlap")?,
        });
        #[cfg(not(test))]
        k.pipelines.clear();
        Ok(k)
    }

    pub(crate) fn compile(src: &str) -> Result<Self, String> {
        let device = Device::system_default().ok_or("no Metal device")?;
        if !device.supports_family(MTLGPUFamily::Apple7) {
            return Err("Apple7 or newer GPU required".into());
        }
        let options = CompileOptions::new();
        options.set_language_version(MTLLanguageVersion::V2_4);
        let library = device.new_library_with_source(src, &options)?;
        let mut pipelines = HashMap::new();
        for name in library.function_names() {
            let function = library.get_function(&name, None)?;
            let pipe = device.new_compute_pipeline_state_with_function(&function)?;
            if pipe.thread_execution_width() != 32 {
                return Err("Metal SIMD width must be 32".into());
            }
            pipelines.insert(name, pipe);
        }
        let queue = device.new_command_queue();
        Ok(Self {
            device,
            queue,
            pipelines,
            pipes: None,
        })
    }

    #[inline(always)]
    pub(super) fn p(&self) -> &Pipelines {
        self.pipes.as_ref().expect("Pipelines initialized")
    }

    pub(super) fn pipeline(&self, name: &str) -> Result<ComputePipelineState, String> {
        self.pipelines
            .get(name)
            .cloned()
            .ok_or_else(|| format!("missing Metal kernel '{name}'"))
    }

    pub fn data<T: bytemuck::Pod>(&self, x: &[T]) -> Buffer {
        assert!(!x.is_empty());
        self.device.new_buffer_with_data(
            x.as_ptr().cast(),
            std::mem::size_of_val(x) as u64,
            MTLResourceOptions::StorageModeShared,
        )
    }
    pub fn half(&self, x: &[f32]) -> Buffer {
        self.data(
            &x.iter()
                .map(|&v| f16::from_f32(v).to_bits())
                .collect::<Vec<_>>(),
        )
    }
    pub fn shared_bytes(&self, bytes: usize) -> Buffer {
        self.device
            .new_buffer(bytes.max(16) as u64, MTLResourceOptions::StorageModeShared)
    }
    pub fn scratch(&self, bytes: usize) -> Buffer {
        self.device
            .new_buffer(bytes as u64, MTLResourceOptions::StorageModePrivate)
    }
    pub fn readback(&self, n: usize) -> Buffer {
        self.device
            .new_buffer((n * 4) as u64, MTLResourceOptions::StorageModeShared)
    }

    pub(super) fn encode(&self, cmd: &CommandBufferRef, body: impl FnOnce(&Pass)) {
        let enc = cmd.new_compute_command_encoder();
        body(&Pass {
            kernels: self,
            enc,
            last_pipe: Cell::new(std::ptr::null()),
        });
        enc.end_encoding();
    }
}

pub(super) struct Pass<'a> {
    pub(super) kernels: &'a Kernels,
    pub(super) enc: &'a ComputeCommandEncoderRef,
    pub(super) last_pipe: Cell<*const ()>,
}

impl Pass<'_> {
    #[inline(always)]
    pub fn dispatch(
        &self,
        pipe: &ComputePipelineState,
        buffers: &[&Buffer],
        args: &[u32],
        x: usize,
        y: usize,
        threads: usize,
    ) {
        if x == 0 || y == 0 {
            return;
        }
        let ptr = pipe as *const ComputePipelineState as *const ();
        if self.last_pipe.get() != ptr {
            self.enc.set_compute_pipeline_state(pipe);
            self.last_pipe.set(ptr);
        }
        let mut bindings = [None; 10];
        let mut constants = [0u32; 8];
        constants[..args.len()].copy_from_slice(args);
        for (i, b) in buffers.iter().enumerate() {
            bindings[i] = Some(b.as_ref());
        }
        self.enc
            .set_buffers(0, &bindings[..buffers.len()], &[0; 10][..buffers.len()]);
        self.enc.set_bytes(10, 32, constants.as_ptr().cast());
        self.enc.dispatch_thread_groups(
            MTLSize::new(x as u64, y as u64, 1),
            MTLSize::new(threads as u64, 1, 1),
        );
    }

    #[cfg(test)]
    pub fn run(
        &self,
        name: &str,
        buffers: &[&Buffer],
        args: &[u32],
        x: usize,
        y: usize,
        threads: usize,
    ) {
        self.dispatch(&self.kernels.pipelines[name], buffers, args, x, y, threads);
    }
}

pub(super) struct Linear {
    pub(super) weight: Buffer,
    pub(super) affine: Buffer,
    pub(super) bias: Buffer,
    pub(super) k: usize,
    pub(super) n: usize,
    pub(super) bits: u32,
    pub(super) gs16: bool,
    pub(super) has_bias: bool,
}
impl Linear {
    /// Upload a FlowNet linear layer as Q8_16 (quantizing dense FP32 at upload time with group_size=16
    /// for ultra-tight parity; preserves existing Q8_64 bundle weights as-is).
    pub fn new_q8_16(g: &Kernels, l: &QLinear) -> Result<Self, String> {
        match &l.weights {
            LinearWeights::F32 { weight } if l.in_dim.is_multiple_of(64) => {
                let (k, n) = (l.in_dim, l.out_dim);
                let (packed, affine_f16) = gpu_common::quantize_f32_to_q8_16(weight, k, n);
                let has_bias = l.bias.is_some();
                let bias = l
                    .bias
                    .as_ref()
                    .map_or_else(|| g.data(&[0f32; 4]), |b| g.data(b));
                Ok(Self {
                    weight: g.data(&packed),
                    affine: g.data(&affine_f16),
                    bias,
                    k,
                    n,
                    bits: 8,
                    gs16: true,
                    has_bias,
                })
            }
            _ => Self::new(g, l, false),
        }
    }

    pub fn new(g: &Kernels, l: &QLinear, flow: bool) -> Result<Self, String> {
        let k = l.in_dim;
        let n = l.out_dim;
        if !k.is_multiple_of(32)
            || k == 0
            || n == 0
            || l.bias.as_ref().is_some_and(|b| b.len() != n)
        {
            return Err("invalid Metal matrix dimensions".into());
        }
        let (weight, affine, bits) = match &l.weights {
            LinearWeights::F32 { weight } => {
                if weight.len() != k * n {
                    return Err("invalid dense weight length".into());
                }
                if flow {
                    (g.data(weight), g.data(&[0u32]), 32)
                } else {
                    (g.half(weight), g.data(&[0u32]), 16)
                }
            }
            LinearWeights::Q4 {
                packed,
                scales,
                qbiases,
                group_size,
            }
            | LinearWeights::Q8 {
                packed,
                scales,
                qbiases,
                group_size,
            } => {
                let bits = if matches!(l.weights, LinearWeights::Q4 { .. }) {
                    4
                } else {
                    8
                };
                if *group_size != 64
                    || !k.is_multiple_of(64)
                    || scales.len() != n * k / 64
                    || qbiases.len() != scales.len()
                    || packed.len() != n * k * bits / 8
                {
                    return Err("expected affine groups of 64".into());
                }
                let pairs = gpu_common::pack_affine_f16_pairs(scales, qbiases);
                (g.data(packed), g.data(&pairs), bits as u32)
            }
        };
        let has_bias = l.bias.is_some();
        let bias = l
            .bias
            .as_ref()
            .map_or_else(|| g.data(&[0f32; 4]), |b| g.data(b));
        Ok(Self {
            weight,
            affine,
            bias,
            k,
            n,
            bits,
            gs16: false,
            has_bias,
        })
    }

    #[inline(always)]
    fn packed_bits(&self) -> u32 {
        self.bits | if self.has_bias { 256 } else { 0 }
    }

    pub fn apply(&self, p: &Pass, x: &Buffer, y: &Buffer, rows: usize) {
        let pipes = p.kernels.p();
        let (pipe, gx, gy, threads) = if self.bits == 8
            && (2..=4).contains(&rows)
            && self.n.is_multiple_of(4)
        {
            (&pipes.q8_mv_small_m, self.n / 4, 1, 64)
        } else if rows > 32 && (rows.is_multiple_of(64) || rows % 64 > 32) {
            let (pipe, threads) = match self.bits {
                4 => (&pipes.matmul_64x64_q4, 256),
                8 if self.n >= 1536 => (&pipes.matmul_64x64_q8_4sg, 128),
                8 => (&pipes.matmul_64x64_q8, 256),
                _ => (&pipes.matmul_64x64_f16, 256),
            };
            (pipe, self.n.div_ceil(64), rows.div_ceil(64), threads)
        } else if rows >= 4 {
            let pipe = match self.bits {
                4 => &pipes.matmul_32x64_q4,
                8 => &pipes.matmul_32x64_q8,
                _ => &pipes.matmul_32x64_f16,
            };
            (pipe, self.n.div_ceil(64), rows.div_ceil(32), 128)
        } else if self.bits == 4 && self.n > 1024 && self.n.is_multiple_of(8) {
            (&pipes.q4_mv, self.n / 8, rows, 64)
        } else if self.bits == 4 && self.n.is_multiple_of(4) {
            (&pipes.q4_mv_2r, self.n / 4, rows, 64)
        } else if self.bits == 8 && self.k >= 1920 && self.n.is_multiple_of(8) {
            (&pipes.q8_mv_2r_16b, self.n / 8, rows, 128)
        } else if self.bits == 8 && self.n.is_multiple_of(8) {
            (&pipes.q8_mv_2r, self.n / 8, rows, 128)
        } else if self.bits == 8 && self.n.is_multiple_of(4) {
            (&pipes.q8_mv_1r, self.n / 4, rows, 128)
        } else {
            (&pipes.project, self.n.div_ceil(4), rows, 128)
        };
        p.dispatch(
            pipe,
            &[x, &self.weight, &self.affine, &self.bias, y],
            &[self.k as u32, self.n as u32, rows as u32, self.packed_bits()],
            gx,
            gy,
            threads,
        );
    }

    /// Fused Vocos Q8 pwconv1 + GELU for tiled batches (`rows >= 4`).
    pub fn apply_q8_gelu(&self, p: &Pass, x: &Buffer, y: &Buffer, rows: usize) -> bool {
        if self.bits != 8 || rows < 4 {
            return false;
        }
        let pipes = p.kernels.p();
        if rows <= 8 {
            p.dispatch(
                &pipes.matmul_8x32_q8_gelu,
                &[x, &self.weight, &self.affine, &self.bias, y],
                &[self.k as u32, self.n as u32, rows as u32, self.packed_bits()],
                self.n.div_ceil(32),
                rows.div_ceil(8),
                64,
            );
        } else {
            p.dispatch(
                &pipes.matmul_32x32_q8_gelu,
                &[x, &self.weight, &self.affine, &self.bias, y],
                &[self.k as u32, self.n as u32, rows as u32, self.packed_bits()],
                self.n.div_ceil(32),
                rows.div_ceil(32),
                128,
            );
        }
        true
    }

    /// Fused Vocos Q8 pwconv2 + ring residual add (`y[ring] = res_x[ring] + gamma * proj`).
    #[allow(clippy::too_many_arguments)]
    pub fn apply_q8_vocos_res(
        &self,
        p: &Pass,
        x: &Buffer,
        y: &Buffer,
        res_x: &Buffer,
        gamma: &Buffer,
        rows: usize,
        start_hop: usize,
    ) -> bool {
        if self.bits != 8 || rows < 4 {
            return false;
        }
        let pipes = p.kernels.p();
        let (pipe, gx, gy, threads) = if rows <= 8 {
            (&pipes.matmul_8x16_q8_res, self.n.div_ceil(16), rows.div_ceil(8), 32)
        } else {
            (&pipes.matmul_16x16_q8_res, self.n.div_ceil(16), rows.div_ceil(16), 32)
        };
        p.dispatch(
            pipe,
            &[x, &self.weight, &self.affine, &self.bias, y, res_x, gamma],
            &[
                self.k as u32,
                self.n as u32,
                rows as u32,
                self.packed_bits(),
                start_hop as u32,
            ],
            gx,
            gy,
            threads,
        );
        true
    }

    /// Fused RMSNorm (+ optional residual add) + 8B/lane quad-prefetch Q8 matvec for single-token decode.
    /// Uses 256 threads (32 rows/TG, 1 half4/thread!) when n % 32 == 0, else 128 threads (16 rows/TG).
    #[allow(clippy::too_many_arguments)]
    pub fn apply_q8_rms(
        &self,
        p: &Pass,
        x_in: &Buffer,
        delta: &Buffer,
        post: &Buffer,
        norm_w: &Buffer,
        x_out: &Buffer,
        y: &Buffer,
        has_res: bool,
    ) {
        let pipes = p.kernels.p();
        let (rows_per_tg, threads) = if self.n.is_multiple_of(32) {
            (32, 256)
        } else {
            (16, 128)
        };
        p.dispatch(
            &pipes.q8_mv_rms_2r,
            &[x_in, delta, post, norm_w, x_out, &self.weight, &self.affine, y],
            &[self.k as u32, self.n as u32, 1, u32::from(has_res)],
            self.n / rows_per_tg,
            1,
            threads,
        );
    }

    /// Fused RMSNorm (+ residual add) + 8B/lane quad-prefetch Q8 gate+up + SwiGLU.
    /// Uses 256 threads (16 outputs/TG, 1 half4/thread!) when k == 1024 and ff % 16 == 0, else 128 threads (8 outputs/TG).
    #[allow(clippy::too_many_arguments)]
    pub fn apply_q8_swiglu_rms(
        &self,
        p: &Pass,
        x_in: &Buffer,
        delta: &Buffer,
        post: &Buffer,
        norm_w: &Buffer,
        x_out: &Buffer,
        y: &Buffer,
    ) {
        let ff = self.n / 2;
        let pipes = p.kernels.p();
        let (outs_per_tg, threads) = if ff.is_multiple_of(16) {
            (16, 256)
        } else {
            (8, 128)
        };
        p.dispatch(
            &pipes.q8_mv_swiglu_rms,
            &[x_in, delta, post, norm_w, x_out, &self.weight, &self.affine, y],
            &[self.k as u32, ff as u32, 1, 1],
            ff / outs_per_tg,
            1,
            threads,
        );
    }

    /// Fused Q8 gate+up + SwiGLU for prefill (rows >= 4, strict FP32 accumulation).
    pub fn apply_q8_swiglu_prefill(&self, p: &Pass, x: &Buffer, y: &Buffer, rows: usize) -> bool {
        let ff = self.n / 2;
        if self.bits != 8 || self.has_bias || rows < 4 || !self.n.is_multiple_of(2) {
            return false;
        }
        let pipes = p.kernels.p();
        let (pipe, gy, threads) = if rows > 32 && (rows.is_multiple_of(64) || rows % 64 > 32) {
            (&pipes.matmul_64x32_q8_swiglu, rows.div_ceil(64), 128)
        } else {
            (&pipes.matmul_32x32_q8_swiglu, rows.div_ceil(32), 64)
        };
        p.dispatch(
            pipe,
            &[x, &self.weight, &self.affine, y],
            &[self.k as u32, ff as u32, rows as u32, 8],
            ff.div_ceil(32),
            gy,
            threads,
        );
        true
    }

    /// Fused gate+up linear + SwiGLU for single-token decode (rows == 1).
    pub fn apply_swiglu(&self, p: &Pass, x: &Buffer, y: &Buffer) -> bool {
        let ff = self.n / 2;
        if self.has_bias || !self.n.is_multiple_of(2) {
            return false;
        }
        let pipes = p.kernels.p();
        let (pipe, gx, threads) = match self.bits {
            4 if ff.is_multiple_of(4) => (&pipes.q4_mv_swiglu, ff / 4, 64),
            8 if ff.is_multiple_of(8) => (&pipes.q8_mv_swiglu, ff / 8, 128),
            _ => return false,
        };
        p.dispatch(
            pipe,
            &[x, &self.weight, &self.affine, &self.bias, y],
            &[self.k as u32, ff as u32, 1, self.bits],
            gx,
            1,
            threads,
        );
        true
    }

    pub fn flow(&self, p: &Pass, x: &Buffer, y: &Buffer, noise_step: usize, silu: bool) {
        let pipes = p.kernels.p();
        if self.bits == 32 && self.k == 32 && self.n.is_multiple_of(16) && !silu {
            p.dispatch(
                &pipes.flow_input_f32,
                &[x, &self.weight, &self.bias, y],
                &[self.k as u32, self.n as u32, noise_step as u32, 0],
                self.n / 16,
                1,
                128,
            );
        } else if self.bits == 8 && self.n.is_multiple_of(8) && noise_step == 0 {
            let flags = u32::from(silu) | if self.gs16 { 2 } else { 0 };
            p.dispatch(
                &pipes.flow_mv_q8_2r,
                &[x, &self.weight, &self.affine, &self.bias, y],
                &[self.k as u32, self.n as u32, 0, flags],
                self.n / 8,
                1,
                128,
            );
        } else if self.bits == 16 && self.n.is_multiple_of(8) {
            let (pipe, threads) = if self.n > 2048 {
                (&pipes.flow_mv_f16_2r, 128)
            } else {
                (&pipes.flow_mv_f16, 64)
            };
            p.dispatch(
                pipe,
                &[x, &self.weight, &self.bias, y],
                &[
                    self.k as u32,
                    self.n as u32,
                    noise_step as u32,
                    u32::from(silu),
                ],
                self.n / 8,
                1,
                threads,
            );
        } else {
            p.dispatch(
                &pipes.flow_mv,
                &[x, &self.weight, &self.affine, &self.bias, y],
                &[
                    self.k as u32,
                    self.n as u32,
                    noise_step as u32,
                    self.bits | if silu { 256 } else { 0 },
                ],
                self.n.div_ceil(4),
                1,
                128,
            );
        }
    }
}
