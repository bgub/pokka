use super::driver::{as_bytes, CudaContext, CudaFunction, CudaModule, CudaStream, DeviceBuffer};
use crate::gpu_common;
use crate::ops::{LinearWeights, QLinear};
use flate2::read::GzDecoder;
use half::f16;
use std::ffi::c_void;
use std::io::Read;
use std::sync::Arc;

pub(super) struct Pipelines {
    pub set_step_state: CudaFunction,
    pub advance_step_state: CudaFunction,
    pub project: CudaFunction,
    pub matmul_32x64_q4: CudaFunction,
    pub matmul_32x64_q8: CudaFunction,
    pub matmul_32x64_f16: CudaFunction,
    pub matmul_64x64_q4: CudaFunction,
    pub matmul_64x64_q8: CudaFunction,
    pub matmul_64x64_f16: CudaFunction,
    pub matmul_64x32_q8_swiglu: CudaFunction,
    pub matmul_32x32_q8_gelu: CudaFunction,
    pub matmul_32x32_q8_res: CudaFunction,
    pub matmul_16x16_q8_res: CudaFunction,
    pub q4_mv: CudaFunction,
    pub q4_mv_2r: CudaFunction,
    pub q4_mv_swiglu: CudaFunction,
    pub q8_mv_2r: CudaFunction,
    pub q8_mv_splitk_8b: CudaFunction,
    pub q8_mv_splitk_16b: CudaFunction,
    pub q8_mv_rms_2r: CudaFunction,
    pub q8_mv_small_m: CudaFunction,
    pub q8_mv_swiglu: CudaFunction,
    pub q8_mv_swiglu_rms: CudaFunction,
    pub flow_input_f32: CudaFunction,
    pub flow_cond_eos_act: CudaFunction,
    pub flow_norm: CudaFunction,
    pub flow_mv_q8_1r: CudaFunction,
    pub flow_mv_q8_2r: CudaFunction,
    pub flow_mv_f16_2r: CudaFunction,
    pub flow_mv: CudaFunction,
    pub flow_norm_mv_q8_silu: CudaFunction,
    pub flow_norm_mv_f16_silu: CudaFunction,
    pub flow_norm_output_finish: CudaFunction,
    pub flow_output_finish: CudaFunction,
    pub embed_gather: CudaFunction,
    pub rms: CudaFunction,
    pub kv_write: CudaFunction,
    pub attend_decode: CudaFunction,
    pub attend_align: CudaFunction,
    pub attend: CudaFunction,
    pub attend_prefill: CudaFunction,
    pub swiglu: CudaFunction,
    pub pre_conv: CudaFunction,
    pub voc_norm: CudaFunction,
    pub gelu: CudaFunction,
    pub residual: CudaFunction,
    pub inverse_fft: CudaFunction,
    pub overlap: CudaFunction,
}

pub(crate) struct Kernels {
    pub ctx: Arc<CudaContext>,
    _module: CudaModule,
    pub(super) pipes: Pipelines,
}

pub(crate) fn decompress_ptx(gz: &[u8]) -> Result<Vec<u8>, String> {
    let mut dec = GzDecoder::new(gz);
    let mut ptx = Vec::with_capacity(gz.len() * 6);
    dec.read_to_end(&mut ptx)
        .map_err(|e| format!("failed to decompress embedded CUDA PTX: {e}"))?;
    ptx.push(0);
    Ok(ptx)
}

impl Kernels {
    pub fn new() -> Result<Self, String> {
        let ctx = CudaContext::new(0)?;
        let ptx = decompress_ptx(include_bytes!("kernels.ptx.gz"))?;
        let module = CudaModule::load_ptx(&ctx, &ptx)?;
        let pipes = Pipelines {
            set_step_state: module.function("set_step_state")?,
            advance_step_state: module.function("advance_step_state")?,
            project: module.function("project")?,
            matmul_32x64_q4: module.function("matmul_32x64_q4")?,
            matmul_32x64_q8: module.function("matmul_32x64_q8")?,
            matmul_32x64_f16: module.function("matmul_32x64_f16")?,
            matmul_64x64_q4: module.function("matmul_64x64_q4")?,
            matmul_64x64_q8: module.function("matmul_64x64_q8")?,
            matmul_64x64_f16: module.function("matmul_64x64_f16")?,
            matmul_64x32_q8_swiglu: module.function("matmul_64x32_q8_swiglu")?,
            matmul_32x32_q8_gelu: module.function("matmul_32x32_q8_gelu")?,
            matmul_32x32_q8_res: module.function("matmul_32x32_q8_res")?,
            matmul_16x16_q8_res: module.function("matmul_16x16_q8_res")?,
            q4_mv: module.function("q4_mv")?,
            q4_mv_2r: module.function("q4_mv_2r")?,
            q4_mv_swiglu: module.function("q4_mv_swiglu")?,
            q8_mv_2r: module.function("q8_mv_2r")?,
            q8_mv_splitk_8b: module.function("q8_mv_splitk_8b")?,
            q8_mv_splitk_16b: module.function("q8_mv_splitk_16b")?,
            q8_mv_rms_2r: module.function("q8_mv_rms_2r")?,
            q8_mv_small_m: module.function("q8_mv_small_m")?,
            q8_mv_swiglu: module.function("q8_mv_swiglu")?,
            q8_mv_swiglu_rms: module.function("q8_mv_swiglu_rms")?,
            flow_input_f32: module.function("flow_input_f32")?,
            flow_cond_eos_act: module.function("flow_cond_eos_act")?,
            flow_norm: module.function("flow_norm")?,
            flow_mv_q8_1r: module.function("flow_mv_q8_1r")?,
            flow_mv_q8_2r: module.function("flow_mv_q8_2r")?,
            flow_mv_f16_2r: module.function("flow_mv_f16_2r")?,
            flow_mv: module.function("flow_mv")?,
            flow_norm_mv_q8_silu: module.function("flow_norm_mv_q8_silu")?,
            flow_norm_mv_f16_silu: module.function("flow_norm_mv_f16_silu")?,
            flow_norm_output_finish: module.function("flow_norm_output_finish")?,
            flow_output_finish: module.function("flow_output_finish")?,
            embed_gather: module.function("embed_gather")?,
            rms: module.function("rms")?,
            kv_write: module.function("kv_write")?,
            attend_decode: module.function("attend_decode")?,
            attend_align: module.function("attend_align")?,
            attend: module.function("attend")?,
            attend_prefill: module.function("attend_prefill")?,
            swiglu: module.function("swiglu")?,
            pre_conv: module.function("pre_conv")?,
            voc_norm: module.function("voc_norm")?,
            gelu: module.function("gelu")?,
            residual: module.function("residual")?,
            inverse_fft: module.function("inverse_fft")?,
            overlap: module.function("overlap")?,
        };
        Ok(Self {
            ctx,
            _module: module,
            pipes,
        })
    }

    #[inline(always)]
    pub(super) fn p(&self) -> &Pipelines {
        &self.pipes
    }

    pub fn data<T: Copy>(&self, x: &[T]) -> Result<DeviceBuffer, String> {
        assert!(!x.is_empty());
        DeviceBuffer::from_bytes(&self.ctx, as_bytes(x))
    }

    pub fn half(&self, x: &[f32]) -> Result<DeviceBuffer, String> {
        let bits: Vec<u16> = x.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
        self.data(&bits)
    }

    pub fn scratch(&self, bytes: usize) -> Result<DeviceBuffer, String> {
        DeviceBuffer::alloc(&self.ctx, bytes)
    }
}

#[macro_export]
#[doc(hidden)]
macro_rules! cuda_launch {
    ($stream:expr, $func:expr, ($gx:expr, $gy:expr), $bx:expr; $($arg:expr),* $(,)?) => {{
        let mut _args = ($( $arg, )*);
        $crate::cuda_backend::kernels::launch_tuple($stream, $func, ($gx as u32, $gy as u32, 1), ($bx as u32, 1, 1), &mut _args)
    }};
}

pub(crate) trait KernelArgs {
    fn as_param_ptrs(&mut self, out: &mut [*mut c_void; 16]) -> usize;
}

macro_rules! impl_kernel_args {
    ($($idx:tt : $T:ident),+) => {
        impl<$($T),+> KernelArgs for ($($T,)+) {
            #[inline(always)]
            fn as_param_ptrs(&mut self, out: &mut [*mut c_void; 16]) -> usize {
                let mut count = 0usize;
                $(
                    out[$idx] = (&mut self.$idx as *mut $T).cast::<c_void>();
                    count += 1;
                )+
                count
            }
        }
    };
}

impl_kernel_args!(0: A);
impl_kernel_args!(0: A, 1: B);
impl_kernel_args!(0: A, 1: B, 2: C);
impl_kernel_args!(0: A, 1: B, 2: C, 3: D);
impl_kernel_args!(0: A, 1: B, 2: C, 3: D, 4: E);
impl_kernel_args!(0: A, 1: B, 2: C, 3: D, 4: E, 5: F);
impl_kernel_args!(0: A, 1: B, 2: C, 3: D, 4: E, 5: F, 6: G);
impl_kernel_args!(0: A, 1: B, 2: C, 3: D, 4: E, 5: F, 6: G, 7: H);
impl_kernel_args!(0: A, 1: B, 2: C, 3: D, 4: E, 5: F, 6: G, 7: H, 8: I);
impl_kernel_args!(0: A, 1: B, 2: C, 3: D, 4: E, 5: F, 6: G, 7: H, 8: I, 9: J);
impl_kernel_args!(0: A, 1: B, 2: C, 3: D, 4: E, 5: F, 6: G, 7: H, 8: I, 9: J, 10: K);
impl_kernel_args!(0: A, 1: B, 2: C, 3: D, 4: E, 5: F, 6: G, 7: H, 8: I, 9: J, 10: K, 11: L);
impl_kernel_args!(0: A, 1: B, 2: C, 3: D, 4: E, 5: F, 6: G, 7: H, 8: I, 9: J, 10: K, 11: L, 12: M);
impl_kernel_args!(0: A, 1: B, 2: C, 3: D, 4: E, 5: F, 6: G, 7: H, 8: I, 9: J, 10: K, 11: L, 12: M, 13: N);
impl_kernel_args!(0: A, 1: B, 2: C, 3: D, 4: E, 5: F, 6: G, 7: H, 8: I, 9: J, 10: K, 11: L, 12: M, 13: N, 14: O);

#[inline(always)]
pub(crate) fn launch_tuple<A: KernelArgs>(
    stream: &CudaStream,
    func: CudaFunction,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    args: &mut A,
) -> Result<(), String> {
    let mut ptrs = [std::ptr::null_mut(); 16];
    let n = args.as_param_ptrs(&mut ptrs);
    unsafe { stream.launch(func, grid, block, 0, &mut ptrs[..n]) }
}

pub(super) struct Linear {
    pub(super) weight: DeviceBuffer,
    pub(super) affine: DeviceBuffer,
    pub(super) bias: DeviceBuffer,
    pub(super) k: usize,
    pub(super) n: usize,
    pub(super) bits: u32,
    pub(super) gs16: bool,
    pub(super) has_bias: bool,
}

impl Linear {
    /// Upload a FlowNet linear layer as Q8_16 (quantizing dense FP32 at upload time with
    /// group_size=16 for tight parity; preserves existing Q8_64 bundle weights as-is).
    pub fn new_q8_16(g: &Kernels, l: &QLinear) -> Result<Self, String> {
        match &l.weights {
            LinearWeights::F32 { weight } if l.in_dim.is_multiple_of(64) => {
                let (k, n) = (l.in_dim, l.out_dim);
                let (packed, affine_f16) = gpu_common::quantize_f32_to_q8_16(weight, k, n);
                let has_bias = l.bias.is_some();
                let bias = match &l.bias {
                    Some(b) => g.data(b)?,
                    None => g.data(&[0f32; 4])?,
                };
                Ok(Self {
                    weight: g.data(&packed)?,
                    affine: g.data(&affine_f16)?,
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
            return Err("invalid CUDA matrix dimensions".into());
        }
        let (weight, affine, bits) = match &l.weights {
            LinearWeights::F32 { weight } => {
                if weight.len() != k * n {
                    return Err("invalid dense weight length".into());
                }
                if flow {
                    (g.data(weight)?, g.data(&[0u32])?, 32)
                } else {
                    (g.half(weight)?, g.data(&[0u32])?, 16)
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
                (g.data(packed)?, g.data(&pairs)?, bits as u32)
            }
        };
        let has_bias = l.bias.is_some();
        let bias = match &l.bias {
            Some(b) => g.data(b)?,
            None => g.data(&[0f32; 4])?,
        };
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

    pub fn apply(
        &self,
        g: &Kernels,
        s: &CudaStream,
        x: &DeviceBuffer,
        y: &DeviceBuffer,
        rows: usize,
    ) -> Result<(), String> {
        let p = g.p();
        if self.bits == 8 && (2..=4).contains(&rows) && self.n.is_multiple_of(4) {
            return cuda_launch!(
                s, p.q8_mv_small_m, (self.n / 4, 1), 64;
                x.ptr, self.weight.ptr, self.affine.ptr, self.bias.ptr, y.ptr,
                self.k as u32, self.n as u32, rows as u32, self.packed_bits()
            );
        }
        if rows > 32 && (rows.is_multiple_of(64) || rows % 64 > 32) {
            let func = match self.bits {
                4 => p.matmul_64x64_q4,
                8 => p.matmul_64x64_q8,
                _ => p.matmul_64x64_f16,
            };
            return cuda_launch!(
                s, func, (self.n.div_ceil(64), rows.div_ceil(64)), 128;
                x.ptr, self.weight.ptr, self.affine.ptr, self.bias.ptr, y.ptr,
                self.k as u32, self.n as u32, rows as u32, self.packed_bits()
            );
        }
        if rows >= 4 {
            let func = match self.bits {
                4 => p.matmul_32x64_q4,
                8 => p.matmul_32x64_q8,
                _ => p.matmul_32x64_f16,
            };
            return cuda_launch!(
                s, func, (self.n.div_ceil(64), rows.div_ceil(32)), 128;
                x.ptr, self.weight.ptr, self.affine.ptr, self.bias.ptr, y.ptr,
                self.k as u32, self.n as u32, rows as u32, self.packed_bits()
            );
        }
        if self.bits == 4 && self.n > 1024 && self.n.is_multiple_of(8) {
            return cuda_launch!(
                s, p.q4_mv, (self.n / 8, rows), 64;
                x.ptr, self.weight.ptr, self.affine.ptr, self.bias.ptr, y.ptr,
                self.k as u32, self.n as u32, self.packed_bits()
            );
        }
        if self.bits == 4 && self.n.is_multiple_of(4) {
            return cuda_launch!(
                s, p.q4_mv_2r, (self.n / 4, rows), 64;
                x.ptr, self.weight.ptr, self.affine.ptr, self.bias.ptr, y.ptr,
                self.k as u32, self.n as u32, self.packed_bits()
            );
        }
        if self.bits == 8 && rows == 1 && self.n <= 1024 && self.k >= 1024 && self.k.is_multiple_of(16) {
            let k16 = self.k / 16;
            let threads = k16.next_multiple_of(32).min(256);
            return cuda_launch!(
                s, p.q8_mv_splitk_16b, (self.n, 1), threads;
                x.ptr, self.weight.ptr, self.affine.ptr, self.bias.ptr, y.ptr,
                self.k as u32, self.n as u32, self.packed_bits()
            );
        }
        if self.bits == 8 && rows == 1 && self.n <= 1024 && self.k >= 640 && self.k.is_multiple_of(8) {
            let k8 = self.k / 8;
            let threads = k8.next_multiple_of(32).min(256);
            return cuda_launch!(
                s, p.q8_mv_splitk_8b, (self.n, 1), threads;
                x.ptr, self.weight.ptr, self.affine.ptr, self.bias.ptr, y.ptr,
                self.k as u32, self.n as u32, self.packed_bits()
            );
        }
        if self.bits == 8 && self.n.is_multiple_of(8) {
            return cuda_launch!(
                s, p.q8_mv_2r, (self.n / 8, rows), 128;
                x.ptr, self.weight.ptr, self.affine.ptr, self.bias.ptr, y.ptr,
                self.k as u32, self.n as u32, self.packed_bits()
            );
        }
        cuda_launch!(
            s, p.project, (self.n.div_ceil(4), rows), 128;
            x.ptr, self.weight.ptr, self.affine.ptr, self.bias.ptr, y.ptr,
            self.k as u32, self.n as u32, rows as u32, self.packed_bits()
        )
    }

    pub fn apply_q8_gelu(
        &self,
        g: &Kernels,
        s: &CudaStream,
        x: &DeviceBuffer,
        y: &DeviceBuffer,
        rows: usize,
    ) -> Result<bool, String> {
        if self.bits != 8 || rows < 4 {
            return Ok(false);
        }
        cuda_launch!(
            s, g.p().matmul_32x32_q8_gelu, (self.n.div_ceil(32), rows.div_ceil(32)), 128;
            x.ptr, self.weight.ptr, self.affine.ptr, self.bias.ptr, y.ptr,
            self.k as u32, self.n as u32, rows as u32
        )?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn apply_q8_vocos_res(
        &self,
        g: &Kernels,
        s: &CudaStream,
        x: &DeviceBuffer,
        y: &DeviceBuffer,
        res_x: &DeviceBuffer,
        gamma: &DeviceBuffer,
        rows: usize,
        start_hop: usize,
    ) -> Result<bool, String> {
        if self.bits != 8 || rows < 4 {
            return Ok(false);
        }
        if rows > 16 {
            cuda_launch!(
                s, g.p().matmul_32x32_q8_res, (self.n.div_ceil(32), rows.div_ceil(32)), 128;
                x.ptr, self.weight.ptr, self.affine.ptr, self.bias.ptr, y.ptr,
                res_x.ptr, gamma.ptr,
                self.k as u32, self.n as u32, rows as u32, start_hop as u32
            )?;
        } else {
            cuda_launch!(
                s, g.p().matmul_16x16_q8_res, (self.n.div_ceil(16), rows.div_ceil(16)), 32;
                x.ptr, self.weight.ptr, self.affine.ptr, self.bias.ptr, y.ptr,
                res_x.ptr, gamma.ptr,
                self.k as u32, self.n as u32, rows as u32, start_hop as u32
            )?;
        }
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn apply_q8_rms(
        &self,
        g: &Kernels,
        s: &CudaStream,
        x_in: &DeviceBuffer,
        delta: &DeviceBuffer,
        post: &DeviceBuffer,
        norm_w: &DeviceBuffer,
        x_out: &DeviceBuffer,
        y: &DeviceBuffer,
        has_res: bool,
    ) -> Result<(), String> {
        // 8 warps = 256 threads (1 half4/thread in RMSNorm), 1 row/warp = 8 rows/block -> 192-320 blocks!
        cuda_launch!(
            s, g.p().q8_mv_rms_2r, (self.n / 8, 1), 256;
            x_in.ptr, delta.ptr, post.ptr, norm_w.ptr, x_out.ptr,
            self.weight.ptr, self.affine.ptr, y.ptr,
            self.k as u32, self.n as u32, u32::from(has_res)
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn apply_q8_swiglu_rms(
        &self,
        g: &Kernels,
        s: &CudaStream,
        x_in: &DeviceBuffer,
        delta: &DeviceBuffer,
        post: &DeviceBuffer,
        norm_w: &DeviceBuffer,
        x_out: &DeviceBuffer,
        y: &DeviceBuffer,
    ) -> Result<(), String> {
        let ff = self.n / 2;
        // 8 warps = 256 threads (1 half4/thread in RMSNorm), 1 pair/warp = 8 outputs/block -> 240-384 blocks!
        cuda_launch!(
            s, g.p().q8_mv_swiglu_rms, (ff / 8, 1), 256;
            x_in.ptr, delta.ptr, post.ptr, norm_w.ptr, x_out.ptr,
            self.weight.ptr, self.affine.ptr, y.ptr,
            self.k as u32, ff as u32
        )
    }

    pub fn apply_q8_swiglu_prefill(
        &self,
        g: &Kernels,
        s: &CudaStream,
        x: &DeviceBuffer,
        y: &DeviceBuffer,
        rows: usize,
    ) -> Result<bool, String> {
        let ff = self.n / 2;
        if self.bits != 8 || self.has_bias || rows < 4 || !self.n.is_multiple_of(2) {
            return Ok(false);
        }
        cuda_launch!(
            s, g.p().matmul_64x32_q8_swiglu, (ff.div_ceil(32), rows.div_ceil(64)), 128;
            x.ptr, self.weight.ptr, self.affine.ptr, y.ptr,
            self.k as u32, ff as u32, rows as u32
        )?;
        Ok(true)
    }

    pub fn apply_swiglu(
        &self,
        g: &Kernels,
        s: &CudaStream,
        x: &DeviceBuffer,
        y: &DeviceBuffer,
    ) -> Result<bool, String> {
        let ff = self.n / 2;
        if self.has_bias || !self.n.is_multiple_of(2) {
            return Ok(false);
        }
        let p = g.p();
        let (func, gx, threads) = match self.bits {
            4 if ff.is_multiple_of(4) => (p.q4_mv_swiglu, ff / 4, 64),
            8 if ff.is_multiple_of(8) => (p.q8_mv_swiglu, ff / 8, 128),
            _ => return Ok(false),
        };
        cuda_launch!(
            s, func, (gx, 1), threads;
            x.ptr, self.weight.ptr, self.affine.ptr, y.ptr,
            self.k as u32, ff as u32
        )?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn flow(
        &self,
        g: &Kernels,
        s: &CudaStream,
        x: &DeviceBuffer,
        y: &DeviceBuffer,
        step_state: &DeviceBuffer,
        use_step_offset: bool,
        silu: bool,
    ) -> Result<(), String> {
        let p = g.p();
        if self.bits == 32 && self.k == 32 && self.n.is_multiple_of(16) && use_step_offset && !silu
        {
            return cuda_launch!(
                s, p.flow_input_f32, (self.n / 16, 1), 128;
                x.ptr, self.weight.ptr, self.bias.ptr, y.ptr, step_state.ptr, self.n as u32
            );
        }
        if self.bits == 8 && self.n <= 2048 && self.n.is_multiple_of(2) && !use_step_offset {
            let flags = u32::from(silu) | if self.gs16 { 2 } else { 0 };
            return cuda_launch!(
                s, p.flow_mv_q8_1r, (self.n / 2, 1), 64;
                x.ptr, self.weight.ptr, self.affine.ptr, self.bias.ptr, y.ptr,
                self.k as u32, self.n as u32, flags
            );
        }
        if self.bits == 8 && self.n.is_multiple_of(8) && !use_step_offset {
            let flags = u32::from(silu) | if self.gs16 { 2 } else { 0 };
            return cuda_launch!(
                s, p.flow_mv_q8_2r, (self.n / 8, 1), 128;
                x.ptr, self.weight.ptr, self.affine.ptr, self.bias.ptr, y.ptr,
                self.k as u32, self.n as u32, flags
            );
        }
        if self.bits == 16 && self.n.is_multiple_of(8) && !use_step_offset {
            return cuda_launch!(
                s, p.flow_mv_f16_2r, (self.n / 8, 1), 128;
                x.ptr, self.weight.ptr, self.bias.ptr, y.ptr,
                self.k as u32, self.n as u32, u32::from(silu)
            );
        }
        cuda_launch!(
            s, p.flow_mv, (self.n.div_ceil(4), 1), 128;
            x.ptr, self.weight.ptr, self.affine.ptr, self.bias.ptr, y.ptr,
            step_state.ptr, u32::from(use_step_offset),
            self.k as u32, self.n as u32, self.bits | if silu { 256 } else { 0 }
        )
    }
}
