use super::driver::{CudaStream, DeviceBuffer, PinnedBuffer};
use super::kernels::{Kernels, Linear};
use crate::{cuda_launch, gpu_common, PokkaModel};

pub(super) struct Layer {
    pub(super) norm: DeviceBuffer,
    pub(super) post: DeviceBuffer,
    pub(super) ff_norm: DeviceBuffer,
    pub(super) ff_post: DeviceBuffer,
    pub(super) q: DeviceBuffer,
    pub(super) k: DeviceBuffer,
    pub(super) lambda: DeviceBuffer,
    pub(super) keys: DeviceBuffer,
    pub(super) values: DeviceBuffer,
    pub(super) qkv: Linear,
    pub(super) output: Linear,
    pub(super) up: Linear,
    pub(super) down: Linear,
}

pub(super) struct AlignTarget<'a> {
    pub buf: &'a DeviceBuffer,
    pub heads: &'a [(usize, usize)],
    pub text_start: usize,
    pub text_len: usize,
}

pub(super) struct Transformer {
    pub(super) layers: Vec<Layer>,
    pub(super) d: usize,
    pub(super) kv: usize,
    pub(super) ff: usize,
    pub(super) cap: usize,
    pub(super) rotary: usize,
    speaker: Linear,
    input: Linear,
    output_norm: DeviceBuffer,
    z: Option<Linear>,
    bos_before_voice: DeviceBuffer,
    embed_table: DeviceBuffer,
    embed_rows: usize,
    voice_host: PinnedBuffer<u16>,
    voice_dev: DeviceBuffer,
    id_host: PinnedBuffer<u32>,
    id_dev: DeviceBuffer,
    pub(super) x: DeviceBuffer,
    pub(super) x2: DeviceBuffer,
    pub(super) norm: DeviceBuffer,
    pub(super) proj: DeviceBuffer,
    pub(super) first: DeviceBuffer,
    pub(super) attn: DeviceBuffer,
    pub(super) delta: DeviceBuffer,
    pub(super) mid: DeviceBuffer,
    pub(super) act: DeviceBuffer,
}

impl Transformer {
    fn upload_layer(
        g: &Kernels,
        l: &crate::transformer::V4TransformerLayer,
        d: usize,
        kv: usize,
        cap: usize,
    ) -> Result<Layer, String> {
        let a = &l.self_attn;
        let matrix = |lin| Linear::new(g, lin, false);
        let norm = |v: &Option<Vec<f32>>, size| -> Result<DeviceBuffer, String> {
            match v.as_ref().filter(|x| x.len() == size) {
                Some(x) => g.data(x),
                None => Err("unsupported normalization layout".into()),
            }
        };
        Ok(Layer {
            norm: g.data(&l.norm1)?,
            post: norm(&l.norm1_post, d)?,
            ff_norm: g.data(&l.norm2)?,
            ff_post: norm(&l.norm2_post, d)?,
            q: norm(&a.q_norm, 64)?,
            k: norm(&a.k_norm, 64)?,
            lambda: match &a.v_res_lam {
                Some(v) if v.len() == kv / 64 => g.data(v)?,
                None => g.data(&vec![0f32; kv / 64])?,
                _ => return Err("invalid value residual".into()),
            },
            keys: g.scratch(cap * kv * 2)?,
            values: g.scratch(cap * kv * 2)?,
            qkv: matrix(&a.in_proj)?,
            output: matrix(&a.out_proj)?,
            up: matrix(&l.linear1)?,
            down: matrix(&l.linear2)?,
        })
    }

    pub fn new(g: &Kernels, m: &PokkaModel, cap: usize) -> Result<Self, String> {
        gpu_common::validate_transformer_layers(m, "CUDA")?;
        let arch = &m.config.arch;
        let d = arch.d_model;
        let kv = arch.num_kv_heads * 64;
        let mut layers = Vec::with_capacity(m.transformer.layers.len());
        for l in &m.transformer.layers {
            layers.push(Self::upload_layer(g, l, d, kv, cap)?);
        }
        Self::finish(g, m, layers, cap)
    }

    pub fn from_owned(g: &Kernels, m: &mut PokkaModel, cap: usize) -> Result<Self, String> {
        gpu_common::validate_transformer_layers(m, "CUDA")?;
        let arch = &m.config.arch;
        let d = arch.d_model;
        let kv = arch.num_kv_heads * 64;
        let raw_layers = std::mem::take(&mut m.transformer.layers);
        let mut layers = Vec::with_capacity(raw_layers.len());
        for l in raw_layers {
            layers.push(Self::upload_layer(g, &l, d, kv, cap)?);
        }
        let out = Self::finish(g, m, layers, cap)?;
        m.embed_weight = Vec::new();
        Ok(out)
    }

    fn finish(g: &Kernels, m: &PokkaModel, layers: Vec<Layer>, cap: usize) -> Result<Self, String> {
        let arch = &m.config.arch;
        let d = arch.d_model;
        let kv = arch.num_kv_heads * 64;
        let ff = arch.dim_feedforward;
        let matrix = |lin| Linear::new(g, lin, false);
        let buf = |width| g.scratch(cap * width * 2);
        Ok(Self {
            layers,
            d,
            kv,
            ff,
            cap,
            rotary: arch.rope_dims(),
            speaker: matrix(&m.speaker_proj)?,
            input: matrix(&m.input_linear)?,
            output_norm: g.data(&m.out_norm)?,
            z: m.z_proj.as_ref().map(matrix).transpose()?,
            bos_before_voice: g.half(&m.bos_before_voice)?,
            embed_table: g.data(&m.embed_weight)?,
            embed_rows: m.embed_rows,
            voice_host: PinnedBuffer::alloc(&g.ctx, cap * 32)?,
            voice_dev: g.scratch(cap * 32 * 2)?,
            id_host: PinnedBuffer::alloc(&g.ctx, cap)?,
            id_dev: g.scratch(cap * 4)?,
            x: buf(d)?,
            x2: g.scratch(d * 2)?,
            norm: buf(d)?,
            proj: buf(2 * (d + kv))?,
            first: buf(kv)?,
            attn: buf(d)?,
            delta: buf(d)?,
            mid: buf(ff * 2)?,
            act: buf(ff)?,
        })
    }

    pub fn prefill(
        &mut self,
        g: &Kernels,
        s: &CudaStream,
        ids: &[u32],
        voice: &[f32],
        count: usize,
    ) -> Result<(), String> {
        let d4 = self.d / 4;
        let rows = 1 + count + ids.len();
        if count > 0 {
            let padded_elems = count.next_multiple_of(32) * 32;
            let dst = &mut self.voice_host.as_mut_slice()[..padded_elems];
            gpu_common::f32_to_f16_bits(voice, &mut dst[..voice.len()]);
            dst[voice.len()..padded_elems].fill(0);
            self.voice_dev
                .copy_from_host_async(self.voice_host.as_bytes(padded_elems), s)?;
        }
        if !ids.is_empty() {
            self.id_host.as_mut_slice()[..ids.len()].copy_from_slice(ids);
            self.id_dev
                .copy_from_host_async(self.id_host.as_bytes(ids.len()), s)?;
        }
        if count > 0 {
            self.speaker.apply(g, s, &self.voice_dev, &self.norm, count)?;
        }
        cuda_launch!(
            s, g.p().embed_gather, (d4.div_ceil(64), rows), 64;
            self.bos_before_voice.ptr, self.norm.ptr, self.embed_table.ptr, self.id_dev.ptr, self.x.ptr,
            d4 as u32, count as u32, rows as u32, (self.embed_rows - 1) as u32
        )?;
        self.run(g, s, rows, 0, true, None, None)
    }

    fn dispatch_align(
        &self,
        g: &Kernels,
        s: &CudaStream,
        layer_idx: usize,
        l: &Layer,
        state: &DeviceBuffer,
        align: &AlignTarget<'_>,
        written_any: &mut bool,
    ) -> Result<(), String> {
        if align.text_len == 0 || align.heads.is_empty() {
            return Ok(());
        }
        let p = g.p();
        let inv_heads = 1.0f32 / align.heads.len() as f32;
        for &(hl, hh) in align.heads {
            if hl != layer_idx {
                continue;
            }
            cuda_launch!(
                s, p.attend_align, (1, 1), 256;
                self.proj.ptr, l.q.ptr, l.keys.ptr, align.buf.ptr, state.ptr,
                self.d as u32, self.kv as u32, self.cap as u32, self.rotary as u32,
                hh as u32, align.text_start as u32, align.text_len as u32,
                u32::from(*written_any), 0.125f32, inv_heads
            )?;
            *written_any = true;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        g: &Kernels,
        s: &CudaStream,
        rows: usize,
        slot: usize,
        prefix: bool,
        step_state: Option<&DeviceBuffer>,
        align: Option<&AlignTarget<'_>>,
    ) -> Result<(), String> {
        let p = g.p();
        let d = self.d as u32;
        let rms_threads = self.d / 4;
        let mut align_written = false;
        let fuse_rms = !prefix
            && rows == 1
            && self.d <= 1024
            && step_state.is_some()
            && self.layers.iter().all(|l| {
                l.qkv.bits == 8
                    && !l.qkv.has_bias
                    && l.qkv.n.is_multiple_of(16)
                    && l.up.bits == 8
                    && !l.up.has_bias
                    && (l.up.n / 2).is_multiple_of(8)
            });

        if fuse_rms {
            let state = step_state.unwrap();
            let mut x_cur = &self.x;
            let mut x_alt = &self.x2;
            for (i, l) in self.layers.iter().enumerate() {
                if i == 0 {
                    l.qkv.apply_q8_rms(
                        g,
                        s,
                        x_cur,
                        &self.delta,
                        &l.norm,
                        &l.norm,
                        x_alt,
                        &self.proj,
                        false,
                    )?;
                } else {
                    let prev_post = &self.layers[i - 1].ff_post;
                    l.qkv.apply_q8_rms(
                        g,
                        s,
                        x_cur,
                        &self.delta,
                        prev_post,
                        &l.norm,
                        x_alt,
                        &self.proj,
                        true,
                    )?;
                    std::mem::swap(&mut x_cur, &mut x_alt);
                }
                cuda_launch!(
                    s, p.attend_decode, (self.d / 64, 1), 256;
                    self.proj.ptr, l.q.ptr, l.k.ptr, l.lambda.ptr, self.first.ptr,
                    l.keys.ptr, l.values.ptr, self.attn.ptr, state.ptr,
                    d, self.kv as u32, self.cap as u32, self.rotary as u32, i as u32, 0.125f32
                )?;
                if let Some(a) = align {
                    self.dispatch_align(g, s, i, l, state, a, &mut align_written)?;
                }
                l.output.apply(g, s, &self.attn, &self.delta, 1)?;
                l.up.apply_q8_swiglu_rms(
                    g,
                    s,
                    x_cur,
                    &self.delta,
                    &l.post,
                    &l.ff_norm,
                    x_alt,
                    &self.act,
                )?;
                std::mem::swap(&mut x_cur, &mut x_alt);
                l.down.apply(g, s, &self.act, &self.delta, 1)?;
            }
            let last_post = &self.layers.last().unwrap().ff_post;
            cuda_launch!(
                s, p.rms, (1, 1), rms_threads;
                x_cur.ptr, self.delta.ptr, last_post.ptr, self.output_norm.ptr, self.norm.ptr,
                d, 1u32
            )?;
            return Ok(());
        }

        let first = &self.layers[0].norm;
        cuda_launch!(
            s, p.rms, (rows, 1), rms_threads;
            self.x.ptr, self.delta.ptr, first.ptr, first.ptr, self.norm.ptr,
            d, 0u32
        )?;
        for (i, l) in self.layers.iter().enumerate() {
            l.qkv.apply(g, s, &self.norm, &self.proj, rows)?;
            if !prefix && rows == 1 {
                let state = step_state.expect("step_state required for decode");
                cuda_launch!(
                    s, p.attend_decode, (self.d / 64, 1), 256;
                    self.proj.ptr, l.q.ptr, l.k.ptr, l.lambda.ptr, self.first.ptr,
                    l.keys.ptr, l.values.ptr, self.attn.ptr, state.ptr,
                    d, self.kv as u32, self.cap as u32, self.rotary as u32, i as u32, 0.125f32
                )?;
                if let Some(a) = align {
                    self.dispatch_align(g, s, i, l, state, a, &mut align_written)?;
                }
            } else {
                cuda_launch!(
                    s, p.kv_write, (self.kv / 64, rows), 32;
                    self.proj.ptr, l.k.ptr, l.lambda.ptr, self.first.ptr, l.keys.ptr, l.values.ptr,
                    d, self.kv as u32, slot as u32, self.cap as u32, self.rotary as u32, i as u32
                )?;
                if prefix && i + 1 == self.layers.len() {
                    break;
                }
                if prefix && rows >= 4 {
                    cuda_launch!(
                        s, p.attend_prefill, (self.d / 64, rows.div_ceil(4)), 256;
                        self.proj.ptr, l.q.ptr, l.keys.ptr, l.values.ptr, self.attn.ptr,
                        d, self.kv as u32, slot as u32, rows as u32,
                        self.cap as u32, self.rotary as u32, 0.125f32
                    )?;
                } else {
                    cuda_launch!(
                        s, p.attend, (self.d / 64, rows), 256;
                        self.proj.ptr, l.q.ptr, l.keys.ptr, l.values.ptr, self.attn.ptr,
                        d, self.kv as u32, slot as u32, if prefix { rows as u32 } else { 0u32 },
                        self.cap as u32, self.rotary as u32, 0.125f32
                    )?;
                }
            }
            l.output.apply(g, s, &self.attn, &self.delta, rows)?;
            cuda_launch!(
                s, p.rms, (rows, 1), rms_threads;
                self.x.ptr, self.delta.ptr, l.post.ptr, l.ff_norm.ptr, self.norm.ptr,
                d, 1u32
            )?;
            if rows == 1 && l.up.apply_swiglu(g, s, &self.norm, &self.act)? {
                // fused decode SwiGLU
            } else if rows >= 4 && l.up.apply_q8_swiglu_prefill(g, s, &self.norm, &self.act, rows)?
            {
                // fused prefill Q8 SwiGLU
            } else {
                l.up.apply(g, s, &self.norm, &self.mid, rows)?;
                cuda_launch!(
                    s, p.swiglu, (self.ff.div_ceil(256), rows), 64;
                    self.mid.ptr, self.act.ptr, (self.ff / 4) as u32
                )?;
            }
            l.down.apply(g, s, &self.act, &self.delta, rows)?;
            let next = self
                .layers
                .get(i + 1)
                .map_or(&self.output_norm, |l| &l.norm);
            cuda_launch!(
                s, p.rms, (rows, 1), rms_threads;
                self.x.ptr, self.delta.ptr, l.ff_post.ptr, next.ptr, self.norm.ptr,
                d, 1u32
            )?;
        }
        Ok(())
    }

    pub fn step<'a>(
        &'a self,
        g: &Kernels,
        s: &CudaStream,
        prev: &DeviceBuffer,
        step_state: &DeviceBuffer,
    ) -> Result<&'a DeviceBuffer, String> {
        self.step_with_align(g, s, prev, step_state, None)
    }

    pub fn step_with_align<'a>(
        &'a self,
        g: &Kernels,
        s: &CudaStream,
        prev: &DeviceBuffer,
        step_state: &DeviceBuffer,
        align: Option<&AlignTarget<'_>>,
    ) -> Result<&'a DeviceBuffer, String> {
        self.input.apply(g, s, prev, &self.x, 1)?;
        self.run(g, s, 1, 0, false, Some(step_state), align)?;
        if let Some(proj) = &self.z {
            proj.apply(g, s, &self.norm, &self.delta, 1)?;
            Ok(&self.delta)
        } else {
            Ok(&self.norm)
        }
    }
}
