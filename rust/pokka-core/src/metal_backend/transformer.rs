use super::kernels::{Kernels, Linear, Pass};
use crate::{gpu_common, PokkaModel};
use metal::Buffer;

pub(super) struct Layer {
    pub(super) norm: Buffer,
    pub(super) post: Buffer,
    pub(super) ff_norm: Buffer,
    pub(super) ff_post: Buffer,
    pub(super) q: Buffer,
    pub(super) k: Buffer,
    pub(super) lambda: Buffer,
    pub(super) keys: Buffer,
    pub(super) values: Buffer,
    pub(super) qkv: Linear,
    pub(super) output: Linear,
    pub(super) up: Linear,
    pub(super) down: Linear,
}

pub(super) struct AlignTarget<'a> {
    pub buf: &'a Buffer,
    pub heads: &'a [(usize, usize)],
    pub text_start: usize,
    pub text_len: usize,
    pub step: usize,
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
    output_norm: Buffer,
    z: Option<Linear>,
    bos_before_voice: Buffer,
    embed_table: Buffer,
    embed_rows: usize,
    voice_staging: Buffer,
    id_staging: Buffer,
    pub(super) x: Buffer,
    pub(super) x2: Buffer,
    pub(super) norm: Buffer,
    pub(super) proj: Buffer,
    pub(super) first: Buffer,
    pub(super) attn: Buffer,
    pub(super) delta: Buffer,
    pub(super) mid: Buffer,
    pub(super) act: Buffer,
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
        let norm = |v: &Option<Vec<f32>>, size| {
            v.as_ref()
                .filter(|x| x.len() == size)
                .map(|x| g.data(x))
                .ok_or("unsupported normalization layout")
        };
        Ok(Layer {
            norm: g.data(&l.norm1),
            post: norm(&l.norm1_post, d)?,
            ff_norm: g.data(&l.norm2),
            ff_post: norm(&l.norm2_post, d)?,
            q: norm(&a.q_norm, 64)?,
            k: norm(&a.k_norm, 64)?,
            lambda: match &a.v_res_lam {
                Some(v) if v.len() == kv / 64 => g.data(v),
                None => g.data(&vec![0f32; kv / 64]),
                _ => return Err("invalid value residual".into()),
            },
            keys: g.scratch(cap * kv * 2),
            values: g.scratch(cap * kv * 2),
            qkv: matrix(&a.in_proj)?,
            output: matrix(&a.out_proj)?,
            up: matrix(&l.linear1)?,
            down: matrix(&l.linear2)?,
        })
    }

    pub fn new(g: &Kernels, m: &PokkaModel, cap: usize) -> Result<Self, String> {
        gpu_common::validate_transformer_layers(m, "Metal")?;
        let arch = &m.config.arch;
        let d = arch.d_model;
        let kv = arch.num_kv_heads * 64;
        let mut layers = Vec::with_capacity(m.transformer.layers.len());
        for l in &m.transformer.layers {
            layers.push(Self::upload_layer(g, l, d, kv, cap)?);
        }
        Self::finish(g, m, layers, cap)
    }

    /// Upload transformer weights while draining and freeing CPU layers and the
    /// embedding table immediately after each GPU buffer is populated.
    pub fn from_owned(g: &Kernels, m: &mut PokkaModel, cap: usize) -> Result<Self, String> {
        gpu_common::validate_transformer_layers(m, "Metal")?;
        let arch = &m.config.arch;
        let d = arch.d_model;
        let kv = arch.num_kv_heads * 64;
        let raw_layers = std::mem::take(&mut m.transformer.layers);
        let mut layers = Vec::with_capacity(raw_layers.len());
        for l in raw_layers {
            layers.push(Self::upload_layer(g, &l, d, kv, cap)?);
            // `l` drops here, returning each layer's CPU buffers before uploading the next.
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
            output_norm: g.data(&m.out_norm),
            z: m.z_proj.as_ref().map(matrix).transpose()?,
            bos_before_voice: g.half(&m.bos_before_voice),
            embed_table: g.data(&m.embed_weight),
            embed_rows: m.embed_rows,
            voice_staging: g.shared_bytes(cap * 32 * 2),
            id_staging: g.shared_bytes(cap * 4),
            x: buf(d),
            x2: g.scratch(d * 2),
            norm: buf(d),
            proj: buf(2 * (d + kv)),
            first: buf(kv),
            attn: buf(d),
            delta: buf(d),
            mid: buf(ff * 2),
            act: buf(ff),
        })
    }

    pub fn prefill(
        &self,
        g: &Kernels,
        ids: &[u32],
        voice: &[f32],
        count: usize,
    ) -> metal::CommandBuffer {
        let cmd = g.queue.new_command_buffer();
        let d4 = self.d / 4;
        let rows = 1 + count + ids.len();
        if count > 0 {
            let padded_elems = count.next_multiple_of(32) * 32;
            // SAFETY: single-stream engine; previous stream has completed before prefill.
            let dst = unsafe {
                std::slice::from_raw_parts_mut(
                    self.voice_staging.contents().cast::<u16>(),
                    padded_elems,
                )
            };
            gpu_common::f32_to_f16_bits(voice, &mut dst[..voice.len()]);
            dst[voice.len()..padded_elems].fill(0);
        }
        if !ids.is_empty() {
            // SAFETY: single-stream engine; previous stream has completed before prefill.
            let dst = unsafe {
                std::slice::from_raw_parts_mut(self.id_staging.contents().cast::<u32>(), ids.len())
            };
            dst.copy_from_slice(ids);
        }
        g.encode(cmd, |p| {
            if count > 0 {
                self.speaker
                    .apply(p, &self.voice_staging, &self.norm, count);
            }
            p.dispatch(
                &p.kernels.p().embed_gather,
                &[
                    &self.bos_before_voice,
                    &self.norm,
                    &self.embed_table,
                    &self.id_staging,
                    &self.x,
                ],
                &[
                    d4 as u32,
                    count as u32,
                    rows as u32,
                    (self.embed_rows - 1) as u32,
                ],
                d4.div_ceil(64),
                rows,
                64,
            );
            self.run(p, rows, 0, true, None);
        });
        cmd.commit();
        cmd.to_owned()
    }

    fn dispatch_align(
        &self,
        p: &Pass,
        layer_idx: usize,
        l: &Layer,
        slot: usize,
        align: &AlignTarget<'_>,
        written_any: &mut bool,
    ) {
        if align.text_len == 0 || align.heads.is_empty() {
            return;
        }
        let pipes = p.kernels.p();
        let inv_heads = 1.0f32 / align.heads.len() as f32;
        for &(hl, hh) in align.heads {
            if hl != layer_idx {
                continue;
            }
            let ap = [
                ((self.d as u32) << 16) | (self.kv as u32),
                ((slot as u32) << 16) | (self.cap as u32),
                ((self.rotary as u32) << 16) | (hh as u32),
                align.text_start as u32,
                align.text_len as u32,
                ((align.step as u32) << 1) | u32::from(*written_any),
                0.125f32.to_bits(),
                inv_heads.to_bits(),
            ];
            p.dispatch(
                &pipes.attend_align,
                &[&self.proj, &l.q, &l.keys, align.buf],
                &ap,
                1,
                1,
                256,
            );
            *written_any = true;
        }
    }

    fn run(
        &self,
        p: &Pass,
        rows: usize,
        slot: usize,
        prefix: bool,
        align: Option<&AlignTarget<'_>>,
    ) {
        let pipes = p.kernels.p();
        let d = self.d as u32;
        let rms_threads = self.d / 4;
        let mut align_written = false;
        let fuse_rms = !prefix
            && rows == 1
            && self.d <= 1024
            && self.layers.iter().all(|l| {
                l.qkv.bits == 8
                    && !l.qkv.has_bias
                    && l.qkv.n.is_multiple_of(16)
                    && l.up.bits == 8
                    && !l.up.has_bias
                    && (l.up.n / 2).is_multiple_of(8)
            });
        if fuse_rms {
            // Double-buffered residual state (x_cur <-> x_alt): eliminates all 2*L+1 inter-layer rms dispatches!
            let mut x_cur = &self.x;
            let mut x_alt = &self.x2;
            for (i, l) in self.layers.iter().enumerate() {
                if i == 0 {
                    l.qkv.apply_q8_rms(
                        p,
                        x_cur,
                        &self.delta,
                        &l.norm,
                        &l.norm,
                        x_alt,
                        &self.proj,
                        false,
                    );
                } else {
                    let prev_post = &self.layers[i - 1].ff_post;
                    l.qkv.apply_q8_rms(
                        p,
                        x_cur,
                        &self.delta,
                        prev_post,
                        &l.norm,
                        x_alt,
                        &self.proj,
                        true,
                    );
                    std::mem::swap(&mut x_cur, &mut x_alt);
                }
                let shape = [
                    d,
                    self.kv as u32,
                    slot as u32,
                    0,
                    self.cap as u32,
                    self.rotary as u32,
                    i as u32,
                    0.125f32.to_bits(),
                ];
                p.dispatch(
                    &pipes.attend_decode,
                    &[
                        &self.proj,
                        &l.q,
                        &l.k,
                        &l.lambda,
                        &self.first,
                        &l.keys,
                        &l.values,
                        &self.attn,
                    ],
                    &shape,
                    self.d / 64,
                    1,
                    256,
                );
                if let Some(a) = align {
                    self.dispatch_align(p, i, l, slot, a, &mut align_written);
                }
                l.output.apply(p, &self.attn, &self.delta, 1);
                l.up.apply_q8_swiglu_rms(
                    p,
                    x_cur,
                    &self.delta,
                    &l.post,
                    &l.ff_norm,
                    x_alt,
                    &self.act,
                );
                std::mem::swap(&mut x_cur, &mut x_alt);
                l.down.apply(p, &self.act, &self.delta, 1);
            }
            let last_post = &self.layers.last().unwrap().ff_post;
            p.dispatch(
                &pipes.rms,
                &[x_cur, &self.delta, last_post, &self.output_norm, &self.norm],
                &[d, 1],
                1,
                1,
                rms_threads,
            );
            return;
        }
        let first = &self.layers[0].norm;
        p.dispatch(
            &pipes.rms,
            &[&self.x, &self.delta, first, first, &self.norm],
            &[d, 0],
            rows,
            1,
            rms_threads,
        );
        for (i, l) in self.layers.iter().enumerate() {
            l.qkv.apply(p, &self.norm, &self.proj, rows);
            let shape = [
                d,
                self.kv as u32,
                slot as u32,
                if prefix { rows as u32 } else { 0 },
                self.cap as u32,
                self.rotary as u32,
                i as u32,
                0.125f32.to_bits(),
            ];
            if !prefix && rows == 1 {
                // Fused kv_write + decode attention (eliminates kv_write dispatch & barrier).
                p.dispatch(
                    &pipes.attend_decode,
                    &[
                        &self.proj,
                        &l.q,
                        &l.k,
                        &l.lambda,
                        &self.first,
                        &l.keys,
                        &l.values,
                        &self.attn,
                    ],
                    &shape,
                    self.d / 64,
                    1,
                    256,
                );
                if let Some(a) = align {
                    self.dispatch_align(p, i, l, slot, a, &mut align_written);
                }
            } else {
                p.dispatch(
                    &pipes.kv_write,
                    &[&self.proj, &l.k, &l.lambda, &self.first, &l.keys, &l.values],
                    &shape,
                    self.kv / 64,
                    rows,
                    32,
                );
                // Prefix outputs are discarded. Only its final layer's K/V matter.
                if prefix && i + 1 == self.layers.len() {
                    break;
                }
                if prefix && rows >= 4 {
                    p.dispatch(
                        &pipes.attend_prefill,
                        &[&self.proj, &l.q, &l.keys, &l.values, &self.attn],
                        &shape,
                        self.d / 64,
                        rows.div_ceil(4),
                        256,
                    );
                } else {
                    p.dispatch(
                        &pipes.attend,
                        &[&self.proj, &l.q, &l.keys, &l.values, &self.attn],
                        &shape,
                        self.d / 64,
                        rows,
                        256,
                    );
                }
            }
            l.output.apply(p, &self.attn, &self.delta, rows);
            p.dispatch(
                &pipes.rms,
                &[&self.x, &self.delta, &l.post, &l.ff_norm, &self.norm],
                &[d, 1],
                rows,
                1,
                rms_threads,
            );
            if rows == 1 && l.up.apply_swiglu(p, &self.norm, &self.act) {
                // Fused gate+up + SwiGLU directly into self.act.
            } else if rows >= 4 && l.up.apply_q8_swiglu_prefill(p, &self.norm, &self.act, rows) {
                // Fused prefill Q8 gate+up + SwiGLU directly into self.act!
            } else {
                l.up.apply(p, &self.norm, &self.mid, rows);
                p.dispatch(
                    &pipes.swiglu,
                    &[&self.mid, &self.act],
                    &[(self.ff / 4) as u32],
                    self.ff.div_ceil(256),
                    rows,
                    64,
                );
            }
            l.down.apply(p, &self.act, &self.delta, rows);
            let next = self
                .layers
                .get(i + 1)
                .map_or(&self.output_norm, |l| &l.norm);
            p.dispatch(
                &pipes.rms,
                &[&self.x, &self.delta, &l.ff_post, next, &self.norm],
                &[d, 1],
                rows,
                1,
                rms_threads,
            );
        }
    }

    /// Run one autoregressive transformer step and return the half-precision
    /// conditioning buffer (`cond_dim` elements) for FlowNet & EOS.
    #[allow(dead_code)]
    pub fn step(&self, p: &Pass, slot: usize, prev: &Buffer) -> &Buffer {
        self.step_with_align(p, slot, prev, None)
    }

    pub fn step_with_align(
        &self,
        p: &Pass,
        slot: usize,
        prev: &Buffer,
        align: Option<&AlignTarget<'_>>,
    ) -> &Buffer {
        self.input.apply(p, prev, &self.x, 1);
        self.run(p, 1, slot, false, align);
        if let Some(proj) = &self.z {
            proj.apply(p, &self.norm, &self.delta, 1);
            &self.delta
        } else {
            &self.norm
        }
    }
}
