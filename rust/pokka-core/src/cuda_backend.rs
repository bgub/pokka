//! Native NVIDIA CUDA streaming inference for the Pokka 1.0 model layouts.
//!
//! Zero build-time CUDA Toolkit dependency and zero runtime NVRTC/cuBLAS/cudart dependency:
//! loads `libcuda.so.1` (Linux) / `nvcuda.dll` (Windows) dynamically and JIT-compiles
//! embedded `sm_75` PTX across Turing, Ampere, Ada, Hopper, and Blackwell GPUs.

mod driver;
mod flow;
pub(crate) mod kernels;
mod mimi;
pub(crate) use mimi::MimiCudaEncoder;
mod transformer;
mod vocos;

use crate::gpu_common;
use crate::{cuda_launch, model::SimpleRng, GenParams, GenStats, PokkaModel};
use driver::{CudaEvent, CudaGraphExec, CudaStream, DeviceBuffer, PinnedBuffer};
use kernels::Kernels;
use std::ops::Range;
use std::time::Instant;

const MAX_BATCH: usize = 8;
const FRAME: usize = 1920;

struct OutputSlot {
    pcm_dev: DeviceBuffer,
    pcm_host: PinnedBuffer<f32>,
    eos_host: PinnedBuffer<f32>,
    decode_start: CudaEvent,
    decode_end: CudaEvent,
    decode_done: CudaEvent,
    vocos_start: CudaEvent,
    vocos_end: CudaEvent,
    audio_done: CudaEvent,
}

impl OutputSlot {
    fn new(g: &Kernels) -> Result<Self, String> {
        Ok(Self {
            pcm_dev: g.scratch(MAX_BATCH * FRAME * 4)?,
            pcm_host: PinnedBuffer::alloc(&g.ctx, MAX_BATCH * FRAME)?,
            eos_host: PinnedBuffer::alloc(&g.ctx, MAX_BATCH)?,
            decode_start: CudaEvent::new(&g.ctx, true)?,
            decode_end: CudaEvent::new(&g.ctx, true)?,
            decode_done: CudaEvent::new(&g.ctx, false)?,
            vocos_start: CudaEvent::new(&g.ctx, true)?,
            vocos_end: CudaEvent::new(&g.ctx, true)?,
            audio_done: CudaEvent::new(&g.ctx, false)?,
        })
    }
}

struct EngineResources {
    decode_stream: CudaStream,
    audio_stream: CudaStream,
    prefill_start: CudaEvent,
    prefill_end: CudaEvent,
    step_state: DeviceBuffer,
    latents: DeviceBuffer,
    noise_host: PinnedBuffer<f32>,
    noise_dev: DeviceBuffer,
    prev_host: PinnedBuffer<u16>,
    prev_dev: DeviceBuffer,
    eos_dev: DeviceBuffer,
    outputs: [OutputSlot; 2],
}

impl EngineResources {
    fn new(g: &Kernels, capacity: usize) -> Result<Self, String> {
        Ok(Self {
            decode_stream: CudaStream::new(&g.ctx)?,
            audio_stream: CudaStream::new(&g.ctx)?,
            prefill_start: CudaEvent::new(&g.ctx, true)?,
            prefill_end: CudaEvent::new(&g.ctx, true)?,
            step_state: g.scratch(16)?,
            latents: g.scratch(capacity * 32 * 4)?,
            noise_host: PinnedBuffer::alloc(&g.ctx, capacity * 32)?,
            noise_dev: g.scratch(capacity * 32 * 4)?,
            prev_host: PinnedBuffer::alloc(&g.ctx, 32)?,
            prev_dev: g.scratch(32 * 2)?,
            eos_dev: g.scratch(capacity * 4)?,
            outputs: [OutputSlot::new(g)?, OutputSlot::new(g)?],
        })
    }
}

struct Batch {
    start: usize,
    end: usize,
    index: usize,
    samples: usize,
}

/// A reusable, single-stream NVIDIA CUDA engine. Weights are uploaded once and the
/// autoregressive decode+flow step is captured into a reusable CUDA Graph.
pub struct CudaEngine {
    bos_emb: Vec<f32>,
    g: Kernels,
    res: EngineResources,
    capacity: usize,
    transformer: transformer::Transformer,
    flow: flow::Flow,
    vocos: vocos::Vocos,
    step_graph: Option<CudaGraphExec>,
    align_buf: Option<(DeviceBuffer, [PinnedBuffer<f32>; 2], usize, usize)>,
}

type CudaAlignCfg<'a> = (&'a [(usize, usize)], usize, usize);

impl CudaEngine {
    fn init_shared(
        model: &PokkaModel,
        capacity: usize,
    ) -> Result<(Kernels, EngineResources, flow::Flow, vocos::Vocos), String> {
        gpu_common::validate_model(model, capacity, "CUDA")?;
        let g = Kernels::new()?;
        let res = EngineResources::new(&g, capacity)?;
        let flow = flow::Flow::new(&g, model)?;
        let vocos = vocos::Vocos::new(&g, model)?;
        Ok((g, res, flow, vocos))
    }

    fn assemble(
        g: Kernels,
        res: EngineResources,
        bos_emb: Vec<f32>,
        capacity: usize,
        transformer: transformer::Transformer,
        flow: flow::Flow,
        vocos: vocos::Vocos,
    ) -> Self {
        let step_graph = res
            .decode_stream
            .capture_graph(|s| {
                let z = transformer.step(&g, s, &res.prev_dev, &res.step_state)?;
                flow.step(
                    &g,
                    s,
                    &res.step_state,
                    z,
                    &res.noise_dev,
                    &res.prev_dev,
                    &res.latents,
                    &res.eos_dev,
                )?;
                cuda_launch!(s, g.p().advance_step_state, (1, 1), 1; res.step_state.ptr)?;
                Ok(())
            })
            .ok()
            .flatten();
        Self {
            bos_emb,
            g,
            res,
            capacity,
            transformer,
            flow,
            vocos,
            step_graph,
            align_buf: None,
        }
    }

    pub fn new(model: &PokkaModel, capacity: usize) -> Result<Self, String> {
        let (g, res, flow, vocos) = Self::init_shared(model, capacity)?;
        let transformer = transformer::Transformer::new(&g, model, capacity.next_multiple_of(32))?;
        Ok(Self::assemble(
            g,
            res,
            model.bos_emb.clone(),
            capacity,
            transformer,
            flow,
            vocos,
        ))
    }

    /// Consume a CPU `PokkaModel`, freeing CPU transformer layers and embeddings
    /// progressively as they are uploaded to CUDA VRAM to minimize peak and steady-state RAM.
    pub fn from_owned(
        mut model: Box<PokkaModel>,
        capacity: usize,
    ) -> Result<Self, (Box<PokkaModel>, String)> {
        let (g, res, flow, vocos) = match Self::init_shared(&model, capacity) {
            Ok(v) => v,
            Err(e) => return Err((model, e)),
        };
        let bos_emb = model.bos_emb.clone();
        let transformer = match transformer::Transformer::from_owned(
            &g,
            &mut model,
            capacity.next_multiple_of(32),
        ) {
            Ok(t) => t,
            Err(e) => return Err((model, e)),
        };
        drop(model);
        Ok(Self::assemble(
            g,
            res,
            bos_emb,
            capacity,
            transformer,
            flow,
            vocos,
        ))
    }

    pub fn device_name(&self) -> &str {
        &self.g.ctx.device_name
    }

    fn launch_step(&self, align: Option<CudaAlignCfg<'_>>) -> Result<(), String> {
        if align.is_none() {
            if let Some(graph) = &self.step_graph {
                return graph.launch(&self.res.decode_stream);
            }
        }
        let s = &self.res.decode_stream;
        let target = align.and_then(|(heads, text_start, text_len)| {
            self.align_buf
                .as_ref()
                .map(|(dev, _, _, _)| transformer::AlignTarget {
                    buf: dev,
                    heads,
                    text_start,
                    text_len,
                })
        });
        let z = self.transformer.step_with_align(
            &self.g,
            s,
            &self.res.prev_dev,
            &self.res.step_state,
            target.as_ref(),
        )?;
        self.flow.step(
            &self.g,
            s,
            &self.res.step_state,
            z,
            &self.res.noise_dev,
            &self.res.prev_dev,
            &self.res.latents,
            &self.res.eos_dev,
        )?;
        cuda_launch!(s, self.g.p().advance_step_state, (1, 1), 1; self.res.step_state.ptr)
    }

    fn upload_noise_range(
        &mut self,
        range: Range<usize>,
        rng: &mut SimpleRng,
        std_dev: f32,
        noise_override: Option<&[f32]>,
    ) -> Result<(), String> {
        if range.is_empty() {
            return Ok(());
        }
        let dst = self.res.noise_host.as_mut_slice();
        gpu_common::fill_noise_range(dst, range.clone(), rng, std_dev, noise_override);
        let elem_range = (range.start * 32)..(range.end * 32);
        self.res.noise_dev.copy_from_host_offset_async(
            elem_range.start * 4,
            self.res.noise_host.byte_slice(elem_range),
            &self.res.decode_stream,
        )
    }

    fn submit_batch(
        &mut self,
        start: usize,
        end: usize,
        index: usize,
        prefix: usize,
        align: Option<CudaAlignCfg<'_>>,
    ) -> Result<Batch, String> {
        cuda_launch!(
            &self.res.decode_stream,
            self.g.p().set_step_state,
            (1, 1),
            1;
            self.res.step_state.ptr,
            (prefix + start) as u32,
            start as u32
        )?;
        self.res.outputs[index]
            .decode_start
            .record(&self.res.decode_stream)?;
        for _ in start..end {
            self.launch_step(align)?;
        }
        self.res.outputs[index]
            .decode_end
            .record(&self.res.decode_stream)?;
        let n_steps = end - start;
        self.res.eos_dev.copy_to_host_async(
            start * 4,
            self.res.outputs[index].eos_host.as_bytes_mut(n_steps),
            &self.res.decode_stream,
        )?;
        if let Some((_, _, text_len)) = align {
            if let Some((dev, host_slots, _, _)) = self.align_buf.as_mut() {
                dev.copy_to_host_async(
                    start * text_len * 4,
                    host_slots[index].as_bytes_mut(n_steps * text_len),
                    &self.res.decode_stream,
                )?;
            }
        }
        self.res.outputs[index]
            .decode_done
            .record(&self.res.decode_stream)?;

        self.res
            .audio_stream
            .wait_event(&self.res.outputs[index].decode_done)?;
        self.res.outputs[index]
            .vocos_start
            .record(&self.res.audio_stream)?;
        let samples = self.vocos.encode(
            &self.g,
            &self.res.audio_stream,
            &self.res.latents,
            start,
            end,
            false,
            &self.res.outputs[index].pcm_dev,
        )?;
        self.res.outputs[index]
            .vocos_end
            .record(&self.res.audio_stream)?;
        if samples > 0 {
            self.res.outputs[index].pcm_dev.copy_to_host_async(
                0,
                self.res.outputs[index].pcm_host.as_bytes_mut(samples),
                &self.res.audio_stream,
            )?;
        }
        self.res.outputs[index]
            .audio_done
            .record(&self.res.audio_stream)?;

        Ok(Batch {
            start,
            end,
            index,
            samples,
        })
    }

    /// Generate PCM for a tokenized sentence.
    pub fn stream_tokens(
        &mut self,
        ids: &[u32],
        voice: &[f32],
        voice_frames: usize,
        params: &GenParams,
        noise_override: Option<&[f32]>,
        mut emit: impl FnMut(&[f32]),
    ) -> Result<GenStats, String> {
        self.stream_until(ids, voice, voice_frames, params, noise_override, |pcm| {
            emit(pcm);
            true
        })
    }

    pub fn stream_until(
        &mut self,
        ids: &[u32],
        voice: &[f32],
        voice_frames: usize,
        params: &GenParams,
        noise_override: Option<&[f32]>,
        emit: impl FnMut(&[f32]) -> bool,
    ) -> Result<GenStats, String> {
        self.stream_until_with_attn(ids, voice, voice_frames, params, noise_override, None, emit)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn stream_until_with_attn(
        &mut self,
        ids: &[u32],
        voice: &[f32],
        voice_frames: usize,
        params: &GenParams,
        noise_override: Option<&[f32]>,
        mut attn_cap: Option<&mut crate::align::AttentionCapture>,
        mut emit: impl FnMut(&[f32]) -> bool,
    ) -> Result<GenStats, String> {
        if voice_frames >= self.capacity
            || voice.len() != voice_frames * 32
            || ids.len() + 1 >= self.capacity - voice_frames
        {
            return Err("invalid CUDA prefix or voice length".into());
        }
        self.g.ctx.make_current()?;

        let start_wall = Instant::now();
        let prefix = 1 + ids.len() + voice_frames;
        let mut limit = params.max_steps.min(self.capacity - prefix);
        let mut stats = GenStats::default();
        if limit == 0 {
            return Ok(stats);
        }

        let align_heads = attn_cap
            .as_deref()
            .filter(|_| !ids.is_empty())
            .and_then(|cap| cap.selected_heads().map(<[_]>::to_vec));
        if align_heads.is_some() {
            let need_dev = limit * ids.len();
            let need_host = MAX_BATCH * ids.len();
            let need_alloc = self
                .align_buf
                .as_ref()
                .is_none_or(|(_, _, dc, hc)| *dc < need_dev || *hc < need_host);
            if need_alloc {
                let dev_cap = need_dev.next_multiple_of(4096);
                let host_cap = need_host.next_multiple_of(1024);
                let dev = self.g.scratch(dev_cap * 4)?;
                let h0 = PinnedBuffer::alloc(&self.g.ctx, host_cap)?;
                let h1 = PinnedBuffer::alloc(&self.g.ctx, host_cap)?;
                self.align_buf = Some((dev, [h0, h1], dev_cap, host_cap));
            }
        }
        let align_cfg = align_heads
            .as_deref()
            .map(|heads| (heads, 1 + voice_frames, ids.len()));

        self.res.prefill_start.record(&self.res.decode_stream)?;
        self.transformer
            .prefill(&self.g, &self.res.decode_stream, ids, voice, voice_frames)?;
        self.res.prefill_end.record(&self.res.decode_stream)?;

        let mut rng = SimpleRng::new(params.seed);
        let std_dev = params.temp.max(0.).sqrt();
        let first_end = 3.min(limit);
        self.upload_noise_range(0..first_end, &mut rng, std_dev, noise_override)?;
        gpu_common::f32_to_f16_bits(&self.bos_emb, &mut self.res.prev_host.as_mut_slice()[..32]);
        self.res
            .prev_dev
            .copy_from_host_async(self.res.prev_host.as_bytes(32), &self.res.decode_stream)?;

        let mut batch = self.submit_batch(0, first_end, 0, prefix, align_cfg)?;
        self.upload_noise_range(first_end..limit, &mut rng, std_dev, noise_override)?;

        let chunk = params.chunk_frames.clamp(1, MAX_BATCH);
        let max_onset_step = first_end + 8;
        let mut speech_started = false;
        let mut decode_ms = 0.0;
        let mut vocos_ms = 0.0;

        loop {
            self.res.outputs[batch.index].decode_done.synchronize()?;
            if batch.start == 0 {
                stats.prefill_ms =
                    CudaEvent::elapsed_ms(&self.res.prefill_start, &self.res.prefill_end)?;
            }
            decode_ms += CudaEvent::elapsed_ms(
                &self.res.outputs[batch.index].decode_start,
                &self.res.outputs[batch.index].decode_end,
            )?;

            let n_steps = batch.end - batch.start;
            gpu_common::update_eos_limit(
                &self.res.outputs[batch.index].eos_host.as_slice()[..n_steps],
                batch.start,
                params,
                &mut limit,
            );
            if let (Some(cap), Some((_, _, tl))) = (attn_cap.as_deref_mut(), align_cfg) {
                let valid_end = batch.end.min(limit);
                if valid_end > batch.start {
                    if let Some((_, host_slots, _, _)) = &self.align_buf {
                        let rows = &host_slots[batch.index].as_slice()
                            [..(valid_end - batch.start) * tl];
                        cap.push_rows(rows);
                    }
                }
            }

            let cur_chunk = if !speech_started && batch.end < max_onset_step {
                1
            } else {
                chunk
            };
            let next = if batch.end < limit {
                let next_end = (batch.end + cur_chunk).min(limit);
                Some(self.submit_batch(batch.end, next_end, batch.index ^ 1, prefix, align_cfg)?)
            } else {
                None
            };

            self.res.outputs[batch.index].audio_done.synchronize()?;
            vocos_ms += CudaEvent::elapsed_ms(
                &self.res.outputs[batch.index].vocos_start,
                &self.res.outputs[batch.index].vocos_end,
            )?;

            stats.steps = batch.end.min(limit);
            let n = batch
                .samples
                .min((stats.steps.saturating_sub(2) * FRAME).saturating_sub(stats.samples));
            if n > 0 {
                let pcm = &self.res.outputs[batch.index].pcm_host.as_slice()[..n];
                if !speech_started && crate::model::has_speech_energy(pcm) {
                    speech_started = true;
                }
                if stats.samples == 0 {
                    stats.ttfa_ms = start_wall.elapsed().as_secs_f64() * 1000.0;
                }
                if !emit(pcm) {
                    if let Some(b) = next {
                        self.res.outputs[b.index].audio_done.synchronize()?;
                    }
                    stats.total_ms = start_wall.elapsed().as_secs_f64() * 1000.0;
                    if stats.steps > 0 {
                        stats.decode_ms_per_step = decode_ms / stats.steps as f64;
                        stats.vocos_ms_per_step = vocos_ms / stats.steps as f64;
                    }
                    return Ok(stats);
                }
                stats.samples += n;
            }

            match next {
                Some(b) => batch = b,
                None => break,
            }
        }

        // Flush final lookahead frames on audio_stream.
        self.res.outputs[0].vocos_start.record(&self.res.audio_stream)?;
        let tail_samples = self.vocos.encode(
            &self.g,
            &self.res.audio_stream,
            &self.res.latents,
            stats.steps,
            stats.steps,
            true,
            &self.res.outputs[0].pcm_dev,
        )?;
        self.res.outputs[0].vocos_end.record(&self.res.audio_stream)?;
        if tail_samples > 0 {
            self.res.outputs[0].pcm_dev.copy_to_host_async(
                0,
                self.res.outputs[0].pcm_host.as_bytes_mut(tail_samples),
                &self.res.audio_stream,
            )?;
        }
        self.res.outputs[0].audio_done.record(&self.res.audio_stream)?;
        self.res.outputs[0].audio_done.synchronize()?;
        vocos_ms += CudaEvent::elapsed_ms(
            &self.res.outputs[0].vocos_start,
            &self.res.outputs[0].vocos_end,
        )?;

        if tail_samples > 0 {
            if stats.samples == 0 {
                stats.ttfa_ms = start_wall.elapsed().as_secs_f64() * 1000.0;
            }
            emit(&self.res.outputs[0].pcm_host.as_slice()[..tail_samples]);
            stats.samples += tail_samples;
        }
        stats.total_ms = start_wall.elapsed().as_secs_f64() * 1000.0;
        stats.decode_ms_per_step = decode_ms / stats.steps as f64;
        stats.vocos_ms_per_step = vocos_ms / stats.steps as f64;
        Ok(stats)
    }
}

#[cfg(test)]
mod tests;
