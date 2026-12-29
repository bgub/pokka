use std::sync::atomic::{AtomicBool, Ordering};

use js_sys::{Float32Array, Function, Object, Reflect};
use pokka_core::align::{convert_offsets, AttentionCapture, LiveWordStream, Offsets, WordSpan};
#[cfg(feature = "webgpu")]
use pokka_core::WgpuEngine;
use pokka_core::{
    default_chunk_max_steps, filter_silence_stop, max_pause_samples, pause_samples,
    short_chunk_silence_samples, ChunkAccumulator, GenParams, PokkaFrontend, PokkaModel,
    SilenceStopMonitor, StreamSilenceTrimmer, DEFAULT_FADE_SAMPLES, DEFAULT_MAX_PAUSE_SAMPLES,
    SAMPLE_RATE,
};
use wasm_bindgen::prelude::*;

static CANCEL: AtomicBool = AtomicBool::new(false);

#[wasm_bindgen]
pub fn cancel_synthesis() {
    CANCEL.store(true, Ordering::Relaxed);
}

#[wasm_bindgen]
pub fn pokka_version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

#[wasm_bindgen]
pub fn has_simd128() -> bool {
    cfg!(target_feature = "simd128")
}

#[wasm_bindgen]
pub struct PokkaWasm {
    model: PokkaModel,
    frontend: PokkaFrontend,
    max_pause_samples: Option<usize>,
    #[cfg(feature = "webgpu")]
    gpu: Option<WgpuEngine>,
}

fn emit_pcm(on_chunk: &Function, samples: &[f32], total_samples: &mut usize) {
    *total_samples += samples.len();
    let arr = Float32Array::from(samples);
    let _ = on_chunk.call1(&JsValue::NULL, &arr);
}

fn emit_words_json(on_words: &Function, json: &str) {
    let _ = on_words.call1(&JsValue::NULL, &JsValue::from_str(json));
}

/// One prepared chunk of text, optionally carrying UTF-16 word spans into the whole input text.
struct PreparedChunk {
    toks: Vec<u32>,
    spans: Vec<WordSpan>,
    is_para: bool,
    max_sil: Option<usize>,
    word_offset: usize,
}

fn plan_json(text: &str, chunks: &[PreparedChunk]) -> String {
    let words: Vec<_> = chunks
        .iter()
        .flat_map(|c| &c.spans)
        .map(|w| {
            serde_json::json!({ "word": w.word, "u16_start": w.char_start, "u16_end": w.char_end })
        })
        .collect();
    serde_json::json!({ "phase": "plan", "text": text, "words": words }).to_string()
}

/// Shared per-chunk streaming state (silence-stop, trimmer, optional live + DTW word timing)
/// used identically by CPU and WebGPU streaming entrypoints.
struct StreamChunkDriver<'a> {
    trimmer: StreamSilenceTrimmer,
    monitor: Option<SilenceStopMonitor>,
    chunk_trimmed: Vec<f32>,
    live_words: Option<LiveWordStream>,
    live_emitted: usize,
    last_word_end_s: f64,
    chunk_audio_offset: usize,
    word_offset: usize,
    on_chunk: &'a Function,
    on_words: Option<&'a Function>,
}

impl<'a> StreamChunkDriver<'a> {
    fn new(
        ch: &PreparedChunk,
        chunk_audio_offset: usize,
        last_word_end_s: f64,
        max_pause: Option<usize>,
        live_words: Option<LiveWordStream>,
        on_chunk: &'a Function,
        on_words: Option<&'a Function>,
    ) -> Self {
        Self {
            trimmer: StreamSilenceTrimmer::with_max_pause(DEFAULT_FADE_SAMPLES, max_pause),
            monitor: ch.max_sil.map(SilenceStopMonitor::new),
            chunk_trimmed: Vec::new(),
            live_words,
            live_emitted: 0,
            last_word_end_s,
            chunk_audio_offset,
            word_offset: ch.word_offset,
            on_chunk,
            on_words,
        }
    }

    fn push(&mut self, pcm: &[f32], total_samples: &mut usize) -> bool {
        if CANCEL.load(Ordering::Relaxed) {
            return false;
        }
        let (keep, cont) = filter_silence_stop(&mut self.monitor, pcm);
        if !keep.is_empty() {
            if let Some(trimmed) = self.trimmer.push(keep) {
                if self.on_words.is_some() {
                    self.chunk_trimmed.extend_from_slice(&trimmed);
                }
                emit_pcm(self.on_chunk, &trimmed, total_samples);
            }
        }
        if let (Some(on_words), Some(lw)) = (self.on_words, self.live_words.as_ref()) {
            let mut drained = lw.drain();
            if !drained.is_empty() {
                let trim_map = self.trimmer.trim_map();
                let offset_s = self.chunk_audio_offset as f64 / SAMPLE_RATE as f64;
                let items: Vec<_> = drained
                    .iter_mut()
                    .map(|w| {
                        self.last_word_end_s =
                            trim_map.remap_word(w, offset_s, self.last_word_end_s);
                        serde_json::json!({ "start_s": w.start_s, "end_s": w.end_s })
                    })
                    .collect();
                let msg = serde_json::json!({
                    "phase": "live",
                    "offset": self.word_offset + self.live_emitted,
                    "words": items,
                })
                .to_string();
                emit_words_json(on_words, &msg);
                self.live_emitted += drained.len();
            }
        }
        cont
    }

    fn finish(
        mut self,
        cap: Option<&AttentionCapture>,
        spans: &[WordSpan],
        total_samples: &mut usize,
    ) -> f64 {
        let trim_map = self.trimmer.trim_map();
        if let Some(tail) = self.trimmer.finish() {
            if self.on_words.is_some() {
                self.chunk_trimmed.extend_from_slice(&tail);
            }
            emit_pcm(self.on_chunk, &tail, total_samples);
        }
        if let (Some(on_words), Some(cap)) = (self.on_words, cap) {
            let refined = cap.align_words(
                spans,
                &trim_map,
                &self.chunk_trimmed,
                self.chunk_audio_offset,
            );
            if let Some(last) = refined.last() {
                self.last_word_end_s = self.last_word_end_s.max(last.end_s);
            }
            let items: Vec<_> = refined
                .iter()
                .map(|w| serde_json::json!({ "start_s": w.start_s, "end_s": w.end_s }))
                .collect();
            let final_msg = serde_json::json!({
                "phase": "final",
                "offset": self.word_offset,
                "words": items,
            })
            .to_string();
            emit_words_json(on_words, &final_msg);
        }
        self.last_word_end_s
    }
}

fn acc_into_js_with_words(acc: ChunkAccumulator) -> Result<JsValue, JsValue> {
    let words_json =
        serde_json::to_string(&acc.words).map_err(|e| JsValue::from_str(&e.to_string()))?;
    let obj = Object::new();
    Reflect::set(&obj, &"pcm".into(), &Float32Array::from(acc.pcm.as_slice()))?;
    Reflect::set(&obj, &"words_json".into(), &JsValue::from_str(&words_json))?;
    Ok(obj.into())
}

impl PokkaWasm {
    fn prepare_chunks<'a>(
        &'a self,
        text: &str,
        lang: &str,
        voice: &str,
        variety: Option<&str>,
        with_spans: bool,
    ) -> Result<(usize, &'a [f32], Vec<PreparedChunk>), JsValue> {
        let eff_var = variety.or_else(|| (lang == "en").then_some("en-US"));
        let (v_frames, v_lat) = self
            .model
            .resolve_voice(voice, eff_var)
            .map_err(|e| JsValue::from_str(&e))?;
        let max_tok = pokka_core::chunking::default_max_tokens(lang);
        let count = |s: &str| {
            Ok::<_, std::convert::Infallible>(self.frontend.encode(lang, s, eff_var).len())
        };
        let Ok(plan) =
            pokka_core::chunking::split_chunks(text, max_tok, true, 25, with_spans, count);
        let mut offsets = with_spans.then(|| Offsets::new(text, char::len_utf16));
        let mut word_offset = 0usize;
        let chunks = plan
            .into_iter()
            .map(|chunk| {
                let (toks, spans) = if let Some(offs) = offsets.as_mut() {
                    let (toks, words) = self.frontend.encode_with_spans(lang, &chunk.text, eff_var);
                    let mut spans = chunk.words_in_source(text, &words);
                    convert_offsets(&mut spans, offs);
                    (toks, spans)
                } else {
                    (self.frontend.encode(lang, &chunk.text, eff_var), Vec::new())
                };
                let max_sil = short_chunk_silence_samples(&chunk.text, toks.len());
                let cur_offset = word_offset;
                word_offset += spans.len();
                PreparedChunk {
                    toks,
                    spans,
                    is_para: chunk.paragraph_end,
                    max_sil,
                    word_offset: cur_offset,
                }
            })
            .collect();
        Ok((v_frames, v_lat, chunks))
    }

    fn chunk_params(
        &self,
        temp: f32,
        chunk_frames: usize,
        seed: u32,
        ci: usize,
        token_count: usize,
    ) -> GenParams {
        let d = &self.model.config.defaults;
        GenParams {
            temp,
            eos_threshold: d.eos_threshold,
            steps_after_eos: d.steps_after_eos,
            min_steps_before_eos: d.min_steps_before_eos,
            max_steps: default_chunk_max_steps(token_count),
            chunk_frames: chunk_frames.max(1),
            seed: seed as u64 + ci as u64,
        }
    }

    fn make_live_capture(
        &self,
        v_frames: usize,
        ch: &PreparedChunk,
        chunk_audio_offset: usize,
        with_words: bool,
    ) -> (Option<AttentionCapture>, Option<LiveWordStream>) {
        if !with_words {
            return (None, None);
        }
        let arch = &self.model.config.arch;
        let (cap, lw) = AttentionCapture::for_live_words(
            v_frames,
            ch.toks.len(),
            arch.num_layers,
            arch.num_heads,
            ch.spans.clone(),
            chunk_audio_offset,
        );
        (Some(cap), Some(lw))
    }

    fn make_capture(&self, v_frames: usize, text_len: usize) -> AttentionCapture {
        let arch = &self.model.config.arch;
        AttentionCapture::for_arch(v_frames, text_len, arch.num_layers, arch.num_heads)
    }

    #[allow(clippy::too_many_arguments)]
    fn stream_cpu_inner(
        &self,
        text: &str,
        lang: &str,
        voice: &str,
        variety: Option<&str>,
        temp: f32,
        chunk_frames: usize,
        seed: u32,
        on_chunk: &Function,
        on_words: Option<&Function>,
    ) -> Result<String, JsValue> {
        CANCEL.store(false, Ordering::Relaxed);
        let with_words = on_words.is_some();
        let (v_frames, v_lat, chunks) =
            self.prepare_chunks(text, lang, voice, variety, with_words)?;
        if let Some(cb) = on_words {
            emit_words_json(cb, &plan_json(text, &chunks));
        }
        let n_chunks = chunks.len();
        let mut total_samples = 0usize;
        let mut total_steps = 0usize;
        let mut last_word_end_s = 0.0f64;

        for (ci, ch) in chunks.into_iter().enumerate() {
            if CANCEL.load(Ordering::Relaxed) {
                break;
            }
            let params = self.chunk_params(temp, chunk_frames, seed, ci, ch.toks.len());
            let (mut cap, lw) = self.make_live_capture(v_frames, &ch, total_samples, with_words);
            let mut driver = StreamChunkDriver::new(
                &ch,
                total_samples,
                last_word_end_s,
                self.max_pause_samples,
                lw,
                on_chunk,
                on_words,
            );
            let st = self.model.stream_until_with_attn(
                &ch.toks,
                v_lat,
                v_frames,
                &params,
                None,
                cap.as_mut(),
                |pcm| driver.push(pcm, &mut total_samples),
            );
            if CANCEL.load(Ordering::Relaxed) {
                break;
            }
            last_word_end_s = driver.finish(cap.as_ref(), &ch.spans, &mut total_samples);
            total_steps += st.steps;
            if ci + 1 < n_chunks {
                let zeros = vec![0.0f32; pause_samples(ch.is_para)];
                emit_pcm(on_chunk, &zeros, &mut total_samples);
            }
        }
        Ok(format!(
            "{{\"backend\":\"wasm-simd128\",\"steps\":{total_steps},\"samples\":{total_samples}}}"
        ))
    }

    #[cfg(feature = "webgpu")]
    #[allow(clippy::too_many_arguments)]
    async fn stream_gpu_inner(
        &self,
        text: &str,
        lang: &str,
        voice: &str,
        variety: Option<&str>,
        temp: f32,
        chunk_frames: usize,
        seed: u32,
        on_chunk: &Function,
        on_words: Option<&Function>,
    ) -> Result<String, JsValue> {
        CANCEL.store(false, Ordering::Relaxed);
        let gpu = self
            .gpu
            .as_ref()
            .ok_or_else(|| JsValue::from_str("Call init_webgpu() first"))?;
        let with_words = on_words.is_some();
        let (v_frames, v_lat, chunks) =
            self.prepare_chunks(text, lang, voice, variety, with_words)?;
        if let Some(cb) = on_words {
            emit_words_json(cb, &plan_json(text, &chunks));
        }
        let n_chunks = chunks.len();
        let mut total_samples = 0usize;
        let mut total_steps = 0usize;
        let mut last_word_end_s = 0.0f64;

        for (ci, ch) in chunks.into_iter().enumerate() {
            if CANCEL.load(Ordering::Relaxed) {
                break;
            }
            let params = self.chunk_params(temp, chunk_frames, seed, ci, ch.toks.len());
            let (mut cap, lw) = self.make_live_capture(v_frames, &ch, total_samples, with_words);
            let mut driver = StreamChunkDriver::new(
                &ch,
                total_samples,
                last_word_end_s,
                self.max_pause_samples,
                lw,
                on_chunk,
                on_words,
            );
            let st = gpu
                .stream_until_with_attn_async(
                    &self.model,
                    &ch.toks,
                    v_lat,
                    v_frames,
                    &params,
                    None,
                    cap.as_mut(),
                    |pcm| driver.push(pcm, &mut total_samples),
                )
                .await
                .map_err(|e| JsValue::from_str(&e))?;
            if CANCEL.load(Ordering::Relaxed) {
                break;
            }
            last_word_end_s = driver.finish(cap.as_ref(), &ch.spans, &mut total_samples);
            total_steps += st.steps;
            if ci + 1 < n_chunks {
                let zeros = vec![0.0f32; pause_samples(ch.is_para)];
                emit_pcm(on_chunk, &zeros, &mut total_samples);
            }
        }
        Ok(format!(
            "{{\"backend\":\"webgpu\",\"steps\":{total_steps},\"samples\":{total_samples}}}"
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn synthesize_cpu_inner(
        &self,
        text: &str,
        lang: &str,
        voice: &str,
        variety: Option<&str>,
        temp: f32,
        chunk_frames: usize,
        seed: u32,
        with_timestamps: bool,
    ) -> Result<ChunkAccumulator, JsValue> {
        let (v_frames, v_lat, chunks) =
            self.prepare_chunks(text, lang, voice, variety, with_timestamps)?;
        let n_chunks = chunks.len();
        let mut acc = ChunkAccumulator::new(DEFAULT_FADE_SAMPLES, self.max_pause_samples);
        for (ci, ch) in chunks.into_iter().enumerate() {
            let params = self.chunk_params(temp, chunk_frames, seed, ci, ch.toks.len());
            let mut wav_raw = Vec::new();
            let mut monitor = ch.max_sil.map(SilenceStopMonitor::new);
            let mut cap = with_timestamps.then(|| self.make_capture(v_frames, ch.toks.len()));
            self.model.stream_until_with_attn(
                &ch.toks,
                v_lat,
                v_frames,
                &params,
                None,
                cap.as_mut(),
                |pcm| {
                    let (keep, cont) = filter_silence_stop(&mut monitor, pcm);
                    wav_raw.extend_from_slice(keep);
                    cont
                },
            );
            acc.push_chunk(
                &wav_raw,
                cap.as_ref(),
                &ch.spans,
                ch.is_para,
                ci + 1 == n_chunks,
            );
        }
        Ok(acc)
    }
}

#[wasm_bindgen]
impl PokkaWasm {
    /// Load Pokka v5 model + BPE tokenizer from in-memory bytes (fetched from CDN / OPFS).
    #[wasm_bindgen(constructor)]
    pub fn new(
        config_json: &str,
        model_bytes: &[u8],
        tokenizer_json: &str,
    ) -> Result<PokkaWasm, JsValue> {
        let model = PokkaModel::from_bytes(config_json, model_bytes, true)
            .map_err(|e| JsValue::from_str(&e))?;
        let frontend = PokkaFrontend::from_tokenizer_json(tokenizer_json)
            .map_err(|e| JsValue::from_str(&e))?;
        Ok(Self {
            model,
            frontend,
            max_pause_samples: Some(DEFAULT_MAX_PAUSE_SAMPLES),
            #[cfg(feature = "webgpu")]
            gpu: None,
        })
    }

    /// Cap interior dead-silence runs within a chunk in seconds (default 0.6; pass `null`/`undefined` to disable).
    pub fn set_max_pause_seconds(&mut self, seconds: Option<f64>) -> Result<(), JsValue> {
        self.max_pause_samples =
            max_pause_samples(seconds).map_err(JsValue::from_str)?;
        Ok(())
    }

    /// Current interior dead-silence cap in seconds, or `undefined` if disabled.
    pub fn max_pause_seconds(&self) -> Option<f64> {
        self.max_pause_samples
            .map(|s| s as f64 / SAMPLE_RATE as f64)
    }

    pub fn load_en_us_dict(&mut self, gz_bytes: &[u8]) -> Result<(), JsValue> {
        self.frontend
            .load_en_us_bytes(gz_bytes)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn load_en_gb_dict(&mut self, gz_bytes: &[u8]) -> Result<(), JsValue> {
        self.frontend
            .load_en_gb_bytes(gz_bytes)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn load_en_pos(&mut self, gz_bytes: &[u8]) -> Result<(), JsValue> {
        self.frontend
            .load_en_pos_bytes(gz_bytes)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn load_fr_dict(&mut self, gz_bytes: &[u8]) -> Result<(), JsValue> {
        self.frontend
            .load_fr_bytes(gz_bytes)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn load_zh_dict(&mut self, gz_bytes: &[u8]) -> Result<(), JsValue> {
        self.frontend
            .load_zh_bytes(gz_bytes)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn load_ru_dict(&mut self, gz_bytes: &[u8]) -> Result<(), JsValue> {
        self.frontend
            .load_ru_bytes(gz_bytes)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn add_voice(&mut self, id: &str, safetensors_bytes: &[u8]) -> Result<(), JsValue> {
        self.model
            .add_voice_safetensors(id, safetensors_bytes)
            .map_err(|e| JsValue::from_str(&e))
    }

    pub fn encode(&self, text: &str, lang: &str, variety: Option<String>) -> Vec<u32> {
        self.frontend.encode(lang, text, variety.as_deref())
    }

    pub fn has_webgpu(&self) -> bool {
        #[cfg(feature = "webgpu")]
        {
            self.gpu.is_some()
        }
        #[cfg(not(feature = "webgpu"))]
        {
            false
        }
    }

    /// Initialize browser WebGPU acceleration (`wgpu` WGSL compute shaders).
    #[cfg(feature = "webgpu")]
    pub async fn init_webgpu(&mut self) -> Result<String, JsValue> {
        let eng = WgpuEngine::new_async(&self.model, 1024)
            .await
            .map_err(|e| JsValue::from_str(&e))?;
        let name = eng.adapter_name.clone();
        self.gpu = Some(eng);
        Ok(name)
    }

    /// Stream synthesized 24 kHz float32 PCM chunks on WASM SIMD128 CPU.
    /// Invokes `on_chunk(Float32Array)` as soon as each chunk is decoded.
    #[allow(clippy::too_many_arguments)]
    pub fn stream_text_cpu(
        &self,
        text: &str,
        lang: &str,
        voice: &str,
        variety: Option<String>,
        temp: f32,
        chunk_frames: usize,
        seed: u32,
        on_chunk: &Function,
    ) -> Result<String, JsValue> {
        self.stream_cpu_inner(
            text,
            lang,
            voice,
            variety.as_deref(),
            temp,
            chunk_frames,
            seed,
            on_chunk,
            None,
        )
    }

    /// Stream synthesized 24 kHz PCM on WASM SIMD128 CPU while emitting live + DTW-refined
    /// word timestamps via `on_words(json_str)`.
    #[allow(clippy::too_many_arguments)]
    pub fn stream_text_cpu_aligned(
        &self,
        text: &str,
        lang: &str,
        voice: &str,
        variety: Option<String>,
        temp: f32,
        chunk_frames: usize,
        seed: u32,
        on_chunk: &Function,
        on_words: &Function,
    ) -> Result<String, JsValue> {
        self.stream_cpu_inner(
            text,
            lang,
            voice,
            variety.as_deref(),
            temp,
            chunk_frames,
            seed,
            on_chunk,
            Some(on_words),
        )
    }

    /// One-shot synthesis on WASM CPU returning a single Float32Array (24 kHz mono).
    #[allow(clippy::too_many_arguments)]
    pub fn synthesize_text_cpu(
        &self,
        text: &str,
        lang: &str,
        voice: &str,
        variety: Option<String>,
        temp: f32,
        chunk_frames: usize,
        seed: u32,
    ) -> Result<Float32Array, JsValue> {
        let acc = self.synthesize_cpu_inner(
            text,
            lang,
            voice,
            variety.as_deref(),
            temp,
            chunk_frames,
            seed,
            false,
        )?;
        Ok(Float32Array::from(acc.pcm.as_slice()))
    }

    /// One-shot synthesis on WASM CPU returning `{ pcm: Float32Array, words_json: string }`.
    #[allow(clippy::too_many_arguments)]
    pub fn synthesize_text_cpu_with_timestamps(
        &self,
        text: &str,
        lang: &str,
        voice: &str,
        variety: Option<String>,
        temp: f32,
        chunk_frames: usize,
        seed: u32,
    ) -> Result<JsValue, JsValue> {
        let acc = self.synthesize_cpu_inner(
            text,
            lang,
            voice,
            variety.as_deref(),
            temp,
            chunk_frames,
            seed,
            true,
        )?;
        acc_into_js_with_words(acc)
    }

    /// Stream trimmed PCM from the shared WebGPU engine.
    #[cfg(feature = "webgpu")]
    #[allow(clippy::too_many_arguments)]
    pub async fn stream_text_gpu(
        &self,
        text: &str,
        lang: &str,
        voice: &str,
        variety: Option<String>,
        temp: f32,
        chunk_frames: usize,
        seed: u32,
        on_chunk: Function,
    ) -> Result<String, JsValue> {
        self.stream_gpu_inner(
            text,
            lang,
            voice,
            variety.as_deref(),
            temp,
            chunk_frames,
            seed,
            &on_chunk,
            None,
        )
        .await
    }

    /// Stream trimmed PCM from WebGPU while emitting live + DTW-refined word timestamps
    /// via `on_words(json_str)`.
    #[cfg(feature = "webgpu")]
    #[allow(clippy::too_many_arguments)]
    pub async fn stream_text_gpu_aligned(
        &self,
        text: &str,
        lang: &str,
        voice: &str,
        variety: Option<String>,
        temp: f32,
        chunk_frames: usize,
        seed: u32,
        on_chunk: Function,
        on_words: Function,
    ) -> Result<String, JsValue> {
        self.stream_gpu_inner(
            text,
            lang,
            voice,
            variety.as_deref(),
            temp,
            chunk_frames,
            seed,
            &on_chunk,
            Some(&on_words),
        )
        .await
    }

    /// One-shot WebGPU synthesis returning `{ pcm: Float32Array, words_json: string }`.
    #[cfg(feature = "webgpu")]
    #[allow(clippy::too_many_arguments)]
    pub async fn synthesize_text_gpu_with_timestamps(
        &self,
        text: &str,
        lang: &str,
        voice: &str,
        variety: Option<String>,
        temp: f32,
        chunk_frames: usize,
        seed: u32,
    ) -> Result<JsValue, JsValue> {
        let gpu = self
            .gpu
            .as_ref()
            .ok_or_else(|| JsValue::from_str("Call init_webgpu() first"))?;
        let (v_frames, v_lat, chunks) =
            self.prepare_chunks(text, lang, voice, variety.as_deref(), true)?;
        let n_chunks = chunks.len();
        let mut acc = ChunkAccumulator::new(DEFAULT_FADE_SAMPLES, self.max_pause_samples);
        for (ci, ch) in chunks.into_iter().enumerate() {
            let params = self.chunk_params(temp, chunk_frames, seed, ci, ch.toks.len());
            let mut wav_raw = Vec::new();
            let mut monitor = ch.max_sil.map(SilenceStopMonitor::new);
            let mut cap = self.make_capture(v_frames, ch.toks.len());
            gpu.stream_until_with_attn_async(
                &self.model,
                &ch.toks,
                v_lat,
                v_frames,
                &params,
                None,
                Some(&mut cap),
                |pcm| {
                    let (keep, cont) = filter_silence_stop(&mut monitor, pcm);
                    wav_raw.extend_from_slice(keep);
                    cont
                },
            )
            .await
            .map_err(|e| JsValue::from_str(&e))?;
            acc.push_chunk(
                &wav_raw,
                Some(&cap),
                &ch.spans,
                ch.is_para,
                ci + 1 == n_chunks,
            );
        }
        acc_into_js_with_words(acc)
    }
}
