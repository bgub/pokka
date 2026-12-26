use std::sync::atomic::{AtomicBool, Ordering};

use js_sys::{Float32Array, Function};
use pokka_core::{
    apply_edge_fade, default_chunk_max_steps, short_chunk_silence_samples, trim_chunk_silence,
    GenParams, PokkaFrontend, PokkaModel, SilenceStopMonitor, StreamSilenceTrimmer,
};
#[cfg(feature = "webgpu")]
use pokka_core::WgpuEngine;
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
    #[cfg(feature = "webgpu")]
    gpu: Option<WgpuEngine>,
}

fn emit_pcm(on_chunk: &Function, samples: &[f32], total_samples: &mut usize) {
    *total_samples += samples.len();
    let arr = Float32Array::from(samples);
    let _ = on_chunk.call1(&JsValue::NULL, &arr);
}

type PreparedChunks<'a> = (usize, &'a [f32], Vec<(Vec<u32>, bool, Option<usize>)>);

impl PokkaWasm {
    fn prepare_chunks<'a>(
        &'a self,
        text: &str,
        lang: &str,
        voice: &str,
        variety: Option<&str>,
    ) -> Result<PreparedChunks<'a>, JsValue> {
        let eff_var = variety.or_else(|| (lang == "en").then_some("en-US"));
        let (v_frames, v_lat) = self
            .model
            .resolve_voice(voice, eff_var)
            .map_err(|e| JsValue::from_str(&e))?;
        let max_tok = pokka_core::chunking::default_max_tokens(lang);
        let plan = self.frontend.split_text_for_tts(text, lang, eff_var, max_tok);
        let chunks = plan
            .into_iter()
            .map(|(chunk_text, is_para)| {
                let toks = self.frontend.encode(lang, &chunk_text, eff_var);
                let max_sil = short_chunk_silence_samples(&chunk_text, toks.len());
                (toks, is_para, max_sil)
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
            #[cfg(feature = "webgpu")]
            gpu: None,
        })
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
        CANCEL.store(false, Ordering::Relaxed);
        let (v_frames, v_lat, chunks) =
            self.prepare_chunks(text, lang, voice, variety.as_deref())?;
        let n_chunks = chunks.len();
        let mut total_samples = 0usize;
        let mut total_steps = 0usize;

        for (ci, (toks, is_para, max_sil)) in chunks.into_iter().enumerate() {
            if CANCEL.load(Ordering::Relaxed) {
                break;
            }
            let params = self.chunk_params(temp, chunk_frames, seed, ci, toks.len());
            let mut trimmer = StreamSilenceTrimmer::new(120);
            let mut monitor = max_sil.map(SilenceStopMonitor::new);
            let st = self
                .model
                .stream_until(&toks, v_lat, v_frames, &params, None, |pcm| {
                    if CANCEL.load(Ordering::Relaxed) {
                        return false;
                    }
                    if let Some(mon) = &mut monitor {
                        if let Some(keep) = mon.check(pcm) {
                            if keep > 0 {
                                if let Some(trimmed) = trimmer.push(&pcm[..keep]) {
                                    emit_pcm(on_chunk, &trimmed, &mut total_samples);
                                }
                            }
                            return false;
                        }
                    }
                    if let Some(trimmed) = trimmer.push(pcm) {
                        emit_pcm(on_chunk, &trimmed, &mut total_samples);
                    }
                    true
                });
            if CANCEL.load(Ordering::Relaxed) {
                break;
            }
            if let Some(tail) = trimmer.finish() {
                emit_pcm(on_chunk, &tail, &mut total_samples);
            }
            total_steps += st.steps;
            if ci + 1 < n_chunks {
                let zeros = vec![0.0f32; if is_para { 10800 } else { 5280 }];
                emit_pcm(on_chunk, &zeros, &mut total_samples);
            }
        }
        Ok(format!(
            "{{\"backend\":\"wasm-simd128\",\"steps\":{total_steps},\"samples\":{total_samples}}}"
        ))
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
        let (v_frames, v_lat, chunks) =
            self.prepare_chunks(text, lang, voice, variety.as_deref())?;
        let n_chunks = chunks.len();
        let mut out = Vec::new();
        for (ci, (toks, is_para, max_sil)) in chunks.into_iter().enumerate() {
            let params = self.chunk_params(temp, chunk_frames, seed, ci, toks.len());
            let mut wav_raw = Vec::new();
            let mut monitor = max_sil.map(SilenceStopMonitor::new);
            self.model
                .stream_until(&toks, v_lat, v_frames, &params, None, |pcm| {
                    if let Some(mon) = &mut monitor {
                        if let Some(keep) = mon.check(pcm) {
                            wav_raw.extend_from_slice(&pcm[..keep]);
                            return false;
                        }
                    }
                    wav_raw.extend_from_slice(pcm);
                    true
                });
            let mut wav = trim_chunk_silence(&wav_raw);
            apply_edge_fade(&mut wav, 120);
            out.extend_from_slice(&wav);
            if ci + 1 < n_chunks {
                out.resize(out.len() + if is_para { 10800 } else { 5280 }, 0.0);
            }
        }
        Ok(Float32Array::from(out.as_slice()))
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
        CANCEL.store(false, Ordering::Relaxed);
        let gpu = self
            .gpu
            .as_ref()
            .ok_or_else(|| JsValue::from_str("Call init_webgpu() first"))?;
        let (v_frames, v_lat, chunks) =
            self.prepare_chunks(text, lang, voice, variety.as_deref())?;
        let n_chunks = chunks.len();
        let mut total_samples = 0usize;
        let mut total_steps = 0usize;

        for (ci, (toks, is_para, max_sil)) in chunks.into_iter().enumerate() {
            if CANCEL.load(Ordering::Relaxed) {
                break;
            }
            let mut trimmer = StreamSilenceTrimmer::new(120);
            let mut monitor = max_sil.map(SilenceStopMonitor::new);
            let params = self.chunk_params(temp, chunk_frames, seed, ci, toks.len());
            let stats = gpu
                .stream_until_async(&self.model, &toks, v_lat, v_frames, &params, None, |pcm| {
                    if CANCEL.load(Ordering::Relaxed) {
                        return false;
                    }
                    if let Some(mon) = &mut monitor {
                        if let Some(keep) = mon.check(pcm) {
                            if keep > 0 {
                                if let Some(trimmed) = trimmer.push(&pcm[..keep]) {
                                    emit_pcm(&on_chunk, &trimmed, &mut total_samples);
                                }
                            }
                            return false;
                        }
                    }
                    if let Some(trimmed) = trimmer.push(pcm) {
                        emit_pcm(&on_chunk, &trimmed, &mut total_samples);
                    }
                    true
                })
                .await
                .map_err(|e| JsValue::from_str(&e))?;
            if CANCEL.load(Ordering::Relaxed) {
                break;
            }
            total_steps += stats.steps;
            if let Some(rem) = trimmer.finish() {
                emit_pcm(&on_chunk, &rem, &mut total_samples);
            }
            if ci + 1 < n_chunks {
                let zeros = vec![0.0f32; if is_para { 10800 } else { 5280 }];
                emit_pcm(&on_chunk, &zeros, &mut total_samples);
            }
        }

        Ok(format!(
            "{{\"backend\":\"webgpu\",\"steps\":{total_steps},\"samples\":{total_samples}}}"
        ))
    }
}
