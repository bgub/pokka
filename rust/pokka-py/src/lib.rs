mod normalizer;
mod processing;
mod stream;
use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pokka_core::align::{convert_offsets, Offsets};
use pokka_core::{
    ChunkAccumulator, GenParams, GenStats, PokkaFrontend, Runtime, DEFAULT_FADE_SAMPLES,
    SAMPLE_RATE,
};
use pyo3::exceptions::{PyKeyError, PyRuntimeError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::sync::Arc;

fn stats_to_pydict<'py>(py: Python<'py>, st: &GenStats) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("steps", st.steps)?;
    d.set_item("samples", st.samples)?;
    d.set_item("seconds", st.samples as f64 / SAMPLE_RATE as f64)?;
    d.set_item("prefill_ms", st.prefill_ms)?;
    d.set_item("ttfa_ms", st.ttfa_ms)?;
    d.set_item("total_ms", st.total_ms)?;
    d.set_item(
        "speed_xrt",
        if st.total_ms > 0.0 {
            (st.samples as f64 / SAMPLE_RATE as f64) / (st.total_ms / 1000.0)
        } else {
            0.0
        },
    )?;
    d.set_item("decode_ms_per_step", st.decode_ms_per_step)?;
    d.set_item("vocos_ms_per_step", st.vocos_ms_per_step)?;
    Ok(d)
}

#[pyclass(name = "PokkaEngine")]
struct PyPokkaEngine {
    runtime: Arc<Runtime>,
    frontend: Option<PokkaFrontend>,
}

fn voice_samples(voice: PyReadonlyArray2<'_, f32>) -> PyResult<Vec<f32>> {
    let shape = voice.shape();
    if shape[0] == 0 || shape[1] != 32 {
        return Err(PyRuntimeError::new_err(format!(
            "voice_latents must have shape [T, 32], got {shape:?}"
        )));
    }
    // Own the samples before releasing the GIL or transferring them to the worker.
    Ok(voice.as_array().iter().copied().collect())
}

impl PyPokkaEngine {
    fn frontend(&self) -> PyResult<&PokkaFrontend> {
        self.frontend
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("Frontend not loaded"))
    }

    fn synthesize<'py>(
        &self,
        py: Python<'py>,
        tokens: &[u32],
        voice: &[f32],
        params: &GenParams,
        max_silence_samples: Option<usize>,
        return_attention: bool,
    ) -> PyResult<(Bound<'py, PyArray1<f32>>, Bound<'py, PyDict>)> {
        let (wav, stats, cap) = py
            .allow_threads(|| {
                self.runtime.synthesize_with_attn(
                    tokens,
                    voice,
                    params,
                    max_silence_samples,
                    return_attention,
                )
            })
            .map_err(PyRuntimeError::new_err)?;
        let dict = stats_to_pydict(py, &stats)?;
        if let Some(cap) = cap {
            let arr = numpy::ndarray::Array2::from_shape_vec((cap.steps, cap.text_len), cap.weights)
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
            dict.set_item("attention", PyArray2::from_owned_array(py, arr))?;
            dict.set_item("alignment_shift_s", self.runtime.alignment_shift_s())?;
        }
        Ok((PyArray1::from_vec(py, wav), dict))
    }
}

#[pymethods]
impl PyPokkaEngine {
    #[getter]
    fn backend(&self) -> &str {
        self.runtime.name()
    }
    fn encode_voice<'py>(
        &self,
        py: Python<'py>,
        audio: PyReadonlyArray1<'_, f32>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let samples = audio.as_array().to_vec();
        let data = py
            .allow_threads(|| self.runtime.encode_voice(&samples))
            .map_err(PyRuntimeError::new_err)?;
        let frames = numpy::ndarray::Array2::from_shape_vec((data.len() / 32, 32), data).unwrap();
        Ok(PyArray2::from_owned_array(py, frames))
    }
    #[new]
    #[pyo3(signature = (bundle_dir, q8_flow = true, load_frontend = true, backend="cpu"))]
    fn new(
        py: Python<'_>,
        bundle_dir: &str,
        q8_flow: bool,
        load_frontend: bool,
        backend: &str,
    ) -> PyResult<Self> {
        py.allow_threads(|| {
            let model =
                Runtime::new(bundle_dir, q8_flow, backend).map_err(PyRuntimeError::new_err)?;
            let frontend = if load_frontend {
                Some(PokkaFrontend::from_bundle_dir(bundle_dir).map_err(PyRuntimeError::new_err)?)
            } else {
                None
            };
            Ok(Self {
                runtime: Arc::new(model),
                frontend,
            })
        })
    }

    #[pyo3(signature = (text, lang = "en", variety = None))]
    fn normalize(&self, text: &str, lang: &str, variety: Option<&str>) -> PyResult<String> {
        let fe = self.frontend()?;
        Ok(fe.normalize(lang, text, variety))
    }

    #[pyo3(signature = (text, lang = "en", variety = None))]
    fn encode(
        &self,
        py: Python<'_>,
        text: &str,
        lang: &str,
        variety: Option<&str>,
    ) -> PyResult<Vec<u32>> {
        let fe = self.frontend()?;
        processing::encode(py, fe, lang, text, variety)
    }

    #[pyo3(signature = (
        text,
        lang = "en",
        voice = None,
        variety = None,
        temp = 0.25,
        chunk_frames = 8,
        max_tokens_per_chunk = None,
        seed = 470,
        timestamps = false,
        max_pause_seconds = Some(0.6)
    ))]
    #[allow(clippy::too_many_arguments)]
    fn generate<'py>(
        &self,
        py: Python<'py>,
        text: &str,
        lang: &str,
        voice: Option<&str>,
        variety: Option<&str>,
        temp: f32,
        chunk_frames: usize,
        max_tokens_per_chunk: Option<usize>,
        seed: u64,
        timestamps: bool,
        max_pause_seconds: Option<f64>,
    ) -> PyResult<(Bound<'py, PyArray1<f32>>, Bound<'py, PyDict>)> {
        let max_pause_samples = processing::max_pause_to_samples(max_pause_seconds)?;
        let fe = self.frontend()?;
        let eff_var = variety.or((lang == "en").then_some("en-US"));
        let voice_key = voice.unwrap_or(lang);
        let (_, v_lat) = self
            .runtime
            .resolve_voice(voice_key, eff_var)
            .map_err(PyRuntimeError::new_err)?;
        let max_tok =
            max_tokens_per_chunk.unwrap_or_else(|| pokka_core::chunking::default_max_tokens(lang));
        let mut encode_cache: std::collections::HashMap<String, Vec<u32>> =
            std::collections::HashMap::new();
        let count = |s: &str| {
            if let Some(ids) = encode_cache.get(s) {
                return PyResult::Ok(ids.len());
            }
            let ids = processing::encode(py, fe, lang, s, eff_var)?;
            let len = ids.len();
            encode_cache.insert(s.to_string(), ids);
            PyResult::Ok(len)
        };
        let plan = pokka_core::chunking::split_chunks(text, max_tok, true, 25, timestamps, count)?;
        let mut offsets = Offsets::new(text, |_| 1);
        let encoded_chunks = plan
            .into_iter()
            .map(|chunk| {
                let (ids, words) = if timestamps {
                    let (ids, words) =
                        processing::encode_with_spans(py, fe, lang, &chunk.text, eff_var)?;
                    let mut words = chunk.words_in_source(text, &words);
                    convert_offsets(&mut words, &mut offsets);
                    (ids, words)
                } else {
                    let ids = match encode_cache.remove(&chunk.text) {
                        Some(ids) => ids,
                        None => processing::encode(py, fe, lang, &chunk.text, eff_var)?,
                    };
                    (ids, Vec::new())
                };
                let max_sil = pokka_core::short_chunk_silence_samples(&chunk.text, ids.len());
                Ok((ids, words, chunk.paragraph_end, max_sil))
            })
            .collect::<PyResult<Vec<_>>>()?;

        let (wav, stats, all_words) = py
            .allow_threads(|| {
                let t0 = std::time::Instant::now();
                let mut acc = ChunkAccumulator::new(DEFAULT_FADE_SAMPLES, max_pause_samples);
                let mut stats = GenStats::default();
                let n_chunks = encoded_chunks.len();
                for (ci, (toks, spans, is_para, max_sil)) in
                    encoded_chunks.into_iter().enumerate()
                {
                    let params = GenParams {
                        temp,
                        max_steps: pokka_core::default_chunk_max_steps(toks.len()),
                        chunk_frames,
                        seed: seed + ci as u64,
                        ..GenParams::default()
                    };
                    let (w_raw, st, cap) =
                        self.runtime
                            .synthesize_with_attn(&toks, v_lat, &params, max_sil, timestamps)?;
                    if ci == 0 {
                        stats.ttfa_ms = st.ttfa_ms;
                    }
                    stats.prefill_ms += st.prefill_ms;
                    stats.steps += st.steps;
                    stats.decode_ms_per_step += st.decode_ms_per_step * st.steps as f64;
                    stats.vocos_ms_per_step += st.vocos_ms_per_step * st.steps as f64;
                    acc.push_chunk(&w_raw, cap.as_ref(), &spans, is_para, ci + 1 == n_chunks);
                }
                stats.total_ms = t0.elapsed().as_secs_f64() * 1000.0;
                stats.samples = acc.pcm.len();
                let steps = stats.steps.max(1) as f64;
                stats.decode_ms_per_step /= steps;
                stats.vocos_ms_per_step /= steps;
                Ok::<_, String>((acc.pcm, stats, acc.words))
            })
            .map_err(PyRuntimeError::new_err)?;
        let dict = stats_to_pydict(py, &stats)?;
        if timestamps {
            dict.set_item("words", processing::words_to_pylist(py, &all_words)?)?;
        }
        Ok((PyArray1::from_vec(py, wav), dict))
    }

    fn list_voices(&self) -> Vec<String> {
        self.runtime.list_voices()
    }

    fn voice_info_json(&self, voice_id: &str) -> Option<String> {
        self.runtime.voice_info_json(voice_id)
    }

    #[pyo3(signature = (voice, variety = None))]
    fn resolve_voice<'py>(
        &self,
        py: Python<'py>,
        voice: &str,
        variety: Option<&str>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let (frames, data) = self
            .runtime
            .resolve_voice(voice, variety)
            .map_err(PyKeyError::new_err)?;
        let arr = numpy::ndarray::Array2::from_shape_vec((frames, 32), data.to_vec())
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(PyArray2::from_owned_array(py, arr))
    }

    #[pyo3(signature = (
        token_ids,
        voice = "en-us-f",
        variety = None,
        temp = 0.25,
        eos_threshold = -4.0,
        steps_after_eos = 2,
        min_steps_before_eos = 6,
        max_steps = 300,
        chunk_frames = 8,
        seed = 470
    ))]
    #[allow(clippy::too_many_arguments)]
    fn synthesize_tokens<'py>(
        &self,
        py: Python<'py>,
        token_ids: Vec<u32>,
        voice: &str,
        variety: Option<&str>,
        temp: f32,
        eos_threshold: f32,
        steps_after_eos: usize,
        min_steps_before_eos: usize,
        max_steps: usize,
        chunk_frames: usize,
        seed: u64,
    ) -> PyResult<(Bound<'py, PyArray1<f32>>, Bound<'py, PyDict>)> {
        let (_, voice) = self
            .runtime
            .resolve_voice(voice, variety)
            .map_err(PyRuntimeError::new_err)?;
        let params = GenParams {
            temp,
            eos_threshold,
            steps_after_eos,
            min_steps_before_eos,
            max_steps,
            chunk_frames,
            seed,
        };
        self.synthesize(py, &token_ids, voice, &params, None, false)
    }

    #[pyo3(signature = (
        token_ids,
        voice_latents,
        temp = 0.25,
        eos_threshold = -4.0,
        steps_after_eos = 2,
        min_steps_before_eos = 6,
        max_steps = 300,
        chunk_frames = 8,
        seed = 470,
        max_silence_samples = None,
        word_spans = None,
        audio_offset_samples = 0
    ))]
    #[allow(clippy::too_many_arguments)]
    fn stream_with_latents<'py>(
        &self,
        token_ids: Vec<u32>,
        voice_latents: PyReadonlyArray2<'py, f32>,
        temp: f32,
        eos_threshold: f32,
        steps_after_eos: usize,
        min_steps_before_eos: usize,
        max_steps: usize,
        chunk_frames: usize,
        seed: u64,
        max_silence_samples: Option<usize>,
        word_spans: Option<Vec<processing::SpanTuple>>,
        audio_offset_samples: usize,
    ) -> PyResult<stream::AudioStream> {
        let voice = voice_samples(voice_latents)?;
        let params = GenParams {
            temp,
            eos_threshold,
            steps_after_eos,
            min_steps_before_eos,
            max_steps,
            chunk_frames,
            seed,
        };
        let align = word_spans.map(|sp| (processing::spans_from_tuples(sp), audio_offset_samples));
        Ok(stream::AudioStream::start(
            self.runtime.clone(),
            token_ids,
            voice,
            params,
            max_silence_samples,
            align,
        ))
    }

    #[pyo3(signature = (
        token_ids,
        voice_latents,
        temp = 0.25,
        eos_threshold = -4.0,
        steps_after_eos = 2,
        min_steps_before_eos = 6,
        max_steps = 300,
        chunk_frames = 8,
        seed = 470,
        max_silence_samples = None,
        return_attention = false
    ))]
    #[allow(clippy::too_many_arguments)]
    fn synthesize_with_latents<'py>(
        &self,
        py: Python<'py>,
        token_ids: Vec<u32>,
        voice_latents: PyReadonlyArray2<'py, f32>,
        temp: f32,
        eos_threshold: f32,
        steps_after_eos: usize,
        min_steps_before_eos: usize,
        max_steps: usize,
        chunk_frames: usize,
        seed: u64,
        max_silence_samples: Option<usize>,
        return_attention: bool,
    ) -> PyResult<(Bound<'py, PyArray1<f32>>, Bound<'py, PyDict>)> {
        let voice = voice_samples(voice_latents)?;
        let params = GenParams {
            temp,
            eos_threshold,
            steps_after_eos,
            min_steps_before_eos,
            max_steps,
            chunk_frames,
            seed,
        };
        self.synthesize(
            py,
            &token_ids,
            &voice,
            &params,
            max_silence_samples,
            return_attention,
        )
    }
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    normalizer::register(m)?;
    processing::register(m)?;
    m.add_class::<PyPokkaEngine>()?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
