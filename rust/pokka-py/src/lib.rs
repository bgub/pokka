mod normalizer;
mod processing;
mod runtime;
mod stream;
use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pokka_core::{apply_edge_fade, trim_chunk_silence, GenParams, GenStats, PokkaFrontend};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::sync::Arc;

fn stats_to_pydict<'py>(py: Python<'py>, st: &GenStats) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("steps", st.steps)?;
    d.set_item("samples", st.samples)?;
    d.set_item("seconds", st.samples as f64 / 24000.0)?;
    d.set_item("prefill_ms", st.prefill_ms)?;
    d.set_item("ttfa_ms", st.ttfa_ms)?;
    d.set_item("total_ms", st.total_ms)?;
    d.set_item(
        "speed_xrt",
        if st.total_ms > 0.0 {
            (st.samples as f64 / 24000.0) / (st.total_ms / 1000.0)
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
    runtime: Arc<runtime::Runtime>,
    frontend: Option<PokkaFrontend>,
    bundle: std::path::PathBuf,
    encoder: std::sync::OnceLock<Result<pokka_core::mimi::MimiEncoder, String>>,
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
    ) -> PyResult<(Bound<'py, PyArray1<f32>>, Bound<'py, PyDict>)> {
        let (wav, stats) = py
            .allow_threads(|| {
                self.runtime
                    .synthesize(tokens, voice, params, max_silence_samples)
            })
            .map_err(PyRuntimeError::new_err)?;
        Ok((PyArray1::from_vec(py, wav), stats_to_pydict(py, &stats)?))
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
            .allow_threads(|| {
                let encoder = self
                    .encoder
                    .get_or_init(|| {
                        let encoder = pokka_core::mimi::MimiEncoder::from_file(
                            self.bundle.join("model.safetensors"),
                        )?;
                        #[cfg(all(
                            feature = "wgpu-gpu",
                            target_os = "macos",
                            target_arch = "aarch64"
                        ))]
                        if self.runtime.name() == "metal" {
                            return encoder.with_metal();
                        }
                        #[cfg(all(
                            any(target_os = "linux", target_os = "windows"),
                            any(target_arch = "x86_64", target_arch = "aarch64")
                        ))]
                        if self.runtime.name() == "cuda" {
                            return encoder.with_cuda();
                        }
                        Ok(encoder)
                    })
                    .as_ref()
                    .map_err(Clone::clone)?;
                encoder.encode(&samples)
            })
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
            let model = runtime::Runtime::new(bundle_dir, q8_flow, backend)
                .map_err(PyRuntimeError::new_err)?;
            let frontend = if load_frontend {
                Some(PokkaFrontend::from_bundle_dir(bundle_dir).map_err(PyRuntimeError::new_err)?)
            } else {
                None
            };
            Ok(Self {
                runtime: Arc::new(model),
                bundle: std::path::Path::new(bundle_dir).canonicalize()?,
                encoder: Default::default(),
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
        seed = 470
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
    ) -> PyResult<(Bound<'py, PyArray1<f32>>, Bound<'py, PyDict>)> {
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
        let plan = pokka_core::chunking::split(text, max_tok, true, 25, |s| {
            if let Some(ids) = encode_cache.get(s) {
                return PyResult::Ok(ids.len());
            }
            let ids = processing::encode(py, fe, lang, s, eff_var)?;
            let len = ids.len();
            encode_cache.insert(s.to_string(), ids);
            PyResult::Ok(len)
        })?;
        let encoded_chunks = plan
            .into_iter()
            .map(|(ct, is_para)| {
                let ids = match encode_cache.remove(&ct) {
                    Some(ids) => ids,
                    None => processing::encode(py, fe, lang, &ct, eff_var)?,
                };
                let max_sil = pokka_core::short_chunk_silence_samples(&ct, ids.len());
                Ok((ids, is_para, max_sil))
            })
            .collect::<PyResult<Vec<_>>>()?;

        let (wav, stats) = py
            .allow_threads(|| {
                let t0 = std::time::Instant::now();
                let mut all_wav = Vec::new();
                let mut stats = GenStats::default();
                let n_chunks = encoded_chunks.len();
                for (ci, (toks, is_para, max_sil)) in encoded_chunks.into_iter().enumerate() {
                    let params = GenParams {
                        temp,
                        max_steps: pokka_core::default_chunk_max_steps(toks.len()),
                        chunk_frames,
                        seed: seed + ci as u64,
                        ..GenParams::default()
                    };
                    let (w_raw, st) = self.runtime.synthesize(&toks, v_lat, &params, max_sil)?;
                    if ci == 0 {
                        stats.ttfa_ms = st.ttfa_ms;
                    }
                    stats.prefill_ms += st.prefill_ms;
                    stats.steps += st.steps;
                    stats.decode_ms_per_step += st.decode_ms_per_step * st.steps as f64;
                    stats.vocos_ms_per_step += st.vocos_ms_per_step * st.steps as f64;
                    let mut w = trim_chunk_silence(&w_raw);
                    apply_edge_fade(&mut w, 120);
                    all_wav.extend_from_slice(&w);
                    if ci + 1 < n_chunks {
                        let gap = if is_para { 10800 } else { 5280 };
                        all_wav.resize(all_wav.len() + gap, 0.0);
                    }
                }
                stats.total_ms = t0.elapsed().as_secs_f64() * 1000.0;
                stats.samples = all_wav.len();
                let steps = stats.steps.max(1) as f64;
                stats.decode_ms_per_step /= steps;
                stats.vocos_ms_per_step /= steps;
                Ok::<_, String>((all_wav, stats))
            })
            .map_err(PyRuntimeError::new_err)?;
        Ok((PyArray1::from_vec(py, wav), stats_to_pydict(py, &stats)?))
    }

    fn list_voices(&self) -> Vec<String> {
        self.runtime.list_voices()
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
        self.synthesize(py, &token_ids, voice, &params, None)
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
        max_silence_samples = None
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
        Ok(stream::AudioStream::start(
            self.runtime.clone(),
            token_ids,
            voice,
            params,
            max_silence_samples,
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
        max_silence_samples = None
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
        self.synthesize(py, &token_ids, &voice, &params, max_silence_samples)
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
