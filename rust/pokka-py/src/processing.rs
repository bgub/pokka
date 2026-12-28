use numpy::{PyArray1, PyReadonlyArray1};
use pokka_core::{frontend, PokkaFrontend, StreamSilenceTrimmer};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
};

pub fn encode(
    py: Python<'_>,
    fe: &PokkaFrontend,
    language: &str,
    text: &str,
    variety: Option<&str>,
) -> PyResult<Vec<u32>> {
    let lang = if language == "auto" {
        frontend::detect_language(text)
    } else {
        language
    };
    if lang == "ja" {
        let provider = py
            .import("pokka.frontend.cjk")?
            .getattr("openjtalk_tokens")?;
        fe.encode_japanese(text, |span| provider.call1((span,))?.extract())
    } else {
        Ok(py.allow_threads(|| fe.encode(lang, text, variety)))
    }
}

#[pyclass(name = "Frontend")]
struct Frontend(PokkaFrontend);

#[pymethods]
impl Frontend {
    #[new]
    fn new(py: Python<'_>, directory: String) -> PyResult<Self> {
        py.allow_threads(|| PokkaFrontend::from_bundle_dir(directory))
            .map(Self)
            .map_err(PyRuntimeError::new_err)
    }
    #[pyo3(signature=(language,text,variety=None))]
    fn encode(
        &self,
        py: Python<'_>,
        language: &str,
        text: &str,
        variety: Option<&str>,
    ) -> PyResult<Vec<u32>> {
        encode(py, &self.0, language, text, variety)
    }
    #[pyo3(signature=(language,text,variety=None))]
    fn normalize(&self, language: &str, text: &str, variety: Option<&str>) -> String {
        self.0.normalize(language, text, variety)
    }
}

#[pyfunction]
#[pyo3(signature=(text,default="en"))]
fn detect_language(text: &str, default: &str) -> String {
    pokka_core::language::detect(text)
        .unwrap_or(default)
        .to_owned()
}

#[pyfunction]
#[pyo3(signature=(text,encode_fn,*,max_tokens=280,split_by_sentence=true,min_tokens_per_chunk=25))]
fn split_text_for_tts(
    text: &str,
    encode_fn: &Bound<'_, PyAny>,
    max_tokens: usize,
    split_by_sentence: bool,
    min_tokens_per_chunk: usize,
) -> PyResult<Vec<(String, bool)>> {
    if max_tokens == 0 {
        return Err(PyValueError::new_err("max_tokens must be positive"));
    }
    let chunks = pokka_core::chunking::split(
        text,
        max_tokens,
        split_by_sentence,
        min_tokens_per_chunk,
        |s| encode_fn.call1((s,))?.len(),
    )?;
    for (chunk, _) in &chunks {
        if encode_fn.call1((chunk,))?.len()? > max_tokens {
            return Err(PyValueError::new_err(
                "max_tokens cannot accommodate a single character",
            ));
        }
    }
    Ok(chunks)
}

#[pyfunction]
fn trim_chunk_silence<'py>(
    py: Python<'py>,
    pcm: PyReadonlyArray1<'py, f32>,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    Ok(PyArray1::from_vec(
        py,
        frontend::trim_chunk_silence(pcm.as_slice()?),
    ))
}

#[pyfunction]
fn vad_pack_voice<'py>(
    py: Python<'py>,
    pcm: PyReadonlyArray1<'py, f32>,
    max_samples: usize,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    Ok(PyArray1::from_vec(
        py,
        frontend::vad_pack_voice(pcm.as_slice()?, max_samples),
    ))
}

#[pyfunction]
#[pyo3(signature=(pcm,fade_samples,*,start_only=false))]
fn fade<'py>(
    py: Python<'py>,
    pcm: PyReadonlyArray1<'py, f32>,
    fade_samples: usize,
    start_only: bool,
) -> Bound<'py, PyArray1<f32>> {
    let mut samples = pcm.as_array().to_vec();
    if start_only {
        frontend::apply_fade_in(&mut samples, fade_samples);
    } else {
        frontend::apply_edge_fade(&mut samples, fade_samples);
    }
    PyArray1::from_vec(py, samples)
}

#[pyclass]
struct Trimmer(Option<StreamSilenceTrimmer>);

#[pymethods]
impl Trimmer {
    #[new]
    fn new(fade_samples: usize) -> Self {
        Self(Some(StreamSilenceTrimmer::new(fade_samples)))
    }
    fn push<'py>(
        &mut self,
        py: Python<'py>,
        pcm: PyReadonlyArray1<'py, f32>,
    ) -> PyResult<Option<Bound<'py, PyArray1<f32>>>> {
        let t = self
            .0
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("stream finished"))?;
        Ok(t.push(pcm.as_slice()?).map(|v| PyArray1::from_vec(py, v)))
    }
    fn finish<'py>(&mut self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f32>>> {
        self.0.take()?.finish().map(|v| PyArray1::from_vec(py, v))
    }
}

#[pyfunction]
fn short_chunk_silence_samples(text: &str, token_count: usize) -> Option<usize> {
    pokka_core::short_chunk_silence_samples(text, token_count)
}

#[pyfunction]
fn default_chunk_max_steps(token_count: usize) -> usize {
    pokka_core::default_chunk_max_steps(token_count)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Frontend>()?;
    m.add_class::<Trimmer>()?;
    m.add_function(wrap_pyfunction!(split_text_for_tts, m)?)?;
    m.add_function(wrap_pyfunction!(detect_language, m)?)?;
    m.add_function(wrap_pyfunction!(trim_chunk_silence, m)?)?;
    m.add_function(wrap_pyfunction!(vad_pack_voice, m)?)?;
    m.add_function(wrap_pyfunction!(fade, m)?)?;
    m.add_function(wrap_pyfunction!(short_chunk_silence_samples, m)?)?;
    m.add_function(wrap_pyfunction!(default_chunk_max_steps, m)?)?;
    Ok(())
}
