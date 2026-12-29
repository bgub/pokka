use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pokka_core::align::{
    align_words_from_attention_with_map, convert_offsets, Offsets, WordSpan, WordTimestamp,
};
use pokka_core::{audio, chunking, frontend, PokkaFrontend, SilenceTrimMap, StreamSilenceTrimmer};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::{PyDict, PyList},
};
use std::sync::{Arc, Mutex};

pub type SpanTuple = (String, usize, usize, usize, usize);

pub fn spans_from_tuples(tuples: Vec<SpanTuple>) -> Vec<WordSpan> {
    tuples
        .into_iter()
        .map(|(word, tok_start, tok_end, char_start, char_end)| WordSpan {
            word,
            tok_start,
            tok_end,
            char_start,
            char_end,
        })
        .collect()
}

pub fn spans_to_tuples(spans: Vec<WordSpan>) -> Vec<SpanTuple> {
    spans
        .into_iter()
        .map(|s| (s.word, s.tok_start, s.tok_end, s.char_start, s.char_end))
        .collect()
}

pub fn words_to_pylist<'py>(
    py: Python<'py>,
    words: &[WordTimestamp],
) -> PyResult<Bound<'py, PyList>> {
    let out = PyList::empty(py);
    for w in words {
        let d = PyDict::new(py);
        d.set_item("word", &w.word)?;
        d.set_item("start_s", w.start_s)?;
        d.set_item("end_s", w.end_s)?;
        d.set_item("char_start", w.char_start)?;
        d.set_item("char_end", w.char_end)?;
        out.append(d)?;
    }
    Ok(out)
}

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
            .getattr("openjtalk_words")?;
        fe.encode_japanese(text, |span| provider.call1((span,))?.extract())
    } else {
        Ok(py.allow_threads(|| fe.encode(lang, text, variety)))
    }
}

/// Token IDs, and the words of `text` with the tokens that say them.
pub fn encode_with_spans(
    py: Python<'_>,
    fe: &PokkaFrontend,
    language: &str,
    text: &str,
    variety: Option<&str>,
) -> PyResult<(Vec<u32>, Vec<WordSpan>)> {
    let lang = if language == "auto" {
        frontend::detect_language(text)
    } else {
        language
    };
    if lang == "ja" {
        let provider = py
            .import("pokka.frontend.cjk")?
            .getattr("openjtalk_words")?;
        fe.encode_japanese_with_spans(text, |span| provider.call1((span,))?.extract())
    } else {
        Ok(py.allow_threads(|| fe.encode_with_spans(lang, text, variety)))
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
    fn encode_with_spans(
        &self,
        py: Python<'_>,
        language: &str,
        text: &str,
        variety: Option<&str>,
    ) -> PyResult<(Vec<u32>, Vec<SpanTuple>)> {
        let (ids, mut spans) = encode_with_spans(py, &self.0, language, text, variety)?;
        convert_offsets(&mut spans, &mut Offsets::new(text, |_| 1));
        Ok((ids, spans_to_tuples(spans)))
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

/// Part of a longer text, which knows where its words are in that text.
#[pyclass]
struct TextChunk {
    chunk: chunking::Chunk,
    source: Arc<Source>,
}

struct Source {
    text: String,
    /// Shared because it is only fast when chunks are used in order.
    offsets: Mutex<Offsets>,
}

#[pymethods]
impl TextChunk {
    #[getter]
    fn text(&self) -> &str {
        &self.chunk.text
    }
    #[getter]
    fn paragraph_end(&self) -> bool {
        self.chunk.paragraph_end
    }
    /// Point word spans of this chunk's text at the text that was split.
    fn words_in_source(&self, words: Vec<SpanTuple>) -> Vec<SpanTuple> {
        let mut words = spans_from_tuples(words);
        let bytes: Vec<usize> = self.chunk.text.char_indices().map(|(i, _)| i).collect();
        let byte = |i: usize| bytes.get(i).copied().unwrap_or(self.chunk.text.len());
        for w in &mut words {
            (w.char_start, w.char_end) = (byte(w.char_start), byte(w.char_end));
        }
        let mut words = self.chunk.words_in_source(&self.source.text, &words);
        convert_offsets(&mut words, &mut self.source.offsets.lock().unwrap());
        spans_to_tuples(words)
    }
}

/// Like `split_text_for_tts`. `TextChunk.words_in_source` only finds words if `spans` is set.
#[pyfunction]
#[pyo3(signature=(text,encode_fn,*,max_tokens=280,split_by_sentence=true,min_tokens_per_chunk=25,spans=false))]
fn split_text_chunks(
    text: &str,
    encode_fn: &Bound<'_, PyAny>,
    max_tokens: usize,
    split_by_sentence: bool,
    min_tokens_per_chunk: usize,
    spans: bool,
) -> PyResult<Vec<TextChunk>> {
    let chunks = split_checked(encode_fn, max_tokens, |count| {
        let min = min_tokens_per_chunk;
        chunking::split_chunks(text, max_tokens, split_by_sentence, min, spans, count)
    }, |c| &c.text)?;
    let source = Arc::new(Source {
        text: text.to_owned(),
        offsets: Mutex::new(Offsets::new(text, |_| 1)),
    });
    Ok(chunks
        .into_iter()
        .map(|chunk| TextChunk {
            chunk,
            source: source.clone(),
        })
        .collect())
}

/// Run `split` with a token counter, and make sure that no chunk is too long.
fn split_checked<C>(
    encode_fn: &Bound<'_, PyAny>,
    max_tokens: usize,
    split: impl FnOnce(&dyn Fn(&str) -> PyResult<usize>) -> PyResult<Vec<C>>,
    text: impl Fn(&C) -> &str,
) -> PyResult<Vec<C>> {
    if max_tokens == 0 {
        return Err(PyValueError::new_err("max_tokens must be positive"));
    }
    let count = |s: &str| encode_fn.call1((s,))?.len();
    let chunks = split(&count)?;
    for chunk in &chunks {
        if count(text(chunk))? > max_tokens {
            return Err(PyValueError::new_err(
                "max_tokens cannot accommodate a single character",
            ));
        }
    }
    Ok(chunks)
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
    split_checked(encode_fn, max_tokens, |count| {
        chunking::split(text, max_tokens, split_by_sentence, min_tokens_per_chunk, count)
    }, |(chunk, _)| chunk)
}

pub(crate) fn max_pause_to_samples(max_pause_seconds: Option<f64>) -> PyResult<Option<usize>> {
    pokka_core::max_pause_samples(max_pause_seconds).map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature=(pcm, *, max_pause_seconds=Some(0.6)))]
fn trim_chunk_silence<'py>(
    py: Python<'py>,
    pcm: PyReadonlyArray1<'py, f32>,
    max_pause_seconds: Option<f64>,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let cap = max_pause_to_samples(max_pause_seconds)?;
    Ok(PyArray1::from_vec(
        py,
        audio::trim_chunk_silence_with_cap(pcm.as_slice()?, cap),
    ))
}

type TrimmedWithCuts<'py> = (Bound<'py, PyArray1<f32>>, usize, Vec<(usize, usize)>);

#[pyfunction]
#[pyo3(signature=(pcm, *, max_pause_seconds=Some(0.6)))]
fn trim_chunk_silence_with_cuts<'py>(
    py: Python<'py>,
    pcm: PyReadonlyArray1<'py, f32>,
    max_pause_seconds: Option<f64>,
) -> PyResult<TrimmedWithCuts<'py>> {
    let cap = max_pause_to_samples(max_pause_seconds)?;
    let (trimmed, map) = audio::trim_chunk_silence_with_map_and_cap(pcm.as_slice()?, cap);
    Ok((PyArray1::from_vec(py, trimmed), map.lead_dropped, map.interior_cuts))
}

#[pyfunction]
#[pyo3(signature=(attn, spans, lead_trim_samples, chunk_pcm, audio_offset_samples=0, shift_s=0.0, interior_cuts=None))]
#[allow(clippy::too_many_arguments)]
fn align_words<'py>(
    py: Python<'py>,
    attn: PyReadonlyArray2<'py, f32>,
    spans: Vec<SpanTuple>,
    lead_trim_samples: usize,
    chunk_pcm: PyReadonlyArray1<'py, f32>,
    audio_offset_samples: usize,
    shift_s: f64,
    interior_cuts: Option<Vec<(usize, usize)>>,
) -> PyResult<Bound<'py, PyList>> {
    let shape = attn.shape();
    let n_frames = shape[0];
    let text_len = shape[1];
    let attn_vec: Vec<f32> = attn.as_array().iter().copied().collect();
    let pcm_slice = chunk_pcm.as_slice()?;
    let span_vec = spans_from_tuples(spans);
    let trim_map = SilenceTrimMap::from_parts(lead_trim_samples, interior_cuts.unwrap_or_default());
    let words = py.allow_threads(|| {
        align_words_from_attention_with_map(
            &attn_vec,
            n_frames,
            text_len,
            &span_vec,
            &trim_map,
            pcm_slice,
            audio_offset_samples,
            shift_s,
        )
    });
    words_to_pylist(py, &words)
}

#[pyfunction]
fn vad_pack_voice<'py>(
    py: Python<'py>,
    pcm: PyReadonlyArray1<'py, f32>,
    max_samples: usize,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    Ok(PyArray1::from_vec(
        py,
        audio::vad_pack_voice(pcm.as_slice()?, max_samples),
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
        audio::apply_fade_in(&mut samples, fade_samples);
    } else {
        audio::apply_edge_fade(&mut samples, fade_samples);
    }
    PyArray1::from_vec(py, samples)
}

#[pyclass]
struct Trimmer {
    inner: Option<StreamSilenceTrimmer>,
    last_map: SilenceTrimMap,
}

#[pymethods]
impl Trimmer {
    #[new]
    #[pyo3(signature=(fade_samples, *, max_pause_seconds=Some(0.6)))]
    fn new(fade_samples: usize, max_pause_seconds: Option<f64>) -> PyResult<Self> {
        let cap = max_pause_to_samples(max_pause_seconds)?;
        Ok(Self {
            inner: Some(StreamSilenceTrimmer::with_max_pause(fade_samples, cap)),
            last_map: SilenceTrimMap::default(),
        })
    }
    fn push<'py>(
        &mut self,
        py: Python<'py>,
        pcm: PyReadonlyArray1<'py, f32>,
    ) -> PyResult<Option<Bound<'py, PyArray1<f32>>>> {
        let t = self
            .inner
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("stream finished"))?;
        let out = t.push(pcm.as_slice()?);
        self.last_map = t.trim_map();
        Ok(out.map(|v| PyArray1::from_vec(py, v)))
    }
    fn finish<'py>(&mut self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f32>>> {
        let t = self.inner.take()?;
        self.last_map = t.trim_map();
        t.finish().map(|v| PyArray1::from_vec(py, v))
    }
    #[getter]
    fn trimmed_lead_samples(&self) -> usize {
        self.last_map.lead_dropped
    }
    #[getter]
    fn interior_cuts(&self) -> Vec<(usize, usize)> {
        self.last_map.interior_cuts.clone()
    }
    fn map_raw_seconds(&self, raw_s: f64) -> f64 {
        self.last_map.map_raw_seconds(raw_s)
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

#[pyclass(name = "EnPosTagger")]
struct PyEnPosTagger(pokka_core::pos_tagger::EnPosTagger);

#[pymethods]
impl PyEnPosTagger {
    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<Self> {
        pokka_core::pos_tagger::EnPosTagger::from_bytes(data)
            .map(Self)
            .map_err(PyValueError::new_err)
    }

    #[staticmethod]
    fn from_file(path: std::path::PathBuf) -> PyResult<Self> {
        pokka_core::pos_tagger::EnPosTagger::from_file(path)
            .map(Self)
            .map_err(PyValueError::new_err)
    }

    fn tag(&self, tokens: Vec<String>) -> Vec<String> {
        let refs: Vec<&str> = tokens.iter().map(String::as_str).collect();
        self.0.tag(&refs).into_iter().map(str::to_owned).collect()
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Frontend>()?;
    m.add_class::<PyEnPosTagger>()?;
    m.add_class::<Trimmer>()?;
    m.add_class::<TextChunk>()?;
    m.add_function(wrap_pyfunction!(split_text_for_tts, m)?)?;
    m.add_function(wrap_pyfunction!(split_text_chunks, m)?)?;
    m.add_function(wrap_pyfunction!(detect_language, m)?)?;
    m.add_function(wrap_pyfunction!(trim_chunk_silence, m)?)?;
    m.add_function(wrap_pyfunction!(trim_chunk_silence_with_cuts, m)?)?;
    m.add_function(wrap_pyfunction!(align_words, m)?)?;
    m.add_function(wrap_pyfunction!(vad_pack_voice, m)?)?;
    m.add_function(wrap_pyfunction!(fade, m)?)?;
    m.add_function(wrap_pyfunction!(short_chunk_silence_samples, m)?)?;
    m.add_function(wrap_pyfunction!(default_chunk_max_steps, m)?)?;
    Ok(())
}
