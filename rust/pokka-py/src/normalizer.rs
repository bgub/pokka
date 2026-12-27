//! Python bindings for the shared Rust text normalizer (backed by `intone`).
use pokka_core::normalizer as core;
use pyo3::prelude::*;

#[pyfunction]
#[pyo3(signature=(text, language, *, en_known_words=None, variety=None, preserve_overrides=false))]
fn normalize_text(
    text: &str,
    language: &str,
    en_known_words: Option<&Bound<'_, PyAny>>,
    variety: Option<&str>,
    preserve_overrides: bool,
) -> String {
    let _ = en_known_words;
    core::normalize_text(text, language, variety, preserve_overrides)
}

#[pyfunction]
fn clean_text(text: &str, language: &str) -> String {
    core::clean_text(text, language)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("NORMALIZER_VERSION", core::NORMALIZER_VERSION)?;
    m.add_function(wrap_pyfunction!(normalize_text, m)?)?;
    m.add_function(wrap_pyfunction!(clean_text, m)?)?;
    Ok(())
}
