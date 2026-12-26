//! `pokka-text` — Fast, pure-Rust multilingual TTS text normalization,
//! sentence chunking, and compact English POS tagging.
//!
//! Compiles cleanly to native CPU and `wasm32-unknown-unknown` with zero Python,
//! C/C++, or ML framework dependencies.

#![forbid(unsafe_code)]

pub mod chunking;
pub mod language;
pub mod normalizer;
pub mod pos_tagger;

pub use chunking::{split as split_chunks, split_by_chars};
pub use language::detect as detect_language;
pub use normalizer::{
    clean_text, is_supported_language, normalize, normalize_with, NormalizeOptions,
    NORMALIZER_VERSION, SUPPORTED_LANGUAGES,
};
pub use pos_tagger::{tokenize_en, EnPosTagger};
