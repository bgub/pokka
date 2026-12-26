pub mod config;
pub mod flow;
pub mod frontend;
pub mod mimi;
pub mod model;
pub mod ops;
mod pool;
mod readings;
pub mod safetensors;
mod sampling;
pub mod transformer;
pub mod vocos;
#[cfg(any(feature = "wgpu-gpu", feature = "wgpu-web"))]
pub mod wgpu_backend;

pub use pokka_text::{language, pos_tagger};

/// Sentence/clause chunking re-exported from [`pokka_text::chunking`] with Pokka's
/// per-language token budget defaults.
pub mod chunking {
    pub use pokka_text::chunking::*;

    /// Recommended per-chunk token budget by language.
    /// Cantonese (`yue`) emits 3 phonetic tokens per character (onset + rime + tone)
    /// and has an ~8s training-segment EOS prior, so capping chunks at 110 tokens
    /// splits multi-clause sentences cleanly at commas and prevents early EOS.
    pub fn default_max_tokens(language: &str) -> usize {
        match language {
            "yue" => 110,
            _ => 280,
        }
    }
}

/// Multilingual text normalizer re-exported from [`pokka_text::normalizer`] with
/// Pokka reserved-tag and inline pronunciation-override preservation.
pub mod normalizer {
    pub use pokka_text::normalizer::*;

    use regex::Regex;
    use std::sync::OnceLock;

    /// Normalize text while preserving Pokka reserved tags (`<|...|>`, `<en:...>`, ...)
    /// and optional inline pronunciation overrides (`[word](/ipa/)`, `[pinyin1]`).
    pub fn normalize_text<F>(
        text: &str,
        language: &str,
        en_is_known: F,
        variety: Option<&str>,
        preserve_overrides: bool,
    ) -> String
    where
        F: Fn(&str) -> bool,
    {
        static PATTERNS: OnceLock<(Regex, Regex, Regex)> = OnceLock::new();
        let (re_reserved, re_en_fr_ov, re_cjk_ov) = PATTERNS.get_or_init(|| {
            (
                Regex::new(r"<(?:\||zh:|ja:|ko:|yue:|en:|fr:)[^>\s]{1,32}>").unwrap(),
                Regex::new(r"\[[^\[\]]+\]\(/[^/]+/\)").unwrap(),
                Regex::new(r"\[(?:[a-züê:]+[1-6]|[ぁ-ゖァ-ヺー]+)\]").unwrap(),
            )
        });
        let ov_re = if matches!(language, "en" | "fr") {
            re_en_fr_ov
        } else {
            re_cjk_ov
        };
        let both = [re_reserved, ov_re];
        let reserved_only = [re_reserved];
        let opts = NormalizeOptions {
            variety,
            is_known_en_word: Some(&en_is_known),
            preserve_patterns: if preserve_overrides {
                &both
            } else {
                &reserved_only
            },
        };
        normalize_with(text, language, &opts)
    }
}

pub use config::BundleConfig;
pub use frontend::{
    apply_edge_fade, default_chunk_max_steps, is_short_single_clause, short_chunk_silence_samples,
    trim_chunk_silence, PokkaFrontend, SilenceStopMonitor, StreamSilenceTrimmer,
    SHORT_CHUNK_SILENCE_SAMPLES,
};
pub use model::{GenParams, GenStats, PokkaModel};
#[cfg(any(feature = "wgpu-gpu", feature = "wgpu-web"))]
pub use wgpu_backend::WgpuEngine;

#[cfg(any(
    all(feature = "wgpu-gpu", target_os = "macos", target_arch = "aarch64"),
    all(
        any(target_os = "linux", target_os = "windows"),
        any(target_arch = "x86_64", target_arch = "aarch64")
    )
))]
mod gpu_common;

#[cfg(all(feature = "wgpu-gpu", target_os = "macos", target_arch = "aarch64"))]
mod metal_backend;
#[cfg(all(feature = "wgpu-gpu", target_os = "macos", target_arch = "aarch64"))]
pub use metal_backend::MetalEngine;

#[cfg(all(
    any(target_os = "linux", target_os = "windows"),
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub(crate) mod cuda_backend;
#[cfg(all(
    any(target_os = "linux", target_os = "windows"),
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub use cuda_backend::CudaEngine;
