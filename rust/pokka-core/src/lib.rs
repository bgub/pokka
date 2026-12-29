pub mod align;
pub mod audio;
pub mod bpe;
pub mod config;
pub mod flow;
pub mod frontend;
pub mod mimi;
pub mod model;
pub mod ops;
mod pool;
mod readings;
#[cfg(not(target_arch = "wasm32"))]
pub mod runtime;
pub mod safetensors;
mod sampling;
pub mod transformer;
pub mod vocos;
#[cfg(any(feature = "wgpu-gpu", feature = "wgpu-web"))]
pub mod wgpu_backend;

pub mod language {
    pub use intone::detect_language as detect;
}

/// English POS tagger re-exported from [`intone::pos`] with Pokka's Misaki
/// heteronym resolution rules.
pub mod pos_tagger {
    pub use intone::pos::{tokenize_en, EnPosTagger};

    use std::collections::HashMap;

    const NON_POS_KEYS: &[&str] = &[
        "STRONG",
        "CONSONANT",
        "VOWEL",
        "ARGUE",
        "DRAIN",
        "SEW",
        "None",
    ];

    /// Return true if a Misaki dict entry is POS-keyed (and not semantic/phonological/weak-strong).
    pub fn is_resolvable_heteronym(entry: &HashMap<String, Option<String>>) -> bool {
        !entry.keys().any(|k| NON_POS_KEYS.contains(&k.as_str()))
    }

    /// Resolve a Misaki heteronym dict using a Penn Treebank POS tag.
    ///
    /// Mirrors `pokka.frontend.pos_tagger.resolve_en_heteronym` bit-for-bit.
    pub fn resolve_en_heteronym<'a>(
        word: &str,
        entry: &'a HashMap<String, Option<String>>,
        tag: &str,
        next_word: Option<&str>,
    ) -> Option<&'a str> {
        if !is_resolvable_heteronym(entry) {
            return None;
        }

        let low = word.to_lowercase();

        // `used`: /jˈust/ ONLY when immediately followed by "to" (case-insensitive);
        // otherwise /jˈuzd/ ("He used a hammer").
        if low == "used" {
            let key = if next_word.is_some_and(|nw| nw.eq_ignore_ascii_case("to")) {
                "VBD"
            } else {
                "DEFAULT"
            };
            return entry.get(key).and_then(|v| v.as_deref());
        }

        // `Polish` vs `polish`: capitalized `Polish` -> /pˈOlɪʃ/ unless verb ("Polish the silver");
        // lowercase `polish` (verb or noun, e.g. "nail polish") -> /pˈɑlɪʃ/.
        if low == "polish" {
            let key = if word == "Polish" && !tag.starts_with("VB") {
                "ADJ"
            } else {
                "VERB"
            };
            return entry.get(key).and_then(|v| v.as_deref());
        }

        // Exact PTB tag first (VBD, VBN, DT only — intentionally excluding VBP so
        // present non-3sg "I read books" uses DEFAULT /ɹˈid/ instead of past tense).
        if matches!(tag, "VBD" | "VBN" | "DT") {
            if let Some(val) = entry.get(tag) {
                return val.as_deref();
            }
        }

        // Coarse Penn Treebank -> Misaki tag mapping.
        let mapped = if tag.starts_with("NN") {
            Some("NOUN")
        } else if tag.starts_with("VB") {
            Some("VERB")
        } else if tag.starts_with("JJ") {
            Some("ADJ")
        } else if tag.starts_with("RB") {
            Some("ADV")
        } else {
            None
        };

        if let Some(mkey) = mapped {
            if let Some(val) = entry.get(mkey) {
                return val.as_deref();
            }
        }

        entry.get("DEFAULT").and_then(|v| v.as_deref())
    }
}

fn raw_intone_tags() -> intone::Tags {
    intone::Tags {
        ssml: intone::TagMode::Text,
        bracketed: intone::TagMode::Text,
        angle_tags: intone::TagMode::Text,
        parenthesized: intone::TagMode::Text,
    }
}

/// Sentence/clause chunking backed by [`intone::chunk_with`] with Pokka's
/// per-language token budget defaults, single-newline paragraph breaks, and
/// short-tail merging.
pub mod chunking {
    use super::raw_intone_tags;
    use crate::align::WordSpan;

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

    enum SplitErr<E> {
        Count(E),
        Lang,
    }

    impl<E> From<intone::UnsupportedLanguage> for SplitErr<E> {
        fn from(_: intone::UnsupportedLanguage) -> Self {
            Self::Lang
        }
    }

    fn needs_space_between(left: &str, right: &str) -> bool {
        let is_cjk = |c: char| {
            matches!(
                c as u32,
                0x3000..=0x303F | 0x3040..=0x30FF | 0x3400..=0x4DBF
                | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0xFF01..=0xFF60
            )
        };
        let (Some(a), Some(b)) = (left.chars().next_back(), right.chars().next()) else {
            return false;
        };
        !(is_cjk(a) && is_cjk(b))
    }

    /// Part of a longer text, small enough to synthesize at once.
    #[derive(Debug, Clone)]
    pub struct Chunk {
        pub text: String,
        pub paragraph_end: bool,
        /// Where the words of `text` are in the source text.
        spans: Vec<intone::Span>,
    }

    impl Chunk {
        /// Point words of this chunk's text at `source`, the text that was split.
        pub fn words_in_source(&self, source: &str, words: &[WordSpan]) -> Vec<WordSpan> {
            crate::align::words_in_source(source, &self.text, words, &self.spans)
        }
    }

    /// Split `text` into `(chunk, is_paragraph_end)` pairs bounded by `count(chunk) <= max`.
    pub fn split<E>(
        text: &str,
        max: usize,
        by_sentence: bool,
        min: usize,
        count: impl FnMut(&str) -> Result<usize, E>,
    ) -> Result<Vec<(String, bool)>, E> {
        let chunks = split_chunks(text, max, by_sentence, min, false, count)?;
        Ok(chunks.into_iter().map(|c| (c.text, c.paragraph_end)).collect())
    }

    /// [`split`], keeping track of where words came from if `spans` is set. Only then can
    /// [`Chunk::words_in_source`] find them.
    pub fn split_chunks<E>(
        text: &str,
        max: usize,
        by_sentence: bool,
        min: usize,
        spans: bool,
        mut count: impl FnMut(&str) -> Result<usize, E>,
    ) -> Result<Vec<Chunk>, E> {
        // Use `"fa"` with `expand: false` so `intone`'s internal Unicode cleanup preserves
        // ZWNJ/ZWJ joiners and leaves curly apostrophes untouched until per-language normalization.
        let opts = intone::Options {
            lang: "fa".to_string(),
            expand: false,
            tags: raw_intone_tags(),
            ..intone::Options::default()
        };
        // Keep chunk 0 short (`min`) for fast streaming TTFA, then merge subsequent sentences
        // within each paragraph up to `merge_min..max` for smoother long-form prosody & speaker consistency.
        let merge_min = 210usize.min(max).max(min);

        let mut chunks: Vec<Chunk> = Vec::new();
        for para in text.lines().map(str::trim).filter(|s| !s.is_empty()) {
            let cfg = intone::ChunkConfig {
                max_chars: max,
                min_chars: if !by_sentence {
                    Some(vec![max])
                } else if min > 0 {
                    if chunks.is_empty() {
                        Some(vec![min, merge_min])
                    } else {
                        Some(vec![merge_min])
                    }
                } else {
                    None
                },
                abbreviations: Vec::new(),
                spans,
            };
            let mut line_chunks = match intone::chunk_with(para, cfg, &opts, |s| {
                count(s).map_err(SplitErr::Count)
            }) {
                Ok(c) => c,
                Err(SplitErr::Count(e)) => return Err(e),
                Err(SplitErr::Lang) => unreachable!("static lang 'fa' is supported"),
            };
            if line_chunks.is_empty() {
                continue;
            }
            if let Some(last) = chunks.last_mut() {
                last.paragraph_end = true;
            }
            if by_sentence && min > 0 && line_chunks.len() >= 2 {
                let tail_len = count(&line_chunks.last().unwrap().text)?;
                if tail_len < min {
                    let prev_idx = line_chunks.len() - 2;
                    let sep = if needs_space_between(
                        &line_chunks[prev_idx].text,
                        &line_chunks[prev_idx + 1].text,
                    ) {
                        " "
                    } else {
                        ""
                    };
                    let combined = format!(
                        "{}{sep}{}",
                        line_chunks[prev_idx].text,
                        line_chunks[prev_idx + 1].text
                    );
                    if count(&combined)? <= max {
                        let tail = line_chunks.pop().unwrap();
                        let shift = combined.len() - tail.text.len();
                        line_chunks[prev_idx].text = combined;
                        line_chunks[prev_idx].spans.extend(tail.spans.into_iter().map(|mut s| {
                            s.norm_start += shift;
                            s.norm_end += shift;
                            s
                        }));
                    }
                }
            }
            let para_start = para.as_ptr() as usize - text.as_ptr() as usize;
            chunks.extend(line_chunks.into_iter().map(|mut c| {
                for s in &mut c.spans {
                    s.raw_start += para_start;
                    s.raw_end += para_start;
                }
                Chunk {
                    text: c.text,
                    paragraph_end: false,
                    spans: c.spans,
                }
            }));
        }
        Ok(chunks)
    }
}

/// Multilingual text normalizer backed by [`intone`] with Pokka reserved-tag
/// and inline pronunciation-override preservation.
pub mod normalizer {
    use super::raw_intone_tags;
    use regex::Regex;
    use std::sync::OnceLock;

    pub const NORMALIZER_VERSION: &str = "5.0.2";

    /// Strip emojis, control/format chars, normalize whitespace & NFC without expanding numbers.
    pub fn clean_text(text: &str, language: &str) -> String {
        let mut opts = intone::Options {
            lang: language.to_string(),
            expand: false,
            tags: raw_intone_tags(),
            ..intone::Options::default()
        };
        match intone::normalize(text, &opts) {
            Ok(s) => s,
            Err(_) => {
                // Fallback with neutral cleanup (keep_joiners=false, latin_apos=false).
                opts.lang = "ru".to_string();
                intone::normalize(text, &opts).unwrap_or_else(|_| text.to_string())
            }
        }
    }

    /// Normalize text while preserving Pokka reserved tags (`<|...|>`, `<en:...>`, ...)
    /// and optional inline pronunciation overrides (`[word](/ipa/)`, `[pinyin1]`).
    pub fn normalize_text(
        text: &str,
        language: &str,
        variety: Option<&str>,
        preserve_overrides: bool,
    ) -> String {
        let mut opts = options(language, variety, preserve_overrides);
        if let Ok(s) = intone::normalize(text, &opts) {
            return s;
        }
        if opts.lang != language {
            opts.lang = language.to_string();
            if let Ok(s) = intone::normalize(text, &opts) {
                return s;
            }
        }
        clean_text(text, language)
    }

    /// [`normalize_text`] without overrides, plus the raw text each normalized word came from.
    pub(crate) fn normalize_text_with_spans(
        text: &str,
        language: &str,
        variety: Option<&str>,
    ) -> intone::Normalized {
        let mut opts = options(language, variety, false);
        if let Ok(n) = intone::normalize_with_spans(text, &opts) {
            return n;
        }
        if opts.lang != language {
            opts.lang = language.to_string();
            if let Ok(n) = intone::normalize_with_spans(text, &opts) {
                return n;
            }
        }
        // Same neutral cleanup as `clean_text` for languages Intone doesn't know.
        let opts = intone::Options {
            lang: "ru".to_string(),
            expand: false,
            tags: raw_intone_tags(),
            ..intone::Options::default()
        };
        intone::normalize_with_spans(text, &opts).expect("\"ru\" is supported")
    }

    fn options(language: &str, variety: Option<&str>, preserve_overrides: bool) -> intone::Options {
        static PATTERNS: OnceLock<(Regex, Regex, Regex)> = OnceLock::new();
        let (re_reserved, re_en_fr_ov, re_cjk_ov) = PATTERNS.get_or_init(|| {
            (
                Regex::new(r"<(?:\||zh:|ja:|ko:|yue:|en:|fr:)[^>\s]{1,32}>").unwrap(),
                Regex::new(r"\[[^\[\]]+\]\(/[^/]+/\)").unwrap(),
                Regex::new(r"\[(?:[a-züê:]+[1-6]|[ぁ-ゖァ-ヺー]+)\]").unwrap(),
            )
        });
        let mut preserve_patterns = vec![re_reserved.clone()];
        if preserve_overrides {
            if matches!(language, "en" | "fr") {
                preserve_patterns.push(re_en_fr_ov.clone());
            } else {
                preserve_patterns.push(re_cjk_ov.clone());
            }
        }
        let lang_tag = match (language, variety) {
            ("en", Some(v)) => v,
            _ => language,
        };
        intone::Options {
            lang: lang_tag.to_string(),
            tags: raw_intone_tags(),
            preserve_patterns,
            ..intone::Options::default()
        }
    }
}

pub use align::{LiveWordStream, WordSpan, WordTimestamp};
pub use audio::{
    apply_edge_fade, default_chunk_max_steps, filter_silence_stop, is_short_single_clause,
    max_pause_samples, pause_samples, short_chunk_silence_samples, trim_chunk_silence,
    trim_chunk_silence_with_cap, trim_chunk_silence_with_map,
    trim_chunk_silence_with_map_and_cap, vad_pack_voice, ChunkAccumulator, SilenceStopMonitor,
    SilenceTrimMap, StreamSilenceTrimmer, DEFAULT_FADE_SAMPLES, DEFAULT_MAX_PAUSE_SAMPLES,
    DEFAULT_MAX_PAUSE_SECONDS, DEFAULT_PARAGRAPH_PAUSE_SAMPLES, DEFAULT_SENTENCE_PAUSE_SAMPLES,
    SAMPLE_RATE, SHORT_CHUNK_SILENCE_SAMPLES,
};
pub use config::BundleConfig;
pub use frontend::PokkaFrontend;
pub use readings::Reading;
pub use model::{GenParams, GenStats, PokkaModel};
#[cfg(not(target_arch = "wasm32"))]
pub use runtime::Runtime;
#[cfg(any(feature = "wgpu-gpu", feature = "wgpu-web"))]
pub use wgpu_backend::WgpuEngine;

#[cfg(any(
    feature = "wgpu-gpu",
    feature = "wgpu-web",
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
