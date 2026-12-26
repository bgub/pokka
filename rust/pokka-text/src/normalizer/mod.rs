//! Multilingual TTS text normalizer (`NORMALIZER_VERSION = "5.0.2"`).
//! Covers all 25 languages (`en`, `fr`, `es`, `pt`, `de`, `cs`, `it`, `ru`, `uk`,
//! `pl`, `nl`, `sv`, `tr`, `ar`, `fa`, `ur`, `hi`, `bn`, `th`, `vi`, `id`, `zh`,
//! `yue`, `ja`, `ko`), pluggable sentinel preservation, and Unicode cleanup.

mod ar;
mod bn;
mod common;
mod cs;
mod de;
mod en;
mod es;
mod fa;
mod fr;
mod hi;
mod id;
mod it;
mod ja;
mod ko;
mod nl;
mod pl;
mod pt;
mod ru;
mod sv;
mod th;
mod tr;
mod uk;
mod ur;
mod vi;
mod zh;

use common::collapse_ws;
use regex::{Captures, Regex};
use std::sync::OnceLock;
use unicode_normalization::UnicodeNormalization;

pub use ar::{ar_decimal_to_words, ar_int_to_words, normalize_ar};
pub use bn::{bn_decimal_to_words, bn_int_to_words, normalize_bn};
pub use cs::{cs_decimal_to_words, cs_int_to_words, normalize_cs};
pub use de::{de_decimal_to_words, de_int_to_words, normalize_de};
pub use en::{
    en_decimal_to_words, en_digits_to_words, en_int_to_words, en_ordinal_to_words,
    en_year_to_words, normalize_en,
};
pub use es::{es_decimal_to_words, es_int_to_words, normalize_es};
pub use fa::{fa_decimal_to_words, fa_int_to_words, normalize_fa};
pub use fr::{fr_decimal_to_words, fr_int_to_words, fr_ordinal_to_words, normalize_fr};
pub use hi::{hi_decimal_to_words, hi_int_to_words, normalize_hi};
pub use id::{id_decimal_to_words, id_int_to_words, normalize_id};
pub use it::{it_decimal_to_words, it_int_to_words, normalize_it};
pub use ja::{ja_decimal_to_words, ja_int_to_words, normalize_ja};
pub use ko::{ko_decimal_to_words, ko_int_to_words, normalize_ko};
pub use nl::{nl_decimal_to_words, nl_int_to_words, normalize_nl};
pub use pl::{normalize_pl, pl_decimal_to_words, pl_int_to_words};
pub use pt::{normalize_pt, pt_decimal_to_words, pt_int_to_words};
pub use ru::{normalize_ru, ru_decimal_to_words, ru_int_to_words};
pub use sv::{normalize_sv, sv_decimal_to_words, sv_int_to_words};
pub use th::{normalize_th, th_decimal_to_words, th_int_to_words};
pub use tr::{normalize_tr, tr_decimal_to_words, tr_int_to_words};
pub use uk::{normalize_uk, uk_decimal_to_words, uk_int_to_words};
pub use ur::{normalize_ur, ur_decimal_to_words, ur_int_to_words};
pub use vi::{normalize_vi, vi_decimal_to_words, vi_int_to_words};
pub use zh::{normalize_yue, normalize_zh, zh_int_to_words};

pub const NORMALIZER_VERSION: &str = "5.0.2";

/// All 25 languages with dedicated numeric/unit/date/currency normalization rules.
/// Any other ISO-639 code still runs Unicode cleanup (`clean_text`).
pub const SUPPORTED_LANGUAGES: &[&str] = &[
    "en", "fr", "es", "pt", "de", "cs", "it", "ru", "uk", "pl", "nl", "sv", "tr", "ar", "fa", "ur",
    "hi", "bn", "th", "vi", "id", "zh", "yue", "ja", "ko",
];

/// Returns `true` if `language` has dedicated normalization rules beyond [`clean_text`].
pub fn is_supported_language(language: &str) -> bool {
    SUPPORTED_LANGUAGES.contains(&language)
}

// Unicode decimal digits occur in consecutive groups of ten. Convert them
// only for languages with rules that interpret numbers, leaving other scripts untouched.
fn ascii_decimal(c: char) -> char {
    use unicode_general_category::{get_general_category, GeneralCategory::DecimalNumber};
    if c.is_ascii() || get_general_category(c) != DecimalNumber {
        return c;
    }
    let mut first = c as u32;
    while char::from_u32(first - 1).is_some_and(|prev| get_general_category(prev) == DecimalNumber)
    {
        first -= 1;
    }
    char::from_digit((c as u32 - first) % 10, 10).unwrap()
}

/// Strip emojis/control/format characters (preserving ZWNJ/ZWJ for scripts that need them),
/// normalize curly apostrophes for Latin scripts, collapse whitespace, and NFC-normalize.
pub fn clean_text(text: &str, language: &str) -> String {
    let keep_joiners = matches!(language, "fa" | "ur" | "ar" | "hi" | "bn" | "th");
    let latin_apos = matches!(
        language,
        "en" | "fr" | "es" | "de" | "it" | "pt" | "nl" | "cs" | "pl" | "sv" | "tr" | "id" | "vi"
    );
    let nfc: String = text.nfc().collect();
    static EMOJI: OnceLock<Regex> = OnceLock::new();
    let emoji = EMOJI.get_or_init(|| {
        Regex::new(concat!(
            r"\p{Extended_Pictographic}[\u{fe0e}\u{fe0f}\p{Emoji_Modifier}]*(?:\u{200d}\p{Extended_Pictographic}[\u{fe0e}\u{fe0f}\p{Emoji_Modifier}]*)+|",
            r"[#*0-9]\u{fe0f}?\u{20e3}|[\p{Extended_Pictographic}\p{Regional_Indicator}\p{Emoji_Modifier}\u{2700}-\u{27bf}\u{fe0e}\u{fe0f}\u{0640}]"
        ))
        .unwrap()
    });
    let nfc = emoji.replace_all(&nfc, "");
    let mut cleaned = String::with_capacity(nfc.len());
    for ch in nfc.chars() {
        if ch.is_control()
            || unicode_general_category::get_general_category(ch)
                == unicode_general_category::GeneralCategory::Format
        {
            if keep_joiners && matches!(ch, '\u{200C}' | '\u{200D}') {
                cleaned.push(ch);
            } else if ch.is_whitespace() {
                cleaned.push(' ');
            }
            continue;
        }
        if latin_apos && matches!(ch, '\u{2018}' | '\u{2019}') {
            cleaned.push('\'');
        } else {
            cleaned.push(ch);
        }
    }
    collapse_ws(&cleaned).nfc().collect()
}

/// Stash matches of `patterns` behind Private-Use-Area sentinels so downstream rules
/// leave caller markup (e.g. SSML tags or phoneme overrides) verbatim.
fn stash_patterns(mut text: String, patterns: &[&Regex]) -> (String, Vec<(String, String)>) {
    let mut saved: Vec<(String, String)> = Vec::new();
    for &re in patterns {
        text = re
            .replace_all(&text, |c: &Captures| {
                let idx = saved.len();
                let mut tag = String::with_capacity(6);
                tag.push('\u{E000}');
                for shift in [12u32, 8, 4, 0] {
                    let nib = ((idx >> shift) & 0xF) as u32;
                    tag.push(char::from_u32(0xE010 + nib).unwrap());
                }
                tag.push('\u{E001}');
                saved.push((tag.clone(), c[0].to_string()));
                tag
            })
            .into_owned();
    }
    (text, saved)
}

// ============================================================================
// Public entry points
// ============================================================================

/// Options controlling multilingual text normalization.
#[derive(Default)]
pub struct NormalizeOptions<'a> {
    /// Optional regional variety (e.g. `"en-US"`, `"en-GB"`, `"en-AU"`).
    pub variety: Option<&'a str>,
    /// Optional predicate returning `true` for known English words (used to avoid
    /// spelling out common ALL-CAPS English words like `"THE"` or `"STOP"`).
    pub is_known_en_word: Option<&'a dyn Fn(&str) -> bool>,
    /// Optional caller-supplied regexes whose matches are preserved verbatim
    /// across normalization passes (e.g. SSML tags or custom phoneme markup).
    pub preserve_patterns: &'a [&'a Regex],
}

/// Normalize text for TTS using default options.
pub fn normalize(text: &str, language: &str) -> String {
    normalize_with(text, language, &NormalizeOptions::default())
}

/// Normalize text for TTS with explicit [`NormalizeOptions`].
pub fn normalize_with(text: &str, language: &str, opts: &NormalizeOptions<'_>) -> String {
    let mut s = clean_text(text, language);
    if s.is_empty() {
        return s;
    }

    let saved = if opts.preserve_patterns.is_empty() {
        Vec::new()
    } else {
        let (stashed, saved) = stash_patterns(s, opts.preserve_patterns);
        s = stashed;
        saved
    };

    if is_supported_language(language) && !s.is_ascii() {
        s = s.chars().map(ascii_decimal).collect();
    }

    s = match language {
        "en" => match opts.is_known_en_word {
            Some(f) => normalize_en(&s, f, opts.variety),
            None => normalize_en(&s, |_| false, opts.variety),
        },
        "fr" => normalize_fr(&s),
        "es" => normalize_es(&s),
        "pt" => normalize_pt(&s),
        "de" => normalize_de(&s),
        "cs" => normalize_cs(&s),
        "it" => normalize_it(&s),
        "ru" => normalize_ru(&s),
        "uk" => normalize_uk(&s),
        "pl" => normalize_pl(&s),
        "nl" => normalize_nl(&s),
        "sv" => normalize_sv(&s),
        "tr" => normalize_tr(&s),
        "ar" => normalize_ar(&s),
        "fa" => normalize_fa(&s),
        "ur" => normalize_ur(&s),
        "hi" => normalize_hi(&s),
        "bn" => normalize_bn(&s),
        "th" => normalize_th(&s),
        "vi" => normalize_vi(&s),
        "id" => normalize_id(&s),
        "zh" => normalize_zh(&s),
        "yue" => normalize_yue(&s),
        "ja" => normalize_ja(&s),
        "ko" => normalize_ko(&s),
        _ => s,
    };

    for (tag, orig) in saved {
        s = s.replace(&tag, &orig);
    }
    s
}
