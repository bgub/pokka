# `pokka-text`

Fast, zero-ML-dependency, `#![forbid(unsafe_code)]` pure-Rust multilingual TTS text normalizer, sentence chunker, and compact English POS tagger. Extracted from [Pokka](https://github.com/bgub/pokka) and compiles cleanly to native CPU and `wasm32-unknown-unknown` (~506 KiB gzipped WASM, or 1.73 MiB with the English POS model embedded).

## Features

- **Multilingual TTS Text Normalization (`pokka_text::normalizer`)**
  - **All 25 languages with full rule-based TN (`SUPPORTED_LANGUAGES`):**
    `en` (`en-US`, `en-GB`, `en-AU`), `fr`, `es`, `pt`, `de`, `cs`, `it`, `ru` (unstressed), `uk`, `pl`, `nl`, `sv`, `tr`, `ar`, `fa`, `ur`, `hi`, `bn`, `th`, `vi`, `id`, `zh`, `yue`, `ja`, `ko`.
  - Handles native numeral scripts (`٠-٩`, `۰-۹`, `०-९`, `০-৯`, `๐-๙`), cardinals, decimals, ordinals, currencies, percentages, dates, times, temperatures, units, fractions, math, Unicode superscript powers (`10⁻¹²`, `10⁶`, `m²`, `m³`), phones, URLs/emails/filepaths, and Unicode cleanup (`clean_text`).
  - **Conservative by design for neural TTS:** leaves well-understood tech tokens (`1080p`, `H264`, `32B`) untouched rather than over-rewriting.
  - **Pluggable pass-through:** supply custom `preserve_patterns` regexes (e.g. SSML `<break time="500ms"/>`) via `NormalizeOptions` — zero model-specific markup baked in.
  - Any other ISO-639 code still runs deterministic Unicode cleanup (`clean_text`).
- **Script + Trigram Language Detection (`pokka_text::language`)**
  - Zero-ML-dependency `detect_language(text)` across all 25 languages (Unicode script detection + character-trigram/stopword/diacritic scoring for the 13 Latin-script languages).
- **Compact English POS Tagger (`pokka_text::pos_tagger`)**
  - `1.29 MB` int8 Averaged Perceptron (`PPOS` v1 format) with exact `i32` integer scoring — bit-exact across Rust, WASM, and Python.
  - Permissively licensed (Apache-2.0 / MIT compatible; distilled from `spaCy en_core_web_sm` onto public-domain prose, zero GPL / CC-BY-SA).
  - Includes `tokenize_en`, `EnPosTagger::from_file`, `EnPosTagger::from_bytes`, `EnPosTagger::tag_text`, optional `embedded-en-pos` Cargo feature, and an optional `pos_tagger::misaki` helper module.
- **TTS Sentence & Clause Chunker (`pokka_text::chunking`)**
  - Abbreviation- and decimal-safe sentence splitting (`Dr.`, `U.S.`, `$1,482.50`, multilingual punctuation `。！？؟।`) with progressive clause/word/scalar fallback and short-fragment merging (`split` / `split_by_chars`).

## Usage

```rust
use pokka_text::{normalize, normalize_with, split_by_chars, NormalizeOptions};
use regex::Regex;

assert_eq!(
    normalize("Dr. Chen arrives at 3:45 PM with $12.50.", "en"),
    "Doctor Chen arrives at three forty-five P M with twelve dollars and fifty cents."
);
assert_eq!(normalize("ราคา 199 บาท", "th"), "ราคา หนึ่งร้อยเก้าสิบเก้าบาท");
assert_eq!(normalize("数值为1.5×10⁻¹²", "zh"), "数值为一点五乘以十的负十二次方");

let ssml = Regex::new(r"<[^>]+>").unwrap();
let opts = NormalizeOptions {
    variety: Some("en-GB"),
    preserve_patterns: &[&ssml],
    ..Default::default()
};
let out = normalize_with(r#"Wait <break time="500ms"/> for 10⁻¹²."#, "en", &opts);

let chunks = split_by_chars("Dr. Lu said hello. Next sentence.", 40, true, 0);
```

With the `embedded-en-pos` feature enabled (or `EnPosTagger::from_file("en_pos.bin.gz")`):

```rust
#[cfg(feature = "embedded-en-pos")]
{
    use pokka_text::EnPosTagger;
    let tagger = EnPosTagger::embedded();
    let tagged = tagger.tag_text("She read the book yesterday.");
    assert_eq!(tagged[1], ("read", "VBD"));
}
```

## License

Apache-2.0. See [`pokka/frontend/assets/LICENSES.md`](../../pokka/frontend/assets/LICENSES.md) for asset provenance.
