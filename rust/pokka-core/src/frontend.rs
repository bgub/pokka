//! Pure-Rust Pokka v5 frontend: ByteLevel BPE tokenizer, rule-based normalizer,
//! Misaki EN / FR IPA / RU stress / KO Jamo phonetic routing, and sentence chunking.
//! Compiles cleanly to native CPU and `wasm32-unknown-unknown` with zero Python/C deps.

use flate2::read::GzDecoder;
use serde::de::{Deserializer, MapAccess, Visitor};
use serde::Deserialize;
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use unicode_normalization::UnicodeNormalization;

// ============================================================================
// Pure-Rust ByteLevel BPE Tokenizer (loads HuggingFace tokenizer-v5.json)
// ============================================================================

#[derive(Deserialize)]
struct HfTokenizerJson {
    #[serde(default)]
    added_tokens: Vec<HfAddedToken>,
    model: HfBpeModel,
}

#[derive(Deserialize)]
struct HfAddedToken {
    id: u32,
    content: String,
}

#[derive(Deserialize)]
struct HfBpeModel {
    vocab: HashMap<String, u32>,
    #[serde(default)]
    merges: Vec<serde_json::Value>,
}

/// GPT-2 ByteLevel mapping: maps every byte 0..=255 to a printable Unicode scalar.
fn build_byte_to_unicode() -> [char; 256] {
    let mut bs: Vec<u32> = Vec::with_capacity(256);
    for b in b'!'..=b'~' {
        bs.push(b as u32);
    }
    for b in 0xA1u32..=0xACu32 {
        bs.push(b);
    }
    for b in 0xAEu32..=0xFFu32 {
        bs.push(b);
    }
    let mut cs = bs.clone();
    let mut n = 0u32;
    for b in 0u32..256 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut table = ['\0'; 256];
    for (b, c) in bs.into_iter().zip(cs) {
        table[b as usize] = char::from_u32(c).unwrap();
    }
    table
}

// Unicode Alphabetic includes combining marks. ByteLevel uses General_Category=L.
fn is_letter(c: char) -> bool {
    use unicode_general_category::{get_general_category, GeneralCategory::*};
    matches!(
        get_general_category(c),
        UppercaseLetter | LowercaseLetter | TitlecaseLetter | ModifierLetter | OtherLetter
    )
}

/// GPT-2 ByteLevel pre-tokenization (pure Rust, zero regex crate needed!):
/// `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
fn gpt2_pretokenize(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut i = 0;

    while i < len {
        let rest = &text[i..];

        // 1. Contractions ('s, 't, 're, 've, 'm, 'll, 'd)
        if rest.starts_with('\'') {
            let mut matched = 0usize;
            for pat in ["'re", "'ve", "'ll", "'s", "'t", "'m", "'d"] {
                if rest.starts_with(pat) {
                    matched = pat.len();
                    break;
                }
            }
            if matched > 0 {
                out.push(&text[i..i + matched]);
                i += matched;
                continue;
            }
        }

        // Peek first char (and second if first is ASCII space)
        let mut chars = rest.char_indices();
        let (_, c0) = chars.next().unwrap();

        // Optional single leading space before letters / numbers / symbols
        let (has_lead_space, lead_len, first_after) = if c0 == ' ' {
            if let Some((idx1, c1)) = chars.next() {
                if !c1.is_whitespace() {
                    (true, idx1, Some(c1))
                } else {
                    (false, 0, None)
                }
            } else {
                (false, 0, None)
            }
        } else {
            (false, 0, Some(c0))
        };

        if let Some(ch) = first_after {
            let start = i;
            let mut cur = i + lead_len;
            if is_letter(ch) {
                while cur < len {
                    let c = text[cur..].chars().next().unwrap();
                    if is_letter(c) {
                        cur += c.len_utf8();
                    } else {
                        break;
                    }
                }
                out.push(&text[start..cur]);
                i = cur;
                continue;
            } else if ch.is_numeric() {
                while cur < len {
                    let c = text[cur..].chars().next().unwrap();
                    if c.is_numeric() {
                        cur += c.len_utf8();
                    } else {
                        break;
                    }
                }
                out.push(&text[start..cur]);
                i = cur;
                continue;
            } else if !ch.is_whitespace() {
                while cur < len {
                    let c = text[cur..].chars().next().unwrap();
                    if !c.is_whitespace() && !is_letter(c) && !c.is_numeric() {
                        cur += c.len_utf8();
                    } else {
                        break;
                    }
                }
                out.push(&text[start..cur]);
                i = cur;
                continue;
            } else if has_lead_space {
                // unreachable
            }
        }

        // Whitespace run: `\s+(?!\S)|\s+`
        let start = i;
        let mut ws_end = i;
        let mut last_ws_start = i;
        while ws_end < len {
            let c = text[ws_end..].chars().next().unwrap();
            if c.is_whitespace() {
                last_ws_start = ws_end;
                ws_end += c.len_utf8();
            } else {
                break;
            }
        }
        if ws_end < len && last_ws_start > start {
            out.push(&text[start..last_ws_start]);
            i = last_ws_start;
        } else {
            out.push(&text[start..ws_end]);
            i = ws_end;
        }
    }
    out
}

pub struct BpeTokenizer {
    vocab: HashMap<String, u32>,
    merges: HashMap<(String, String), usize>,
    byte_enc: [char; 256],
}

impl BpeTokenizer {
    pub fn from_json_str(json_str: &str) -> Result<Self, String> {
        let raw: HfTokenizerJson =
            serde_json::from_str(json_str).map_err(|e| format!("Invalid tokenizer json: {e}"))?;
        let mut vocab = raw.model.vocab;
        for at in raw.added_tokens {
            vocab.insert(at.content, at.id);
        }
        let mut merges = HashMap::with_capacity(raw.model.merges.len());
        for (rank, m) in raw.model.merges.into_iter().enumerate() {
            if let Some(s) = m.as_str() {
                if let Some((a, b)) = s.split_once(' ') {
                    merges.insert((a.to_string(), b.to_string()), rank);
                }
            } else if let Some(arr) = m.as_array() {
                if arr.len() == 2 {
                    if let (Some(a), Some(b)) = (arr[0].as_str(), arr[1].as_str()) {
                        merges.insert((a.to_string(), b.to_string()), rank);
                    }
                }
            }
        }
        Ok(Self {
            vocab,
            merges,
            byte_enc: build_byte_to_unicode(),
        })
    }

    pub fn token_to_id(&self, tok: &str) -> Option<u32> {
        self.vocab.get(tok).copied()
    }

    fn bpe_word(&self, token: &str) -> Vec<String> {
        let mut word: Vec<String> = token.chars().map(|c| c.to_string()).collect();
        if word.len() <= 1 {
            return word;
        }
        loop {
            let mut best_rank = usize::MAX;
            let mut best_idx = usize::MAX;
            for i in 0..word.len() - 1 {
                if let Some(&r) = self.merges.get(&(word[i].clone(), word[i + 1].clone())) {
                    if r < best_rank {
                        best_rank = r;
                        best_idx = i;
                    }
                }
            }
            if best_idx == usize::MAX {
                break;
            }
            let a = word[best_idx].clone();
            let b = word[best_idx + 1].clone();
            let merged = format!("{a}{b}");
            let mut next = Vec::with_capacity(word.len());
            let mut i = 0;
            while i < word.len() {
                if i + 1 < word.len() && word[i] == a && word[i + 1] == b {
                    next.push(merged.clone());
                    i += 2;
                } else {
                    next.push(word[i].clone());
                    i += 1;
                }
            }
            word = next;
            if word.len() <= 1 {
                break;
            }
        }
        word
    }

    /// Encode plain literal text (no special token expansion) into BPE token IDs.
    pub fn encode_literal(&self, text: &str) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        let nfc: String = text.nfc().collect();
        let mut ids = Vec::new();
        for piece in gpt2_pretokenize(&nfc) {
            let encoded: String = piece
                .as_bytes()
                .iter()
                .map(|&b| self.byte_enc[b as usize])
                .collect();
            for sub in self.bpe_word(&encoded) {
                if let Some(&id) = self.vocab.get(&sub) {
                    ids.push(id);
                }
            }
        }
        ids
    }
}

// ============================================================================
// Compact flat-arena sorted dictionaries + Pokka v5 Frontend
// ============================================================================

/// Compact UTF-8 string-to-string map backed by one contiguous byte arena and a
/// sorted offset table (`12 bytes/entry`, zero per-entry heap allocations).
pub(crate) struct CompactStrMap {
    arena: Box<[u8]>,
    entries: Box<[(u32, u16, u32, u16)]>,
}

struct CompactStrMapBuilder {
    arena: Vec<u8>,
    entries: Vec<(u32, u16, u32, u16)>,
}

impl CompactStrMapBuilder {
    fn new() -> Self {
        Self {
            arena: Vec::new(),
            entries: Vec::new(),
        }
    }

    fn push(&mut self, key: &str, val: &str) -> Result<(), String> {
        let ko = u32::try_from(self.arena.len()).map_err(|_| "Dictionary arena overflow")?;
        let kl = u16::try_from(key.len()).map_err(|_| "Dictionary key too long")?;
        self.arena.extend_from_slice(key.as_bytes());
        let vo = u32::try_from(self.arena.len()).map_err(|_| "Dictionary arena overflow")?;
        let vl = u16::try_from(val.len()).map_err(|_| "Dictionary value too long")?;
        self.arena.extend_from_slice(val.as_bytes());
        self.entries.push((ko, kl, vo, vl));
        Ok(())
    }

    fn finish(mut self) -> CompactStrMap {
        let arena = self.arena.into_boxed_slice();
        self.entries
            .sort_unstable_by(|&(ko1, kl1, _, _), &(ko2, kl2, _, _)| {
                let k1 = &arena[ko1 as usize..ko1 as usize + kl1 as usize];
                let k2 = &arena[ko2 as usize..ko2 as usize + kl2 as usize];
                k1.cmp(k2)
            });
        CompactStrMap {
            arena,
            entries: self.entries.into_boxed_slice(),
        }
    }
}

impl CompactStrMap {
    #[inline]
    pub(crate) fn get(&self, key: &str) -> Option<&str> {
        let target = key.as_bytes();
        let idx = self
            .entries
            .binary_search_by(|&(ko, kl, _, _)| {
                self.arena[ko as usize..ko as usize + kl as usize].cmp(target)
            })
            .ok()?;
        let &(_, _, vo, vl) = &self.entries[idx];
        std::str::from_utf8(&self.arena[vo as usize..vo as usize + vl as usize]).ok()
    }

    pub(crate) fn max_key_chars(&self) -> usize {
        self.entries
            .iter()
            .filter_map(|&(ko, kl, _, _)| {
                std::str::from_utf8(&self.arena[ko as usize..ko as usize + kl as usize])
                    .ok()
                    .map(|s| s.chars().count())
            })
            .max()
            .unwrap_or(0)
    }
}

impl<'de> Deserialize<'de> for CompactStrMap {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct MapVisitor;
        impl<'de> Visitor<'de> for MapVisitor {
            type Value = CompactStrMap;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a string-to-string JSON object")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut builder = CompactStrMapBuilder::new();
                while let Some((k, v)) = map.next_entry::<Cow<'de, str>, Cow<'de, str>>()? {
                    builder.push(&k, &v).map_err(serde::de::Error::custom)?;
                }
                Ok(builder.finish())
            }
        }
        deserializer.deserialize_map(MapVisitor)
    }
}

/// Compact UTF-8 string-to-u16 map (`8 bytes/entry`, zero per-entry heap allocations).
struct CompactU16Map {
    arena: Box<[u8]>,
    entries: Box<[(u32, u16, u16)]>,
}

impl CompactU16Map {
    #[inline]
    fn get(&self, key: &str) -> Option<usize> {
        let target = key.as_bytes();
        let idx = self
            .entries
            .binary_search_by(|&(ko, kl, _)| {
                self.arena[ko as usize..ko as usize + kl as usize].cmp(target)
            })
            .ok()?;
        Some(self.entries[idx].2 as usize)
    }
}

impl<'de> Deserialize<'de> for CompactU16Map {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct MapVisitor;
        impl<'de> Visitor<'de> for MapVisitor {
            type Value = CompactU16Map;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a string-to-integer JSON object")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut arena = Vec::new();
                let mut entries = Vec::new();
                while let Some((k, v)) = map.next_entry::<Cow<'de, str>, usize>()? {
                    let ko = u32::try_from(arena.len())
                        .map_err(|_| serde::de::Error::custom("RU dict arena overflow"))?;
                    let kl = u16::try_from(k.len())
                        .map_err(|_| serde::de::Error::custom("RU dict key too long"))?;
                    let val = u16::try_from(v)
                        .map_err(|_| serde::de::Error::custom("RU stress index overflow"))?;
                    arena.extend_from_slice(k.as_bytes());
                    entries.push((ko, kl, val));
                }
                let arena = arena.into_boxed_slice();
                entries.sort_unstable_by(|&(ko1, kl1, _), &(ko2, kl2, _)| {
                    arena[ko1 as usize..ko1 as usize + kl1 as usize]
                        .cmp(&arena[ko2 as usize..ko2 as usize + kl2 as usize])
                });
                Ok(CompactU16Map {
                    arena,
                    entries: entries.into_boxed_slice(),
                })
            }
        }
        deserializer.deserialize_map(MapVisitor)
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum RawEnLexEntry<'a> {
    Ipa(#[serde(borrow)] Cow<'a, str>),
    Heteronym(HashMap<String, Option<String>>),
    Other(serde::de::IgnoredAny),
}

enum EnEntry<'a> {
    Ipa(&'a str),
    Heteronym(&'a HashMap<String, Option<String>>),
}

pub struct EnDict {
    ipa: CompactStrMap,
    heteronyms: HashMap<String, HashMap<String, Option<String>>>,
    pub multi: HashMap<String, String>,
}

impl<'de> Deserialize<'de> for EnDict {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct EnVisitor;
        impl<'de> Visitor<'de> for EnVisitor {
            type Value = EnDict;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("an English lexicon JSON object")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut ipa = CompactStrMapBuilder::new();
                let mut heteronyms = HashMap::new();
                let mut multi = HashMap::new();
                while let Some((k, v)) = map.next_entry::<Cow<'de, str>, RawEnLexEntry<'de>>()? {
                    match v {
                        RawEnLexEntry::Ipa(s) => {
                            if k.contains(' ') {
                                multi.insert(k.to_lowercase(), s.as_ref().to_string());
                            }
                            ipa.push(&k, &s).map_err(serde::de::Error::custom)?;
                        }
                        RawEnLexEntry::Heteronym(hmap) => {
                            heteronyms.insert(k.into_owned(), hmap);
                        }
                        RawEnLexEntry::Other(_) => {}
                    }
                }
                Ok(EnDict {
                    ipa: ipa.finish(),
                    heteronyms,
                    multi,
                })
            }
        }
        deserializer.deserialize_map(EnVisitor)
    }
}

impl EnDict {
    #[inline]
    fn get(&self, word: &str) -> Option<EnEntry<'_>> {
        if let Some(s) = self.ipa.get(word) {
            Some(EnEntry::Ipa(s))
        } else {
            self.heteronyms.get(word).map(EnEntry::Heteronym)
        }
    }

    pub fn from_gz_bytes(bytes: &[u8]) -> Result<Self, String> {
        deserialize_gz_bytes(bytes, "EN dict JSON")
    }
}

fn gunzip_if_needed(bytes: &[u8]) -> Result<Cow<'_, [u8]>, String> {
    if bytes.len() >= 2 && bytes[0] == 0x1F && bytes[1] == 0x8B {
        let mut dec = GzDecoder::new(bytes);
        let mut out = Vec::with_capacity(bytes.len().saturating_mul(4));
        dec.read_to_end(&mut out)
            .map_err(|e| format!("Gzip decode failed: {e}"))?;
        Ok(Cow::Owned(out))
    } else {
        Ok(Cow::Borrowed(bytes))
    }
}

fn deserialize_gz_bytes<T: for<'de> Deserialize<'de>>(
    bytes: &[u8],
    label: &str,
) -> Result<T, String> {
    let raw = gunzip_if_needed(bytes)?;
    serde_json::from_slice(&raw).map_err(|e| format!("Invalid {label}: {e}"))
}

const EN_IPA_SYMBOLS: &str = "AIOQWYabdfhijklmnpstuvwzæðŋɑɒɔəɛɜɡɪɹɾʃʊʌʒʔʤʧˈˌːθᵊᵻ";
const FR_SKIP: &[&str] = &[
    "les",
    "des",
    "ces",
    "mes",
    "tes",
    "ses",
    "nos",
    "vos",
    "leurs",
    "un",
    "aux",
    "en",
    "on",
    "est",
    "sont",
    "était",
    "étaient",
    "nous",
    "vous",
    "ils",
    "elles",
    "très",
    "tout",
    "tous",
    "dans",
    "sans",
    "sous",
    "chez",
    "mais",
    "plus",
    "moins",
    "bien",
    "trop",
    "quand",
    "dont",
    "deux",
    "trois",
    "six",
    "dix",
    "grand",
    "petit",
    "bon",
    "fils",
    "sens",
    "os",
    "but",
    "soit",
    "as",
    "vis",
    "fier",
    "fiers",
    "lions",
    "couvent",
    "président",
    "résident",
    "parent",
    "violent",
    "négligent",
    "excellent",
    "content",
    "absent",
    "urgent",
    "portions",
    "éditions",
    "mentions",
    "convient",
    "affluent",
    "influent",
    "équivalent",
    "coïncident",
    "expédient",
];
const FR_ELISIONS: &[(&str, &str)] = &[
    ("jusqu'", "ʒysk"),
    ("lorsqu'", "lɔʁsk"),
    ("puisqu'", "pɥisk"),
    ("quelqu'", "kɛlk"),
    ("qu'", "k"),
    ("l'", "l"),
    ("d'", "d"),
    ("j'", "ʒ"),
    ("n'", "n"),
    ("s'", "s"),
    ("c'", "s"),
    ("t'", "t"),
    ("m'", "m"),
];

pub struct PokkaFrontend {
    pub tokenizer: BpeTokenizer,
    assets_dir: Option<PathBuf>,
    en_us: OnceLock<Option<EnDict>>,
    en_gb: OnceLock<Option<EnDict>>,
    en_pos: OnceLock<Option<crate::pos_tagger::EnPosTagger>>,
    fr_ipa: OnceLock<Option<CompactStrMap>>,
    ru_stress: OnceLock<Option<CompactU16Map>>,
    zh_phrases: OnceLock<Option<crate::readings::Phrases>>,
    en_ipa_set: HashSet<char>,
    fr_skip_set: HashSet<&'static str>,
}

impl PokkaFrontend {
    pub fn from_tokenizer_json(json_str: &str) -> Result<Self, String> {
        let tokenizer = BpeTokenizer::from_json_str(json_str)?;
        Ok(Self {
            tokenizer,
            assets_dir: None,
            zh_phrases: OnceLock::new(),
            en_us: OnceLock::new(),
            en_gb: OnceLock::new(),
            en_pos: OnceLock::new(),
            fr_ipa: OnceLock::new(),
            ru_stress: OnceLock::new(),
            en_ipa_set: EN_IPA_SYMBOLS.chars().collect(),
            fr_skip_set: FR_SKIP.iter().copied().collect(),
        })
    }

    pub fn from_bundle_dir(dir: impl AsRef<Path>) -> Result<Self, String> {
        let dir = dir.as_ref();
        let tok_path = dir.join("tokenizer-v5.json");
        let tok_str = std::fs::read_to_string(&tok_path)
            .map_err(|e| format!("Failed to read {}: {e}", tok_path.display()))?;
        let mut fe = Self::from_tokenizer_json(&tok_str)?;

        let assets = dir.join("assets");
        if assets.is_dir() {
            fe.assets_dir = Some(assets);
        }
        Ok(fe)
    }

    fn load_asset<T>(&self, filename: &str, parse: fn(&[u8]) -> Result<T, String>) -> Option<T> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let bytes = std::fs::read(self.assets_dir.as_ref()?.join(filename)).ok()?;
            parse(&bytes).ok()
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = (filename, parse);
            None
        }
    }

    fn en_us(&self) -> Option<&EnDict> {
        self.en_us
            .get_or_init(|| self.load_asset("en_us.json.gz", EnDict::from_gz_bytes))
            .as_ref()
    }

    fn en_gb(&self) -> Option<&EnDict> {
        self.en_gb
            .get_or_init(|| self.load_asset("en_gb.json.gz", EnDict::from_gz_bytes))
            .as_ref()
    }

    fn en_dict(&self, variety: Option<&str>) -> Option<&EnDict> {
        if matches!(variety, Some("en-GB") | Some("en-AU")) {
            self.en_gb().or_else(|| self.en_us())
        } else {
            self.en_us()
        }
    }

    fn en_pos(&self) -> Option<&crate::pos_tagger::EnPosTagger> {
        self.en_pos
            .get_or_init(|| {
                self.load_asset("en_pos.bin.gz", crate::pos_tagger::EnPosTagger::from_bytes)
            })
            .as_ref()
    }

    fn fr_ipa(&self) -> Option<&CompactStrMap> {
        self.fr_ipa
            .get_or_init(|| self.load_asset("fr_ipa.json.gz", Self::parse_fr_bytes))
            .as_ref()
    }

    fn ru_stress(&self) -> Option<&CompactU16Map> {
        self.ru_stress
            .get_or_init(|| self.load_asset("ru_stress.json.gz", Self::parse_ru_bytes))
            .as_ref()
    }

    fn zh_phrases(&self) -> Option<&crate::readings::Phrases> {
        self.zh_phrases
            .get_or_init(|| self.load_asset("zh_phrases.json.gz", Self::parse_zh_bytes))
            .as_ref()
    }

    fn parse_fr_bytes(bytes: &[u8]) -> Result<CompactStrMap, String> {
        deserialize_gz_bytes(bytes, "FR dict")
    }

    fn parse_ru_bytes(bytes: &[u8]) -> Result<CompactU16Map, String> {
        deserialize_gz_bytes(bytes, "RU dict")
    }

    fn parse_zh_bytes(bytes: &[u8]) -> Result<crate::readings::Phrases, String> {
        let raw = gunzip_if_needed(bytes)?;
        crate::readings::Phrases::from_json_slice(&raw)
    }

    pub fn load_en_us_bytes(&mut self, bytes: &[u8]) -> Result<(), String> {
        self.en_us = OnceLock::from(Some(EnDict::from_gz_bytes(bytes)?));
        Ok(())
    }

    pub fn load_en_gb_bytes(&mut self, bytes: &[u8]) -> Result<(), String> {
        self.en_gb = OnceLock::from(Some(EnDict::from_gz_bytes(bytes)?));
        Ok(())
    }

    pub fn load_en_pos_bytes(&mut self, bytes: &[u8]) -> Result<(), String> {
        self.en_pos = OnceLock::from(Some(crate::pos_tagger::EnPosTagger::from_bytes(bytes)?));
        Ok(())
    }

    pub fn load_fr_bytes(&mut self, bytes: &[u8]) -> Result<(), String> {
        self.fr_ipa = OnceLock::from(Some(Self::parse_fr_bytes(bytes)?));
        Ok(())
    }

    pub fn load_zh_bytes(&mut self, bytes: &[u8]) -> Result<(), String> {
        self.zh_phrases = OnceLock::from(Some(Self::parse_zh_bytes(bytes)?));
        Ok(())
    }

    pub fn load_ru_bytes(&mut self, bytes: &[u8]) -> Result<(), String> {
        self.ru_stress = OnceLock::from(Some(Self::parse_ru_bytes(bytes)?));
        Ok(())
    }

    /// Find `word`'s entry, removing contraction suffixes (`'s`, `'ll`, `'d`, `'ve`) until one
    /// matches. Returns the entry, the remaining stem, and the suffixes outermost first.
    ///
    /// Iterative on purpose: `a'd'd'd…` is a single token, so recursing per suffix let a few
    /// kilobytes of text overflow the stack.
    fn en_entry<'l, 'w>(
        lex: &'l EnDict,
        word: &'w str,
    ) -> (Option<EnEntry<'l>>, &'w str, Vec<&'static str>) {
        let lower = word.to_lowercase();
        let (mut stem, mut low) = (word, lower.as_str());
        let mut suffixes = Vec::new();
        loop {
            let entry = lex
                .get(stem)
                .or_else(|| (low != stem).then(|| lex.get(low)).flatten());
            if entry.is_some() {
                return (entry, stem, suffixes);
            }
            let Some(suf) = ["'s", "'ll", "'d", "'ve"]
                .into_iter()
                .find(|suf| low.ends_with(suf) && stem.len() > suf.len())
            else {
                return (None, stem, suffixes);
            };
            stem = &stem[..stem.len() - suf.len()];
            low = &low[..low.len() - suf.len()];
            suffixes.push(suf);
        }
    }

    fn has_resolvable_en_heteronym(&self, word: &str, lex: &EnDict) -> bool {
        match Self::en_entry(lex, word) {
            (Some(EnEntry::Heteronym(map)), ..) => crate::pos_tagger::is_resolvable_heteronym(map),
            (Some(EnEntry::Ipa(_)), ..) => false,
            (None, stem, _) => {
                stem.contains('-')
                    && stem.split('-').all(|p| !p.is_empty())
                    && stem
                        .split('-')
                        .any(|p| self.has_resolvable_en_heteronym(p, lex))
            }
        }
    }

    fn lookup_en_word(
        &self,
        word: &str,
        lex: &EnDict,
        pos_tag: Option<&str>,
        next_word: Option<&str>,
    ) -> Option<String> {
        let (entry, stem, suffixes) = Self::en_entry(lex, word);
        let mut ipa = match entry {
            Some(EnEntry::Ipa(s)) => s.to_string(),
            Some(EnEntry::Heteronym(map)) => {
                let next_word = next_word.filter(|_| suffixes.is_empty());
                crate::pos_tagger::resolve_en_heteronym(stem, map, pos_tag?, next_word)?.to_string()
            }
            // Hyphenated compounds
            None if stem.contains('-') && stem.split('-').all(|p| !p.is_empty()) => stem
                .split('-')
                .map(|p| self.lookup_en_word(p, lex, pos_tag, None))
                .collect::<Option<Vec<_>>>()?
                .join(" "),
            None => return None,
        };
        for suf in suffixes.into_iter().rev() {
            ipa.push_str(match suf {
                "'s" => en_possessive_suffix(&ipa),
                "'ll" => "l",
                "'d" => "d",
                _ => "v",
            });
        }
        Some(ipa)
    }

    fn en_ipa_to_ids(&self, ipa: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        let mut space_ids: Option<Vec<u32>> = None;
        for ch in ipa.chars() {
            if ch == ' ' {
                let sp = space_ids.get_or_insert_with(|| self.tokenizer.encode_literal(" "));
                ids.extend_from_slice(sp);
            } else if self.en_ipa_set.contains(&ch) {
                let key = format!("<en:{ch}>");
                if let Some(id) = self.tokenizer.token_to_id(&key) {
                    ids.push(id);
                }
            }
        }
        ids
    }

    /// Canonicalize standard IPA or Misaki shorthand from an inline `[word](/ipa/)` override.
    /// Mirrors `pokka.frontend.frontend._canonicalize_en_ipa` bit-for-bit.
    fn canonicalize_en_ipa(&self, raw_ipa: &str) -> Option<String> {
        let mut s = raw_ipa
            .trim()
            .trim_matches(['/', '[', ']'])
            .replace(['.', ' '], "");
        if s.is_empty() {
            return None;
        }
        for (src, dst) in [
            ("tʃ", "ʧ"),
            ("t\u{0361}ʃ", "ʧ"),
            ("dʒ", "ʤ"),
            ("d\u{0361}ʒ", "ʤ"),
            ("eɪ", "A"),
            ("aɪ", "I"),
            ("oʊ", "O"),
            ("əʊ", "Q"),
            ("aʊ", "W"),
            ("ɔɪ", "Y"),
            ("ɜr", "ɜɹ"),
            ("ɜɹ", "ɜɹ"),
            ("ɝ", "ɜɹ"),
            ("ɚ", "əɹ"),
        ] {
            s = s.replace(src, dst);
        }
        let mut out = String::with_capacity(s.len());
        for ch in s.chars() {
            let mapped = match ch {
                'r' => 'ɹ',
                'g' => 'ɡ',
                'ɫ' => 'l',
                'ɨ' => 'ᵻ',
                'e' => 'ɛ',
                'o' => 'ɔ',
                'ɐ' => 'ʌ',
                'ʉ' => 'u',
                'ɵ' => 'ə',
                c => c,
            };
            if !self.en_ipa_set.contains(&mapped) {
                return None;
            }
            out.push(mapped);
        }
        Some(out)
    }

    /// Canonicalize standard French IPA from an inline `[word](/ipa/)` override.
    /// Mirrors `pokka.frontend.frontend._canonicalize_fr_ipa` bit-for-bit.
    fn canonicalize_fr_ipa(&self, raw_ipa: &str) -> Option<Vec<u32>> {
        let s: String = raw_ipa
            .trim()
            .trim_matches(['/', '[', ']'])
            .replace(['ˈ', 'ˌ', '.', ' '], "")
            .nfd()
            .collect();
        if s.is_empty() {
            return None;
        }
        let chars: Vec<char> = s.chars().collect();
        let mut ids = Vec::with_capacity(chars.len());
        let mut i = 0;
        while i < chars.len() {
            let ch = match chars[i] {
                'ɡ' => 'g',
                'ʼ' => 'ʔ',
                'r' | 'ʀ' | 'x' => 'ʁ',
                'ɪ' => 'i',
                'ʊ' => 'u',
                c => c,
            };
            let key = if i + 1 < chars.len() && chars[i + 1] == '\u{0303}' {
                i += 2;
                format!("<fr:{ch}\u{0303}>")
            } else {
                i += 1;
                format!("<fr:{ch}>")
            };
            let id = self.tokenizer.token_to_id(&key)?;
            ids.push(id);
        }
        Some(ids)
    }

    fn encode_en(&self, norm: &str, variety: Option<&str>) -> Vec<u32> {
        let Some(lex) = self.en_dict(variety) else {
            return self.tokenizer.encode_literal(norm);
        };

        let items = tokenize_latin_items(norm, false);
        let n = items.len();

        // Lazy POS tagging: ONLY load and run `en_pos` when at least one token
        // in the sentence has a POS-resolvable heteronym entry (0.00 ms otherwise).
        let needs_pos = items.iter().any(|&tok| {
            tok.chars().next().is_some_and(char::is_alphabetic)
                && self.has_resolvable_en_heteronym(tok, lex)
        });
        let (pos_tags, item_to_pos) = if needs_pos {
            if let Some(tagger) = self.en_pos() {
                let mut pos_tokens: Vec<&str> = Vec::with_capacity(n);
                let mut map = vec![None; n];
                for (idx, &tok) in items.iter().enumerate() {
                    if let Some((word, _)) = split_inline_override(tok) {
                        pos_tokens.push(word);
                        continue;
                    }
                    if tok.chars().next().is_some_and(char::is_alphabetic) {
                        map[idx] = Some(pos_tokens.len());
                        pos_tokens.push(tok);
                    } else {
                        for (b_idx, ch) in tok.char_indices() {
                            if !ch.is_whitespace() {
                                pos_tokens.push(&tok[b_idx..b_idx + ch.len_utf8()]);
                            }
                        }
                    }
                }
                (Some(tagger.tag(&pos_tokens)), map)
            } else {
                (None, Vec::new())
            }
        } else {
            (None, Vec::new())
        };

        let mut out_ids = Vec::new();
        let mut lit_buf = String::new();
        let mut i = 0;

        let flush_lit = |buf: &mut String, out: &mut Vec<u32>| {
            if !buf.is_empty() {
                out.extend(self.tokenizer.encode_literal(buf));
                buf.clear();
            }
        };

        while i < n {
            let tok = items[i];
            if let Some((word, raw_ipa)) = split_inline_override(tok) {
                if let Some(ipa) = self.canonicalize_en_ipa(raw_ipa) {
                    let p_ids = self.en_ipa_to_ids(&ipa);
                    if !p_ids.is_empty() {
                        emit_phon_with_space(self, &mut lit_buf, &p_ids, &mut out_ids);
                        i += 1;
                        continue;
                    }
                }
                lit_buf.push_str(word);
                i += 1;
                continue;
            }
            let first_ch = tok.chars().next().unwrap_or(' ');
            if first_ch.is_alphabetic() {
                // Multi-word idiom check (3 words, then 2 words)
                let mut matched_multi = false;
                for kw in [3usize, 2usize] {
                    let end_idx = i + 2 * kw - 1;
                    if end_idx <= n {
                        let span = &items[i..end_idx];
                        let ok = (1..span.len()).step_by(2).all(|j| span[j] == " ")
                            && (0..span.len())
                                .step_by(2)
                                .all(|j| span[j].chars().next().is_some_and(char::is_alphabetic));
                        if ok {
                            let phrase: String = span.concat();
                            if let Some(ipa) = lex.multi.get(&phrase.to_lowercase()) {
                                let p_ids = self.en_ipa_to_ids(ipa);
                                emit_phon_with_space(self, &mut lit_buf, &p_ids, &mut out_ids);
                                i = end_idx;
                                matched_multi = true;
                                break;
                            }
                        }
                    }
                }
                if matched_multi {
                    continue;
                }

                let pos_tag = pos_tags
                    .as_ref()
                    .and_then(|tags| item_to_pos.get(i).copied().flatten().map(|pi| tags[pi]));
                let next_word = if i + 2 < n
                    && !items[i + 1].is_empty()
                    && items[i + 1].chars().all(char::is_whitespace)
                    && items[i + 2].chars().next().is_some_and(char::is_alphabetic)
                {
                    Some(items[i + 2])
                } else {
                    None
                };

                if let Some(ipa) = self.lookup_en_word(tok, lex, pos_tag, next_word) {
                    let p_ids = self.en_ipa_to_ids(&ipa);
                    emit_phon_with_space(self, &mut lit_buf, &p_ids, &mut out_ids);
                } else {
                    lit_buf.push_str(tok);
                }
            } else {
                lit_buf.push_str(tok);
            }
            i += 1;
        }
        flush_lit(&mut lit_buf, &mut out_ids);
        out_ids
    }

    fn lookup_fr_word(&self, word: &str, lex: &CompactStrMap) -> Option<Vec<String>> {
        if word.chars().count() == 1 {
            return lex.get(word).map(split_fr_ipa);
        }
        let low = word.to_lowercase();
        if self.fr_skip_set.contains(low.as_str()) {
            return None;
        }
        if let Some(ipa) = lex.get(&low) {
            return Some(split_fr_ipa(ipa));
        }
        for &(pref, pref_ipa) in FR_ELISIONS {
            if low.starts_with(pref) && low.len() > pref.len() {
                let stem = &low[pref.len()..];
                if self.fr_skip_set.contains(stem) {
                    return None;
                }
                if let Some(stem_ipa) = lex.get(stem) {
                    let mut syms = split_fr_ipa(pref_ipa);
                    syms.extend(split_fr_ipa(stem_ipa));
                    return Some(syms);
                }
                return None;
            }
        }
        // Hyphenated French compounds (e.g., trente-sept, quatre-vingts, peut-être, a-t-il)
        if low.contains('-') {
            let parts: Vec<&str> = low.split('-').collect();
            if parts.iter().all(|p| !p.is_empty())
                && !parts.iter().any(|p| self.fr_skip_set.contains(p))
            {
                let mut sub: Vec<Vec<String>> = Vec::with_capacity(parts.len());
                for (idx, &p) in parts.iter().enumerate() {
                    if p == "t"
                        && idx > 0
                        && idx + 1 < parts.len()
                        && matches!(parts[idx + 1], "il" | "ils" | "elle" | "elles" | "on")
                    {
                        sub.push(vec!["t".to_string()]);
                    } else {
                        let s = self.lookup_fr_word(p, lex)?;
                        sub.push(s);
                    }
                }
                let mut out = Vec::new();
                for (idx, s) in sub.into_iter().enumerate() {
                    if idx > 0 {
                        out.push(" ".to_string());
                    }
                    out.extend(s);
                }
                return Some(out);
            }
        }
        None
    }

    fn encode_fr(&self, norm: &str) -> Vec<u32> {
        let Some(lex) = self.fr_ipa() else {
            return self.tokenizer.encode_literal(norm);
        };
        let items = tokenize_latin_items(norm, true);
        let mut out_ids = Vec::new();
        let mut lit_buf = String::new();
        for tok in items {
            if let Some((word, raw_ipa)) = split_inline_override(tok) {
                if let Some(p_ids) = self.canonicalize_fr_ipa(raw_ipa) {
                    if !p_ids.is_empty() {
                        emit_phon_with_space(self, &mut lit_buf, &p_ids, &mut out_ids);
                        continue;
                    }
                }
                lit_buf.push_str(word);
                continue;
            }
            if tok.chars().next().is_some_and(char::is_alphabetic) {
                if let Some(syms) = self.lookup_fr_word(tok, lex) {
                    let mut p_ids = Vec::new();
                    for s in syms {
                        if s == " " {
                            p_ids.extend(self.tokenizer.encode_literal(" "));
                        } else if let Some(id) = self.tokenizer.token_to_id(&format!("<fr:{s}>")) {
                            p_ids.push(id);
                        }
                    }
                    if !p_ids.is_empty() {
                        emit_phon_with_space(self, &mut lit_buf, &p_ids, &mut out_ids);
                        continue;
                    }
                }
            }
            lit_buf.push_str(tok);
        }
        if !lit_buf.is_empty() {
            out_ids.extend(self.tokenizer.encode_literal(&lit_buf));
        }
        out_ids
    }

    fn encode_ru(&self, norm: &str) -> Vec<u32> {
        let Some(stress) = self.ru_stress() else {
            return self.tokenizer.encode_literal(norm);
        };
        static RU_PIECE_RE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
        let re = RU_PIECE_RE.get_or_init(|| {
            regex::Regex::new(r"(?: ?[А-Яа-яЁё]+(?:\u{0301}[А-Яа-яЁё]*)*)|(?:[^А-Яа-яЁё]+)")
                .unwrap()
        });
        let mut ids = Vec::new();
        for m in re.find_iter(norm) {
            let piece = m.as_str();
            let (lead, word) = if let Some(rest) = piece.strip_prefix(' ') {
                (" ", rest)
            } else {
                ("", piece)
            };
            if let Some(first) = word.chars().next() {
                if first.is_alphabetic()
                    && !word.contains('\u{0301}')
                    && !word.to_lowercase().contains('ё')
                {
                    let low = word.to_lowercase();
                    if let Some(idx) = stress.get(&low) {
                        let wchars: Vec<char> = word.chars().collect();
                        if idx < wchars.len() {
                            let stressed_vowel = format!("{}\u{0301}", wchars[idx]);
                            if let Some(sv_id) = self.tokenizer.token_to_id(&stressed_vowel) {
                                let mut pref = String::from(lead);
                                for &c in &wchars[..idx] {
                                    pref.push(c);
                                }
                                if !pref.is_empty() {
                                    ids.extend(self.tokenizer.encode_literal(&pref));
                                }
                                ids.push(sv_id);
                                let suf: String = wchars[idx + 1..].iter().collect();
                                if !suf.is_empty() {
                                    ids.extend(self.tokenizer.encode_literal(&suf));
                                }
                                continue;
                            }
                        }
                    }
                }
            }
            ids.extend(self.tokenizer.encode_literal(piece));
        }
        ids
    }

    fn encode_ko(&self, norm: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        let mut lit = String::new();
        // Decompose only Hangul. NFKD on the whole string also rewrites
        // code-switched Latin text and full-width punctuation.
        for ch in norm.chars() {
            if !matches!(ch, '가'..='힣' | 'ᄀ'..='ᄒ' | 'ᅡ'..='ᅵ' | 'ᆨ'..='ᇂ' | 'ㄱ'..='ㅣ')
            {
                lit.push(ch);
                continue;
            }
            for c in std::iter::once(ch).nfkd() {
                let role = match c as u32 {
                    0x1100..=0x1112 => Some("L"),
                    0x1161..=0x1175 => Some("V"),
                    0x11A8..=0x11C2 => Some("T"),
                    _ => None,
                };
                if let Some(r) = role {
                    if !lit.is_empty() {
                        ids.extend(self.tokenizer.encode_literal(&lit));
                        lit.clear();
                    }
                    if let Some(id) = self.tokenizer.token_to_id(&format!("<ko:{r}:{c}>")) {
                        ids.push(id);
                    }
                } else {
                    lit.push(c);
                }
            }
        }
        if !lit.is_empty() {
            ids.extend(self.tokenizer.encode_literal(&lit));
        }
        ids
    }

    /// Normalize text using the complete Pokka v5 normalizer (1:1 with Python `normalize_text`).
    pub fn normalize(&self, language: &str, text: &str, variety: Option<&str>) -> String {
        let lang = if language == "auto" {
            detect_language(text)
        } else {
            language
        };
        crate::normalizer::normalize_text(text, lang, variety, false)
    }

    /// Use the host's contextual pronunciation provider for Japanese.
    pub fn encode_japanese<E>(
        &self,
        text: &str,
        read: impl FnMut(&str) -> Result<Vec<String>, E>,
    ) -> Result<Vec<u32>, E> {
        let norm = self.normalize("ja", text, None);
        let mut ids: Vec<_> = self
            .tokenizer
            .token_to_id("<|lang:ja|>")
            .into_iter()
            .collect();
        ids.extend(crate::readings::japanese(&self.tokenizer, &norm, read)?);
        Ok(ids)
    }

    /// Encode text into Pokka v5 token IDs (`[<|lang:XX|>, optional <|var:YY|>, ...]`).
    pub fn encode(&self, language: &str, text: &str, variety: Option<&str>) -> Vec<u32> {
        let lang = if language == "auto" {
            detect_language(text)
        } else {
            language
        };
        let variety = if lang == "ar" && variety.is_none() {
            Some("ar-MSA")
        } else {
            variety
        };
        let mut ids = Vec::new();
        if let Some(lid) = self.tokenizer.token_to_id(&format!("<|lang:{lang}|>")) {
            ids.push(lid);
        }
        if let Some(var) = variety {
            if let Some(vid) = self.tokenizer.token_to_id(&format!("<|var:{var}|>")) {
                ids.push(vid);
            }
        }

        let norm = self.normalize(lang, text, variety);
        if norm.is_empty() {
            return ids;
        }

        let body = match lang {
            "en" => self.encode_en(&norm, variety),
            "fr" => self.encode_fr(&norm),
            "ru" => self.encode_ru(&norm),
            "ko" => self.encode_ko(&norm),
            "zh" => crate::readings::encode(&self.tokenizer, lang, &norm, self.zh_phrases()),
            "yue" => crate::readings::encode(&self.tokenizer, lang, &norm, None),
            _ => self.tokenizer.encode_literal(&norm),
        };
        ids.extend(body);
        ids
    }

    /// Split long text into natural per-sentence `<= max_tokens` chunks (protecting abbreviations).
    /// Merges short fragments/interjections (`< 25` tokens, e.g. "Hi.", "Yes.") so the model
    /// avoids short-chunk EOS repetitions while staying inside its single-sentence training distribution.
    pub fn split_text_for_tts(
        &self,
        text: &str,
        language: &str,
        variety: Option<&str>,
        max_tokens: usize,
    ) -> Vec<(String, bool)> {
        crate::chunking::split(text, max_tokens, true, 25, |s| {
            Ok::<_, std::convert::Infallible>(self.encode(language, s, variety).len())
        })
        .unwrap()
    }
}

fn emit_phon_with_space(
    fe: &PokkaFrontend,
    lit_buf: &mut String,
    p_ids: &[u32],
    out_ids: &mut Vec<u32>,
) {
    if lit_buf == " " {
        lit_buf.clear();
        out_ids.extend(fe.tokenizer.encode_literal(" "));
    } else if lit_buf.ends_with(' ') {
        lit_buf.pop();
        if !lit_buf.is_empty() {
            out_ids.extend(fe.tokenizer.encode_literal(lit_buf));
            lit_buf.clear();
        }
        out_ids.extend(fe.tokenizer.encode_literal(" "));
    } else if !lit_buf.is_empty() {
        out_ids.extend(fe.tokenizer.encode_literal(lit_buf));
        lit_buf.clear();
    }
    out_ids.extend_from_slice(p_ids);
}

fn en_possessive_suffix(stem_ipa: &str) -> &'static str {
    match stem_ipa.chars().last() {
        Some('s' | 'z' | 'ʃ' | 'ʒ' | 'ʧ' | 'ʤ') => "ɪz",
        Some('p' | 't' | 'k' | 'f' | 'θ') => "s",
        _ => "z",
    }
}

fn split_fr_ipa(ipa: &str) -> Vec<String> {
    let chars: Vec<char> = ipa.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        if i + 1 < chars.len() && chars[i + 1] == '\u{0303}' {
            out.push(format!("{}{}", chars[i], chars[i + 1]));
            i += 2;
        } else {
            out.push(chars[i].to_string());
            i += 1;
        }
    }
    out
}

fn split_inline_override(tok: &str) -> Option<(&str, &str)> {
    let rest = tok.strip_prefix('[')?.strip_suffix("/)")?;
    let (word, ipa) = rest.rsplit_once("](/")?;
    if word.is_empty()
        || ipa.is_empty()
        || word.contains('[')
        || word.contains(']')
        || ipa.contains('/')
    {
        return None;
    }
    Some((word, ipa))
}

fn tokenize_latin_items(s: &str, french: bool) -> Vec<&str> {
    // Angle tags and inline pronunciations must remain indivisible literals.
    static EN: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    static FR: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    let re = (if french { &FR } else { &EN }).get_or_init(|| {
        let letters = if french { "A-Za-zÀ-ÖØ-öø-ÿŒœ" } else { "A-Za-zÀ-ÖØ-öø-ÿ" };
        regex::Regex::new(&format!(
            r"\[[^\[\]]+\]\(/[^/]+/\)|<[^>\s]{{1,32}}>|[{letters}]+(?:['-][{letters}]+)*|[^{letters}\[<]+|."
        )).unwrap()
    });
    re.find_iter(s).map(|m| m.as_str()).collect()
}

pub fn detect_language(text: &str) -> &'static str {
    crate::language::detect(text).unwrap_or("en")
}

/// Apply short half-cosine fade at chunk boundaries to avoid clicks.
pub fn apply_edge_fade(pcm: &mut [f32], fade_samples: usize) {
    let n = pcm.len();
    let k = fade_samples.min(n / 4);
    if k <= 1 {
        return;
    }
    for i in 0..k {
        let ramp = 0.5 - 0.5 * (std::f32::consts::PI * (i as f32) / ((k - 1) as f32)).cos();
        pcm[i] *= ramp;
        pcm[n - 1 - i] *= ramp;
    }
}

pub fn apply_fade_in(pcm: &mut [f32], fade_samples: usize) {
    let k = fade_samples.min(pcm.len() / 4);
    if k <= 1 {
        return;
    }
    for (i, sample) in pcm.iter_mut().take(k).enumerate() {
        let ramp = 0.5 - 0.5 * (std::f32::consts::PI * (i as f32) / ((k - 1) as f32)).cos();
        *sample *= ramp;
    }
}

fn apply_fade_out(pcm: &mut [f32], fade_samples: usize) {
    let n = pcm.len();
    let k = fade_samples.min(n / 4);
    if k <= 1 {
        return;
    }
    for i in 0..k {
        let ramp = 0.5 - 0.5 * (std::f32::consts::PI * (i as f32) / ((k - 1) as f32)).cos();
        pcm[n - 1 - i] *= ramp;
    }
}

/// Trim dead leading and trailing silence from a synthesized 24 kHz chunk while keeping soft cushions.
pub fn trim_chunk_silence(pcm: &[f32]) -> Vec<f32> {
    const HOP: usize = 240; // 10 ms at 24 kHz
    const LEAD_PAD: usize = 720; // 30 ms
    const TRAIL_PAD: usize = 1200; // 50 ms
    const ABS_THR: f32 = 0.005;
    const REL_THR: f32 = 0.015;

    let n = pcm.len();
    let n_frames = n / HOP;
    if n_frames == 0 {
        return pcm.to_vec();
    }
    let mut rms = Vec::with_capacity(n_frames);
    let mut peak = 0.0f32;
    for f in 0..n_frames {
        let sl = &pcm[f * HOP..(f + 1) * HOP];
        let mut s = 0.0f32;
        for &x in sl {
            s += x * x;
        }
        let r = (s / HOP as f32).sqrt();
        if r > peak {
            peak = r;
        }
        rms.push(r);
    }
    let thr = ABS_THR.max(peak * REL_THR);
    let first = match rms.iter().position(|&r| r > thr) {
        Some(idx) => idx,
        None => return pcm.to_vec(),
    };
    let last = rms.iter().rposition(|&r| r > thr).unwrap_or(first);
    let start = (first * HOP).saturating_sub(LEAD_PAD);
    let end = ((last + 1) * HOP + TRAIL_PAD).min(n);
    if start >= end {
        return pcm.to_vec();
    }
    pcm[start..end].to_vec()
}

/// VAD-trim dead air and long internal pauses from a 24 kHz reference clip, packing up to
/// `max_samples` of active speech with smooth 10 ms crossfades between retained segments.
/// Short clips (`<= 0.5 s`) and all-silent inputs are returned verbatim (capped to `max_samples`).
pub fn vad_pack_voice(pcm: &[f32], max_samples: usize) -> Vec<f32> {
    const WIN: usize = 600; // 25 ms at 24 kHz
    const HOP: usize = 240; // 10 ms at 24 kHz
    const MIN_VAD_SAMPLES: usize = 12_000; // 0.5 s
    const PAD_FRAMES: usize = 12; // 120 ms cushion around active speech
    const FADE_SAMPLES: usize = 240; // 10 ms crossfade between segments

    if pcm.is_empty() || max_samples == 0 {
        return Vec::new();
    }
    if pcm.len() <= MIN_VAD_SAMPLES || pcm.len() <= WIN {
        return pcm[..pcm.len().min(max_samples)].to_vec();
    }

    let n_frames = 1 + (pcm.len() - WIN) / HOP;
    let mut rms = Vec::with_capacity(n_frames);
    for f in 0..n_frames {
        let sl = &pcm[f * HOP..f * HOP + WIN];
        let mut s = 0.0f32;
        for &x in sl {
            s += x * x;
        }
        rms.push((s / WIN as f32).sqrt());
    }

    let mut sorted = rms.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let p95 = sorted[((n_frames - 1) * 95) / 100];
    let thr = 0.008f32.max(0.08 * p95);

    let mut keep = vec![false; n_frames];
    let mut any_active = false;
    for (f, &r) in rms.iter().enumerate() {
        if r > thr {
            any_active = true;
            let lo = f.saturating_sub(PAD_FRAMES);
            let hi = (f + PAD_FRAMES + 1).min(n_frames);
            for slot in &mut keep[lo..hi] {
                *slot = true;
            }
        }
    }
    if !any_active {
        return pcm[..pcm.len().min(max_samples)].to_vec();
    }

    let mut out: Vec<f32> = Vec::with_capacity(pcm.len().min(max_samples));
    let mut i = 0;
    while i < n_frames && out.len() < max_samples {
        if !keep[i] {
            i += 1;
            continue;
        }
        let mut j = i;
        while j < n_frames && keep[j] {
            j += 1;
        }
        let s0 = i * HOP;
        let s1 = ((j - 1) * HOP + WIN).min(pcm.len());
        let seg = &pcm[s0..s1];
        if out.is_empty() {
            let take = seg.len().min(max_samples);
            out.extend_from_slice(&seg[..take]);
        } else {
            let fade = FADE_SAMPLES.min(out.len()).min(seg.len());
            if fade > 1 {
                let base = out.len() - fade;
                for k in 0..fade {
                    let w = k as f32 / (fade - 1) as f32;
                    out[base + k] = out[base + k] * (1.0 - w) + seg[k] * w;
                }
                let rem = max_samples.saturating_sub(out.len());
                let take = (seg.len() - fade).min(rem);
                out.extend_from_slice(&seg[fade..fade + take]);
            } else {
                let rem = max_samples.saturating_sub(out.len());
                let take = seg.len().min(rem);
                out.extend_from_slice(&seg[..take]);
            }
        }
        i = j;
    }
    if out.is_empty() {
        return pcm[..pcm.len().min(max_samples)].to_vec();
    }
    out
}

/// Zero-latency streaming silence trimmer for a single synthesized chunk.
/// Drops leading dead air (keeping a 30 ms onset cushion) and holds only trailing silence
/// until either speech resumes (flushed verbatim) or the chunk ends (trimmed to 50 ms + fade-out).
pub struct StreamSilenceTrimmer {
    fade_samples: usize,
    started: bool,
    lead_ring: Vec<f32>,
    pending_tail: Vec<f32>,
}

impl StreamSilenceTrimmer {
    const HOP: usize = 240;
    const LEAD_PAD: usize = 720;
    const TRAIL_PAD: usize = 1200;
    const THR: f32 = 0.005;

    pub fn new(fade_samples: usize) -> Self {
        Self {
            fade_samples,
            started: false,
            lead_ring: Vec::new(),
            pending_tail: Vec::new(),
        }
    }

    pub fn push(&mut self, pcm: &[f32]) -> Option<Vec<f32>> {
        if pcm.is_empty() {
            return None;
        }
        let n_frames = pcm.len() / Self::HOP;
        let mut first_act: Option<usize> = None;
        let mut last_act: Option<usize> = None;
        if n_frames > 0 {
            for f in 0..n_frames {
                let sl = &pcm[f * Self::HOP..(f + 1) * Self::HOP];
                let mut s = 0.0f32;
                for &x in sl {
                    s += x * x;
                }
                if (s / Self::HOP as f32).sqrt() > Self::THR {
                    if first_act.is_none() {
                        first_act = Some(f);
                    }
                    last_act = Some(f);
                }
            }
        } else {
            let s: f32 = pcm.iter().map(|x| x * x).sum();
            if (s / pcm.len() as f32).sqrt() > Self::THR {
                first_act = Some(0);
                last_act = Some(0);
            }
        }

        if !self.started {
            let Some(fa) = first_act else {
                self.lead_ring.extend_from_slice(pcm);
                if self.lead_ring.len() > Self::LEAD_PAD {
                    let drop = self.lead_ring.len() - Self::LEAD_PAD;
                    self.lead_ring.drain(0..drop);
                }
                return None;
            };
            self.started = true;
            let la = last_act.unwrap_or(fa);
            let first_pos = fa * Self::HOP;
            let last_end = if n_frames > 0 {
                ((la + 1) * Self::HOP).min(pcm.len())
            } else {
                pcm.len()
            };
            let mut combined = std::mem::take(&mut self.lead_ring);
            let lead_len = combined.len();
            combined.extend_from_slice(&pcm[..last_end]);
            let start_idx = (lead_len + first_pos).saturating_sub(Self::LEAD_PAD);
            let mut out = combined[start_idx..].to_vec();
            if self.fade_samples > 0 {
                apply_fade_in(&mut out, self.fade_samples);
            }
            self.pending_tail.clear();
            self.pending_tail.extend_from_slice(&pcm[last_end..]);
            return if out.is_empty() { None } else { Some(out) };
        }

        match last_act {
            None => {
                self.pending_tail.extend_from_slice(pcm);
                None
            }
            Some(la) => {
                let last_end = if n_frames > 0 {
                    ((la + 1) * Self::HOP).min(pcm.len())
                } else {
                    pcm.len()
                };
                let mut out = std::mem::take(&mut self.pending_tail);
                out.extend_from_slice(&pcm[..last_end]);
                self.pending_tail.extend_from_slice(&pcm[last_end..]);
                if out.is_empty() {
                    None
                } else {
                    Some(out)
                }
            }
        }
    }

    pub fn finish(mut self) -> Option<Vec<f32>> {
        if self.started {
            if self.pending_tail.is_empty() {
                return None;
            }
            let keep = self.pending_tail.len().min(Self::TRAIL_PAD);
            let mut out = self.pending_tail[..keep].to_vec();
            if self.fade_samples > 0 {
                apply_fade_out(&mut out, self.fade_samples);
            }
            Some(out)
        } else if !self.lead_ring.is_empty() {
            Some(std::mem::take(&mut self.lead_ring))
        } else {
            None
        }
    }
}

/// Trailing silence duration (400 ms at 24 kHz) that stops runaway decoding on
/// standalone short single-clause utterances when EOS fails to fire.
pub const SHORT_CHUNK_SILENCE_SAMPLES: usize = 9_600;

/// Trailing silence duration (900 ms at 24 kHz) that stops post-sentence
/// silence-then-babble run-ons on longer single-clause utterances with no
/// internal clause or sentence punctuation.
pub const SINGLE_CLAUSE_SILENCE_SAMPLES: usize = 21_600;

fn is_single_clause_text(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return false;
    }
    let body = trimmed.trim_end_matches(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                '.' | '!' | '?' | '。' | '！' | '？' | '؟' | '।' | '"' | '\'' | '”' | '’' | '»'
                    | '」' | '』' | ')' | ']' | '}' | '）' | '】'
            )
    });
    if body.is_empty() {
        return false;
    }
    !body.chars().any(|c| {
        matches!(
            c,
            ',' | '，'
                | '、'
                | ';'
                | '；'
                | ':'
                | '：'
                | '—'
                | '–'
                | '…'
                | '.'
                | '!'
                | '?'
                | '。'
                | '！'
                | '？'
                | '؟'
                | '।'
                | '\n'
                | '\r'
        )
    })
}

/// Returns `true` when a chunk is a short, single-clause utterance (no internal
/// clause/sentence pause punctuation) where a long post-speech silence indicates
/// a missed EOS rather than a natural mid-sentence pause.
pub fn is_short_single_clause(text: &str, token_count: usize) -> bool {
    if token_count == 0 || token_count > 16 {
        return false;
    }
    let trimmed = text.trim();
    if trimmed.is_empty() || trimmed.chars().count() > 24 {
        return false;
    }
    is_single_clause_text(trimmed)
}

/// Returns the trailing-silence stop threshold (in 24 kHz samples) for a chunk,
/// or `None` for multi-clause / multi-sentence chunks where natural pauses can be long.
///
/// - Short single-clause chunks (`<= 24` chars and `<= 16` tokens): `400 ms`
/// - Longer single-clause chunks (no internal punctuation): `900 ms`
pub fn short_chunk_silence_samples(text: &str, token_count: usize) -> Option<usize> {
    if token_count == 0 || !is_single_clause_text(text) {
        return None;
    }
    if is_short_single_clause(text, token_count) {
        Some(SHORT_CHUNK_SILENCE_SAMPLES)
    } else {
        Some(SINGLE_CLAUSE_SILENCE_SAMPLES)
    }
}

/// Default per-chunk `max_steps` scaled by post-normalization token count (80 ms/step).
/// Keeps normal sentences well within headroom while bounding short runaway utterances
/// that never pause or trigger EOS (instead of running the full 300 steps / 24 s).
pub fn default_chunk_max_steps(token_count: usize) -> usize {
    token_count.saturating_mul(4).saturating_add(20).clamp(32, 300)
}

/// Hop-by-hop silence detector for stopping short-chunk runaway generation as soon
/// as speech is followed by `max_silence_samples` of contiguous silence.
pub struct SilenceStopMonitor {
    max_silence: usize,
    active_hops: usize,
    silent_samples: usize,
    stopped: bool,
}

impl SilenceStopMonitor {
    const HOP: usize = 240; // 10 ms at 24 kHz
    const THR_SQ: f32 = 0.005 * 0.005;
    /// Require at least 60 ms of active speech before arming silence-stop so a
    /// brief onset click/breath never truncates the utterance before the word starts.
    const MIN_ACTIVE_HOPS: usize = 6;

    pub fn new(max_silence_samples: usize) -> Self {
        Self {
            max_silence: max_silence_samples,
            active_hops: 0,
            silent_samples: 0,
            stopped: false,
        }
    }

    pub fn is_stopped(&self) -> bool {
        self.stopped
    }

    /// Scan `pcm` in 10 ms hops. Returns `None` to keep streaming the full slice, or
    /// `Some(keep_len)` when the silence threshold was hit at `keep_len` inside `pcm`
    /// (so any hallucinated restart later in the same batch is discarded).
    pub fn check(&mut self, pcm: &[f32]) -> Option<usize> {
        if self.stopped {
            return Some(0);
        }
        if pcm.is_empty() || self.max_silence == 0 {
            return None;
        }
        let n_frames = pcm.len() / Self::HOP;
        for f in 0..n_frames {
            let start = f * Self::HOP;
            let end = start + Self::HOP;
            let ss: f32 = pcm[start..end].iter().map(|&x| x * x).sum();
            if ss > Self::THR_SQ * (Self::HOP as f32) {
                self.active_hops += 1;
                self.silent_samples = 0;
            } else if self.active_hops >= Self::MIN_ACTIVE_HOPS {
                self.silent_samples += Self::HOP;
                if self.silent_samples >= self.max_silence {
                    self.stopped = true;
                    return Some(end);
                }
            }
        }
        let rem_start = n_frames * Self::HOP;
        if rem_start < pcm.len() {
            let sl = &pcm[rem_start..];
            let ss: f32 = sl.iter().map(|&x| x * x).sum();
            if ss > Self::THR_SQ * (sl.len() as f32) {
                self.active_hops += 1;
                self.silent_samples = 0;
            } else if self.active_hops >= Self::MIN_ACTIVE_HOPS {
                self.silent_samples += sl.len();
                if self.silent_samples >= self.max_silence {
                    self.stopped = true;
                    return Some(pcm.len());
                }
            }
        }
        None
    }
}

#[cfg(test)]
mod en_lookup_tests {
    use super::*;

    fn lookup(word: &str) -> Option<String> {
        static FE: OnceLock<PokkaFrontend> = OnceLock::new();
        let fe = FE.get_or_init(|| {
            let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../pokka/frontend");
            PokkaFrontend::from_bundle_dir(dir).unwrap()
        });
        fe.lookup_en_word(word, fe.en_us().unwrap(), None, None)
    }

    #[test]
    fn contraction_suffixes_attach_in_order() {
        let cat = lookup("cat").unwrap();
        assert_eq!(lookup("cat's"), Some(format!("{cat}s")));
        assert_eq!(lookup("Cat's'd"), Some(format!("{cat}sd")));
        assert_eq!(lookup("zqx's"), None);
    }

    #[test]
    fn stacked_contractions_do_not_overflow_the_stack() {
        // 256 KiB of stack, well below the 1 MiB that browsers give WASM.
        std::thread::Builder::new()
            .stack_size(256 * 1024)
            .spawn(|| {
                lookup("warm-up");
                for suffix in ["'s", "'d", "'ll", "'ve"] {
                    assert_eq!(lookup(&format!("zqx{}", suffix.repeat(4_000))), None);
                }
            })
            .unwrap()
            .join()
            .unwrap();
    }
}

#[cfg(test)]
mod short_stop_tests {
    use super::*;

    #[test]
    fn short_single_clause_classification() {
        assert!(is_short_single_clause("好。", 4));
        assert!(is_short_single_clause("是的", 5));
        assert!(is_short_single_clause("네", 3));
        assert!(is_short_single_clause("Ja.", 3));
        assert!(is_short_single_clause("Bonjour.", 7));
        assert!(is_short_single_clause("お願いします。", 11));
        assert!(!is_short_single_clause("Wait, what?", 6));
        assert!(!is_short_single_clause("今天天气真不错，我们去公园散步吧。", 33));
        assert!(!is_short_single_clause("Dr. Smith.", 8));
        assert!(!is_short_single_clause("One. Two.", 8));
        assert!(!is_short_single_clause("Longer single clause sentence", 17));
        assert_eq!(
            short_chunk_silence_samples("Abri o protocolo de abdome total.", 22),
            Some(SINGLE_CLAUSE_SILENCE_SAMPLES)
        );
        assert_eq!(
            short_chunk_silence_samples("Tarefa concluída. Próxima: rim esquerdo.", 25),
            None
        );
        assert_eq!(
            short_chunk_silence_samples("Bonjour.", 7),
            Some(SHORT_CHUNK_SILENCE_SAMPLES)
        );
    }

    #[test]
    fn chunk_max_steps_bounds() {
        assert_eq!(default_chunk_max_steps(3), 32);
        assert_eq!(default_chunk_max_steps(4), 36);
        assert_eq!(default_chunk_max_steps(7), 48);
        assert_eq!(default_chunk_max_steps(15), 80);
        assert_eq!(default_chunk_max_steps(70), 300);
        assert_eq!(default_chunk_max_steps(280), 300);
    }

    #[test]
    fn silence_monitor_cuts_before_hallucinated_restart_in_same_batch() {
        let mut mon = SilenceStopMonitor::new(SHORT_CHUNK_SILENCE_SAMPLES);
        let lead_silence = vec![0.0f32; 4800];
        let speech = vec![0.08f32; 4800]; // 200 ms (20 active hops)
        assert_eq!(mon.check(&lead_silence), None);
        assert_eq!(mon.check(&speech), None);
        // Single chunk containing 400 ms silence followed immediately by a hallucinated restart
        let mut mixed = vec![0.0f32; SHORT_CHUNK_SILENCE_SAMPLES];
        mixed.extend(vec![0.1f32; 4800]);
        assert_eq!(mon.check(&mixed), Some(SHORT_CHUNK_SILENCE_SAMPLES));
        assert!(mon.is_stopped());
        assert_eq!(mon.check(&speech), Some(0));
    }
}
