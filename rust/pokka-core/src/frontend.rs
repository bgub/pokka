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

pub use crate::bpe::BpeTokenizer;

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

    fn encode_en(
        &self,
        norm: &str,
        variety: Option<&str>,
        tok_offset: usize,
        mut spans: Option<&mut Vec<crate::align::WordSpan>>,
    ) -> Vec<u32> {
        let Some(lex) = self.en_dict(variety) else {
            return self.tokenizer.encode_literal_opt(norm, tok_offset, 0, spans);
        };

        let items = tokenize_latin_items(norm, false);
        let n = items.len();
        let norm_base = norm.as_ptr() as usize;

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
        let mut lit = LiteralBuf::default();
        let mut i = 0;
        let space_id = self.tokenizer.encode_literal(" ").into_iter().next();

        while i < n {
            let tok = items[i];
            let tok_byte = tok.as_ptr() as usize - norm_base;
            if let Some((word, raw_ipa)) = split_inline_override(tok) {
                if let Some(ipa) = self.canonicalize_en_ipa(raw_ipa) {
                    let p_ids = self.en_ipa_to_ids(&ipa);
                    if !p_ids.is_empty() {
                        let t0 = lit.emit_phon(
                            &self.tokenizer,
                            &p_ids,
                            &mut out_ids,
                            tok_offset,
                            spans.as_deref_mut(),
                        );
                        push_span(spans.as_deref_mut(), word, t0, tok_offset + out_ids.len(), tok_byte, tok_byte + tok.len());
                        i += 1;
                        continue;
                    }
                }
                lit.push(word, tok_byte);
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
                                let t0 = lit.emit_phon(
                                    &self.tokenizer,
                                    &p_ids,
                                    &mut out_ids,
                                    tok_offset,
                                    spans.as_deref_mut(),
                                );
                                if let Some(svec) = spans.as_deref_mut() {
                                    let words: Vec<&str> =
                                        (0..span.len()).step_by(2).map(|j| span[j]).collect();
                                    let parts: Vec<(usize, usize)> = if let Some(sid) = space_id {
                                        let mut res = Vec::new();
                                        let mut cur = 0usize;
                                        for (pi, &pid) in p_ids.iter().enumerate() {
                                            if pid == sid {
                                                if pi > cur {
                                                    res.push((t0 + cur, t0 + pi));
                                                }
                                                cur = pi + 1;
                                            }
                                        }
                                        if p_ids.len() > cur {
                                            res.push((t0 + cur, t0 + p_ids.len()));
                                        }
                                        res
                                    } else {
                                        Vec::new()
                                    };
                                    if parts.len() == words.len() {
                                        for (w, (ts, te)) in words.into_iter().zip(parts) {
                                            let wb = w.as_ptr() as usize - norm_base;
                                            push_span(Some(svec), w, ts, te, wb, wb + w.len());
                                        }
                                    } else {
                                        let last_w = span[span.len() - 1];
                                        let end_byte =
                                            (last_w.as_ptr() as usize - norm_base) + last_w.len();
                                        push_span(Some(svec), &phrase, t0, tok_offset + out_ids.len(), tok_byte, end_byte);
                                    }
                                }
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
                    let t0 = lit.emit_phon(
                        &self.tokenizer,
                        &p_ids,
                        &mut out_ids,
                        tok_offset,
                        spans.as_deref_mut(),
                    );
                    if !p_ids.is_empty() {
                        push_span(spans.as_deref_mut(), tok, t0, tok_offset + out_ids.len(), tok_byte, tok_byte + tok.len());
                    }
                } else {
                    lit.push(tok, tok_byte);
                }
            } else {
                lit.push(tok, tok_byte);
            }
            i += 1;
        }
        lit.flush(&self.tokenizer, &mut out_ids, tok_offset, spans);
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

    fn encode_fr(
        &self,
        norm: &str,
        tok_offset: usize,
        mut spans: Option<&mut Vec<crate::align::WordSpan>>,
    ) -> Vec<u32> {
        let Some(lex) = self.fr_ipa() else {
            return self.tokenizer.encode_literal_opt(norm, tok_offset, 0, spans);
        };
        let items = tokenize_latin_items(norm, true);
        let norm_base = norm.as_ptr() as usize;
        let mut out_ids = Vec::new();
        let mut lit = LiteralBuf::default();
        for tok in items {
            let tok_byte = tok.as_ptr() as usize - norm_base;
            if let Some((word, raw_ipa)) = split_inline_override(tok) {
                if let Some(p_ids) = self.canonicalize_fr_ipa(raw_ipa) {
                    if !p_ids.is_empty() {
                        let t0 = lit.emit_phon(
                            &self.tokenizer,
                            &p_ids,
                            &mut out_ids,
                            tok_offset,
                            spans.as_deref_mut(),
                        );
                        push_span(spans.as_deref_mut(), word, t0, tok_offset + out_ids.len(), tok_byte, tok_byte + tok.len());
                        continue;
                    }
                }
                lit.push(word, tok_byte);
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
                        let t0 = lit.emit_phon(
                            &self.tokenizer,
                            &p_ids,
                            &mut out_ids,
                            tok_offset,
                            spans.as_deref_mut(),
                        );
                        push_span(spans.as_deref_mut(), tok, t0, tok_offset + out_ids.len(), tok_byte, tok_byte + tok.len());
                        continue;
                    }
                }
            }
            lit.push(tok, tok_byte);
        }
        lit.flush(&self.tokenizer, &mut out_ids, tok_offset, spans);
        out_ids
    }

    fn encode_ru(
        &self,
        norm: &str,
        tok_offset: usize,
        mut spans: Option<&mut Vec<crate::align::WordSpan>>,
    ) -> Vec<u32> {
        let Some(stress) = self.ru_stress() else {
            return self.tokenizer.encode_literal_opt(norm, tok_offset, 0, spans);
        };
        static RU_PIECE_RE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
        let re = RU_PIECE_RE.get_or_init(|| {
            regex::Regex::new(r"(?: ?[А-Яа-яЁё]+(?:\u{0301}[А-Яа-яЁё]*)*)|(?:[^А-Яа-яЁё]+)")
                .unwrap()
        });
        let mut ids = Vec::new();
        for m in re.find_iter(norm) {
            let piece = m.as_str();
            let piece_byte = m.start();
            let (lead, word) = if let Some(rest) = piece.strip_prefix(' ') {
                (" ", rest)
            } else {
                ("", piece)
            };
            let word_byte = piece_byte + lead.len();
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
                                let t0 = tok_offset + ids.len();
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
                                let t1 = tok_offset + ids.len();
                                if t1 > t0 {
                                    push_span(spans.as_deref_mut(), word, t0, t1, word_byte, word_byte + word.len());
                                }
                                continue;
                            }
                        }
                    }
                }
            }
            let piece_ids = self.tokenizer.encode_literal_opt(
                piece,
                tok_offset + ids.len(),
                piece_byte,
                spans.as_deref_mut(),
            );
            ids.extend(piece_ids);
        }
        ids
    }

    fn encode_ko(
        &self,
        norm: &str,
        tok_offset: usize,
        mut spans: Option<&mut Vec<crate::align::WordSpan>>,
    ) -> Vec<u32> {
        let mut ids = Vec::new();
        let mut lit = LiteralBuf::default();
        // Track current Hangul word span (contiguous Hangul characters)
        let mut ko_word = String::new();
        let mut ko_byte = 0usize;
        let mut ko_tok_start = 0usize;

        let flush_ko_word = |kw: &mut String,
                             kb: usize,
                             kt0: usize,
                             kt1: usize,
                             sp: Option<&mut Vec<crate::align::WordSpan>>| {
            if !kw.is_empty() {
                if kt1 > kt0 {
                    push_span(sp, kw, kt0, kt1, kb, kb + kw.len());
                }
                kw.clear();
            }
        };

        // Decompose only Hangul. NFKD on the whole string also rewrites
        // code-switched Latin text and full-width punctuation.
        for (byte_idx, ch) in norm.char_indices() {
            if !matches!(ch, '가'..='힣' | 'ᄀ'..='ᄒ' | 'ᅡ'..='ᅵ' | 'ᆨ'..='ᇂ' | 'ㄱ'..='ㅣ')
            {
                flush_ko_word(
                    &mut ko_word,
                    ko_byte,
                    ko_tok_start,
                    tok_offset + ids.len(),
                    spans.as_deref_mut(),
                );
                lit.push_char(ch, byte_idx);
                continue;
            }
            lit.flush(&self.tokenizer, &mut ids, tok_offset, spans.as_deref_mut());
            if ko_word.is_empty() {
                ko_byte = byte_idx;
                ko_tok_start = tok_offset + ids.len();
            }
            ko_word.push(ch);
            for c in std::iter::once(ch).nfkd() {
                let role = match c as u32 {
                    0x1100..=0x1112 => Some("L"),
                    0x1161..=0x1175 => Some("V"),
                    0x11A8..=0x11C2 => Some("T"),
                    _ => None,
                };
                if let Some(r) = role {
                    if let Some(id) = self.tokenizer.token_to_id(&format!("<ko:{r}:{c}>")) {
                        ids.push(id);
                    }
                } else {
                    lit.push_char(c, byte_idx);
                }
            }
        }
        flush_ko_word(
            &mut ko_word,
            ko_byte,
            ko_tok_start,
            tok_offset + ids.len(),
            spans.as_deref_mut(),
        );
        lit.flush(&self.tokenizer, &mut ids, tok_offset, spans);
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
        read: impl FnMut(&str) -> Result<Vec<crate::readings::Reading>, E>,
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

    /// Japanese encoding with per-span word offsets mapped back onto `text`.
    pub fn encode_japanese_with_spans<E>(
        &self,
        text: &str,
        read: impl FnMut(&str) -> Result<Vec<crate::readings::Reading>, E>,
    ) -> Result<(Vec<u32>, Vec<crate::align::WordSpan>), E> {
        let intone::Normalized { text: norm, spans } =
            crate::normalizer::normalize_text_with_spans(text, "ja", None);
        let mut ids: Vec<_> = self
            .tokenizer
            .token_to_id("<|lang:ja|>")
            .into_iter()
            .collect();
        let prefix_len = ids.len();
        let mut words = Vec::new();
        ids.extend(crate::readings::japanese_with_spans(
            &self.tokenizer,
            &norm,
            read,
            prefix_len,
            Some(&mut words),
        )?);
        let spans = crate::align::words_in_raw(text, &words, &spans);
        Ok((ids, spans))
    }

    fn resolve_lang_prefix<'a>(
        &self,
        language: &'a str,
        text: &str,
        variety: Option<&'a str>,
    ) -> (&'a str, Option<&'a str>, Vec<u32>) {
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
        (lang, variety, ids)
    }

    fn encode_body(
        &self,
        lang: &str,
        norm: &str,
        variety: Option<&str>,
        prefix_len: usize,
        spans: Option<&mut Vec<crate::align::WordSpan>>,
    ) -> Vec<u32> {
        match lang {
            "en" => self.encode_en(norm, variety, prefix_len, spans),
            "fr" => self.encode_fr(norm, prefix_len, spans),
            "ru" => self.encode_ru(norm, prefix_len, spans),
            "ko" => self.encode_ko(norm, prefix_len, spans),
            "zh" => crate::readings::encode_with_spans(
                &self.tokenizer,
                lang,
                norm,
                self.zh_phrases(),
                prefix_len,
                spans,
            ),
            "yue" => crate::readings::encode_with_spans(
                &self.tokenizer,
                lang,
                norm,
                None,
                prefix_len,
                spans,
            ),
            _ => self.tokenizer.encode_literal_opt(norm, prefix_len, 0, spans),
        }
    }

    /// Encode text into Pokka v5 token IDs (`[<|lang:XX|>, optional <|var:YY|>, ...]`).
    pub fn encode(&self, language: &str, text: &str, variety: Option<&str>) -> Vec<u32> {
        let (lang, variety, mut ids) = self.resolve_lang_prefix(language, text, variety);
        let norm = self.normalize(lang, text, variety);
        if norm.is_empty() {
            return ids;
        }
        let prefix_len = ids.len();
        ids.extend(self.encode_body(lang, &norm, variety, prefix_len, None));
        ids
    }

    /// Encode text into Pokka v5 token IDs along with the words of `text`, as written before
    /// normalization, and the tokens that say them.
    /// Produces bit-for-bit identical token IDs to [`Self::encode`].
    pub fn encode_with_spans(
        &self,
        language: &str,
        text: &str,
        variety: Option<&str>,
    ) -> (Vec<u32>, Vec<crate::align::WordSpan>) {
        let (lang, variety, mut ids) = self.resolve_lang_prefix(language, text, variety);
        let intone::Normalized { text: norm, spans } =
            crate::normalizer::normalize_text_with_spans(text, lang, variety);
        if norm.is_empty() {
            return (ids, Vec::new());
        }
        let prefix_len = ids.len();
        let mut words = Vec::new();
        ids.extend(self.encode_body(lang, &norm, variety, prefix_len, Some(&mut words)));
        let spans = crate::align::words_in_raw(text, &words, &spans);
        (ids, spans)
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

fn push_span(
    spans: Option<&mut Vec<crate::align::WordSpan>>,
    word: &str,
    tok_start: usize,
    tok_end: usize,
    char_start: usize,
    char_end: usize,
) {
    if let Some(svec) = spans {
        svec.push(crate::align::WordSpan {
            word: word.to_string(),
            tok_start,
            tok_end,
            char_start,
            char_end,
        });
    }
}

#[derive(Default)]
struct LiteralBuf {
    buf: String,
    start_byte: usize,
}

impl LiteralBuf {
    fn push(&mut self, s: &str, byte_off: usize) {
        if self.buf.is_empty() {
            self.start_byte = byte_off;
        }
        self.buf.push_str(s);
    }

    fn push_char(&mut self, ch: char, byte_off: usize) {
        if self.buf.is_empty() {
            self.start_byte = byte_off;
        }
        self.buf.push(ch);
    }

    fn flush(
        &mut self,
        tok: &BpeTokenizer,
        out_ids: &mut Vec<u32>,
        tok_offset: usize,
        spans: Option<&mut Vec<crate::align::WordSpan>>,
    ) {
        if !self.buf.is_empty() {
            let ids = tok.encode_literal_opt(&self.buf, tok_offset + out_ids.len(), self.start_byte, spans);
            out_ids.extend(ids);
            self.buf.clear();
        }
    }

    fn emit_phon(
        &mut self,
        tok: &BpeTokenizer,
        p_ids: &[u32],
        out_ids: &mut Vec<u32>,
        tok_offset: usize,
        spans: Option<&mut Vec<crate::align::WordSpan>>,
    ) -> usize {
        if self.buf == " " {
            self.buf.clear();
            out_ids.extend(tok.encode_literal(" "));
        } else if self.buf.ends_with(' ') {
            self.buf.pop();
            self.flush(tok, out_ids, tok_offset, spans);
            out_ids.extend(tok.encode_literal(" "));
        } else {
            self.flush(tok, out_ids, tok_offset, spans);
        }
        let t0 = tok_offset + out_ids.len();
        out_ids.extend_from_slice(p_ids);
        t0
    }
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

pub use crate::audio::*;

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
