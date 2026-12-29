//! Longest-match phonetic readings. Bundle-specific Mandarin phrases take
//! precedence over generic readings, even across a longer fallback word.
use crate::frontend::BpeTokenizer;
use std::{collections::HashMap, ops::Range, sync::OnceLock};
use unicode_script::{Script, UnicodeScript};

type Readings = HashMap<String, Vec<String>>;

struct Lexicon {
    words: Readings,
    longest: usize,
}

impl Lexicon {
    fn bundled(data: &[u8]) -> Self {
        let words: Readings = serde_json::from_reader(flate2::read::GzDecoder::new(data))
            .expect("invalid compiled pronunciation table");
        let longest = words.keys().map(|w| w.chars().count()).max().unwrap_or(1);
        Self { words, longest }
    }
}

pub struct Phrases {
    words: crate::frontend::CompactStrMap,
    longest: usize,
}

impl Phrases {
    pub fn from_json_slice(bytes: &[u8]) -> Result<Self, String> {
        let words: crate::frontend::CompactStrMap =
            serde_json::from_slice(bytes).map_err(|e| format!("Invalid Mandarin phrases: {e}"))?;
        let longest = words.max_key_chars();
        Ok(Self { words, longest })
    }
}

fn syllable(tok: &BpeTokenizer, lang: &str, reading: &str) -> Option<Vec<u32>> {
    let tone = reading.chars().last()?;
    let base = reading.strip_suffix(tone)?;
    let id = |unit: &str| tok.token_to_id(&format!("<{lang}:{unit}>"));
    let tone_id = id(&format!("t{tone}"))?;
    if lang == "zh" {
        let vowel = base.replace("u:", "ü").replace('v', "ü");
        return Some(vec![id(&vowel)?, tone_id]);
    }
    // Try the empty onset last for syllabic m/ng and vowel-initial rimes.
    for onset in [
        "gw", "kw", "ng", "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "w", "h", "z", "c",
        "s", "j", "",
    ] {
        if let Some(rime) = base.strip_prefix(onset) {
            if let Some(r) = id(&format!("r:{rime}")) {
                let o = if onset.is_empty() { "none" } else { onset };
                return Some(vec![id(&format!("o:{o}"))?, r, tone_id]);
            }
        }
    }
    None
}

fn append(out: &mut Vec<u32>, tok: &BpeTokenizer, lang: &str, c: char, reading: &str) {
    let units: Option<Vec<_>> = reading
        .split_whitespace()
        .map(|s| syllable(tok, lang, s))
        .collect();
    if let Some(tokens) = units.filter(|v| !v.is_empty()) {
        out.extend(tokens.into_iter().flatten());
    } else {
        out.extend(tok.encode_literal(&c.to_string()));
    }
}

pub fn encode_with_spans(
    tok: &BpeTokenizer,
    lang: &str,
    text: &str,
    phrases: Option<&Phrases>,
    tok_offset: usize,
    mut spans: Option<&mut Vec<crate::align::WordSpan>>,
) -> Vec<u32> {
    static ZH: OnceLock<Lexicon> = OnceLock::new();
    static YUE: OnceLock<Lexicon> = OnceLock::new();
    let lex = if lang == "zh" {
        ZH.get_or_init(|| Lexicon::bundled(include_bytes!("../data/zh.json.gz")))
    } else {
        YUE.get_or_init(|| Lexicon::bundled(include_bytes!("../data/yue.json.gz")))
    };
    let han = |c: char| c.script() == Script::Han || c == '々';
    let mut out = Vec::new();
    let base_ptr = text.as_ptr() as usize;
    let mut rest = text;
    while !rest.is_empty() {
        let offset = rest.find(han).unwrap_or(rest.len());
        let non_han = &rest[..offset];
        let nh_byte = non_han.as_ptr() as usize - base_ptr;
        out.extend(tok.encode_literal_opt(non_han, tok_offset + out.len(), nh_byte, spans.as_deref_mut()));
        rest = &rest[offset..];
        let end = rest.find(|c| !han(c)).unwrap_or(rest.len());
        let run = &rest[..end];
        let run_byte = run.as_ptr() as usize - base_ptr;
        rest = &rest[end..];
        let bounds: Vec<_> = run
            .char_indices()
            .map(|(i, _)| i)
            .chain([run.len()])
            .collect();
        let n = bounds.len() - 1;
        let word = |i: usize, j: usize| &run[bounds[i]..bounds[j]];
        let mut i = 0;
        let fallback = |start: usize,
                            stop: usize,
                            out: &mut Vec<u32>,
                            mut sp: Option<&mut Vec<crate::align::WordSpan>>| {
            let mut k = start;
            while k < stop {
                let hit = (k + 1..=stop.min(k + lex.longest))
                    .rev()
                    .find_map(|j| lex.words.get(word(k, j)).map(|row| (j, row)));
                if let Some((j, row)) = hit {
                    let t0 = tok_offset + out.len();
                    for (c, r) in word(k, j).chars().zip(row) {
                        append(out, tok, lang, c, r);
                    }
                    let t1 = tok_offset + out.len();
                    if let Some(svec) = sp.as_deref_mut() {
                        if t1 > t0 {
                            svec.push(crate::align::WordSpan {
                                word: word(k, j).to_string(),
                                tok_start: t0,
                                tok_end: t1,
                                char_start: run_byte + bounds[k],
                                char_end: run_byte + bounds[j],
                            });
                        }
                    }
                    k = j;
                } else {
                    let t0 = tok_offset + out.len();
                    out.extend(tok.encode_literal(word(k, k + 1)));
                    let t1 = tok_offset + out.len();
                    if let Some(svec) = sp.as_deref_mut() {
                        if t1 > t0 {
                            svec.push(crate::align::WordSpan {
                                word: word(k, k + 1).to_string(),
                                tok_start: t0,
                                tok_end: t1,
                                char_start: run_byte + bounds[k],
                                char_end: run_byte + bounds[k + 1],
                            });
                        }
                    }
                    k += 1;
                }
            }
        };
        let mut pending = 0;
        if let Some(p) = phrases {
            while i < n {
                let hit = (i + 2..=n.min(i + p.longest)).rev().find_map(|j| {
                    p.words
                        .get(word(i, j))
                        .filter(|r| r.split_whitespace().count() == j - i)
                        .map(|row| (j, row))
                });
                if let Some((j, row)) = hit {
                    fallback(pending, i, &mut out, spans.as_deref_mut());
                    let t0 = tok_offset + out.len();
                    for (c, r) in word(i, j).chars().zip(row.split_whitespace()) {
                        append(&mut out, tok, lang, c, r);
                    }
                    let t1 = tok_offset + out.len();
                    if let Some(svec) = spans.as_deref_mut() {
                        if t1 > t0 {
                            svec.push(crate::align::WordSpan {
                                word: word(i, j).to_string(),
                                tok_start: t0,
                                tok_end: t1,
                                char_start: run_byte + bounds[i],
                                char_end: run_byte + bounds[j],
                            });
                        }
                    }
                    i = j;
                    pending = i;
                } else {
                    i += 1;
                }
            }
        }
        fallback(pending, n, &mut out, spans.as_deref_mut());
    }
    out
}

/// Open JTalk rejects spans over 16 KiB, which would fail the whole request. Unbroken Japanese this
/// long is rare, so where it splits barely matters.
const MAX_SPAN_CHARS: usize = 1_000;

/// One word as written, and the tokens that say it.
pub type Reading = (String, Vec<String>);

/// The host supplies contextual kana and pitch accents from Open JTalk.
/// Keep punctuation and code-switched text in the original BPE vocabulary.
pub fn japanese<E>(
    tok: &BpeTokenizer,
    text: &str,
    read: impl FnMut(&str) -> Result<Vec<Reading>, E>,
) -> Result<Vec<u32>, E> {
    japanese_with_spans(tok, text, read, 0, None)
}

pub fn japanese_with_spans<E>(
    tok: &BpeTokenizer,
    text: &str,
    mut read: impl FnMut(&str) -> Result<Vec<Reading>, E>,
    tok_offset: usize,
    mut spans: Option<&mut Vec<crate::align::WordSpan>>,
) -> Result<Vec<u32>, E> {
    let japanese = |c: char| {
        matches!(
            c.script(),
            Script::Han | Script::Hiragana | Script::Katakana
        ) || matches!(c, 'ー' | '々')
    };
    let base_ptr = text.as_ptr() as usize;
    let mut rest = text;
    let mut out = Vec::new();
    while !rest.is_empty() {
        let start = rest.find(japanese).unwrap_or(rest.len());
        let non_ja = &rest[..start];
        let nj_byte = non_ja.as_ptr() as usize - base_ptr;
        out.extend(tok.encode_literal_opt(non_ja, tok_offset + out.len(), nj_byte, spans.as_deref_mut()));
        rest = &rest[start..];
        if rest.is_empty() {
            break;
        }
        let end = rest
            .char_indices()
            .enumerate()
            .find(|&(n, (_, c))| n == MAX_SPAN_CHARS || !japanese(c))
            .map_or(rest.len(), |(_, (i, _))| i);
        let span = &rest[..end];
        let span_byte = span.as_ptr() as usize - base_ptr;
        let words = read(span)?;
        let ids: Option<Vec<_>> = words
            .iter()
            .flat_map(|(_, units)| units)
            .map(|unit| tok.token_to_id(unit))
            .collect();
        let ids = ids.filter(|ids| !ids.is_empty());
        if let Some(spans) = spans.as_deref_mut() {
            let mut push = |tokens: Range<usize>, bytes: Range<usize>| {
                spans.push(crate::align::WordSpan {
                    word: span[bytes.clone()].to_string(),
                    tok_start: tok_offset + tokens.start,
                    tok_end: tok_offset + tokens.end,
                    char_start: span_byte + bytes.start,
                    char_end: span_byte + bytes.end,
                });
            };
            let len = ids.as_ref().map_or_else(|| tok.encode_literal(span).len(), Vec::len);
            let surfaces: String = words.iter().map(|(surface, _)| surface.as_str()).collect();
            if ids.is_some() && surfaces == span {
                let (mut token, mut byte) = (out.len(), 0);
                for (surface, units) in &words {
                    if !units.is_empty() {
                        push(token..token + units.len(), byte..byte + surface.len());
                    }
                    token += units.len();
                    byte += surface.len();
                }
            } else if len > 0 {
                push(out.len()..out.len() + len, 0..span.len());
            }
        }
        out.extend(ids.unwrap_or_else(|| tok.encode_literal(span)));
        rest = &rest[end..];
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_japanese_runs_are_read_in_bounded_spans() {
        let json = include_str!("../../../pokka/frontend/tokenizer-v5.json");
        let tok = BpeTokenizer::from_json_str(json).unwrap();
        let mut spans = Vec::new();
        let text = format!("{}。日本", "ア".repeat(2_500));
        japanese(&tok, &text, |span| {
            spans.push(span.to_string());
            Ok::<_, std::convert::Infallible>(Vec::<Reading>::new())
        })
        .unwrap();
        let lens: Vec<_> = spans.iter().map(|s| s.chars().count()).collect();
        assert_eq!(lens, [1_000, 1_000, 500, 2]);
        assert_eq!(spans.concat(), text.replace('。', ""));
    }
}
