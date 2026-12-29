//! Pure-Rust GPT-2 ByteLevel BPE tokenizer (loads HuggingFace `tokenizer-v5.json`).

use serde::Deserialize;
use std::collections::HashMap;
use unicode_normalization::UnicodeNormalization;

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

    fn encode_piece(&self, piece: &str, out: &mut Vec<u32>) {
        let encoded: String = piece
            .as_bytes()
            .iter()
            .map(|&b| self.byte_enc[b as usize])
            .collect();
        for sub in self.bpe_word(&encoded) {
            if let Some(&id) = self.vocab.get(&sub) {
                out.push(id);
            }
        }
    }

    /// Encode plain literal text (no special token expansion) into BPE token IDs.
    pub fn encode_literal(&self, text: &str) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        let nfc: String = text.nfc().collect();
        let mut ids = Vec::new();
        for piece in gpt2_pretokenize(&nfc) {
            self.encode_piece(piece, &mut ids);
        }
        ids
    }

    /// Encode plain literal text into BPE token IDs, optionally emitting per-word `WordSpan`s.
    pub(crate) fn encode_literal_opt(
        &self,
        text: &str,
        tok_offset: usize,
        byte_offset: usize,
        spans: Option<&mut Vec<crate::align::WordSpan>>,
    ) -> Vec<u32> {
        match spans {
            Some(sp) => self.encode_literal_with_spans(text, tok_offset, byte_offset, sp),
            None => self.encode_literal(text),
        }
    }

    /// Encode plain literal text into BPE token IDs while emitting per-word `WordSpan`s.
    /// Produces bit-for-bit identical token IDs to [`Self::encode_literal`].
    pub fn encode_literal_with_spans(
        &self,
        text: &str,
        tok_offset: usize,
        byte_offset: usize,
        spans: &mut Vec<crate::align::WordSpan>,
    ) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        let nfc: String = text.nfc().collect();
        let nfc_base = nfc.as_ptr() as usize;
        let mut ids = Vec::new();

        // Collect (piece, tok_start, tok_end, rel_byte_start, rel_byte_end) for each pretoken piece.
        struct PieceRec<'a> {
            s: &'a str,
            t0: usize,
            t1: usize,
            b0: usize,
            b1: usize,
        }
        let mut pieces: Vec<PieceRec<'_>> = Vec::new();
        for piece in gpt2_pretokenize(&nfc) {
            let t0 = tok_offset + ids.len();
            self.encode_piece(piece, &mut ids);
            let t1 = tok_offset + ids.len();
            let b0 = piece.as_ptr() as usize - nfc_base;
            pieces.push(PieceRec {
                s: piece,
                t0,
                t1,
                b0,
                b1: b0 + piece.len(),
            });
        }

        // Flush a contiguous non-whitespace run of pieces into a WordSpan (stripping outer pure punctuation).
        let flush_run = |run: &[PieceRec<'_>], spans: &mut Vec<crate::align::WordSpan>| {
            let first = run.iter().position(|p| p.s.chars().any(char::is_alphanumeric));
            let last = run
                .iter()
                .rposition(|p| p.s.chars().any(char::is_alphanumeric));
            if let (Some(lo), Some(hi)) = (first, last) {
                let slice = &run[lo..=hi];
                let t0 = slice[0].t0;
                let t1 = slice[slice.len() - 1].t1;
                if t1 > t0 {
                    let raw = &nfc[slice[0].b0..slice[slice.len() - 1].b1];
                    let trimmed = raw.trim();
                    if !trimmed.is_empty() {
                        let lead_ws = raw.len() - raw.trim_start().len();
                        let c0 = byte_offset + slice[0].b0 + lead_ws;
                        let c1 = c0 + trimmed.len();
                        spans.push(crate::align::WordSpan {
                            word: trimmed.to_string(),
                            tok_start: t0,
                            tok_end: t1,
                            char_start: c0,
                            char_end: c1,
                        });
                    }
                }
            }
        };

        let mut run_start = 0usize;
        for idx in 0..pieces.len() {
            let starts_ws = pieces[idx].s.chars().next().is_some_and(char::is_whitespace);
            let all_ws = pieces[idx].s.chars().all(char::is_whitespace);
            if starts_ws {
                if idx > run_start {
                    flush_run(&pieces[run_start..idx], spans);
                }
                run_start = if all_ws { idx + 1 } else { idx };
            }
        }
        if run_start < pieces.len() {
            flush_run(&pieces[run_start..], spans);
        }
        ids
    }
}

