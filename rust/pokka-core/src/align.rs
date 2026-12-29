//! Attention-based word-level timestamp alignment for Pokka's Prefix-LM transformer.
//!
//! During autoregressive decoding at 12.5 Hz (80 ms/frame), a subset of `(layer, head)`
//! pairs attend monotonically across the text prefix `[text_start .. text_start + text_len]`.
//! Averaging those calibrated alignment heads produces an `[n_frames, text_len]` attention
//! matrix that monotonic DTW converts into non-overlapping word timestamps with zero
//! extra model weights or retraining.

pub use intone::Offsets;
use serde::{Deserialize, Serialize};
use std::ops::Range;
use std::sync::{Arc, Mutex};

/// Audio frame duration in seconds for Pokka's 12.5 Hz Mimi latents (1920 samples @ 24 kHz).
pub const FRAME_SECONDS: f64 = 1920.0 / 24000.0;
pub const FRAME_SAMPLES: usize = 1920;

/// Tokens that speak one word of the text.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WordSpan {
    /// The word as written in the original text.
    pub word: String,
    /// Inclusive start token index inside `token_ids` (0-based, including any `<|lang:...|>`, `<|var:...|>`, etc. prefix tokens).
    pub tok_start: usize,
    /// Exclusive end token index inside `token_ids`.
    pub tok_end: usize,
    /// Inclusive start offset in the original text, in UTF-8 bytes unless passed through
    /// [`convert_offsets`].
    pub char_start: usize,
    /// Exclusive end offset, in the same unit.
    pub char_end: usize,
}

/// Word-level timestamp aligned to the emitted 24 kHz waveform.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WordTimestamp {
    pub word: String,
    pub start_s: f64,
    pub end_s: f64,
    pub char_start: usize,
    pub char_end: usize,
}

/// Calibrated default alignment heads `(layer, head)` per architecture.
/// Selected via multilingual (EN/FR/DE/ZH) monotonicity, span, sharpness, and text-mass
/// calibration on Pokka 1.1 (`421M Q8`) and Pokka Mini 1.1 (`91M Q8`).
pub fn default_alignment_heads(num_layers: usize, num_heads: usize) -> Vec<(usize, usize)> {
    match (num_layers, num_heads) {
        // Pokka 1.1 Flagship (28L x 16H): top 6 heads (corr 0.988-0.995, mass 81-89%).
        (28, 16) => vec![(11, 6), (14, 10), (14, 11), (15, 5), (18, 12), (20, 15)],
        // Pokka Mini 1.1 (12L x 10H): top 4 heads in layers 4 & 6 (corr 0.991-0.997, mass 83-93%).
        (12, 10) => vec![(4, 2), (4, 3), (6, 3), (6, 4)],
        _ => {
            let l0 = num_layers / 2;
            let l1 = (num_layers * 3 / 4).min(num_layers.saturating_sub(1));
            (l0..=l1).map(|l| (l, 0)).collect()
        }
    }
}

/// Mode for recording `audio -> text` attention slices during decoding.
#[derive(Debug, Clone)]
pub enum CaptureMode {
    /// Average only the specified `(layer, head)` pairs into `[steps, text_len]`.
    SelectedHeads(Vec<(usize, usize)>),
    /// Record every `(layer, head)` separately into `[steps, num_layers, num_heads, text_len]`
    /// (used for offline calibration / head discovery).
    AllHeads {
        num_layers: usize,
        num_heads: usize,
    },
}

type RowCallback = Box<dyn FnMut(&[f32]) + Send>;

/// Reusable, zero-contention collector for per-step `audio -> text` attention weights.
pub struct AttentionCapture {
    pub text_start: usize,
    pub text_len: usize,
    pub mode: CaptureMode,
    /// Number of decode steps recorded so far.
    pub steps: usize,
    /// In `SelectedHeads`: `[steps, text_len]` averaged across heads.
    /// In `AllHeads`: `[steps, num_layers, num_heads, text_len]`.
    pub weights: Vec<f32>,
    /// Per-layer bitmask of heads to capture (`layer_masks[l] & (1 << h) != 0`).
    layer_masks: Vec<u64>,
    /// Scratch `[max_heads * text_len]` filled lock-free by head workers during one layer.
    layer_scratch: Vec<f32>,
    /// Accumulator `[text_len]` for the current step in `SelectedHeads` mode.
    step_accum: Vec<f32>,
    num_heads: usize,
    shift_s: f64,
    /// Optional streaming callback invoked with each completed `[text_len]` averaged row.
    on_row: Option<RowCallback>,
}

/// Thread-safe handle to drain live word timestamps emitted during streaming synthesis.
#[derive(Clone)]
pub struct LiveWordStream {
    aligner: Arc<Mutex<OnlineWordAligner>>,
    pending: Arc<Mutex<Vec<WordTimestamp>>>,
}

impl LiveWordStream {
    /// Drain any words completed since the previous call.
    pub fn drain(&self) -> Vec<WordTimestamp> {
        std::mem::take(&mut *self.pending.lock().unwrap())
    }

    /// Flush any remaining un-emitted words at end of chunk into the pending queue.
    pub fn finish(&self, chunk_trimmed_samples: usize) {
        let tail = self.aligner.lock().unwrap().finish(0, chunk_trimmed_samples);
        if !tail.is_empty() {
            self.pending.lock().unwrap().extend(tail);
        }
    }
}

impl AttentionCapture {
    pub fn selected(
        text_start: usize,
        text_len: usize,
        num_layers: usize,
        num_heads: usize,
        heads: Vec<(usize, usize)>,
    ) -> Self {
        let mut layer_masks = vec![0u64; num_layers];
        let mut valid_heads = Vec::with_capacity(heads.len());
        for (l, h) in heads {
            if l < num_layers && h < num_heads && h < 64 {
                layer_masks[l] |= 1u64 << h;
                valid_heads.push((l, h));
            }
        }
        Self {
            text_start,
            text_len,
            mode: CaptureMode::SelectedHeads(valid_heads),
            steps: 0,
            weights: Vec::new(),
            layer_masks,
            layer_scratch: vec![0.0; num_heads * text_len],
            step_accum: vec![0.0; text_len],
            num_heads,
            shift_s: default_alignment_shift_s(num_layers, num_heads),
            on_row: None,
        }
    }

    /// Create a capture configured with the calibrated default alignment heads and phase shift
    /// for `(num_layers, num_heads)`.
    pub fn for_arch(
        voice_frames: usize,
        text_len: usize,
        num_layers: usize,
        num_heads: usize,
    ) -> Self {
        Self::selected(
            1 + voice_frames,
            text_len,
            num_layers,
            num_heads,
            default_alignment_heads(num_layers, num_heads),
        )
    }

    /// Create a capture wired to an [`OnlineWordAligner`] and return a [`LiveWordStream`]
    /// handle for draining completed words during streaming synthesis.
    pub fn for_live_words(
        voice_frames: usize,
        text_len: usize,
        num_layers: usize,
        num_heads: usize,
        spans: Vec<WordSpan>,
        audio_offset_samples: usize,
    ) -> (Self, LiveWordStream) {
        let shift_s = default_alignment_shift_s(num_layers, num_heads);
        let aligner = Arc::new(Mutex::new(OnlineWordAligner::new(
            spans,
            text_len,
            audio_offset_samples,
            shift_s,
        )));
        let pending = Arc::new(Mutex::new(Vec::new()));
        let al_cb = aligner.clone();
        let sink = pending.clone();
        let cap = Self::for_arch(voice_frames, text_len, num_layers, num_heads).with_row_callback(
            move |row| {
                let newly = al_cb.lock().unwrap().push_frame(row, 0);
                if !newly.is_empty() {
                    sink.lock().unwrap().extend(newly);
                }
            },
        );
        (cap, LiveWordStream { aligner, pending })
    }

    /// Attach a streaming callback invoked with each newly finalized `[text_len]` attention row.
    pub fn with_row_callback(mut self, f: impl FnMut(&[f32]) + Send + 'static) -> Self {
        self.on_row = Some(Box::new(f));
        self
    }

    pub fn all_heads(
        text_start: usize,
        text_len: usize,
        num_layers: usize,
        num_heads: usize,
    ) -> Self {
        let full_mask = if num_heads >= 64 {
            u64::MAX
        } else {
            (1u64 << num_heads) - 1
        };
        Self {
            text_start,
            text_len,
            mode: CaptureMode::AllHeads {
                num_layers,
                num_heads,
            },
            steps: 0,
            weights: Vec::new(),
            layer_masks: vec![full_mask; num_layers],
            layer_scratch: vec![0.0; num_heads * text_len],
            step_accum: Vec::new(),
            num_heads,
            shift_s: default_alignment_shift_s(num_layers, num_heads),
            on_row: None,
        }
    }

    /// Return the selected `(layer, head)` list if this capture is active in `SelectedHeads` mode.
    #[inline]
    pub fn selected_heads(&self) -> Option<&[(usize, usize)]> {
        if self.text_len == 0 {
            return None;
        }
        match &self.mode {
            CaptureMode::SelectedHeads(h) if !h.is_empty() => Some(h.as_slice()),
            _ => None,
        }
    }

    /// Calibrated frame-timing phase shift for this capture's architecture.
    #[inline]
    pub fn shift_s(&self) -> f64 {
        self.shift_s
    }

    /// Bitmask of heads to capture at `layer` (0 when inactive or `text_len == 0`).
    #[inline]
    pub fn layer_mask(&self, layer: usize) -> u64 {
        if self.text_len == 0 {
            0
        } else {
            self.layer_masks.get(layer).copied().unwrap_or(0)
        }
    }

    #[inline]
    pub fn wants_layer(&self, layer: usize) -> bool {
        self.layer_mask(layer) != 0
    }

    #[inline]
    pub fn wants_head(&self, layer: usize, head: usize) -> bool {
        head < 64 && (self.layer_mask(layer) & (1u64 << head)) != 0
    }

    /// Convert captured attention weights + `spans` into DTW-aligned word timestamps.
    pub fn align_words(
        &self,
        spans: &[WordSpan],
        trim_map: &crate::audio::SilenceTrimMap,
        chunk_trimmed_pcm: &[f32],
        audio_offset_samples: usize,
    ) -> Vec<WordTimestamp> {
        align_words_from_attention_with_map(
            &self.weights,
            self.steps,
            self.text_len,
            spans,
            trim_map,
            chunk_trimmed_pcm,
            audio_offset_samples,
            self.shift_s,
        )
    }

    /// Begin a new decode step.
    pub fn begin_step(&mut self) {
        if let CaptureMode::SelectedHeads(_) = self.mode {
            self.step_accum.fill(0.0);
        }
    }

    /// Raw pointer to `layer_scratch` so parallel head workers can write disjoint
    /// `[head * text_len .. (head + 1) * text_len]` slices without locks.
    #[inline]
    pub fn scratch_ptr(&mut self) -> usize {
        self.layer_scratch.as_mut_ptr() as usize
    }

    /// Fold captured head rows for `layer` into the current step buffer.
    pub fn finish_layer(&mut self, layer: usize) {
        let mask = self.layer_masks.get(layer).copied().unwrap_or(0);
        if mask == 0 || self.text_len == 0 {
            return;
        }
        let tl = self.text_len;
        match &self.mode {
            CaptureMode::SelectedHeads(_) => {
                for h in 0..self.num_heads {
                    if (mask & (1u64 << h)) != 0 {
                        let row = &self.layer_scratch[h * tl..(h + 1) * tl];
                        for (dst, &v) in self.step_accum.iter_mut().zip(row) {
                            *dst += v;
                        }
                    }
                }
            }
            CaptureMode::AllHeads { .. } => {
                self.weights.extend_from_slice(&self.layer_scratch);
            }
        }
    }

    /// Finalize the current decode step.
    pub fn finish_step(&mut self) {
        if let CaptureMode::SelectedHeads(heads) = &self.mode {
            let inv = if heads.is_empty() {
                1.0
            } else {
                1.0 / heads.len() as f32
            };
            let row_start = self.weights.len();
            self.weights
                .extend(self.step_accum.iter().map(|&v| v * inv));
            if let Some(cb) = self.on_row.as_deref_mut() {
                cb(&self.weights[row_start..row_start + self.text_len]);
            }
        }
        self.steps += 1;
    }

    /// Append pre-averaged `[n_rows * text_len]` rows (e.g. from Metal GPU readback)
    /// and invoke any streaming row callback for each new row.
    pub fn push_rows(&mut self, rows: &[f32]) {
        if self.text_len == 0 || rows.is_empty() {
            return;
        }
        let n_rows = rows.len() / self.text_len;
        let base = self.weights.len();
        self.weights.extend_from_slice(&rows[..n_rows * self.text_len]);
        if let Some(cb) = self.on_row.as_deref_mut() {
            for r in 0..n_rows {
                let s = base + r * self.text_len;
                cb(&self.weights[s..s + self.text_len]);
            }
        }
        self.steps += n_rows;
    }

    /// Latest recorded `[text_len]` averaged attention row (for `SelectedHeads` mode).
    pub fn last_row(&self) -> Option<&[f32]> {
        if self.steps == 0 || self.text_len == 0 {
            return None;
        }
        match self.mode {
            CaptureMode::SelectedHeads(_) => {
                let start = (self.steps - 1) * self.text_len;
                Some(&self.weights[start..start + self.text_len])
            }
            CaptureMode::AllHeads { .. } => None,
        }
    }
}

/// 1D median filter along the time axis (`frames`) for each text token column.
fn median_filter_time(mat: &[f32], n_frames: usize, n_toks: usize, width: usize) -> Vec<f32> {
    if width <= 1 || n_frames <= 1 || n_toks == 0 {
        return mat.to_vec();
    }
    let half = width / 2;
    let mut out = vec![0.0f32; n_frames * n_toks];
    let mut win = Vec::with_capacity(width);
    for tok in 0..n_toks {
        for t in 0..n_frames {
            win.clear();
            let lo = t.saturating_sub(half);
            let hi = (t + half + 1).min(n_frames);
            for k in lo..hi {
                win.push(mat[k * n_toks + tok]);
            }
            win.sort_by(|a, b| a.total_cmp(b));
            out[t * n_toks + tok] = win[win.len() / 2];
        }
    }
    out
}

/// Compute a monotonic alignment path mapping each text token `j in 0..n_toks`
/// to its start and end audio frame `[start_f, end_f)` via DTW over the
/// `[n_frames, n_toks]` attention matrix (Whisper-style cost = `-zscore(A)`).
pub fn dtw_token_frames(
    attn: &[f32],
    n_frames: usize,
    n_toks: usize,
    tok_slice: std::ops::Range<usize>,
    medfilt_width: usize,
) -> Vec<(usize, usize)> {
    let sub_len = tok_slice.end.saturating_sub(tok_slice.start);
    if n_frames == 0 || sub_len == 0 || tok_slice.end > n_toks {
        return vec![(0, 0); sub_len];
    }

    // Extract sub-matrix [n_frames, sub_len] for the spoken tokens (excluding <|lang|> / <|var|> tags).
    let mut sub = vec![0.0f32; n_frames * sub_len];
    for t in 0..n_frames {
        let src = &attn[t * n_toks + tok_slice.start..t * n_toks + tok_slice.end];
        let dst = &mut sub[t * sub_len..(t + 1) * sub_len];
        // Row-normalize across spoken tokens so quiet/silence frames don't collapse relative peak contrast.
        let sum: f32 = src.iter().sum();
        if sum > 1e-8 {
            let inv = 1.0 / sum;
            for (d, &v) in dst.iter_mut().zip(src) {
                *d = v * inv;
            }
        }
    }

    // Z-score normalize each frame row (Whisper convention) then median-filter along time.
    for t in 0..n_frames {
        let row = &mut sub[t * sub_len..(t + 1) * sub_len];
        let mean = row.iter().sum::<f32>() / sub_len as f32;
        let var = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / sub_len as f32;
        let std = var.sqrt().max(1e-6);
        for v in row.iter_mut() {
            *v = (*v - mean) / std;
        }
    }
    let smooth = median_filter_time(&sub, n_frames, sub_len, medfilt_width);

    // Classic DTW over (tok = 0..sub_len, frame = 0..n_frames) with cost = -smooth[frame, tok].
    let rows = sub_len + 1;
    let cols = n_frames + 1;
    let mut cost = vec![f32::INFINITY; rows * cols];
    let mut trace = vec![0u8; rows * cols]; // 0 = diag, 1 = up (next tok, same frame), 2 = left (same tok, next frame)
    cost[0] = 0.0;

    for i in 1..rows {
        for j in 1..cols {
            let c = -smooth[(j - 1) * sub_len + (i - 1)];
            let diag = cost[(i - 1) * cols + (j - 1)];
            let up = cost[(i - 1) * cols + j];
            let left = cost[i * cols + (j - 1)];
            let (best, dir) = if diag <= up && diag <= left {
                (diag, 0u8)
            } else if up <= left {
                (up, 1u8)
            } else {
                (left, 2u8)
            };
            cost[i * cols + j] = c + best;
            trace[i * cols + j] = dir;
        }
    }

    // Backtrack from (sub_len, n_frames) to (0, 0).
    let mut path_toks = Vec::with_capacity(sub_len + n_frames);
    let mut path_frames = Vec::with_capacity(sub_len + n_frames);
    let mut i = sub_len;
    let mut j = n_frames;
    while i > 0 || j > 0 {
        if i > 0 && j > 0 {
            path_toks.push(i - 1);
            path_frames.push(j - 1);
            match trace[i * cols + j] {
                0 => {
                    i -= 1;
                    j -= 1;
                }
                1 => i -= 1,
                _ => j -= 1,
            }
        } else if i > 0 {
            path_toks.push(i - 1);
            path_frames.push(0);
            i -= 1;
        } else {
            path_toks.push(0);
            path_frames.push(j - 1);
            j -= 1;
        }
    }
    path_toks.reverse();
    path_frames.reverse();

    // Collapse path to [start_frame, end_frame_exclusive) per token.
    let mut bounds = vec![(usize::MAX, 0usize); sub_len];
    for (&ti, &fi) in path_toks.iter().zip(path_frames.iter()) {
        let (ref mut lo, ref mut hi) = bounds[ti];
        if fi < *lo {
            *lo = fi;
        }
        if fi + 1 > *hi {
            *hi = fi + 1;
        }
    }
    // Fill any skipped tokens monotonically.
    let mut last_f = 0usize;
    for (lo, hi) in bounds.iter_mut() {
        if *lo == usize::MAX {
            *lo = last_f;
            *hi = (last_f + 1).min(n_frames);
        } else {
            last_f = *hi;
        }
    }
    bounds
}

/// Calibrated default frame-timing bias (in seconds) added to raw attention-DTW timestamps
/// to center alignment-head phase against emitted 24 kHz waveform boundaries.
pub fn default_alignment_shift_s(num_layers: usize, num_heads: usize) -> f64 {
    match (num_layers, num_heads) {
        (28, 16) => 0.02,
        (12, 10) => -0.04,
        _ => 0.0,
    }
}

/// Convert `WordSpan`s + an `[n_frames, text_len]` attention matrix into word timestamps
/// aligned to the trimmed chunk audio (accounting for `lead_trim_samples`, `audio_offset_samples`,
/// optional model phase shift `shift_s`, and optional 10 ms RMS waveform-energy snapping).
#[allow(clippy::too_many_arguments)]
pub fn align_words_from_attention(
    attn: &[f32],
    n_frames: usize,
    text_len: usize,
    spans: &[WordSpan],
    lead_trim_samples: usize,
    chunk_trimmed_pcm: &[f32],
    audio_offset_samples: usize,
    shift_s: f64,
) -> Vec<WordTimestamp> {
    let trim_map = crate::audio::SilenceTrimMap::from_lead(lead_trim_samples);
    align_words_from_attention_with_map(
        attn,
        n_frames,
        text_len,
        spans,
        &trim_map,
        chunk_trimmed_pcm,
        audio_offset_samples,
        shift_s,
    )
}

/// Same as [`align_words_from_attention`], mapping raw attention frame times through a full
/// [`crate::audio::SilenceTrimMap`] so collapsed interior pauses keep word timestamps aligned.
#[allow(clippy::too_many_arguments)]
pub fn align_words_from_attention_with_map(
    attn: &[f32],
    n_frames: usize,
    text_len: usize,
    spans: &[WordSpan],
    trim_map: &crate::audio::SilenceTrimMap,
    chunk_trimmed_pcm: &[f32],
    audio_offset_samples: usize,
    shift_s: f64,
) -> Vec<WordTimestamp> {
    if spans.is_empty() || n_frames == 0 || text_len == 0 {
        return Vec::new();
    }
    // Include trailing punctuation (e.g. `.`, `?`) in DTW so post-EOS silence maps onto
    // terminal punctuation instead of stretching the final spoken word.
    let first_tok = spans.iter().map(|s| s.tok_start).min().unwrap_or(0);
    let last_tok = text_len;
    if first_tok >= last_tok {
        return Vec::new();
    }

    let tok_bounds = dtw_token_frames(attn, n_frames, text_len, first_tok..last_tok, 3);
    let offset_s = audio_offset_samples as f64 / 24000.0;
    let chunk_dur_s = chunk_trimmed_pcm.len() as f64 / 24000.0;

    // Precompute 10 ms RMS speech-activity envelope on the trimmed chunk waveform so
    // pauses (commas, trailing silence) are snapped off word edges.
    const HOP: usize = 240; // 10 ms @ 24 kHz
    let n_rms = chunk_trimmed_pcm.len() / HOP;
    let active: Vec<bool> = if n_rms > 0 {
        let mut rms = Vec::with_capacity(n_rms);
        for f in 0..n_rms {
            let sl = &chunk_trimmed_pcm[f * HOP..(f + 1) * HOP];
            let s: f32 = sl.iter().map(|&x| x * x).sum();
            rms.push((s / HOP as f32).sqrt());
        }
        let mut sorted = rms.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let p95 = sorted[((n_rms - 1) * 95) / 100];
        let thr = 0.006f32.max(0.025 * p95);
        rms.into_iter().map(|r| r > thr).collect()
    } else {
        Vec::new()
    };

    let mut out = Vec::with_capacity(spans.len());
    let mut prev_end_s = offset_s;
    for sp in spans {
        let lo_idx = sp.tok_start.saturating_sub(first_tok).min(tok_bounds.len() - 1);
        let hi_idx = sp
            .tok_end
            .saturating_sub(1)
            .saturating_sub(first_tok)
            .min(tok_bounds.len() - 1);
        let start_f = tok_bounds[lo_idx].0;
        let end_f = tok_bounds[hi_idx].1.max(start_f + 1);

        let mut local_start = trim_map
            .map_raw_seconds(start_f as f64 * FRAME_SECONDS + shift_s)
            .clamp(0.0, chunk_dur_s);
        let mut local_end = trim_map
            .map_raw_seconds(end_f as f64 * FRAME_SECONDS + shift_s)
            .clamp(local_start, chunk_dur_s);

        // Snap leading/trailing silence out of the word interval using 10 ms RMS envelope.
        if !active.is_empty() && local_end > local_start + 0.04 {
            let f0 = ((local_start * 100.0).floor() as usize).min(active.len() - 1);
            let f1 = ((local_end * 100.0).ceil() as usize).min(active.len());
            if f0 < f1 {
                if let Some(rel_first) = active[f0..f1].iter().position(|&a| a) {
                    let first_active = f0 + rel_first;
                    if first_active > f0 + 1 {
                        let snapped = (first_active.saturating_sub(1) as f64) * 0.01;
                        if snapped < local_end - 0.02 {
                            local_start = snapped;
                        }
                    }
                    if let Some(rel_last) = active[f0..f1].iter().rposition(|&a| a) {
                        let last_active = f0 + rel_last + 1;
                        if last_active + 1 < f1 {
                            let snapped = ((last_active + 1).min(active.len()) as f64) * 0.01;
                            if snapped > local_start + 0.02 {
                                local_end = snapped;
                            }
                        }
                    }
                }
            }
        }

        let start_s = (offset_s + local_start).max(prev_end_s);
        let end_s = (offset_s + local_end).max(start_s);
        prev_end_s = end_s;

        out.push(WordTimestamp {
            word: sp.word.clone(),
            start_s,
            end_s,
            char_start: sp.char_start,
            char_end: sp.char_end,
        });
    }
    out
}

/// Online monotonic word-timestamp tracker for streaming synthesis.
///
/// Runs causal incremental Viterbi DTW over 3-frame median-filtered z-scored attention rows
/// (`1` frame median lookahead + `2` frame commit lag) so single-frame lookahead spikes
/// cannot latch the alignment ahead, matching offline DTW closely while emitting words live.
pub struct OnlineWordAligner {
    spans: Vec<WordSpan>,
    body_start: usize,
    text_len: usize,
    sub_len: usize,
    shift_s: f64,
    audio_offset_s: f64,
    next_span: usize,
    anchor_f: usize,
    frame_idx: usize,
    prev_end_s: f64,
    /// Rolling 3-frame z-scored row buffer for causal 3-frame median filtering.
    z_ring: [Vec<f32>; 3],
    /// Previous Viterbi DP scores `[sub_len]`.
    dp_prev: Vec<f32>,
    /// Reusable scratch buffers for current median row and DP row.
    med_buf: Vec<f32>,
    dp_cur: Vec<f32>,
    /// Backpointers `[viterbi_frames * sub_len]` storing previous token index per finalized frame.
    backptrs: Vec<u16>,
    /// Number of finalized frames currently stored in `backptrs`.
    viterbi_frames: usize,
}

impl OnlineWordAligner {
    const MAX_STEP: usize = 6;
    const COMMIT_LAG: usize = 2;
    const PEN_SLOPE: f32 = 0.08;

    pub fn new(
        spans: Vec<WordSpan>,
        text_len: usize,
        audio_offset_samples: usize,
        shift_s: f64,
    ) -> Self {
        let body_start = spans.iter().map(|s| s.tok_start).min().unwrap_or(0);
        let sub_len = text_len.saturating_sub(body_start);
        let audio_offset_s = audio_offset_samples as f64 / 24000.0;
        Self {
            spans,
            body_start,
            text_len,
            sub_len,
            shift_s,
            audio_offset_s,
            next_span: 0,
            anchor_f: 0,
            frame_idx: 0,
            prev_end_s: audio_offset_s,
            z_ring: [Vec::new(), Vec::new(), Vec::new()],
            dp_prev: vec![f32::NEG_INFINITY; sub_len],
            med_buf: vec![0.0; sub_len],
            dp_cur: vec![f32::NEG_INFINITY; sub_len],
            backptrs: Vec::new(),
            viterbi_frames: 0,
        }
    }

    fn zscore_into(&self, row: &[f32], dst: &mut Vec<f32>) {
        dst.resize(self.sub_len, 0.0);
        let src = &row[self.body_start..self.text_len];
        let sum: f32 = src.iter().sum();
        if sum > 1e-8 {
            let inv = 1.0 / sum;
            for (d, &v) in dst.iter_mut().zip(src) {
                *d = v * inv;
            }
        } else {
            dst.fill(0.0);
        }
        let mean = dst.iter().sum::<f32>() / self.sub_len as f32;
        let var = dst.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / self.sub_len as f32;
        let inv_std = 1.0 / var.sqrt().max(1e-6);
        for v in dst.iter_mut() {
            *v = (*v - mean) * inv_std;
        }
    }

    fn step_viterbi(&mut self, f_idx: usize) {
        let sub_len = self.sub_len;
        let n_seen = self.frame_idx;
        let lo = f_idx.saturating_sub(1);
        let hi = (f_idx + 2).min(n_seen);
        match hi - lo {
            3 => {
                let a = &self.z_ring[lo % 3];
                let b = &self.z_ring[(lo + 1) % 3];
                let c = &self.z_ring[(lo + 2) % 3];
                for t in 0..sub_len {
                    let (x, y, z) = (a[t], b[t], c[t]);
                    self.med_buf[t] = x.max(y).min(x.min(y).max(z));
                }
            }
            2 => {
                let a = &self.z_ring[lo % 3];
                let b = &self.z_ring[(lo + 1) % 3];
                for t in 0..sub_len {
                    self.med_buf[t] = 0.5 * (a[t] + b[t]);
                }
            }
            _ => {
                self.med_buf.copy_from_slice(&self.z_ring[lo % 3]);
            }
        }

        let bt_base = self.backptrs.len();
        self.backptrs.resize(bt_base + sub_len, 0);
        let bt = &mut self.backptrs[bt_base..bt_base + sub_len];

        if f_idx == 0 {
            self.dp_cur.fill(f32::NEG_INFINITY);
            for t in 0..sub_len.min(4) {
                self.dp_cur[t] = self.med_buf[t] - 0.5 * t as f32;
                bt[t] = 0;
            }
        } else {
            for t in 0..sub_len {
                let mut best_v = f32::NEG_INFINITY;
                let mut best_p = t;
                let max_dt = Self::MAX_STEP.min(t);
                for dt in 0..=max_dt {
                    let p = t - dt;
                    let pen = if dt <= 1 {
                        0.0
                    } else {
                        let d = (dt - 1) as f32;
                        Self::PEN_SLOPE * d * d.sqrt()
                    };
                    let v = self.dp_prev[p] - pen;
                    if v > best_v {
                        best_v = v;
                        best_p = p;
                    }
                }
                self.dp_cur[t] = self.med_buf[t] + best_v;
                bt[t] = best_p as u16;
            }
        }
        std::mem::swap(&mut self.dp_prev, &mut self.dp_cur);
        self.viterbi_frames += 1;
    }

    fn backtrack(&self, end_f: usize, end_t: usize) -> Vec<usize> {
        let len = end_f + 1 - self.anchor_f;
        let mut path = vec![0usize; len];
        let mut t = end_t;
        for f in (self.anchor_f..=end_f).rev() {
            path[f - self.anchor_f] = t;
            t = self.backptrs[f * self.sub_len + t] as usize;
        }
        path
    }

    fn emit_word(
        &mut self,
        path: &[usize],
        limit_f: usize,
        lead_s: f64,
        max_end_s: Option<f64>,
        is_final: bool,
    ) -> WordTimestamp {
        let sp = &self.spans[self.next_span];
        let sp_s = sp.tok_start.saturating_sub(self.body_start);
        let sp_e = sp.tok_end.saturating_sub(self.body_start);
        let base = self.anchor_f;
        let rel_lim = limit_f.saturating_sub(base).min(path.len());

        let rel_sf = path[..rel_lim]
            .iter()
            .position(|&t| t >= sp_s)
            .unwrap_or(0);
        let rel_ef = path[rel_sf..rel_lim]
            .iter()
            .position(|&t| t >= sp_e)
            .map(|k| rel_sf + k)
            .unwrap_or(rel_lim);

        let sf = base + rel_sf;
        let ef = base + rel_ef;
        let ef_adj = if is_final {
            ef.max(sf + 1)
        } else {
            (ef + 1).max(sf + 1).min(limit_f)
        };

        let mut start_s = (self.audio_offset_s
            + (sf as f64 * FRAME_SECONDS - lead_s + self.shift_s).max(0.0))
        .max(self.prev_end_s);
        let mut end_s = (self.audio_offset_s
            + (ef_adj as f64 * FRAME_SECONDS - lead_s + self.shift_s).max(0.0))
        .max(start_s);
        if let Some(cap) = max_end_s {
            start_s = start_s.min(cap).max(self.prev_end_s);
            end_s = end_s.min(cap).max(start_s);
        }
        self.prev_end_s = end_s;
        let ts = WordTimestamp {
            word: sp.word.clone(),
            start_s,
            end_s,
            char_start: sp.char_start,
            char_end: sp.char_end,
        };
        self.next_span += 1;
        if limit_f > 0 {
            self.anchor_f = ef.min(limit_f - 1);
        }
        ts
    }

    /// Feed one `[text_len]` attention row (for decode step `self.frame_idx`) and return any
    /// words completed at or before this frame.
    pub fn push_frame(&mut self, row: &[f32], lead_trim_samples: usize) -> Vec<WordTimestamp> {
        let mut emitted = Vec::new();
        if self.next_span >= self.spans.len()
            || row.len() < self.text_len
            || self.sub_len == 0
        {
            self.frame_idx += 1;
            return emitted;
        }
        let slot = self.frame_idx % 3;
        let mut tmp = std::mem::take(&mut self.z_ring[slot]);
        self.zscore_into(row, &mut tmp);
        self.z_ring[slot] = tmp;
        self.frame_idx += 1;

        if self.frame_idx < 2 {
            return emitted;
        }
        let f_ready = self.frame_idx - 2;
        self.step_viterbi(f_ready);
        if f_ready < Self::COMMIT_LAG {
            return emitted;
        }

        let best_t = self
            .dp_prev
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(i, _)| i)
            .unwrap_or(0);
        let base = self.anchor_f;
        let path = self.backtrack(f_ready, best_t);
        let check_f = f_ready - Self::COMMIT_LAG;
        let check_tok = path[check_f.saturating_sub(base)];
        let tip_tok = path[f_ready - base];
        let lead_s = lead_trim_samples as f64 / 24000.0;

        while self.next_span < self.spans.len() {
            let sp_e = self.spans[self.next_span]
                .tok_end
                .saturating_sub(self.body_start);
            if check_tok >= sp_e && tip_tok >= sp_e {
                let off = self.anchor_f - base;
                let ts = self.emit_word(&path[off..], check_f + 1, lead_s, None, false);
                emitted.push(ts);
            } else {
                break;
            }
        }
        emitted
    }

    /// Flush any remaining un-emitted words at end of chunk.
    pub fn finish(
        &mut self,
        lead_trim_samples: usize,
        chunk_trimmed_samples: usize,
    ) -> Vec<WordTimestamp> {
        let mut emitted = Vec::new();
        let remaining = self.spans.len().saturating_sub(self.next_span);
        if remaining == 0 {
            return emitted;
        }
        let lead_s = lead_trim_samples as f64 / 24000.0;
        let max_end_s = self.audio_offset_s + chunk_trimmed_samples as f64 / 24000.0;

        if self.sub_len > 0 && self.frame_idx > 0 {
            while self.viterbi_frames < self.frame_idx {
                self.step_viterbi(self.viterbi_frames);
            }
            let end_f = self.viterbi_frames - 1;
            let base = self.anchor_f;
            let full_path = self.backtrack(end_f, self.sub_len - 1);
            while self.next_span < self.spans.len() {
                let off = self.anchor_f - base;
                let ts = self.emit_word(
                    &full_path[off..],
                    self.viterbi_frames,
                    lead_s,
                    Some(max_end_s),
                    true,
                );
                emitted.push(ts);
            }
            return emitted;
        }

        // Degenerate zero-frame fallback: place remaining words at audio_offset_s.
        let s = self.prev_end_s.min(max_end_s);
        while self.next_span < self.spans.len() {
            let sp = &self.spans[self.next_span];
            emitted.push(WordTimestamp {
                word: sp.word.clone(),
                start_s: s,
                end_s: max_end_s.max(s),
                char_start: sp.char_start,
                char_end: sp.char_end,
            });
            self.next_span += 1;
        }
        self.prev_end_s = max_end_s.max(s);
        emitted
    }
}

/// Point the frontend's `words`, given as ranges of the normalized text, at the `raw` text using
/// Intone's `spans`.
///
/// Whatever overlaps ends up in one word, in either direction: `$42.50` is read as several words,
/// and one dictionary entry can read several Chinese characters.
pub(crate) fn words_in_raw(
    raw: &str,
    words: &[WordSpan],
    spans: &[intone::Span],
) -> Vec<WordSpan> {
    move_words(raw, words, spans, |_, over| {
        let over = &spans[over];
        Some((over.first()?.raw_start, over.last()?.raw_end))
    })
}

/// Give each word the range of `text` that `range` works out from which of the `spans` it overlaps,
/// joining words whose ranges overlap.
fn move_words(
    text: &str,
    words: &[WordSpan],
    spans: &[intone::Span],
    range: impl Fn(&WordSpan, Range<usize>) -> Option<(usize, usize)>,
) -> Vec<WordSpan> {
    let mut out: Vec<WordSpan> = Vec::new();
    let mut next = 0;
    for word in words {
        while spans.get(next).is_some_and(|s| s.norm_end <= word.char_start) {
            next += 1;
        }
        let first = next;
        while spans.get(next).is_some_and(|s| s.norm_start < word.char_end) {
            next += 1;
        }
        let over = first..next;
        // The next word may be read from this same span.
        next = first.max(next.saturating_sub(1));
        let Some((start, end)) = range(word, over) else {
            continue;
        };
        match out.last_mut() {
            Some(prev) if start < prev.char_end => {
                prev.tok_end = word.tok_end;
                prev.char_end = end.max(prev.char_end);
                prev.word = text[prev.char_start..prev.char_end].to_string();
            }
            _ => out.push(WordSpan {
                word: text[start..end].to_string(),
                tok_start: word.tok_start,
                tok_end: word.tok_end,
                char_start: start,
                char_end: end,
            }),
        }
    }
    out
}

/// Point words of `chunk` at the `source` text it was cut from. `spans` say where its words are.
///
/// Chunking only cleans text up (emoji, invisible characters, line breaks), so positions carry over
/// exactly except inside a word that was itself changed.
pub(crate) fn words_in_source(
    source: &str,
    chunk: &str,
    words: &[WordSpan],
    spans: &[intone::Span],
) -> Vec<WordSpan> {
    let unchanged = |s: &intone::Span| s.raw == chunk[s.norm_start..s.norm_end];
    let forward = |from: usize, said: &str| {
        from + bytes_until_said(said.chars(), source[from..].chars())
    };
    let back = |from: usize, said: &str| {
        from - bytes_until_said(said.chars().rev(), source[..from].chars().rev())
    };
    move_words(source, words, spans, |word, over| {
        if over.is_empty() {
            // Symbols such as "%" have no span of their own, so count from the one next to them.
            let said = &chunk[word.char_start..word.char_end];
            let range = if let Some(before) = spans[..over.start].last() {
                let end = forward(before.raw_end, &chunk[before.norm_end..word.char_end]);
                (back(end, said), end)
            } else {
                let after = spans.get(over.start)?;
                let start = back(after.raw_start, &chunk[word.char_start..after.norm_start]);
                (start, forward(start, said))
            };
            return Some(range).filter(|(start, end)| start < end);
        }
        let (first, last) = (&spans[over.start], &spans[over.end - 1]);
        let start = if word.char_start < first.norm_start {
            back(first.raw_start, &chunk[word.char_start..first.norm_start])
        } else if unchanged(first) {
            first.raw_start + (word.char_start - first.norm_start)
        } else {
            first.raw_start
        };
        let end = if word.char_end > last.norm_end {
            forward(last.raw_end, &chunk[last.norm_end..word.char_end])
        } else if unchanged(last) {
            last.raw_start + (word.char_end - last.norm_start)
        } else {
            last.raw_end
        };
        Some((start, end))
    })
}

/// How far to read in `source` to pass every character of `chunk`, skipping what cleanup removes.
/// Spans leave out punctuation that words can include ("Dr."), so they have to be extended.
fn bytes_until_said(
    chunk: impl Iterator<Item = char>,
    mut source: impl Iterator<Item = char>,
) -> usize {
    let (mut said, mut read) = (0, 0);
    for wanted in chunk.filter(|c| !c.is_whitespace()) {
        loop {
            let Some(c) = source.next() else {
                return said;
            };
            read += c.len_utf8();
            if c == wanted {
                said = read;
                break;
            }
            if !c.is_whitespace() && (c.is_ascii() || c.is_alphanumeric()) {
                return said;
            }
        }
    }
    said
}

/// Change the offsets of `words` from UTF-8 bytes to the units of `offsets`: characters for Python,
/// UTF-16 code units for JavaScript.
pub fn convert_offsets(words: &mut [WordSpan], offsets: &mut Offsets) {
    for w in words {
        w.char_start = offsets.get(w.char_start);
        w.char_end = offsets.get(w.char_end);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend::PokkaFrontend;

    #[test]
    fn dtw_recovers_diagonal_alignment_and_snaps_silence() {
        // 4 tokens spoken over 12 frames (frames 0..2 silent, 2..10 diagonal, 10..12 silent)
        let n_frames = 12;
        let n_toks = 5; // 4 spoken + 1 trailing period
        let mut attn = vec![0.01f32; n_frames * n_toks];
        let map = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4];
        for (f, &t) in map.iter().enumerate() {
            attn[f * n_toks + t] = 0.96;
        }
        // Synthetic 24 kHz waveform: silence in [0..0.16s] and [0.80..0.96s], tone in [0.16..0.80s]
        let mut pcm = vec![0.0f32; n_frames * FRAME_SAMPLES];
        for (i, sample) in pcm[2 * FRAME_SAMPLES..10 * FRAME_SAMPLES]
            .iter_mut()
            .enumerate()
        {
            *sample = 0.25 * (i as f32 * 0.1).sin();
        }
        let spans = vec![
            WordSpan {
                word: "hello".into(),
                tok_start: 0,
                tok_end: 2,
                char_start: 0,
                char_end: 5,
            },
            WordSpan {
                word: "world".into(),
                tok_start: 2,
                tok_end: 4,
                char_start: 6,
                char_end: 11,
            },
        ];
        let words = align_words_from_attention(&attn, n_frames, n_toks, &spans, 0, &pcm, 0, 0.0);
        assert_eq!(words.len(), 2);
        assert_eq!(words[0].word, "hello");
        assert_eq!(words[1].word, "world");
        // Leading silence (0.00..0.16s) should be snapped forward close to 0.15s
        assert!(words[0].start_s >= 0.14 && words[0].start_s <= 0.18, "got {:?}", words[0]);
        assert!(words[0].end_s <= words[1].start_s + 1e-6);
        assert!(words[1].end_s >= 0.78 && words[1].end_s <= 0.84, "got {:?}", words[1]);
    }

    #[test]
    fn online_aligner_emits_monotonic_words() {
        let spans = vec![
            WordSpan {
                word: "one".into(),
                tok_start: 2,
                tok_end: 4,
                char_start: 0,
                char_end: 3,
            },
            WordSpan {
                word: "two".into(),
                tok_start: 4,
                tok_end: 6,
                char_start: 4,
                char_end: 7,
            },
        ];
        let mut al = OnlineWordAligner::new(spans, 7, 0, 0.0);
        let mut out = Vec::new();
        for f in 0..8 {
            let mut row = vec![0.0f32; 7];
            let tok = (2 + (f * 5) / 8).min(6);
            row[tok] = 1.0;
            out.extend(al.push_frame(&row, 0));
        }
        out.extend(al.finish(0, 8 * FRAME_SAMPLES));
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].word, "one");
        assert_eq!(out[1].word, "two");
        assert!(out[0].start_s <= out[0].end_s);
        assert!(out[0].end_s <= out[1].start_s);
        assert!(out[1].start_s <= out[1].end_s);
    }

    #[test]
    fn online_aligner_ignores_early_lookahead_spike() {
        // 3 words spanning tokens 1..10 over 18 frames, with a strong stray lookahead spike on
        // frame 0 onto the final token (token 9). Causal Viterbi must not jump ahead prematurely.
        let spans = vec![
            WordSpan { word: "one".into(), tok_start: 1, tok_end: 4, char_start: 0, char_end: 3 },
            WordSpan { word: "two".into(), tok_start: 4, tok_end: 7, char_start: 4, char_end: 7 },
            WordSpan { word: "three".into(), tok_start: 7, tok_end: 10, char_start: 8, char_end: 13 },
        ];
        let mut al = OnlineWordAligner::new(spans, 11, 0, 0.0);
        let mut out = Vec::new();
        for f in 0..18 {
            let mut row = vec![0.01f32; 11];
            if f == 0 {
                row[9] = 0.95; // Stray pre-onset lookahead spike
            } else {
                let tok = 1 + ((f * 9) / 18).min(9);
                row[tok] = 0.95;
            }
            out.extend(al.push_frame(&row, 0));
        }
        out.extend(al.finish(0, 18 * FRAME_SAMPLES));
        assert_eq!(out.len(), 3);
        // Word 2 ("two") must start near frame 6 (~0.48s), NOT at frame 0 (0.0s).
        assert!(out[1].start_s >= 0.32, "spike pulled word 2 early: {:?}", out);
        // Word 3 ("three") must start near frame 12 (~0.96s), NOT near frame 0.
        assert!(out[2].start_s >= 0.72, "spike pulled word 3 early: {:?}", out);
        for pair in out.windows(2) {
            assert!(pair[0].start_s <= pair[0].end_s && pair[0].end_s <= pair[1].start_s + 1e-6);
        }
    }

    #[test]
    fn encode_with_spans_matches_encode_across_languages() {
        let tok_json = include_str!("../../../pokka/frontend/tokenizer-v5.json");
        let fe = PokkaFrontend::from_tokenizer_json(tok_json).unwrap();
        let cases = [
            ("en", Some("en-US"), "Hello world, don't stop at $42.50!"),
            ("de", None, "Heute testen wir die genaue Zeitausrichtung."),
            ("es", None, "Esta mañana probamos la sincronización exacta."),
            ("ko", None, "안녕하세요 오늘 날씨 좋습니다."),
            ("zh", None, "今天我们测试语音合成。"),
            ("yue", None, "今日我哋測試語音合成。"),
        ];
        for (lang, var, txt) in cases {
            let ids = fe.encode(lang, txt, var);
            let (ids_sp, spans) = fe.encode_with_spans(lang, txt, var);
            assert_eq!(ids, ids_sp, "token mismatch for {lang}");
            assert!(!spans.is_empty(), "expected non-empty spans for {lang}");
            for sp in &spans {
                assert!(sp.tok_start < sp.tok_end && sp.tok_end <= ids_sp.len());
                assert!(sp.char_start < sp.char_end && sp.char_end <= txt.len());
                assert_eq!(&txt[sp.char_start..sp.char_end], sp.word);
            }
        }
    }

    #[test]
    fn words_keep_the_text_as_written() {
        let tok_json = include_str!("../../../pokka/frontend/tokenizer-v5.json");
        let fe = PokkaFrontend::from_tokenizer_json(tok_json).unwrap();
        // Expected words are separated by `|`.
        let cases = [
            (
                "en",
                "Dr. Smith spent $42.50 and left $42 million on Dec. 28, 2026 — about 12.5% more! 🚀",
                "Dr.|Smith|spent|$42.50|and|left|$42 million|on|Dec. 28|2026|about|12.5%|more",
            ),
            (
                "fr",
                "L'été, j'ai payé 42,50 € à l'hôtel.",
                "L'été|j'ai|payé|42,50 €|à|l'hôtel",
            ),
            (
                "es",
                "El 15.º aniversario cuesta 50€ hoy.",
                "El|15.º|aniversario|cuesta|50€|hoy",
            ),
            ("cs", "Zaplatil 42,50 Kč a odešel.", "Zaplatil|42,50 Kč|a|odešel"),
            ("th", "ราคา 42 บาท วันนี้", "ราคา|42 บาท|วันนี้"),
            ("ko", "가격은 12,500원입니다.", "가격은|12,500원입니다"),
            (
                "zh",
                "今天是2026年，测试12.5%的语音合成。",
                "今|天|是|2026|年|测|试|12.5%|的|语音|合成",
            ),
        ];
        for (lang, raw, expected) in cases {
            let (ids, words) = fe.encode_with_spans(lang, raw, None);
            assert_eq!(ids, fe.encode(lang, raw, None), "{lang}");
            let got: Vec<_> = words.iter().map(|w| w.word.as_str()).collect();
            assert_eq!(got.join("|"), expected, "{lang}");
            for w in &words {
                assert_eq!(&raw[w.char_start..w.char_end], w.word);
                assert!(w.tok_start < w.tok_end && w.tok_end <= ids.len());
            }
            for pair in words.windows(2) {
                assert!(pair[0].tok_end <= pair[1].tok_start, "{pair:?}");
                assert!(pair[0].char_end <= pair[1].char_start, "{pair:?}");
            }
        }
    }

    #[test]
    fn japanese_words_come_from_the_reader() {
        let tok_json = include_str!("../../../pokka/frontend/tokenizer-v5.json");
        let fe = PokkaFrontend::from_tokenizer_json(tok_json).unwrap();
        let raw = "価格は1,200円です。Hello";
        let encode = |words: &'static [(&str, &str)]| {
            let read = |_: &str| {
                let word = |(surface, reading): &(&str, &str)| {
                    let units = reading.chars().map(|c| format!("<ja:{c}>")).collect();
                    (surface.to_string(), units)
                };
                Ok::<Vec<crate::readings::Reading>, ()>(words.iter().map(word).collect())
            };
            let (ids, spans) = fe.encode_japanese_with_spans(raw, read).unwrap();
            assert_eq!(ids, fe.encode_japanese(raw, read).unwrap());
            spans.into_iter().map(|w| w.word).collect::<Vec<_>>()
        };
        // 1,200 is normalized to 千二百 before it is read.
        let words = &[("価格は", "カカクワ"), ("千", "セン"), ("二百", "ニヒャク"), ("円です", "エンデス")];
        assert_eq!(encode(words), ["価格は", "1,200", "円です", "Hello"]);
        // A reader that doesn't account for the whole text gives one word.
        assert_eq!(encode(&[("価格", "カカク")]), ["価格は1,200円です", "Hello"]);
    }

    #[test]
    fn chunked_words_point_at_the_source() {
        let tok_json = include_str!("../../../pokka/frontend/tokenizer-v5.json");
        let fe = PokkaFrontend::from_tokenizer_json(tok_json).unwrap();
        let source = "  🚀 Dr. Smith paid\u{200b} 50\u{a0}\u{200b}% \n\n\t(Cafe\u{301} 🌞 no. 5, i.e. “home”)! 😀 No.\n今天是2026年。";
        let count = |s: &str| Ok::<_, ()>(fe.encode("en", s, None).len());
        let chunks = crate::chunking::split_chunks(source, 280, true, 0, true, count).unwrap();
        let plain = crate::chunking::split(source, 280, true, 0, count).unwrap();
        let texts: Vec<_> = chunks.iter().map(|c| (c.text.clone(), c.paragraph_end)).collect();
        assert_eq!(texts, plain);

        let mut words = Vec::new();
        for chunk in &chunks {
            let (_, spans) = fe.encode_with_spans("en", &chunk.text, None);
            let found = chunk.words_in_source(source, &spans);
            assert_eq!(found.len(), spans.len());
            words.extend(found);
        }
        let got: Vec<_> = words.iter().map(|w| w.word.as_str()).collect();
        assert_eq!(
            got,
            [
                "Dr.", "Smith", "paid", "50", "%", "Cafe\u{301}", "no", "5", "i.e.", "home", "No",
                "今天是2026年"
            ]
        );
        for w in &words {
            assert_eq!(&source[w.char_start..w.char_end], w.word);
        }
        assert!(words.windows(2).all(|p| p[0].char_end <= p[1].char_start));
    }

    #[test]
    fn offsets_convert_to_characters_and_utf16() {
        let text = "🚀 café ok";
        let word = |a, b| WordSpan {
            word: text[a..b].to_string(),
            tok_start: 0,
            tok_end: 1,
            char_start: a,
            char_end: b,
        };
        let words = vec![word(5, 10), word(11, 13)];
        let offsets = |width| {
            let mut words = words.clone();
            convert_offsets(&mut words, &mut Offsets::new(text, width));
            words.iter().map(|w| (w.char_start, w.char_end)).collect::<Vec<_>>()
        };
        assert_eq!(offsets(|_| 1), [(2, 6), (7, 9)]);
        assert_eq!(offsets(char::len_utf16), [(3, 7), (8, 10)]);
    }
}
