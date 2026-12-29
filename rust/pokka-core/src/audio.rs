//! 24 kHz audio post-processing: edge fades, offline & streaming silence trimming,
//! interior pause capping with timestamp trim maps, VAD reference packing, and
//! short-chunk runaway-silence stopping.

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

/// Output sample rate for Pokka waveforms (24 kHz mono).
pub const SAMPLE_RATE: usize = 24_000;
/// Default edge fade duration at chunk boundaries (5 ms at 24 kHz).
pub const DEFAULT_FADE_SAMPLES: usize = 120;
/// Default silence gap between sentence chunks (220 ms at 24 kHz).
pub const DEFAULT_SENTENCE_PAUSE_SAMPLES: usize = 5_280;
/// Default silence gap between paragraph chunks (450 ms at 24 kHz).
pub const DEFAULT_PARAGRAPH_PAUSE_SAMPLES: usize = 10_800;
/// Default cap for contiguous interior dead-silence runs in seconds.
pub const DEFAULT_MAX_PAUSE_SECONDS: f64 = 0.6;
/// Default cap for contiguous interior dead-silence runs (600 ms at 24 kHz).
pub const DEFAULT_MAX_PAUSE_SAMPLES: usize = 14_400;
const INTERIOR_CROSSFADE_SAMPLES: usize = 240; // 10 ms @ 24 kHz

/// Default inter-chunk pause in samples (`paragraph_end` vs sentence boundary).
#[inline]
pub const fn pause_samples(paragraph_end: bool) -> usize {
    if paragraph_end {
        DEFAULT_PARAGRAPH_PAUSE_SAMPLES
    } else {
        DEFAULT_SENTENCE_PAUSE_SAMPLES
    }
}

/// Validate and convert an optional `max_pause_seconds` cap into 24 kHz samples.
pub fn max_pause_samples(seconds: Option<f64>) -> Result<Option<usize>, &'static str> {
    match seconds {
        None => Ok(None),
        Some(s) if !s.is_finite() || s <= 0.0 => {
            Err("max_pause_seconds must be positive and finite, or None")
        }
        Some(s) => Ok(Some(((s * SAMPLE_RATE as f64).round() as usize).max(240))),
    }
}

/// Mapping from raw (untrimmed) chunk sample positions to trimmed chunk sample positions,
/// accounting for both leading silence removal and collapsed interior silence runs.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SilenceTrimMap {
    /// Leading samples dropped before speech onset.
    pub lead_dropped: usize,
    /// Disjoint, sorted `(raw_start, raw_end)` interior silence intervals removed
    /// (in raw chunk sample coordinates).
    pub interior_cuts: Vec<(usize, usize)>,
}

impl SilenceTrimMap {
    pub fn from_lead(lead_dropped: usize) -> Self {
        Self {
            lead_dropped,
            interior_cuts: Vec::new(),
        }
    }

    pub fn from_parts(lead_dropped: usize, interior_cuts: Vec<(usize, usize)>) -> Self {
        Self {
            lead_dropped,
            interior_cuts,
        }
    }

    /// Total interior silence samples removed across all collapsed pauses.
    pub fn interior_dropped(&self) -> usize {
        self.interior_cuts.iter().map(|&(s, e)| e.saturating_sub(s)).sum()
    }

    /// Total samples removed (leading + interior).
    pub fn total_dropped(&self) -> usize {
        self.lead_dropped + self.interior_dropped()
    }

    /// Map a raw chunk time (in seconds, before trimming) to trimmed chunk time (in seconds).
    pub fn map_raw_seconds(&self, raw_s: f64) -> f64 {
        let samp = raw_s * SAMPLE_RATE as f64;
        let lead = self.lead_dropped as f64;
        if samp <= lead {
            return 0.0;
        }
        let mut removed = lead;
        for &(cs, ce) in &self.interior_cuts {
            let cs = cs as f64;
            let ce = ce as f64;
            if samp >= ce {
                removed += ce - cs;
            } else if samp > cs {
                removed += samp - cs;
                break;
            } else {
                break;
            }
        }
        ((samp - removed) / SAMPLE_RATE as f64).max(0.0)
    }

    /// Remap a live streaming `WordTimestamp` (whose `start_s`/`end_s` are in raw untrimmed
    /// timeline seconds relative to `chunk_offset_s`) into trimmed timeline seconds, clamped
    /// monotonically to `>= min_start_s`. Returns the updated `word.end_s`.
    pub fn remap_word(
        &self,
        word: &mut crate::align::WordTimestamp,
        chunk_offset_s: f64,
        min_start_s: f64,
    ) -> f64 {
        let raw_s = (word.start_s - chunk_offset_s).max(0.0);
        let raw_e = (word.end_s - chunk_offset_s).max(raw_s);
        word.start_s = (chunk_offset_s + self.map_raw_seconds(raw_s)).max(min_start_s);
        word.end_s = (chunk_offset_s + self.map_raw_seconds(raw_e)).max(word.start_s);
        word.end_s
    }
}

/// Cap any contiguous dead-silence run (10 ms RMS <= 0.005) strictly longer than
/// `max_pause_samples` down to `max_pause_samples` (half head + half tail with a 10 ms
/// crossfade) and record removed `(raw_start, raw_end)` intervals in `cuts`.
/// Pass `None` to leave interior silence untouched.
fn collapse_long_silence_runs(
    pcm: &[f32],
    raw_base: usize,
    max_pause_samples: Option<usize>,
    cuts: &mut Vec<(usize, usize)>,
) -> Vec<f32> {
    const HOP: usize = 240;
    const THR: f32 = 0.005;
    let Some(max_samples) = max_pause_samples else {
        return pcm.to_vec();
    };
    let max_hops = (max_samples / HOP).max(1);
    let n = pcm.len();
    let n_frames = n / HOP;
    if n_frames <= max_hops {
        return pcm.to_vec();
    }
    let mut silent = vec![false; n_frames];
    for (f, slot) in silent.iter_mut().enumerate() {
        let sl = &pcm[f * HOP..(f + 1) * HOP];
        let mut s = 0.0f32;
        for &x in sl {
            s += x * x;
        }
        *slot = (s / HOP as f32).sqrt() <= THR;
    }

    let head_samples = (max_hops / 2) * HOP;
    let tail_samples = (max_hops - max_hops / 2) * HOP;
    let mut local_cuts: Vec<(usize, usize)> = Vec::new();
    let mut i = 0usize;
    while i < n_frames {
        if !silent[i] {
            i += 1;
            continue;
        }
        let mut j = i;
        while j < n_frames && silent[j] {
            j += 1;
        }
        if j - i > max_hops {
            let cut_s = i * HOP + head_samples;
            let cut_e = j * HOP - tail_samples;
            if cut_e > cut_s {
                local_cuts.push((cut_s, cut_e));
            }
        }
        i = j;
    }
    if local_cuts.is_empty() {
        return pcm.to_vec();
    }

    let removed_total: usize = local_cuts.iter().map(|&(s, e)| e - s).sum();
    let mut out = Vec::with_capacity(n - removed_total);
    let mut prev = 0usize;
    for (cs, ce) in local_cuts {
        let fade = INTERIOR_CROSSFADE_SAMPLES
            .min(cs.saturating_sub(prev))
            .min(ce.saturating_sub(cs));
        if fade > 1 {
            out.extend_from_slice(&pcm[prev..cs - fade]);
            for k in 0..fade {
                let w = k as f32 / (fade - 1) as f32;
                let a = pcm[cs - fade + k];
                let b = pcm[ce - fade + k];
                out.push(a * (1.0 - w) + b * w);
            }
        } else {
            out.extend_from_slice(&pcm[prev..cs]);
        }
        cuts.push((raw_base + cs, raw_base + ce));
        prev = ce;
    }
    out.extend_from_slice(&pcm[prev..]);
    out
}

/// Trim dead leading and trailing silence from a synthesized 24 kHz chunk while keeping soft cushions,
/// and cap interior dead-silence runs to [`DEFAULT_MAX_PAUSE_SAMPLES`] (600 ms).
pub fn trim_chunk_silence(pcm: &[f32]) -> Vec<f32> {
    trim_chunk_silence_with_cap(pcm, Some(DEFAULT_MAX_PAUSE_SAMPLES))
}

/// Same as [`trim_chunk_silence`], with a custom `max_pause_samples` cap (`None` disables capping).
pub fn trim_chunk_silence_with_cap(pcm: &[f32], max_pause_samples: Option<usize>) -> Vec<f32> {
    trim_chunk_silence_with_map_and_cap(pcm, max_pause_samples).0
}

/// Same as [`trim_chunk_silence`], returning a [`SilenceTrimMap`] covering both leading trim
/// and any collapsed interior silence intervals so frame-aligned timestamps stay sample-accurate.
pub fn trim_chunk_silence_with_map(pcm: &[f32]) -> (Vec<f32>, SilenceTrimMap) {
    trim_chunk_silence_with_map_and_cap(pcm, Some(DEFAULT_MAX_PAUSE_SAMPLES))
}

/// Same as [`trim_chunk_silence_with_map`], with a custom `max_pause_samples` cap
/// (`None` disables interior pause capping).
pub fn trim_chunk_silence_with_map_and_cap(
    pcm: &[f32],
    max_pause_samples: Option<usize>,
) -> (Vec<f32>, SilenceTrimMap) {
    const HOP: usize = 240; // 10 ms at 24 kHz
    const LEAD_PAD: usize = 720; // 30 ms
    const TRAIL_PAD: usize = 1200; // 50 ms
    const ABS_THR: f32 = 0.005;
    const REL_THR: f32 = 0.015;

    let n = pcm.len();
    let n_frames = n / HOP;
    if n_frames == 0 {
        return (pcm.to_vec(), SilenceTrimMap::default());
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
        None => return (pcm.to_vec(), SilenceTrimMap::default()),
    };
    let last = rms.iter().rposition(|&r| r > thr).unwrap_or(first);
    let start = (first * HOP).saturating_sub(LEAD_PAD);
    let end = ((last + 1) * HOP + TRAIL_PAD).min(n);
    if start >= end {
        return (pcm.to_vec(), SilenceTrimMap::default());
    }
    let mut interior_cuts = Vec::new();
    let trimmed = collapse_long_silence_runs(
        &pcm[start..end],
        start,
        max_pause_samples,
        &mut interior_cuts,
    );
    (trimmed, SilenceTrimMap::from_parts(start, interior_cuts))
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
/// Drops leading dead air (keeping a 30 ms onset cushion), holds trailing silence until either
/// speech resumes (capping interior dead-silence runs to `max_pause_samples` with a 10 ms
/// crossfade when set) or the chunk ends (trimmed to 50 ms + fade-out).
pub struct StreamSilenceTrimmer {
    fade_samples: usize,
    max_pause_samples: Option<usize>,
    started: bool,
    lead_ring: Vec<f32>,
    pending_tail: Vec<f32>,
    lead_dropped: usize,
    raw_samples_seen: usize,
    interior_cuts: Vec<(usize, usize)>,
}

impl StreamSilenceTrimmer {
    const HOP: usize = 240;
    const LEAD_PAD: usize = 720;
    const TRAIL_PAD: usize = 1200;
    const THR: f32 = 0.005;

    pub fn new(fade_samples: usize) -> Self {
        Self::with_max_pause(fade_samples, Some(DEFAULT_MAX_PAUSE_SAMPLES))
    }

    pub fn with_max_pause(fade_samples: usize, max_pause_samples: Option<usize>) -> Self {
        Self {
            fade_samples,
            max_pause_samples,
            started: false,
            lead_ring: Vec::new(),
            pending_tail: Vec::new(),
            lead_dropped: 0,
            raw_samples_seen: 0,
            interior_cuts: Vec::new(),
        }
    }

    /// Number of leading silence samples trimmed before speech onset.
    pub fn trimmed_lead_samples(&self) -> usize {
        self.lead_dropped
    }

    /// Snapshot of all silence trims (leading + collapsed interior pauses) applied so far.
    pub fn trim_map(&self) -> SilenceTrimMap {
        SilenceTrimMap::from_parts(self.lead_dropped, self.interior_cuts.clone())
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
                    self.lead_dropped += drop;
                }
                self.raw_samples_seen += pcm.len();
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
            self.lead_dropped += start_idx;
            let mut out = collapse_long_silence_runs(
                &combined[start_idx..],
                self.lead_dropped,
                self.max_pause_samples,
                &mut self.interior_cuts,
            );
            if self.fade_samples > 0 {
                apply_fade_in(&mut out, self.fade_samples);
            }
            self.pending_tail.clear();
            self.pending_tail.extend_from_slice(&pcm[last_end..]);
            self.raw_samples_seen += pcm.len();
            return if out.is_empty() { None } else { Some(out) };
        }

        match last_act {
            None => {
                self.pending_tail.extend_from_slice(pcm);
                self.raw_samples_seen += pcm.len();
                None
            }
            Some(la) => {
                let pending_start_raw = self.raw_samples_seen - self.pending_tail.len();
                let last_end = if n_frames > 0 {
                    ((la + 1) * Self::HOP).min(pcm.len())
                } else {
                    pcm.len()
                };
                let mut combined = std::mem::take(&mut self.pending_tail);
                combined.extend_from_slice(&pcm[..last_end]);
                let out = collapse_long_silence_runs(
                    &combined,
                    pending_start_raw,
                    self.max_pause_samples,
                    &mut self.interior_cuts,
                );
                self.pending_tail.extend_from_slice(&pcm[last_end..]);
                self.raw_samples_seen += pcm.len();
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

    /// Filter an incoming PCM slice, returning `(kept_slice, keep_streaming)`.
    #[inline]
    pub fn filter<'a>(&mut self, pcm: &'a [f32]) -> (&'a [f32], bool) {
        match self.check(pcm) {
            Some(keep) => (&pcm[..keep], false),
            None => (pcm, true),
        }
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

/// Convenience helper for streaming callbacks with an optional [`SilenceStopMonitor`].
/// Returns `(kept_slice, keep_streaming)`.
#[inline]
pub fn filter_silence_stop<'a>(
    monitor: &mut Option<SilenceStopMonitor>,
    pcm: &'a [f32],
) -> (&'a [f32], bool) {
    match monitor {
        Some(mon) => mon.filter(pcm),
        None => (pcm, true),
    }
}

/// Accumulates offline synthesized chunks with silence trimming, interior pause capping,
/// edge fading, optional DTW word alignment, and inter-chunk pauses.
pub struct ChunkAccumulator {
    fade_samples: usize,
    max_pause_samples: Option<usize>,
    pub pcm: Vec<f32>,
    pub words: Vec<crate::align::WordTimestamp>,
}

impl ChunkAccumulator {
    pub fn new(fade_samples: usize, max_pause_samples: Option<usize>) -> Self {
        Self {
            fade_samples,
            max_pause_samples,
            pcm: Vec::new(),
            words: Vec::new(),
        }
    }

    pub fn push_chunk(
        &mut self,
        wav_raw: &[f32],
        cap: Option<&crate::align::AttentionCapture>,
        spans: &[crate::align::WordSpan],
        is_para: bool,
        is_last: bool,
    ) {
        let audio_offset = self.pcm.len();
        let (mut wav, trim_map) =
            trim_chunk_silence_with_map_and_cap(wav_raw, self.max_pause_samples);
        apply_edge_fade(&mut wav, self.fade_samples);
        if let Some(cap) = cap {
            self.words
                .extend(cap.align_words(spans, &trim_map, &wav, audio_offset));
        }
        self.pcm.extend_from_slice(&wav);
        if !is_last {
            self.pcm
                .resize(self.pcm.len() + pause_samples(is_para), 0.0);
        }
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

    #[test]
    fn interior_silence_cap_offline_and_streaming_parity() {
        // Build [4800 lead sil] + [2400 speech A] + [40800 (1.70s) dead sil] + [2400 speech B] + [4800 trail sil].
        let mut raw = Vec::new();
        raw.extend(vec![0.0f32; 4800]);
        raw.extend(vec![0.2f32; 2400]);
        raw.extend(vec![0.0f32; 40_800]);
        raw.extend(vec![0.15f32; 2400]);
        raw.extend(vec![0.0f32; 4800]);

        let (offline, off_map) = trim_chunk_silence_with_map(&raw);
        // Expected: 720 lead pad + 2400 speech A + 14400 (600 ms default cap) + 2400 speech B + 1200 trail pad.
        assert_eq!(off_map.lead_dropped, 4800 - 720);
        assert_eq!(off_map.interior_cuts.len(), 1);
        let (cs, ce) = off_map.interior_cuts[0];
        assert_eq!(ce - cs, 40_800 - DEFAULT_MAX_PAUSE_SAMPLES);
        assert_eq!(
            offline.len(),
            720 + 2400 + DEFAULT_MAX_PAUSE_SAMPLES + 2400 + 1200
        );

        // Map raw timestamps before and after the cut.
        let s_a_raw = 4800.0 / 24000.0;
        let s_b_raw = (4800 + 2400 + 40_800) as f64 / 24000.0;
        assert!((off_map.map_raw_seconds(s_a_raw) - 720.0 / 24000.0).abs() < 1e-6);
        assert!(
            (off_map.map_raw_seconds(s_b_raw)
                - (720 + 2400 + DEFAULT_MAX_PAUSE_SAMPLES) as f64 / 24000.0)
                .abs()
                < 1e-6
        );

        // Streaming parity across chunk sizes (1920 = 1 latent frame, 7680 = 4 frames).
        for chunk_sz in [1920usize, 7680] {
            let mut trimmer = StreamSilenceTrimmer::new(0);
            let mut streamed = Vec::new();
            for sl in raw.chunks(chunk_sz) {
                if let Some(out) = trimmer.push(sl) {
                    streamed.extend_from_slice(&out);
                }
            }
            let st_map = trimmer.trim_map();
            if let Some(tail) = trimmer.finish() {
                streamed.extend_from_slice(&tail);
            }
            assert_eq!(streamed, offline, "streaming mismatch for chunk_sz={chunk_sz}");
            assert_eq!(st_map, off_map, "trim_map mismatch for chunk_sz={chunk_sz}");
        }

        // Custom cap (400 ms) and disabled cap (None).
        let (tight, tight_map) = trim_chunk_silence_with_map_and_cap(&raw, Some(9_600));
        assert_eq!(tight.len(), 720 + 2400 + 9_600 + 2400 + 1200);
        assert_eq!(tight_map.interior_dropped(), 40_800 - 9_600);
        let (uncapped, uncapped_map) = trim_chunk_silence_with_map_and_cap(&raw, None);
        assert_eq!(uncapped.len(), 720 + 2400 + 40_800 + 2400 + 1200);
        assert!(uncapped_map.interior_cuts.is_empty());
    }

    #[test]
    fn short_interior_pause_is_preserved_verbatim() {
        // 500 ms interior pause (<= 600 ms default cap) must not be altered.
        let mut raw = Vec::new();
        raw.extend(vec![0.2f32; 2400]);
        raw.extend(vec![0.0f32; 12_000]); // 500 ms
        raw.extend(vec![0.2f32; 2400]);

        let (trimmed, map) = trim_chunk_silence_with_map(&raw);
        assert!(map.interior_cuts.is_empty());
        assert_eq!(trimmed, raw);
    }
}
