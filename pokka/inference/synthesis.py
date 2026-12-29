"""Long-form text-chunked synthesis for Pokka."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from functools import lru_cache
from typing import Any, NamedTuple

import numpy as np

from pokka._native import (
    Trimmer,
    align_words as _align_words,
    default_chunk_max_steps,
    fade,
    short_chunk_silence_samples,
    split_text_chunks,
)
from pokka._native import trim_chunk_silence as _trim_chunk_silence
from pokka._native import trim_chunk_silence_with_cuts as _trim_chunk_silence_with_cuts
from pokka.frontend import PokkaV5Frontend
from pokka.frontend.frontend import WordSpan

SAMPLE_RATE = 24_000


class _Chunk(NamedTuple):
    text: str
    tokens: list[int] | np.ndarray
    pause_samples: int
    # (word, tok_start, tok_end, char_start, char_end) with offsets into the whole text.
    words: list[WordSpan] | None

    def info(self, index: int, samples: int, started: float, profile: dict) -> dict[str, Any]:
        return {
            "chunk_index": index,
            "text": self.text,
            "tokens": len(self.tokens),
            "seconds": samples / SAMPLE_RATE,
            "elapsed_s": time.perf_counter() - started,
            "profile": profile,
        }


def _plan(
    frontend: PokkaV5Frontend,
    text: str,
    language: str,
    variety: str | None,
    max_tokens: int | None,
    split_by_sentence: bool,
    min_tokens: int,
    pause_seconds: float,
    paragraph_pause_seconds: float,
    timestamps: bool,
) -> list[_Chunk]:
    eff_max_tokens = default_max_tokens_per_chunk(language) if max_tokens is None else max_tokens

    # Sizing and generation must use the same tokens, including external G2P readings.
    @lru_cache
    def encode(s: str):
        return frontend.encode(language, s, variety=variety)

    chunks = split_text_chunks(
        text,
        encode,
        max_tokens=eff_max_tokens,
        split_by_sentence=split_by_sentence,
        min_tokens_per_chunk=min_tokens,
        spans=timestamps,
    )
    plan = []
    for index, chunk in enumerate(chunks):
        pause = paragraph_pause_seconds if chunk.paragraph_end else pause_seconds
        gap = max(0, round(pause * SAMPLE_RATE)) if index + 1 < len(chunks) else 0
        if timestamps:
            tokens, words = frontend.encode_with_spans(language, chunk.text, variety=variety)
            words = chunk.words_in_source(words)
        else:
            tokens, words = encode(chunk.text), None
        plan.append(_Chunk(chunk.text, tokens, gap, words))
    return plan


def _chunk_gen_kwargs(chunk: _Chunk, base_kwargs: dict[str, Any], trim_silence: bool) -> dict[str, Any]:
    kwargs = dict(base_kwargs)
    kwargs.setdefault("max_steps", default_chunk_max_steps(len(chunk.tokens)))
    if "max_silence_samples" not in kwargs:
        kwargs["max_silence_samples"] = (
            short_chunk_silence_samples(chunk.text, len(chunk.tokens)) if trim_silence else None
        )
    return kwargs


def default_max_tokens_per_chunk(language: str) -> int:
    """Language-aware default chunk budget (Cantonese emits 3 tokens/char)."""
    return 110 if language == "yue" else 280


class TextSynthesis:
    """Backends implement generate and stream_audio."""

    def stream_text(
        self,
        text: str,
        language: str,
        voice_latents: Any,
        *,
        frontend: PokkaV5Frontend,
        variety: str | None = None,
        max_tokens_per_chunk: int | None = None,
        split_by_sentence: bool = True,
        min_tokens_per_chunk: int = 25,
        trim_silence: bool = True,
        pause_seconds: float = 0.22,
        paragraph_pause_seconds: float = 0.45,
        max_pause_seconds: float | None = 0.6,
        fade_ms: float = 5.0,
        seed: int = 470,
        chunk_info_out: list[dict[str, Any]] | None = None,
        timestamps_out: list[dict[str, Any]] | None = None,
        on_word: Callable[[dict[str, Any]], None] | None = None,
        **stream_kwargs,
    ) -> Iterator[np.ndarray]:
        """Stream arbitrary-length text (paragraphs, articles, books) with per-sentence chunking.

        Each chunk stays within the token budget. The trimmer buffers trailing
        silence while releasing speech as soon as it arrives.
        """
        want_ts = timestamps_out is not None or on_word is not None
        plan = _plan(
            frontend,
            text,
            language,
            variety,
            max_tokens_per_chunk,
            split_by_sentence,
            min_tokens_per_chunk,
            pause_seconds,
            paragraph_pause_seconds,
            timestamps=want_ts,
        )
        fade_samples = max(0, round(fade_ms * SAMPLE_RATE / 1000))
        stream_kwargs.setdefault("mimi_chunk_frames", 4)
        emitted_samples = 0
        last_word_end_s = 0.0

        for index, chunk in enumerate(plan):
            profile: dict[str, float] = {}
            started = time.perf_counter()
            total_samples = 0
            chunk_offset_s = emitted_samples / SAMPLE_RATE

            trimmer = (
                Trimmer(fade_samples, max_pause_seconds=max_pause_seconds) if trim_silence else None
            )

            def dispatch_words(words: list[dict[str, Any]]) -> None:
                nonlocal last_word_end_s
                for w in words:
                    if trimmer is not None:
                        raw_s = max(0.0, w["start_s"] - chunk_offset_s)
                        raw_e = max(raw_s, w["end_s"] - chunk_offset_s)
                        s = max(chunk_offset_s + trimmer.map_raw_seconds(raw_s), last_word_end_s)
                        e = max(chunk_offset_s + trimmer.map_raw_seconds(raw_e), s)
                        w = {**w, "start_s": s, "end_s": e}
                    last_word_end_s = max(last_word_end_s, w["end_s"])
                    if timestamps_out is not None:
                        timestamps_out.append(w)
                    if on_word is not None:
                        on_word(w)

            chunk_kwargs = _chunk_gen_kwargs(chunk, stream_kwargs, trim_silence)
            if want_ts:
                chunk_kwargs["word_spans"] = chunk.words
                chunk_kwargs["audio_offset_samples"] = emitted_samples
                chunk_kwargs["on_words"] = dispatch_words

            for pcm, _logit in self.stream_audio(
                chunk.tokens, voice_latents, seed=seed + index, profile_out=profile, **chunk_kwargs
            ):
                pcm = np.ascontiguousarray(pcm, dtype=np.float32)
                if trimmer is not None:
                    pcm = trimmer.push(pcm)
                elif not total_samples and fade_samples:
                    pcm = fade(pcm, fade_samples, start_only=True)
                if pcm is not None and len(pcm):
                    total_samples += len(pcm)
                    emitted_samples += len(pcm)
                    yield pcm
            if trimmer is not None:
                tail = trimmer.finish()
                if tail is not None:
                    total_samples += len(tail)
                    emitted_samples += len(tail)
                    yield tail

            if chunk_info_out is not None:
                chunk_info_out.append(chunk.info(index, total_samples, started, profile))
            if chunk.pause_samples:
                emitted_samples += chunk.pause_samples
                yield np.zeros(chunk.pause_samples, dtype=np.float32)

    def generate_text(
        self,
        text: str,
        language: str,
        voice_latents: Any,
        *,
        frontend: PokkaV5Frontend,
        variety: str | None = None,
        max_tokens_per_chunk: int | None = None,
        split_by_sentence: bool = True,
        min_tokens_per_chunk: int = 25,
        trim_silence: bool = True,
        pause_seconds: float = 0.22,
        paragraph_pause_seconds: float = 0.45,
        max_pause_seconds: float | None = 0.6,
        fade_ms: float = 5.0,
        seed: int = 470,
        timestamps: bool = False,
        **stream_kwargs,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Synthesize arbitrary-length text with per-sentence chunking, edge trimming, and metadata."""
        plan = _plan(
            frontend,
            text,
            language,
            variety,
            max_tokens_per_chunk,
            split_by_sentence,
            min_tokens_per_chunk,
            pause_seconds,
            paragraph_pause_seconds,
            timestamps=timestamps,
        )
        fade_samples = max(0, round(fade_ms * SAMPLE_RATE / 1000))

        t0 = time.perf_counter()
        all_parts: list[np.ndarray] = []
        chunk_infos: list[dict[str, Any]] = []
        all_words: list[dict[str, Any]] = []
        emitted_samples = 0

        for index, chunk in enumerate(plan):
            started = time.perf_counter()
            chunk_kwargs = _chunk_gen_kwargs(chunk, stream_kwargs, trim_silence)
            if timestamps:
                chunk_kwargs["return_attention"] = True
            pcm, info = self.generate(
                chunk.tokens,
                voice_latents,
                seed=seed + index,
                **chunk_kwargs,
            )
            lead_trim = 0
            interior_cuts: list[tuple[int, int]] = []
            chunk_audio_offset = emitted_samples
            if len(pcm):
                if trim_silence:
                    if timestamps:
                        pcm, lead_trim, interior_cuts = _trim_chunk_silence_with_cuts(
                            pcm, max_pause_seconds=max_pause_seconds
                        )
                    else:
                        pcm = _trim_chunk_silence(pcm, max_pause_seconds=max_pause_seconds)
                faded = fade(pcm, fade_samples)
                all_parts.append(faded)
                emitted_samples += len(faded)

            profile = info["profile"]
            chunk_words: list[dict[str, Any]] | None = None
            if timestamps:
                attn = profile.pop("attention", None)
                shift_s = float(profile.pop("alignment_shift_s", 0.0))
                if attn is not None and chunk.words:
                    chunk_words = _align_words(
                        attn,
                        chunk.words,
                        lead_trim,
                        pcm,
                        audio_offset_samples=chunk_audio_offset,
                        shift_s=shift_s,
                        interior_cuts=interior_cuts,
                    )
                    all_words.extend(chunk_words)
                else:
                    chunk_words = []

            summary = chunk.info(index, len(pcm), started, profile)
            summary["hit_cap"] = bool(info["hit_cap"])
            if chunk_words is not None:
                summary["words"] = chunk_words
            chunk_infos.append(summary)
            if chunk.pause_samples:
                all_parts.append(np.zeros(chunk.pause_samples, dtype=np.float32))
                emitted_samples += chunk.pause_samples

        wave = np.concatenate(all_parts) if all_parts else np.empty(0, dtype=np.float32)
        total_elapsed = time.perf_counter() - t0
        seconds = len(wave) / SAMPLE_RATE
        result: dict[str, Any] = {
            "seconds": seconds,
            "elapsed_s": total_elapsed,
            "rt": seconds / max(1e-6, total_elapsed),
            "ttfa_ms": float(chunk_infos[0]["profile"].get("ttfa_ms", 0.0)) if chunk_infos else 0.0,
            "num_chunks": len(chunk_infos),
            "chunks": chunk_infos,
        }
        if timestamps:
            result["words"] = all_words
        return wave, result
