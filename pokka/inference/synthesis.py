"""Long-form text-chunked synthesis for Pokka."""

from __future__ import annotations

import time
from collections.abc import Iterator
from functools import lru_cache
from typing import Any, NamedTuple

import numpy as np

from pokka._native import (
    Trimmer,
    default_chunk_max_steps,
    fade,
    short_chunk_silence_samples,
    split_text_for_tts,
)
from pokka._native import trim_chunk_silence as _trim_chunk_silence
from pokka.frontend import PokkaV5Frontend
from pokka.inference.voices import VoicePresets

SAMPLE_RATE = 24_000


class _Chunk(NamedTuple):
    text: str
    tokens: list[int] | np.ndarray
    pause_samples: int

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
    max_tokens: int,
    split_by_sentence: bool,
    min_tokens: int,
    pause_seconds: float,
    paragraph_pause_seconds: float,
) -> list[_Chunk]:
    # Sizing and generation must use the same tokens, including external G2P readings.
    @lru_cache
    def encode(s: str):
        return frontend.encode(language, s, variety=variety)

    chunks = split_text_for_tts(
        text,
        encode,
        max_tokens=max_tokens,
        split_by_sentence=split_by_sentence,
        min_tokens_per_chunk=min_tokens,
    )
    plan = []
    for index, (sentence, paragraph_end) in enumerate(chunks):
        pause = paragraph_pause_seconds if paragraph_end else pause_seconds
        gap = max(0, round(pause * SAMPLE_RATE)) if index + 1 < len(chunks) else 0
        plan.append(_Chunk(sentence, encode(sentence), gap))
    return plan


def default_max_tokens_per_chunk(language: str) -> int:
    """Language-aware default chunk budget (Cantonese emits 3 tokens/char)."""
    return 110 if language == "yue" else 280


class TextSynthesis(VoicePresets):
    """Backends implement generate, stream_audio and _read_voice_tensor."""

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
        fade_ms: float = 5.0,
        seed: int = 470,
        chunk_info_out: list[dict[str, Any]] | None = None,
        **stream_kwargs,
    ) -> Iterator[np.ndarray]:
        """Stream arbitrary-length text (paragraphs, articles, books) with per-sentence chunking.

        Each chunk stays within the token budget. The trimmer buffers trailing
        silence while releasing speech as soon as it arrives.
        """
        eff_max_tokens = (
            default_max_tokens_per_chunk(language)
            if max_tokens_per_chunk is None
            else max_tokens_per_chunk
        )
        plan = _plan(
            frontend,
            text,
            language,
            variety,
            eff_max_tokens,
            split_by_sentence,
            min_tokens_per_chunk,
            pause_seconds,
            paragraph_pause_seconds,
        )
        fade_samples = max(0, round(fade_ms * SAMPLE_RATE / 1000))
        stream_kwargs.setdefault("mimi_chunk_frames", 4)

        for index, chunk in enumerate(plan):
            profile: dict[str, float] = {}
            started = time.perf_counter()
            total_samples = 0

            chunk_kwargs = dict(stream_kwargs)
            chunk_kwargs.setdefault("max_steps", default_chunk_max_steps(len(chunk.tokens)))
            if "max_silence_samples" not in chunk_kwargs:
                chunk_kwargs["max_silence_samples"] = (
                    short_chunk_silence_samples(chunk.text, len(chunk.tokens))
                    if trim_silence
                    else None
                )

            trimmer = Trimmer(fade_samples) if trim_silence else None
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
                    yield pcm
            if trimmer is not None:
                tail = trimmer.finish()
                if tail is not None:
                    total_samples += len(tail)
                    yield tail

            if chunk_info_out is not None:
                chunk_info_out.append(chunk.info(index, total_samples, started, profile))
            if chunk.pause_samples:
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
        fade_ms: float = 5.0,
        seed: int = 470,
        **stream_kwargs,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Synthesize arbitrary-length text with per-sentence chunking, edge trimming, and metadata."""
        eff_max_tokens = (
            default_max_tokens_per_chunk(language)
            if max_tokens_per_chunk is None
            else max_tokens_per_chunk
        )
        plan = _plan(
            frontend,
            text,
            language,
            variety,
            eff_max_tokens,
            split_by_sentence,
            min_tokens_per_chunk,
            pause_seconds,
            paragraph_pause_seconds,
        )
        fade_samples = max(0, round(fade_ms * SAMPLE_RATE / 1000))

        t0 = time.perf_counter()
        all_parts: list[np.ndarray] = []
        chunk_infos: list[dict[str, Any]] = []

        for index, chunk in enumerate(plan):
            started = time.perf_counter()
            chunk_kwargs = dict(stream_kwargs)
            chunk_kwargs.setdefault("max_steps", default_chunk_max_steps(len(chunk.tokens)))
            if "max_silence_samples" not in chunk_kwargs:
                chunk_kwargs["max_silence_samples"] = (
                    short_chunk_silence_samples(chunk.text, len(chunk.tokens))
                    if trim_silence
                    else None
                )
            pcm, info = self.generate(
                chunk.tokens,
                voice_latents,
                seed=seed + index,
                **chunk_kwargs,
            )
            if len(pcm):
                if trim_silence:
                    pcm = _trim_chunk_silence(pcm)
                all_parts.append(fade(pcm, fade_samples))
            summary = chunk.info(index, len(pcm), started, info["profile"])
            summary["hit_cap"] = bool(info["hit_cap"])
            chunk_infos.append(summary)
            if chunk.pause_samples:
                all_parts.append(np.zeros(chunk.pause_samples, dtype=np.float32))

        wave = np.concatenate(all_parts) if all_parts else np.empty(0, dtype=np.float32)
        total_elapsed = time.perf_counter() - t0
        seconds = len(wave) / SAMPLE_RATE
        return wave, {
            "seconds": seconds,
            "elapsed_s": total_elapsed,
            "rt": seconds / max(1e-6, total_elapsed),
            "ttfa_ms": float(chunk_infos[0]["profile"].get("ttfa_ms", 0.0)) if chunk_infos else 0.0,
            "num_chunks": len(chunk_infos),
            "chunks": chunk_infos,
        }
