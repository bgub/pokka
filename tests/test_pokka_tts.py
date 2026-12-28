"""Tests for top-level `pokka` package exports and `PokkaTTS` high-level API."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import pokka
from pokka import LANGUAGES, VARIETIES, PokkaTTS, PokkaV5Frontend


def test_top_level_exports_and_default_frontend() -> None:
    assert len(LANGUAGES) == 25
    assert len(VARIETIES) == 10
    fe = PokkaV5Frontend()
    ids = fe.encode("en", "Dr. Smith paid $1,482.50 in 2026.", variety="en-US")
    assert len(ids) > 5
    assert hasattr(pokka, "PokkaTTS")
    assert hasattr(pokka, "export_bundle")


def test_pokka_tts_from_pretrained_local_bundle() -> None:
    bundle = Path("outputs/hf-release-pokka-1.0/pokka-mini-q8")
    if not bundle.exists():
        pytest.skip("Local Pokka Mini bundle not present")

    tts = PokkaTTS.from_pretrained(bundle)
    voices = tts.list_voices()
    assert len(voices) == 30
    assert "en-gb-m" in voices

    wav, info = tts.generate(
        "Hello from Pokka.",
        lang="en",
        voice="en-gb-m",
        variety="en-GB",
        temp=0.25,
    )
    assert isinstance(wav, np.ndarray)
    assert wav.dtype == np.float32
    assert len(wav) > 2400
    assert info["seconds"] > 0.1
    assert info["rt"] > 1.0


def test_pokka_tts_encode_voice() -> None:
    bundle = Path("outputs/hf-release-pokka-1.0/pokka-mini-q8")
    ref_clip = Path("outputs/v5-launch-samples/capabilities/voice-cloning/studio_us_male_ref.wav")
    if not bundle.exists() or not ref_clip.exists():
        pytest.skip("Local Pokka Mini bundle or sample reference clip not present")

    tts = PokkaTTS.from_pretrained(bundle, backend="cpu")
    v_lat = tts.encode_voice(ref_clip, max_seconds=5.0)
    assert isinstance(v_lat, np.ndarray)
    assert v_lat.ndim == 2 and v_lat.shape[1] == 32
    assert v_lat.shape[0] > 10
    assert np.isfinite(v_lat).all()


def test_pokka_tts_from_pretrained_ar_diacritizer() -> None:
    bundle = Path("outputs/hf-release-pokka-1.0/pokka-mini-q8")
    if not bundle.exists():
        pytest.skip("Local Pokka Mini bundle not present")

    calls: list[str] = []

    def diacritize(text: str) -> str:
        calls.append(text)
        return "السَّلَامُ"

    tts = PokkaTTS.from_pretrained(bundle, backend="cpu", ar_diacritizer=diacritize)
    ids = tts.frontend.encode("ar", "السلام")
    assert calls == ["السلام"]
    assert ids[:2] == [
        tts.frontend.lang_token_ids["ar"],
        tts.frontend.variety_token_ids["ar-MSA"],
    ]
