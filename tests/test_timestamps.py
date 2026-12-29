"""Tests for zero-retrain attention-based word timestamps across Python, CLI, and Rust."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from pokka.cli import _format_timestamps

BUNDLE_11 = Path("/Volumes/NVMe/pokka/outputs/pokka-1.1-bundles/pokka-mini-q8")


def test_subtitle_formatters_srt_vtt_json():
    words = [
        {"word": "Hello", "start_s": 0.05, "end_s": 0.35, "char_start": 0, "char_end": 5},
        {"word": "world", "start_s": 0.35, "end_s": 0.72, "char_start": 6, "char_end": 11},
        {"word": "Next", "start_s": 1.40, "end_s": 1.75, "char_start": 14, "char_end": 18},
        {"word": "line", "start_s": 1.75, "end_s": 2.10, "char_start": 19, "char_end": 23},
    ]
    text = "Hello world. (Next\nline)"
    srt = _format_timestamps(words, "srt", text)
    assert "00:00:00,050 --> 00:00:00,720\nHello world.\n" in srt
    assert "00:00:01,400 --> 00:00:02,100\n(Next line)\n" in srt

    vtt = _format_timestamps(words, "vtt", text)
    assert vtt.startswith("WEBVTT\n")
    assert "00:00:00.050 --> 00:00:00.720\nHello world." in vtt

    parsed = json.loads(_format_timestamps(words, "json", text))
    assert len(parsed) == 4
    assert parsed[0]["word"] == "Hello"


@pytest.mark.skipif(not (BUNDLE_11 / "config.json").is_file(), reason="Local Pokka 1.1 Mini bundle not mounted")
@pytest.mark.parametrize("backend", ["cpu", "metal", "wgpu"])
def test_generate_and_stream_timestamps_end_to_end(backend: str):
    from pokka import PokkaTTS

    tts = PokkaTTS.from_pretrained(BUNDLE_11, backend=backend)
    text = "Dr. Smith spent $42.50 on Dec. 28, 2026.\n\nAbout 12.5% more than usual!"

    wav, info = tts.generate(text, lang="en", voice="en-us-m", seed=470, timestamps=True)
    dur_s = len(wav) / tts.SAMPLE_RATE
    assert dur_s > 2.5
    words = info["words"]
    word_strs = [w["word"] for w in words]
    assert word_strs == [
        "Dr.",
        "Smith",
        "spent",
        "$42.50",
        "on",
        "Dec. 28",
        "2026",
        "About",
        "12.5%",
        "more",
        "than",
        "usual",
    ]

    prev_end = 0.0
    for w in words:
        assert w["start_s"] >= prev_end - 1e-6
        assert w["end_s"] >= w["start_s"] - 1e-6
        assert w["end_s"] <= dur_s + 0.05
        assert text[w["char_start"] : w["char_end"]] == w["word"]
        prev_end = w["end_s"]

    # Live streaming word timestamps
    streamed_words: list[dict] = []
    cb_words: list[dict] = []
    pcm_chunks = list(
        tts.stream(
            "Testing live word timestamps.",
            lang="en",
            voice="en-us-m",
            seed=470,
            timestamps_out=streamed_words,
            on_word=cb_words.append,
        )
    )
    assert sum(len(c) for c in pcm_chunks) > 0
    assert streamed_words == cb_words
    assert [w["word"] for w in streamed_words] == ["Testing", "live", "word", "timestamps"]
    for a, b in zip(streamed_words, streamed_words[1:]):
        assert a["start_s"] <= a["end_s"] <= b["start_s"] + 1e-6


@pytest.mark.skipif(not (BUNDLE_11 / "config.json").is_file(), reason="Local Pokka 1.1 Mini bundle not mounted")
def test_offsets_index_python_strings_across_chunks():
    """Offsets index the text as passed in, although chunks lose emoji and line breaks."""
    from pokka import PokkaTTS
    from pokka._native import PokkaEngine

    tts = PokkaTTS.from_pretrained(BUNDLE_11, backend="cpu")
    text = "🚀 L'été 🌞  coûte 42,50 € à l'hôtel.\n\n\tÇa va déjà mieux."
    expected = ["L'été", "coûte", "42,50 €", "à", "l'hôtel", "Ça", "va", "déjà", "mieux"]

    _, info = tts.generate(text, lang="fr", timestamps=True)
    streamed: list[dict] = []
    for _ in tts.stream(text, lang="fr", timestamps_out=streamed):
        pass
    engine = PokkaEngine(str(BUNDLE_11), load_frontend=True, backend="cpu")
    _, native = engine.generate(text, lang="fr", timestamps=True)

    for words in (info["words"], streamed, native["words"]):
        assert [w["word"] for w in words] == expected
        assert [text[w["char_start"] : w["char_end"]] for w in words] == expected


@pytest.mark.skipif(not (BUNDLE_11 / "config.json").is_file(), reason="Local Pokka 1.1 Mini bundle not mounted")
def test_japanese_words_are_timed_separately():
    from pokka import PokkaTTS
    from pokka._native import PokkaEngine

    tts = PokkaTTS.from_pretrained(BUNDLE_11, backend="cpu")
    text = "今日は12月28日です。🗼東京に行きます。"
    wav, info = tts.generate(text, lang="ja", voice="ja", seed=470, timestamps=True)
    words = info["words"]
    assert [w["word"] for w in words] == ["今日は", "12月", "28日です", "東京に", "行きます"]
    assert [text[w["char_start"] : w["char_end"]] for w in words] == [w["word"] for w in words]
    starts = [w["start_s"] for w in words]
    assert starts == sorted(set(starts))

    # Interior silence cap eliminates the ~1.7s Mini pause between short JA sentences
    # while keeping post-pause word timestamps aligned onto active speech.
    gap_s = words[3]["start_s"] - words[2]["end_s"]
    assert gap_s < 0.75, f"inter-sentence gap too long: {gap_s:.3f}s"
    for w in words:
        seg = wav[int(w["start_s"] * 24000) : max(int(w["start_s"] * 24000) + 240, int(w["end_s"] * 24000))]
        assert float(np.sqrt(np.mean(seg**2))) > 0.015, f"word {w} misaligned onto silence"

    # Streaming and native PokkaEngine.generate paths stay capped and monotonic too.
    streamed: list[dict] = []
    stream_wav = np.concatenate(
        list(tts.stream(text, lang="ja", voice="ja", seed=470, timestamps_out=streamed))
    )
    assert [w["word"] for w in streamed] == ["今日は", "12月", "28日です", "東京に", "行きます"]
    assert abs(len(stream_wav) - len(wav)) <= 4800
    assert streamed[3]["start_s"] - streamed[2]["end_s"] < 0.85

    engine = PokkaEngine(str(BUNDLE_11), load_frontend=True, backend="cpu")
    nat_wav, nat_info = engine.generate(text, lang="ja", voice="ja", seed=470, timestamps=True)
    assert abs(len(nat_wav) - len(wav)) <= 480
    assert nat_info["words"][3]["start_s"] - nat_info["words"][2]["end_s"] < 0.75


@pytest.mark.skipif(not (BUNDLE_11 / "config.json").is_file(), reason="Local Pokka 1.1 Mini bundle not mounted")
def test_added_arabic_diacritics_do_not_move_offsets():
    from pokka import PokkaTTS

    frontend = PokkaTTS.from_pretrained(BUNDLE_11, backend="cpu").frontend
    text = "قال مرحبا، ثم ذهب."
    # A fatha after every letter.
    frontend.ar_diacritizer = lambda s: "".join(c + "\u064e" * c.isalpha() for c in s)
    ids, words = frontend.encode_with_spans("ar", text)
    assert ids == frontend.encode("ar", text)
    assert [w[0] for w in words] == ["قال", "مرحبا", "ثم", "ذهب"]
    assert all(text[start:end] == word for word, _, _, start, end in words)


@pytest.mark.skipif(
    not Path("/Volumes/NVMe/pokka/outputs/pokka-1.1-bundles/pokka-q8/config.json").is_file(),
    reason="Local Pokka 1.1 Flagship bundle not mounted",
)
def test_cross_backend_timestamp_parity():
    from pokka import PokkaTTS

    bundle = Path("/Volumes/NVMe/pokka/outputs/pokka-1.1-bundles/pokka-q8")
    text = "Deep beneath the Pacific Ocean, volcanic vents release superheated water packed with dissolved minerals."
    words_by_backend = {}
    for backend in ("cpu", "metal", "wgpu"):
        tts = PokkaTTS.from_pretrained(bundle, backend=backend)
        _, info = tts.generate(text, lang="en", voice="en-us-m", seed=470, timestamps=True)
        words_by_backend[backend] = info["words"]
    cpu_words = words_by_backend["cpu"]
    for backend in ("metal", "wgpu"):
        diffs_ms = [
            abs(a["start_s"] - b["start_s"]) * 1000.0
            for a, b in zip(cpu_words, words_by_backend[backend], strict=True)
        ]
        assert float(np.median(diffs_ms)) <= 80.0
        assert max(diffs_ms) <= 160.0
