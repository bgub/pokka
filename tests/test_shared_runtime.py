"""Portable tests for the shared frontend, synthesis pipeline and CPU adapter."""

import json
import platform
import sys
from pathlib import Path

import numpy as np
import pytest

from pokka import LANGUAGES, PokkaTTS, PokkaV5Frontend, _native, split_text_for_tts
from pokka.constants import V5_TOKENIZER_PATH

# Exact token streams from the original Python frontend before migration.
CASES = json.loads((Path(__file__).parent / "fixtures/frontend_v5.json").read_text(encoding="utf-8"))
RELEASE = Path("outputs/hf-release-pokka-1.0")


@pytest.fixture(scope="module")
def frontend():
    return PokkaV5Frontend()


@pytest.fixture(scope="module")
def native():
    return _native.Frontend(str(V5_TOKENIZER_PATH.parent))


def test_all_languages_covered():
    assert sorted(c["lang"] for c in CASES) == sorted(LANGUAGES)


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["lang"])
def test_pre_migration_tokens(case, frontend, native):
    lang, text, variety = case["lang"], case["text"], case["variety"]
    if lang == "ja":
        pytest.importorskip("pyopenjtalk")
    assert native.encode(lang, text, variety) == case["ids"]
    assert frontend.encode(lang, text, variety=variety) == case["ids"]
    assert frontend.encode_batch(lang, [text], variety=variety) == [case["ids"]]


def test_chunk_limits_and_multilingual_boundaries():
    text = "Dr. Jones paid $3.50. “Really?” Yes.\n一。二！三？\nمرحبا؟نعم۔"
    chunks = split_text_for_tts(text, list, max_tokens=24, min_tokens_per_chunk=0)
    assert chunks == [
        ("Dr. Jones paid $3.50.", False),
        ("“Really?”", False),
        ("Yes.", True),
        ("一。", False),
        ("二！", False),
        ("三？", True),
        ("مرحبا؟", False),
        ("نعم۔", False),
    ]
    text = "one " + "長" * 42 + " two"
    bounded = split_text_for_tts(text, list, max_tokens=8, min_tokens_per_chunk=0)
    assert all(len(chunk) <= 8 for chunk, _ in bounded)
    assert "".join(chunk.replace(" ", "") for chunk, _ in bounded) == text.replace(" ", "")
    with pytest.raises(ValueError):
        split_text_for_tts("hello", lambda s: [1, 2], max_tokens=1)


def test_native_audio_processing():
    silence = np.zeros(4800, dtype=np.float32)
    speech = np.full(2400, 0.2, dtype=np.float32)
    pcm = np.concatenate([silence, speech, silence])
    expected = _native.trim_chunk_silence(pcm)
    assert len(expected) == 720 + len(speech) + 1200
    trimmer = _native.Trimmer(0)
    assert trimmer.push(silence) is None
    head = trimmer.push(speech)
    assert trimmer.push(silence) is None
    np.testing.assert_array_equal(np.concatenate([head, trimmer.finish()]), expected)
    assert trimmer.finish() is None
    with pytest.raises(RuntimeError):
        trimmer.push(silence)

    # Long interior pause (>600 ms default) is capped to max_pause_seconds identically
    # offline & streaming; custom caps and None (disabled) are honored.
    long_pause = np.zeros(40_800, dtype=np.float32)  # 1.70 s
    two_sent = np.concatenate([silence, speech, long_pause, speech, silence])
    trimmed_two, lead_two, cuts_two = _native.trim_chunk_silence_with_cuts(two_sent)
    assert lead_two == 4800 - 720
    assert len(cuts_two) == 1 and (cuts_two[0][1] - cuts_two[0][0]) == 40_800 - 14_400
    assert len(trimmed_two) == 720 + len(speech) + 14_400 + len(speech) + 1200

    st = _native.Trimmer(0)
    parts = []
    for i in range(0, len(two_sent), 7680):
        out = st.push(two_sent[i : i + 7680])
        if out is not None:
            parts.append(out)
    assert st.trimmed_lead_samples == lead_two
    assert st.interior_cuts == cuts_two
    tail = st.finish()
    if tail is not None:
        parts.append(tail)
    np.testing.assert_array_equal(np.concatenate(parts), trimmed_two)
    assert (
        abs(
            st.map_raw_seconds((4800 + 2400 + 40_800) / 24000.0)
            - (720 + 2400 + 14_400) / 24000.0
        )
        < 1e-6
    )

    # Custom cap (0.4 s) and disabled cap (None)
    tight, _, tight_cuts = _native.trim_chunk_silence_with_cuts(two_sent, max_pause_seconds=0.4)
    assert len(tight) == 720 + len(speech) + 9_600 + len(speech) + 1200
    assert tight_cuts[0][1] - tight_cuts[0][0] == 40_800 - 9_600
    uncapped, _, no_cuts = _native.trim_chunk_silence_with_cuts(two_sent, max_pause_seconds=None)
    assert no_cuts == []
    assert len(uncapped) == 720 + len(speech) + 40_800 + len(speech) + 1200
    with pytest.raises(ValueError):
        _native.trim_chunk_silence(two_sent, max_pause_seconds=0.0)

    short_pause = np.zeros(12_000, dtype=np.float32)  # 500 ms
    short_two = np.concatenate([speech, short_pause, speech])
    trimmed_short, lead_short, cuts_short = _native.trim_chunk_silence_with_cuts(short_two)
    assert lead_short == 0 and cuts_short == []
    np.testing.assert_array_equal(trimmed_short, short_two)

    faded = _native.fade(speech, 120)
    assert faded[0] == faded[-1] == 0 and faded[120] == speech[120]
    assert speech[0] == 0.2

    # VAD voice packing: strips long dead air, packs active speech up to max_samples,
    # leaves short (<=0.5s) and silent clips untouched.
    sr = 24000
    seg = np.full(int(0.8 * sr), 0.15, dtype=np.float32)
    dead = np.zeros(int(1.2 * sr), dtype=np.float32)
    raw = np.concatenate([dead, seg, dead, seg, dead])
    packed = _native.vad_pack_voice(raw, int(10.0 * sr))
    assert int(1.6 * sr) <= len(packed) <= int(2.2 * sr)
    capped = _native.vad_pack_voice(raw, int(1.0 * sr))
    assert len(capped) == int(1.0 * sr)
    short = np.full(1921, 0.1, dtype=np.float32)
    np.testing.assert_array_equal(_native.vad_pack_voice(short, int(10.0 * sr)), short)
    all_quiet = np.zeros(sr, dtype=np.float32)
    np.testing.assert_array_equal(_native.vad_pack_voice(all_quiet, sr), all_quiet)


def test_chunk_merge_after_first_sentence():
    def enc(s: str) -> list[int]:
        return [1] * (len(s.split()) * 4 + 2)

    text = (
        "First sentence stays short for fast time to first audio. "
        "Second sentence continues the same thought smoothly. "
        "Third sentence merges with the second inside the paragraph.\n"
        "Paragraph two sentence one starts cleanly. "
        "Paragraph two sentence two merges right into it."
    )
    chunks = split_text_for_tts(text, enc, max_tokens=280, min_tokens_per_chunk=25)
    assert chunks == [
        ("First sentence stays short for fast time to first audio.", False),
        (
            "Second sentence continues the same thought smoothly. "
            "Third sentence merges with the second inside the paragraph.",
            True,
        ),
        (
            "Paragraph two sentence one starts cleanly. "
            "Paragraph two sentence two merges right into it.",
            False,
        ),
    ]


def test_backend_validation_before_download():
    with pytest.raises(ValueError, match="backend"):
        PokkaTTS.from_pretrained(backend="invalid")


@pytest.mark.skipif(not (RELEASE / "pokka-mini-q8").is_dir(), reason="needs local release bundle")
def test_cpu_streaming_and_voices():
    tts = PokkaTTS.from_pretrained(RELEASE, variant="mini", backend="cpu")
    assert tts.backend == "cpu"
    preset = tts.load_voice("en-US")
    assert preset.shape[1] == 32
    assert tts.voice_info("en-us-f")["id"] in tts.list_voices()
    text = "This is a test.\nHere is another one."
    opts = {"seed": 9, "fade_ms": 0, "trim_silence": False, "max_steps": 10, "mimi_chunk_frames": 4}
    wav, info = tts.generate(text, voice=preset, **opts)
    assert info["num_chunks"] == 2 and info["ttfa_ms"] > 0
    chunks = []
    parts = list(tts.stream(text, voice="en-US", chunk_info_out=chunks, **opts))
    assert len(chunks) == 2 and len(parts) > 3
    assert all(c["profile"]["steps"] > 0 for c in chunks)
    np.testing.assert_array_equal(wav, np.concatenate(parts))
    stream = tts.stream(text)
    assert len(next(stream)) > 0
    stream.close()
    voice = tts.encode_voice(wav[:1921])
    assert voice.shape == (2, 32)
    assert np.isfinite(voice).all()
    assert len(tts.generate("Hello.", voice=voice, **opts)[0])
    with pytest.raises(RuntimeError, match="nonempty"):
        tts.encode_voice(np.zeros(0, dtype=np.float32))


def test_normalization_unicode_and_code_switching(frontend):
    assert _native.clean_text("🧑‍💻 1️⃣ © ™ 🇫🇷", "hi") == ""
    assert _native.clean_text("foo\u00adbar", "en") == "foobar"
    assert _native.normalize_text("٣٠%", "en") == "thirty percent"
    assert _native.normalize_text("٣٠%", "ar") == "ثلاثون بالمئة"
    assert _native.normalize_text("३०%", "hi") == "तीस प्रतिशत"
    assert _native.normalize_text("٣٠%", "el") == "٣٠%"
    assert (
        _native.normalize_text("Celebramos el 15.º aniversario del proyecto.", "es")
        == "Celebramos el décimo quinto aniversario del proyecto."
    )
    assert (
        frontend.encode("ko", "서울 café ①！")
        == frontend.encode_batch("ko", ["서울 café ①！"], allow_overrides=True)[0]
    )


def test_local_bundle_resolution(tmp_path):
    from pokka.inference.tts import _bundle_dir

    # Prefer the current Q8 directory name, retain legacy checkouts and explicit bundles.
    candidates = (
        tmp_path / "pokka-mini-v5-12l-mlx-q4",
        tmp_path / "pokka-mini-mlx-q4",
        tmp_path / "pokka-mini-1.1-q8",
        tmp_path / "pokka-mini-q8",
    )
    for directory in candidates:
        directory.mkdir()
        (directory / "config.json").write_text("{}")
        assert _bundle_dir(tmp_path, "mini", None, None) == directory
        assert _bundle_dir(directory, "pokka", None, None) == directory

    web_dir = tmp_path / "pokka-mini-web"
    web_dir.mkdir()
    (web_dir / "config.json").write_text("{}")
    assert _bundle_dir(tmp_path, "web", None, None) == web_dir
    assert _bundle_dir(tmp_path, "mini-web", None, None) == web_dir


def test_cpu_voice_files(tmp_path):
    from safetensors.numpy import save_file

    from pokka.inference.cpu import CPUModel

    samples = np.arange(64, dtype=np.float16).reshape(1, 2, 32)
    source = tmp_path / "voice.npy"
    np.save(source, samples)
    tensor = tmp_path / "voice.safetensors"
    save_file({"voice_latents": samples}, str(tensor))
    for path in (source, tensor):
        voice = CPUModel._read_voice_tensor(path)
        assert voice.dtype == np.float32
        np.testing.assert_array_equal(voice, samples[0])

    np.save(source, samples[:, :, :31])
    with pytest.raises(ValueError, match="shape"):
        CPUModel._read_voice_tensor(source)
    save_file({"a": samples, "b": samples.copy()}, str(tensor))
    with pytest.raises(ValueError, match="voice_latents"):
        CPUModel._read_voice_tensor(tensor)


@pytest.mark.skipif(not (RELEASE / "pokka-mini-q8").is_dir(), reason="needs local release bundle")
@pytest.mark.skipif(sys.platform != "darwin", reason="Apple GPU integration")
def test_rust_mimi_cpu_matches_metal():
    if platform.machine() != "arm64":
        pytest.skip("requires Apple Silicon")
    cpu = PokkaTTS.from_pretrained(RELEASE, variant="mini", backend="cpu")
    metal = PokkaTTS.from_pretrained(RELEASE, variant="mini", backend="metal")
    clip, _ = cpu.generate("This is a voice reference.", voice="en-us-f", max_steps=16)
    for samples in (clip, clip[:1920], clip[:1921], np.tile(clip, 6)):
        actual = metal.encode_voice(samples)
        expected = cpu.encode_voice(samples)
        assert actual.shape == expected.shape
        np.testing.assert_array_equal(actual, actual.astype(np.float16))
        assert np.linalg.norm(actual - expected) < 0.002 * np.linalg.norm(expected)


@pytest.mark.skipif(not (RELEASE / "pokka-mini-q8").is_dir(), reason="needs local release bundle")
@pytest.mark.skipif(sys.platform != "darwin", reason="Apple GPU integration")
@pytest.mark.parametrize("backend", ["auto", "metal", "wgpu"])
def test_native_gpu_stream_and_cancel(backend):
    if platform.machine() != "arm64":
        pytest.skip("requires Apple Silicon")
    tts = PokkaTTS.from_pretrained(RELEASE, variant="mini", backend=backend)
    assert tts.backend == ("metal" if backend == "auto" else backend)
    text = "Today is a fine day."
    opts = {"seed": 17, "max_steps": 12, "fade_ms": 0, "trim_silence": False, "mimi_chunk_frames": 4}
    stream = tts.stream(text, **opts)
    assert len(next(stream)) > 0
    stream.close()
    wave, info = tts.generate(text, **opts)
    assert info["ttfa_ms"] > 0
    assert np.isfinite(wave).all()
    np.testing.assert_allclose(np.concatenate(list(tts.stream(text, **opts))), wave, atol=1e-5)


@pytest.mark.skipif(not (RELEASE / "pokka-q8").is_dir(), reason="needs local release bundle")
def test_polish_default_seed_finishes_sentence():
    # The former RNG drove this prompt into silence until the 300-frame cap.
    case = next(c for c in CASES if c["lang"] == "pl")
    tts = PokkaTTS.from_pretrained(RELEASE, backend="cpu")
    pcm, info = tts.generate(case["text"], lang="pl")
    assert 4 * tts.SAMPLE_RATE < len(pcm) < 10 * tts.SAMPLE_RATE
    assert info["chunks"][0]["profile"]["steps"] < 300


@pytest.mark.skipif(not (RELEASE / "pokka-q8").is_dir(), reason="needs local release bundle")
def test_short_standalone_replies_stop_cleanly():
    # bgub/pokka#5: short replies in zh/ja/ko/de/fr must stop cleanly instead of running 3-24s.
    tts = PokkaTTS.from_pretrained(RELEASE, backend="auto")
    for lang, voice, text, max_s in [
        ("zh", "zh", "好。", 1.5),
        ("zh", "zh", "是的", 1.5),
        ("zh", "zh", "对！", 1.5),
        ("zh", "zh", "你好。", 1.5),
        ("de", "de", "Ja.", 1.5),
        ("de", "de", "Nein.", 1.5),
        ("fr", "fr", "Oui.", 1.5),
        ("fr", "fr", "Bonjour.", 1.5),
        ("ko", "ko", "네.", 1.5),
        ("ko", "ko", "네", 3.0),
        ("en", "en-us-f", "Hi.", 1.2),
    ]:
        pcm, info = tts.generate(text, lang=lang, voice=voice, seed=470)
        dur = len(pcm) / tts.SAMPLE_RATE
        assert 0.15 < dur < max_s, f"{lang} {text!r} took {dur:.2f}s (expected < {max_s}s)"
        streamed = np.concatenate(list(tts.stream(text, lang=lang, voice=voice, seed=470)))
        assert abs(len(streamed) - len(pcm)) / tts.SAMPLE_RATE < 0.15

    # Long Chinese sentence control must not be cut short.
    long_zh = "今天天气真不错，我们去公园散步吧。"
    pcm, _ = tts.generate(long_zh, lang="zh", voice="zh", seed=470)
    assert 2.5 < len(pcm) / tts.SAMPLE_RATE < 6.0

    try:
        import pyopenjtalk  # noqa: F401
    except ImportError:
        return
    for text, max_s in [
        ("はい。", 1.8),
        ("いいえ。", 1.5),
        ("お願いします。", 2.0),
        ("そうですね。", 1.8),
    ]:
        pcm, _ = tts.generate(text, lang="ja", voice="ja", seed=470)
        dur = len(pcm) / tts.SAMPLE_RATE
        assert 0.15 < dur < max_s, f"ja {text!r} took {dur:.2f}s (expected < {max_s}s)"
