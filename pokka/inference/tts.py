"""High-level PokkaTTS inference wrapper backed by the unified Rust runtime (`pokka._native`)."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, Literal

import numpy as np

from pokka.frontend import PokkaV5Frontend
from pokka.frontend.frontend import detect_language
from pokka.inference.rust import RustModel
from pokka.inference.synthesis import SAMPLE_RATE as AUDIO_SAMPLE_RATE

type Voice = str | Path | np.ndarray | None

_HF_SUBFOLDERS = {
    "pokka": "pokka-q8",
    "default": "pokka-q8",
    "flagship": "pokka-q8",
    "421m": "pokka-q8",
    "pokka-q8": "pokka-q8",
    "mini": "pokka-mini-q8",
    "pokka-mini": "pokka-mini-q8",
    "mini-12l": "pokka-mini-q8",
    "12l": "pokka-mini-q8",
    "pokka-mini-q8": "pokka-mini-q8",
    "web": "pokka-mini-web",
    "mini-web": "pokka-mini-web",
    "pokka-mini-web": "pokka-mini-web",
}

_LEGACY_LOCAL_SUBFOLDERS: dict[str, tuple[str, ...]] = {
    "pokka-q8": ("pokka-1.1-q8", "pokka-mlx-q4", "pokka-v5-421m-mlx-q4"),
    "pokka-mini-q8": ("pokka-mini-1.1-q8", "pokka-mini-mlx-q4", "pokka-mini-v5-12l-mlx-q4"),
    "pokka-mini-web": ("pokka-mini-1.1-web", "pokka-mini-v5-12l-web"),
    "pokka-mlx-q4": ("pokka-v5-421m-mlx-q4",),
    "pokka-mini-mlx-q4": ("pokka-mini-v5-12l-mlx-q4",),
}


def _bundle_dir(
    path_or_repo: str | Path, variant: str, revision: str | None, token: str | bool | None
) -> Path:
    root = Path(path_or_repo)
    sub = _HF_SUBFOLDERS.get(variant, variant)
    if not root.exists():
        from huggingface_hub import snapshot_download

        snapshot = snapshot_download(
            repo_id=str(path_or_repo), allow_patterns=[f"{sub}/*"], revision=revision, token=token
        )
        return Path(snapshot) / sub

    # A local path may point directly at a bundle or at a multi-model release.
    for folder in ("", sub, *_LEGACY_LOCAL_SUBFOLDERS.get(sub, ())):
        if (root / folder / "config.json").is_file():
            return root / folder
    return root


class PokkaTTS:
    """Pokka TTS with shared text processing, voice selection, and streaming via `pokka._native`."""

    SAMPLE_RATE = AUDIO_SAMPLE_RATE

    def __init__(self, model: RustModel, frontend: PokkaV5Frontend, *, backend: str = "cpu"):
        self.backend = backend
        self.model = model
        self.frontend = frontend

    @classmethod
    def from_pretrained(
        cls,
        path_or_repo: str | Path = "bgub/pokka",
        *,
        variant: str = "pokka",
        backend: Literal["auto", "metal", "cuda", "wgpu", "cpu"] = "auto",
        revision: str | None = None,
        token: str | bool | None = None,
        ar_diacritizer: Callable[[str], str] | None = None,
    ) -> PokkaTTS:
        """Load a Pokka bundle from a local directory or HuggingFace repo ID.

        Args:
            path_or_repo: Local path to an exported Pokka bundle directory, or a HuggingFace
                repo ID such as ``"bgub/pokka"``.
            variant: Bundle variant when downloading from a unified HuggingFace repo
                (``"pokka"`` / ``"flagship"`` for 25-language Pokka Q8, ``"mini"`` for
                15-language Pokka Mini Q8, ``"web"`` / ``"mini-web"`` for the slim
                WebGPU/WASM bundle, or an explicit subfolder name).
            backend: ``"auto"`` selects native Metal on Apple Silicon or native CUDA on
                NVIDIA GPUs when available, then WebGPU, then CPU. Pass ``"metal"``,
                ``"cuda"``, ``"wgpu"``, or ``"cpu"`` to require a specific backend.
            revision: Optional HuggingFace git revision.
            token: Optional HuggingFace auth token (needed for private repos).
            ar_diacritizer: Optional ``(str) -> str`` callback that adds Arabic diacritics
                (tashkeel) to undiacritized ``ar-MSA`` text before tokenization. Existing
                user-supplied diacritics and dialect varieties (``ar-EG``, ``ar-LEV``,
                ``ar-GLF``, ``ar-MAG``) are left untouched.
        """
        if backend not in ("auto", "metal", "cuda", "wgpu", "cpu"):
            raise ValueError("backend must be 'auto', 'metal', 'cuda', 'wgpu' or 'cpu'")
        pkg_dir = _bundle_dir(path_or_repo, variant, revision, token)
        model = RustModel(pkg_dir, backend)
        resolved_backend = model.engine.backend
        tokenizer = pkg_dir / "tokenizer-v5.json"
        if tokenizer.is_file() and (pkg_dir / "assets").is_dir():
            frontend = PokkaV5Frontend(tokenizer_path=tokenizer, ar_diacritizer=ar_diacritizer)
        else:
            frontend = PokkaV5Frontend(ar_diacritizer=ar_diacritizer)
        frontend.prepare_native()
        return cls(model=model, frontend=frontend, backend=resolved_backend)

    load_model = from_pretrained

    def list_voices(self) -> list[str]:
        return self.model.list_voices()

    def voice_info(self, voice_id: str) -> dict[str, Any] | None:
        return self.model.voice_info(voice_id)

    def load_voice(self, voice: str | Path, *, variety: str | None = None) -> np.ndarray:
        return self.model.load_voice(voice, variety=variety)

    get_voice_state = load_voice

    def encode_voice(
        self,
        wav_24k: np.ndarray | str | Path,
        max_seconds: float = 10.0,
        *,
        sample_rate: int = 24000,
        trim_silence: bool = True,
    ) -> np.ndarray:
        """Encode a reference audio clip (array or file path) into a Pokka voice latent.

        Args:
            wav_24k: Mono/stereo float waveform or path to an audio file.
            max_seconds: Maximum duration (seconds) of active speech to encode (default 10.0).
            sample_rate: Sample rate of ``wav_24k`` when passing a NumPy array (default 24000).
            trim_silence: VAD-trim dead air and long pauses before encoding, allowing longer
                uploads (up to 30 s) to pack the cleanest ``max_seconds`` of speech (default True).
        """
        if not np.isfinite(max_seconds) or max_seconds <= 0:
            raise ValueError("max_seconds must be positive and finite")
        if isinstance(wav_24k, (str, Path)):
            import soundfile as sf

            wav, sr = sf.read(wav_24k, dtype="float32")
        else:
            wav = np.asarray(wav_24k, dtype=np.float32)
            sr = int(sample_rate)

        if sr <= 0 or wav.ndim not in (1, 2):
            raise ValueError("expected mono or multichannel audio at a positive sample rate")
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)

        in_seconds = max(30.0, max_seconds * 3.0) if trim_silence else (max_seconds + 0.25)
        max_in = round(in_seconds * sr)
        if len(wav) > max_in:
            wav = wav[:max_in]

        if sr != self.SAMPLE_RATE:
            from scipy.signal import resample_poly

            wav = resample_poly(wav, self.SAMPLE_RATE, sr).astype(np.float32)

        return self.model.encode_voice(wav, max_seconds=max_seconds, trim_silence=trim_silence)

    def _resolve_voice(
        self,
        voice: Voice,
        lang: str,
        variety: str | None,
        text: str,
    ) -> np.ndarray:
        if voice is not None and not isinstance(voice, (str, Path)):
            return np.asarray(voice, dtype=np.float32)
        if voice is None:
            voice = detect_language(text) if lang == "auto" else lang
        return self.model.load_voice(voice, variety=variety)

    def generate(
        self,
        text: str,
        lang: str = "en",
        *,
        voice: Voice = None,
        variety: str | None = None,
        temp: float = 0.25,
        timestamps: bool = False,
        max_pause_seconds: float | None = 0.6,
        **kwargs,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Synthesize arbitrary-length text into a 24 kHz float32 waveform.

        Set ``timestamps=True`` to include word-level timestamps in ``info["words"]``
        (each item has ``word``, ``start_s``, ``end_s``, ``char_start``, ``char_end``).
        Words are as written, and ``text[char_start:char_end]`` is the word.
        ``max_pause_seconds`` caps interior dead-silence runs within a chunk (default 0.6 s;
        pass ``None`` to disable).
        """
        v = self._resolve_voice(voice, lang, variety, text)
        return self.model.generate_text(
            text,
            lang,
            v,
            frontend=self.frontend,
            variety=variety,
            temp=temp,
            timestamps=timestamps,
            max_pause_seconds=max_pause_seconds,
            **kwargs,
        )

    def stream(
        self,
        text: str,
        lang: str = "en",
        *,
        voice: Voice = None,
        variety: str | None = None,
        temp: float = 0.25,
        timestamps_out: list[dict[str, Any]] | None = None,
        on_word: Callable[[dict[str, Any]], None] | None = None,
        max_pause_seconds: float | None = 0.6,
        **kwargs,
    ) -> Iterator[np.ndarray]:
        """Stream 24 kHz float32 audio chunks for arbitrary-length text.

        Pass ``timestamps_out`` (a list) and/or ``on_word`` (a callback) to receive
        live word-level timestamps as words finish speaking, in the same form as
        :meth:`generate` returns them. ``max_pause_seconds`` caps interior dead-silence
        runs within a chunk (default 0.6 s; pass ``None`` to disable).
        """
        v = self._resolve_voice(voice, lang, variety, text)
        return self.model.stream_text(
            text,
            lang,
            v,
            frontend=self.frontend,
            variety=variety,
            temp=temp,
            timestamps_out=timestamps_out,
            on_word=on_word,
            max_pause_seconds=max_pause_seconds,
            **kwargs,
        )
