"""Rust Metal, WebGPU, and CPU inference on Pokka safetensors bundles."""

import json
from pathlib import Path

import numpy as np

from pokka._native import PokkaEngine, vad_pack_voice
from pokka.inference.synthesis import TextSynthesis
from pokka.inference.voices import read_voice_tensor


class RustModel(TextSynthesis):
    def __init__(self, directory: Path, backend: str = "cpu"):
        self.package_dir = directory
        self.package_config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        self.engine = PokkaEngine(
            str(directory), load_frontend=False, backend=backend, q8_flow=backend == "cpu"
        )

    def encode_voice(self, wav, max_seconds=10.0, *, trim_silence: bool = True):
        samples = np.ascontiguousarray(wav, dtype=np.float32)
        if max_seconds is not None:
            max_samples = round(max_seconds * 24000)
            if trim_silence:
                samples = vad_pack_voice(samples, max_samples)
            else:
                samples = samples[:max_samples]
        return self.engine.encode_voice(samples)

    @staticmethod
    def _read_voice_tensor(path: Path) -> np.ndarray:
        from safetensors.numpy import load_file

        return read_voice_tensor(path, load_file).astype(np.float32, copy=False)

    @staticmethod
    def _options(*, mimi_chunk_frames=4, cfg_coef=1.0, lsd_decode_steps=1, **kwargs):
        if cfg_coef != 1 or lsd_decode_steps != 1:
            raise ValueError("Rust supports single-pass inference only")
        return dict(chunk_frames=mimi_chunk_frames, **kwargs)

    def stream_audio(self, token_ids, voice_latents, *, profile_out=None, **kwargs):
        stream = self.engine.stream_with_latents(token_ids, voice_latents, **self._options(**kwargs))
        for pcm in stream:
            yield pcm, None
        if profile_out is not None:
            profile_out.update(stream.stats)

    def generate(self, token_ids, voice_latents, **kwargs):
        wave, profile = self.engine.synthesize_with_latents(
            token_ids, voice_latents, **self._options(**kwargs)
        )
        return wave, {"profile": profile, "hit_cap": profile["steps"] >= kwargs.get("max_steps", 300)}
