"""External voice file loader for Pokka inference."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np


def read_voice_tensor(path: Path, load_safetensors: Callable) -> Any:
    """Read a single voice with the backend's native safetensors loader."""
    if path.suffix == ".npy":
        data = np.load(path)
    else:
        tensors = load_safetensors(str(path))
        if "voice_latents" in tensors:
            data = tensors["voice_latents"]
        elif len(tensors) == 1:
            data = next(iter(tensors.values()))
        else:
            raise ValueError(f"Expected 'voice_latents' tensor in {path}, got {list(tensors)}")
    if data.ndim == 3 and data.shape[0] == 1:
        data = data[0]
    if data.ndim != 2 or data.shape[1] != 32:
        raise ValueError(f"Expected voice tensor shape (T, 32), got {tuple(data.shape)} from {path}")
    return data
