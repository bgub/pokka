"""Command-line interface for Pokka TTS (`pokka`)."""

from __future__ import annotations

import argparse
import importlib.metadata
import sys
import time
from pathlib import Path
from typing import Sequence

import soundfile as sf

from pokka.inference.tts import PokkaTTS

_AUDIO_EXTS = {".wav", ".flac", ".ogg", ".mp3", ".m4a", ".opus", ".aiff", ".aif"}


def _package_version() -> str:
    try:
        return importlib.metadata.version("pokka-tts")
    except importlib.metadata.PackageNotFoundError:
        return "1.1.0"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="pokka",
        description="Pokka 1.0 — fast, local, 25-language text-to-speech with zero-shot voice cloning.",
    )
    p.add_argument(
        "text",
        nargs="?",
        default=None,
        help="Text to synthesize (use '-' or pipe via stdin).",
    )
    p.add_argument(
        "-o",
        "--output",
        default="out.wav",
        help="Output WAV file path (default: out.wav).",
    )
    p.add_argument(
        "-m",
        "--model",
        default="bgub/pokka",
        help="Hugging Face repo ID or local bundle directory (default: bgub/pokka).",
    )
    p.add_argument(
        "--variant",
        default="pokka",
        help="Model variant in the Hugging Face repo: 'pokka' (497 MB, 25 langs), 'mini' (162 MB, 15 langs), or 'web' (143 MB).",
    )
    p.add_argument(
        "--mini",
        action="store_true",
        help="Shorthand for --variant mini (162 MB, 15 languages, fastest).",
    )
    p.add_argument(
        "-v",
        "--voice",
        default=None,
        help="Studio voice ID (e.g. en-gb-m), preset .safetensors path, or a 3-30s reference audio file to clone.",
    )
    p.add_argument(
        "-l",
        "--lang",
        default="auto",
        help="ISO language code (e.g. en, fr, es, zh, yue, ar). Auto-detected when omitted.",
    )
    p.add_argument(
        "--variety",
        default=None,
        help="Optional accent/variety (e.g. en-US, en-GB, en-AU, pt-BR, ar-EG).",
    )
    p.add_argument(
        "--backend",
        choices=["auto", "metal", "wgpu", "cpu"],
        default="auto",
        help="Inference backend (default: auto).",
    )
    p.add_argument(
        "--temp",
        type=float,
        default=0.25,
        help="Sampling temperature (default: 0.25).",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=470,
        help="Deterministic random seed (default: 470).",
    )
    p.add_argument(
        "--max-ref-seconds",
        type=float,
        default=10.0,
        help="Maximum seconds of active reference speech to encode when cloning a voice (default: 10.0).",
    )
    p.add_argument(
        "--list-voices",
        action="store_true",
        help="List built-in studio voices for the selected model and exit.",
    )
    p.add_argument(
        "--version",
        action="version",
        version=f"pokka-tts {_package_version()}",
    )
    return p


def _read_text(arg_text: str | None) -> str:
    if arg_text is not None and arg_text != "-":
        return arg_text
    if arg_text == "-" or not sys.stdin.isatty():
        data = sys.stdin.read().strip()
        if data:
            return data
    raise SystemExit("error: provide text as an argument or pipe it via stdin (try `pokka --help`).")


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    variant = "mini" if args.mini else args.variant
    tts = PokkaTTS.from_pretrained(args.model, variant=variant, backend=args.backend)

    if args.list_voices:
        voices = tts.list_voices()
        try:
            for vid in voices:
                info = tts.voice_info(vid) or {}
                lang = info.get("variety") or info.get("lang") or ""
                name = info.get("name") or ""
                print(f"{vid:<14} {lang:<8} {name}")
        except BrokenPipeError:
            pass
        return 0

    text = _read_text(args.text)

    voice_arg = args.voice
    if voice_arg is not None:
        vpath = Path(voice_arg)
        if vpath.is_file() and vpath.suffix.lower() in _AUDIO_EXTS:
            voice_arg = tts.encode_voice(vpath, max_seconds=args.max_ref_seconds)

    t0 = time.perf_counter()
    wav, _info = tts.generate(
        text,
        lang=args.lang,
        voice=voice_arg,
        variety=args.variety,
        temp=args.temp,
        seed=args.seed,
    )
    elapsed = max(time.perf_counter() - t0, 1e-6)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), wav, tts.SAMPLE_RATE)

    dur = len(wav) / tts.SAMPLE_RATE
    rtf = dur / elapsed
    print(
        f"Wrote {out_path} ({dur:.2f}s @ {tts.SAMPLE_RATE} Hz, {rtf:.1f}x RT, {tts.backend})",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
