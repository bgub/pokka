"""Command-line interface for Pokka TTS (`pokka`)."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import soundfile as sf

from pokka.inference.tts import PokkaTTS

_AUDIO_EXTS = {".wav", ".flac", ".ogg", ".mp3", ".m4a", ".opus", ".aiff", ".aif"}
_CLOSING_PUNCTUATION = re.compile(r"""[.,;:!?…%)\]}»”’"'、。，！？；：」』）】》،؛؟।]*""")


def _fmt_ts(seconds: float, sep: str) -> str:
    ms = max(0, round(seconds * 1000))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1_000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def _group_subtitle_cues(
    words: list[dict[str, Any]],
    source: str,
    max_words: int = 8,
    max_chars: int = 42,
    pause_break_s: float = 0.35,
) -> list[tuple[float, float, str]]:
    """Group ``words`` into cues that show ``source`` as written, with its punctuation."""
    groups: list[list[dict[str, Any]]] = []
    for w in words:
        if (
            not groups
            or len(groups[-1]) >= max_words
            or w["char_end"] - groups[-1][0]["char_start"] > max_chars
            or w["start_s"] - groups[-1][-1]["end_s"] >= pause_break_s
        ):
            groups.append([])
        groups[-1].append(w)

    cues = []
    start = 0
    for i, group in enumerate(groups):
        end = group[-1]["char_end"]
        limit = groups[i + 1][0]["char_start"] if i + 1 < len(groups) else len(source)
        # Punctuation after the last word, but not an opening bracket or quote before the next.
        end = _CLOSING_PUNCTUATION.match(source, end, limit).end()
        text = " ".join(source[start:end].split())
        start = end
        cues.append((group[0]["start_s"], group[-1]["end_s"], text))
    return cues


def _format_timestamps(words: list[dict[str, Any]], fmt: str, source: str) -> str:
    if fmt == "srt":
        lines = []
        for idx, (s, e, txt) in enumerate(_group_subtitle_cues(words, source), 1):
            lines.append(f"{idx}\n{_fmt_ts(s, ',')} --> {_fmt_ts(e, ',')}\n{txt}\n")
        return "\n".join(lines)
    if fmt == "vtt":
        lines = ["WEBVTT\n"]
        for s, e, txt in _group_subtitle_cues(words, source):
            lines.append(f"{_fmt_ts(s, '.')} --> {_fmt_ts(e, '.')}\n{txt}\n")
        return "\n".join(lines)
    return json.dumps(words, ensure_ascii=False, indent=2) + "\n"


def _package_version() -> str:
    try:
        return importlib.metadata.version("pokka-tts")
    except importlib.metadata.PackageNotFoundError:
        return "1.2.0"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="pokka",
        description="Pokka — fast, local, 25-language text-to-speech with zero-shot voice cloning.",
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
        choices=["auto", "metal", "cuda", "wgpu", "cpu"],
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
        "--timestamps",
        default=None,
        metavar="PATH",
        help="Write word-level timestamps to PATH (.json, .srt, .vtt, or '-' for JSON on stdout).",
    )
    p.add_argument(
        "--max-pause",
        type=float,
        default=0.6,
        metavar="SECONDS",
        help="Cap interior dead-silence pauses within a chunk in seconds (default: 0.6; 0 disables).",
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
    want_ts = args.timestamps is not None
    max_pause = None if args.max_pause <= 0 else args.max_pause
    wav, info = tts.generate(
        text,
        lang=args.lang,
        voice=voice_arg,
        variety=args.variety,
        temp=args.temp,
        seed=args.seed,
        timestamps=want_ts,
        max_pause_seconds=max_pause,
    )
    elapsed = max(time.perf_counter() - t0, 1e-6)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), wav, tts.SAMPLE_RATE)

    if args.timestamps is not None:
        words = info.get("words", [])
        if args.timestamps == "-":
            sys.stdout.write(_format_timestamps(words, "json", text))
        else:
            ts_path = Path(args.timestamps)
            ext = ts_path.suffix.lower().lstrip(".")
            fmt = ext if ext in ("srt", "vtt") else "json"
            ts_path.parent.mkdir(parents=True, exist_ok=True)
            ts_path.write_text(_format_timestamps(words, fmt, text), encoding="utf-8")

    dur = len(wav) / tts.SAMPLE_RATE
    rtf = dur / elapsed
    print(
        f"Wrote {out_path} ({dur:.2f}s @ {tts.SAMPLE_RATE} Hz, {rtf:.1f}x RT, {tts.backend})",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
