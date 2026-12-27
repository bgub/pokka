"""Shared Rust normalizer (backed by `intone`) and compatibility helpers."""

from pokka._native import (
    NORMALIZER_VERSION,
    clean_text,
    normalize_text,
)


def normalize_en(text, known_words=None, *, variety=None):
    return normalize_text(text, "en", en_known_words=known_words, variety=variety)


def normalize_fr(text):
    return normalize_text(text, "fr")


def normalize_zh(text):
    return normalize_text(text, "zh")


def normalize_yue(text):
    return normalize_text(text, "yue")


__all__ = [
    "NORMALIZER_VERSION",
    "clean_text",
    "normalize_en",
    "normalize_fr",
    "normalize_text",
    "normalize_yue",
    "normalize_zh",
]
