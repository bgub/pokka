"""English POS tagger (backed by `pokka._native.EnPosTagger`) & Misaki heteronym resolver."""

from __future__ import annotations

from functools import lru_cache

from pokka._native import EnPosTagger

# Non-POS semantic, phonological, or weak/strong-prosody keys in Misaki dicts.
# Entries containing any of these keys are skipped to raw BPE so Prefix-LM
# handles context-dependent reduction / semantic disambiguation natively.
NON_POS_KEYS = frozenset({"STRONG", "CONSONANT", "VOWEL", "ARGUE", "DRAIN", "SEW", "None"})

_EXACT_PTB_KEYS = frozenset({"VBD", "VBN", "DT"})


def is_resolvable_heteronym(entry: dict) -> bool:
    """Return True if a Misaki dict entry is POS-keyed (and not semantic/phonological)."""
    return not any(k in NON_POS_KEYS for k in entry)


def resolve_en_heteronym(
    word: str,
    entry: dict[str, str | None],
    tag: str,
    next_word: str | None = None,
) -> str | None:
    """Resolve a Misaki heteronym dict using a Penn Treebank POS tag.

    Returns Misaki IPA string, or `None` to fall back to raw BPE (e.g. ALL-CAPS
    acronyms where `NOUN: None` or non-POS entries).
    """
    if not is_resolvable_heteronym(entry):
        return None

    low = word.lower()

    # `used`: /jˈust/ ONLY when immediately followed by "to" (case-insensitive);
    # otherwise /jˈuzd/ ("He used a hammer").
    if low == "used":
        key = "VBD" if (next_word is not None and next_word.lower() == "to") else "DEFAULT"
        return entry.get(key)

    # `Polish` vs `polish`: capitalized `Polish` -> /pˈOlɪʃ/ unless verb ("Polish the silver");
    # lowercase `polish` (verb or noun, e.g. "nail polish") -> /pˈɑlɪʃ/.
    if low == "polish":
        if word == "Polish" and not tag.startswith("VB"):
            return entry.get("ADJ")
        return entry.get("VERB")

    # Exact PTB tag first (VBD, VBN, DT only — intentionally excluding VBP so
    # present non-3sg "I read books" uses DEFAULT /ɹˈid/ instead of past tense!).
    if tag in _EXACT_PTB_KEYS and tag in entry:
        return entry[tag]

    # Coarse Penn Treebank -> Misaki tag mapping.
    mapped: str | None = None
    if tag.startswith("NN"):
        mapped = "NOUN"
    elif tag.startswith("VB"):
        mapped = "VERB"
    elif tag.startswith("JJ"):
        mapped = "ADJ"
    elif tag.startswith("RB"):
        mapped = "ADV"

    if mapped is not None and mapped in entry:
        return entry[mapped]

    return entry.get("DEFAULT")


@lru_cache(maxsize=4)
def load_en_pos_tagger(path_str: str) -> EnPosTagger:
    """Process-wide cached loader for `en_pos.bin.gz`."""
    return EnPosTagger.from_file(path_str)
