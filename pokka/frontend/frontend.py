"""Unified Pokka v5 text normalization, phonetic routing, and dropout frontend.

Rust handles deterministic inference. Python supplies training augmentation,
custom lexicons and optional pronunciation providers.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import random
import re
import unicodedata as ud
from bisect import bisect_left
from collections.abc import Callable
from functools import lru_cache, partial
from pathlib import Path

from tokenizers import Tokenizer

from pokka._native import Frontend, detect_language
from pokka.constants import (
    ASSET_FILES,
    LANGUAGES,
    V5_ASSETS_DIR,
    V5_FRONTEND_PIN_PATH,
    V5_TOKENIZER_PATH,
    VARIETIES,
    VARIETY_TO_LANG,
)
from pokka.frontend.cjk import (
    ARABIC_OPTIONAL_DIACRITICS_RE,
    CONTROLS,
    JAMO,
    ONSETS,  # noqa: F401 - legacy module export
    PINYIN,  # noqa: F401 - legacy module export
    RIMES,  # noqa: F401 - legacy module export
    _kana_tokens,
    fullcontext_tokens,
    has_arabic_diacritics,
    jyutping_tokens,
    openjtalk_tokens,
    strip_arabic_diacritics,
)
from pokka.frontend.cjk import RUNS as CJK_RUNS
from pokka.frontend.cjk import phonetic_token_inventory as v4_phonetic_token_inventory
from pokka.frontend.dictionaries import (
    EN_IPA_SET,
    EN_IPA_SYMBOLS,
    FR_IPA_SET,
    FR_IPA_SYMBOLS,
)
from pokka.frontend.normalizer import NORMALIZER_VERSION, clean_text, normalize_text
from pokka.frontend.pos_tagger import (
    EnPosTagger,
    is_resolvable_heteronym,
    load_en_pos_tagger,
    resolve_en_heteronym,
)

INVENTORY_VERSION = 2

# Stressed Russian Cyrillic vowel tokens (18 atomic tokens: vowel + U+0301).
RU_STRESSED_VOWELS = tuple(
    c + "\u0301" for c in "аеиоуыэюяАЕИОУЫЭЮЯ"
)

# Reserved tag prefix guard so raw text cannot inject control or phonetic tokens.
_RESERVED_RE = re.compile(r"<(?:\||zh:|ja:|ko:|yue:|en:|fr:)")

# ---------------------------------------------------------------------------
# English phonetic helpers (possessives, contractions, inline IPA, idioms)
# ---------------------------------------------------------------------------

_EN_SIBILANTS = frozenset(("s", "z", "ʃ", "ʒ", "ʧ", "ʤ"))
_EN_VOICELESS = frozenset(("p", "t", "k", "f", "θ"))

# Standard IPA -> Misaki 50-symbol canonicalization for inline `[word](/ipa/)`.
_EN_INLINE_MULTI = (
    ("tʃ", "ʧ"),
    ("t͡ʃ", "ʧ"),
    ("dʒ", "ʤ"),
    ("d͡ʒ", "ʤ"),
    ("eɪ", "A"),
    ("aɪ", "I"),
    ("oʊ", "O"),
    ("əʊ", "Q"),
    ("aʊ", "W"),
    ("ɔɪ", "Y"),
    ("ɜr", "ɜɹ"),
    ("ɜɹ", "ɜɹ"),
    ("ɝ", "ɜɹ"),
    ("ɚ", "əɹ"),
)
_EN_INLINE_CHAR = {
    "r": "ɹ",
    "g": "ɡ",
    "ɫ": "l",
    "ɨ": "ᵻ",
    "e": "ɛ",
    "o": "ɔ",
    "ɐ": "ʌ",
    "ʉ": "u",
    "ɵ": "ə",
}

# French elision prefixes split before stem lookup (longest first).
_FR_ELISIONS: tuple[tuple[str, str], ...] = (
    ("jusqu'", "ʒysk"),
    ("lorsqu'", "lɔʁsk"),
    ("puisqu'", "pɥisk"),
    ("quelqu'", "kɛlk"),
    ("qu'", "k"),
    ("l'", "l"),
    ("d'", "d"),
    ("j'", "ʒ"),
    ("n'", "n"),
    ("s'", "s"),
    ("c'", "s"),
    ("t'", "t"),
    ("m'", "m"),
)

# High-frequency French liaison trigger words left as raw BPE so Prefix-LM
# bidirectional attention produces natural liaison against a following vowel.
FR_LIAISON_SKIP = frozenset({
    "les", "des", "ces", "mes", "tes", "ses", "nos", "vos", "leurs",
    "un", "aux", "en", "on", "est", "sont", "était", "étaient",
    "nous", "vous", "ils", "elles", "très", "tout", "tous",
    "dans", "sans", "sous", "chez", "mais", "plus", "moins", "bien",
    "trop", "quand", "dont", "deux", "trois", "six", "dix",
    "grand", "petit", "bon",
})

# Classic French homographs with context-dependent pronunciation (e.g., noun vs 3pl verb -ent,
# fils /fis/ vs /fil/, fier /fjɛʁ/ vs /fje/, os /ɔs/ vs /o/, sens /sɑ̃s/ vs /sɑ̃/).
# Left as raw BPE so Prefix-LM disambiguates from full-sentence context.
FR_HOMOGRAPH_SKIP = frozenset({
    "fils", "sens", "os", "but", "soit", "as", "vis", "fier", "fiers", "lions",
    "couvent", "président", "résident", "parent", "violent", "négligent",
    "excellent", "content", "absent", "urgent", "portions", "éditions",
    "mentions", "convient", "affluent", "influent", "équivalent",
    "coïncident", "expédient",
})

_FR_SKIP = FR_LIAISON_SKIP | FR_HOMOGRAPH_SKIP
_FR_EUPHONIC_T_FOLLOWERS = frozenset({"il", "ils", "elle", "elles", "on"})

_FR_INLINE_CHAR = {
    "ɡ": "g",
    "ʼ": "ʔ",
    "r": "ʁ",
    "ʀ": "ʁ",
    "ɪ": "i",
    "ʊ": "u",
    "x": "ʁ",
}

# Tokenizing regexes that preserve exact spaces, punctuation, and literal <...> tags.
_EN_ITEM_RE = re.compile(
    r"\[[^\[\]]+\]\(/[^/]+/\)"  # inline override [word](/ipa/)
    r"|<[^>\s]{1,32}>"  # angle-bracketed tag kept literal (anti-injection)
    r"|[A-Za-zÀ-ÖØ-öø-ÿ]+(?:['-][A-Za-zÀ-ÖØ-öø-ÿ]+)*"  # word (incl. contractions/hyphens)
    r"|[^A-Za-zÀ-ÖØ-öø-ÿ\[<]+"  # whitespace / punctuation run
    r"|."  # stray '[' or '<' fallback
)
_FR_ITEM_RE = re.compile(
    r"\[[^\[\]]+\]\(/[^/]+/\)"
    r"|<[^>\s]{1,32}>"
    r"|[A-Za-zÀ-ÖØ-öø-ÿŒœÆæ]+(?:['-][A-Za-zÀ-ÖØ-öø-ÿŒœÆæ]+)*"
    r"|[^A-Za-zÀ-ÖØ-öø-ÿŒœÆæ\[<]+"
    r"|."
)
_RU_WORD_RE = re.compile(r"([А-Яа-яЁё]+(?:\u0301[А-Яа-яЁё]*)*)|([^А-Яа-яЁё]+)")
_OVERRIDE_PARSE_RE = re.compile(r"^\[([^\[\]]+)\]\(/([^/]+)/\)$")


def phonetic_token_inventory() -> dict[str, list[str]]:
    """Return all v5 phonetic tokens grouped by language (v4 CJK + v5 EN/FR)."""
    inv = v4_phonetic_token_inventory()
    inv["en"] = [f"<en:{s}>" for s in EN_IPA_SYMBOLS]
    inv["fr"] = [f"<fr:{s}>" for s in FR_IPA_SYMBOLS]
    return inv


def v5_added_phonetic_tokens() -> list[str]:
    """Phonetic tokens added in v5 (not present in v4)."""
    return [f"<en:{s}>" for s in EN_IPA_SYMBOLS] + [f"<fr:{s}>" for s in FR_IPA_SYMBOLS]


def all_phonetic_tokens() -> list[str]:
    return [tok for group in phonetic_token_inventory().values() for tok in group]


def _canonicalize_en_ipa(raw_ipa: str) -> list[str]:
    s = raw_ipa.strip().strip("/[]").replace(".", "").replace(" ", "")
    if not s:
        return []
    for src, dst in _EN_INLINE_MULTI:
        s = s.replace(src, dst)
    out: list[str] = []
    for ch in s:
        ch = _EN_INLINE_CHAR.get(ch, ch)
        if ch not in EN_IPA_SET:
            return []
        out.append(ch)
    return out


def _canonicalize_fr_ipa(raw_ipa: str) -> list[str]:
    s = raw_ipa.strip().strip("/[]").replace("ˈ", "").replace("ˌ", "").replace(".", "").replace(" ", "")
    if not s:
        return []
    s = ud.normalize("NFD", s)
    out: list[str] = []
    i = 0
    while i < len(s):
        ch = _FR_INLINE_CHAR.get(s[i], s[i])
        if i + 1 < len(s) and s[i + 1] == "\u0303":
            nasal = ch + "\u0303"
            if nasal not in FR_IPA_SET:
                return []
            out.append(nasal)
            i += 2
            continue
        if ch not in FR_IPA_SET:
            return []
        out.append(ch)
        i += 1
    return out


def _split_fr_ipa_symbols(ipa: str) -> list[str]:
    """Split a pre-normalized French IPA string into FR_IPA_SET atomic symbols."""
    out: list[str] = []
    i = 0
    n = len(ipa)
    while i < n:
        if i + 1 < n and ipa[i + 1] == "\u0303":
            sym = ipa[i : i + 2]
            if sym in FR_IPA_SET:
                out.append(sym)
            i += 2
        else:
            if ipa[i] in FR_IPA_SET:
                out.append(ipa[i])
            i += 1
    return out


def _en_plural_or_possessive_suffix(stem_ipa: str) -> str:
    if not stem_ipa:
        return "z"
    last = stem_ipa[-1]
    if last in _EN_SIBILANTS:
        return "ɪz"
    if last in _EN_VOICELESS:
        return "s"
    return "z"


@lru_cache(maxsize=16)
def _load_gz_json(path_str: str) -> dict:
    with gzip.open(path_str, "rt", encoding="utf-8") as f:
        return json.load(f)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _cjk_segments(lang: str, text: str, overrides: bool):
    run = CJK_RUNS.get(lang)
    if not run:
        yield "literal", text
        return
    cursor = 0
    pattern = {
        "zh": r"[a-züê:]+[1-5]",
        "yue": r"[a-z]+[1-6]",
        "ja": r"[ぁ-ゖァ-ヺー]+",
    }.get(lang)
    for match in run.finditer(text):
        if match.start() < cursor:
            continue
        yield "literal", text[cursor : match.start()]
        cursor = match.end()
        override = (
            re.match(r"\[(" + pattern + r")\]", text[cursor:])
            if overrides and pattern
            else None
        )
        if override:
            if len(match[0]) > 1:
                yield lang, match[0][:-1]
            yield "override", (match[0][-1], override[1])
            cursor += override.end()
        else:
            yield lang, match[0]
    yield "literal", text[cursor:]


# (word, tok_start, tok_end, char_start, char_end)
WordSpan = tuple[str, int, int, int, int]


def _without_added_diacritics(text: str, vocalized: str, words: list[WordSpan]) -> list[WordSpan]:
    """Point words of ``vocalized`` at ``text``, which has the same letters."""

    def letters(s: str) -> list[int]:
        return [i for i, c in enumerate(s) if not has_arabic_diacritics(c)]

    kept, voiced = letters(text), letters(vocalized)
    if [text[i] for i in kept] != [vocalized[i] for i in voiced]:
        raise ValueError("ar_diacritizer may only add or remove diacritics when timestamps are on")
    kept.append(len(text))
    out = []
    for _, tok_start, tok_end, char_start, char_end in words:
        # Letters before each edge; a letter's own diacritics stay with it.
        start, end = kept[bisect_left(voiced, char_start)], kept[bisect_left(voiced, char_end)]
        out.append((text[start:end], tok_start, tok_end, start, end))
    return out


class PokkaV5Frontend:
    """Unified Pokka v5 frontend (normalizer + EN/FR/RU/AR/CJK G2P + 12,160-ID BPE)."""

    def __init__(
        self,
        tokenizer_path: Path | str = V5_TOKENIZER_PATH,
        pin_path: Path | str | None = None,
        assets_dir: Path | str | None = None,
        *,
        verify_pin: bool = True,
        g2p_backend: str = "pypinyin_phrase",
        g2pw_model_dir: str | None = None,
        g2pw_tokenizer_dir: str | None = None,
        ja_backend: str = "pyopenjtalk",
        ar_diacritizer: Callable[[str], str] | None = None,
    ):
        path = Path(tokenizer_path)
        pin = Path(pin_path) if pin_path else path.with_name(V5_FRONTEND_PIN_PATH.name)
        self.assets_dir = (
            Path(assets_dir)
            if assets_dir is not None
            else (path.parent / "assets" if (path.parent / "assets").is_dir() else V5_ASSETS_DIR)
        )
        data = path.read_bytes()
        pin_obj = json.loads(pin.read_text(encoding="utf-8")) if pin.exists() else None
        if verify_pin and pin_obj is not None:
            expected_tok_sha = pin_obj["tokenizer_sha256"]
            if (
                hashlib.sha256(data).hexdigest() != expected_tok_sha
                and hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest() != expected_tok_sha
            ):
                raise ValueError(f"Tokenizer SHA-256 mismatch for {path}")
            if pin_obj.get("normalizer_version") != NORMALIZER_VERSION:
                raise ValueError(
                    f"Normalizer version mismatch: expected {pin_obj.get('normalizer_version')}, "
                    f"got {NORMALIZER_VERSION}"
                )
            for key, expected_sha in (pin_obj.get("asset_sha256") or {}).items():
                asset_path = self.assets_dir / ASSET_FILES[key]
                if not asset_path.exists():
                    raise FileNotFoundError(f"Missing pinned asset: {asset_path}")
                actual_sha = _sha256_file(asset_path)
                if actual_sha != expected_sha:
                    raise ValueError(
                        f"Asset SHA-256 mismatch for {key} ({asset_path}): "
                        f"expected {expected_sha}, got {actual_sha}"
                    )

        self._native_dir = (
            path.parent
            if path.name == "tokenizer-v5.json" and self.assets_dir == path.parent / "assets"
            else None
        )
        self._native = None
        tok = Tokenizer.from_str(data.decode())
        self.tokenizer = tok.compile() if hasattr(tok, "compile") else tok
        self.vocab_size = self.tokenizer.get_vocab_size()
        vocab = self.tokenizer.get_vocab()
        self.lang_token_ids = {l: vocab[f"<|lang:{l}|>"] for l in LANGUAGES}
        self.variety_token_ids = {v: vocab[f"<|var:{v}|>"] for v in VARIETIES}
        self.units = {u: vocab[u] for u in all_phonetic_tokens()}

        self.g2p_backend = g2p_backend.lower()
        if self.g2p_backend not in {"pypinyin_phrase", "g2pw", "pypinyin"}:
            raise ValueError(f"Unknown zh g2p_backend: {g2p_backend!r}")
        if ja_backend not in {"pyopenjtalk", "g2p", "fugashi"}:
            raise ValueError(f"Unknown ja_backend: {ja_backend!r}")
        self.ja_backend = ja_backend
        self.model_dir = g2pw_model_dir or os.getenv("POKKA_G2PW_MODEL_DIR")
        self.tokenizer_dir = g2pw_tokenizer_dir or os.getenv("POKKA_G2PW_TOKENIZER_DIR")
        self.ar_diacritizer = ar_diacritizer
        self._converter = None
        self._tagger = None

        # Lazy-loaded Stage 1 dictionaries (cached process-wide by path).
        self._en_us: dict | None = None
        self._en_gb: dict | None = None
        self._en_us_multi: dict[str, str] | None = None
        self._en_gb_multi: dict[str, str] | None = None
        self._en_pos: EnPosTagger | None = None
        self._en_pos_checked: bool = False
        self._fr_ipa: dict[str, str] | None = None
        self._ru_stress: dict[str, int] | None = None
        self._zh_phrases: dict[str, str] | None = None
        self._zh_max_len: int = 5

    def prepare_native(self) -> None:
        """Load bundled dictionaries before the first inference request."""
        if self._native is None and self._native_dir is not None:
            self._native = Frontend(str(self._native_dir))

    def __getstate__(self):
        # Workers reconstruct the native handle on first use.
        return {**self.__dict__, "_native": None, "_en_pos": None, "_en_pos_checked": False}

    # ---- Lazy dictionary loaders ----

    def _get_en_pos(self) -> EnPosTagger | None:
        if not self._en_pos_checked:
            self._en_pos_checked = True
            pos_path = self.assets_dir / "en_pos.bin.gz"
            if pos_path.is_file():
                self._en_pos = load_en_pos_tagger(str(pos_path.resolve()))
        return self._en_pos

    def _load_en_lexicon(self, key: str) -> tuple[dict, dict[str, str]]:
        d = _load_gz_json(str((self.assets_dir / ASSET_FILES[key]).resolve()))
        multi = {k.lower(): v for k, v in d.items() if " " in k and isinstance(v, str)}
        return d, multi

    def _get_en_dict(self, variety: str | None) -> tuple[dict, dict[str, str]]:
        if variety in ("en-GB", "en-AU"):
            if self._en_gb is None or self._en_gb_multi is None:
                self._en_gb, self._en_gb_multi = self._load_en_lexicon("en_gb")
            return self._en_gb, self._en_gb_multi
        if self._en_us is None or self._en_us_multi is None:
            self._en_us, self._en_us_multi = self._load_en_lexicon("en_us")
        return self._en_us, self._en_us_multi

    def _get_fr_dict(self) -> dict[str, str]:
        if self._fr_ipa is None:
            self._fr_ipa = _load_gz_json(str((self.assets_dir / ASSET_FILES["fr_ipa"]).resolve()))
        return self._fr_ipa

    def _get_ru_dict(self) -> dict[str, int]:
        if self._ru_stress is None:
            self._ru_stress = _load_gz_json(str((self.assets_dir / ASSET_FILES["ru_stress"]).resolve()))
        return self._ru_stress

    def _get_zh_phrases(self) -> dict[str, str]:
        if self._zh_phrases is None:
            self._zh_phrases = _load_gz_json(str((self.assets_dir / ASSET_FILES["zh_phrases"]).resolve()))
            self._zh_max_len = max((len(k) for k in self._zh_phrases), default=5)
        return self._zh_phrases

    # ---- Low-level BPE literal helper ----

    def _literal(self, text: str) -> list[int]:
        if not text:
            return []
        parts = re.split("(<)", text) if _RESERVED_RE.search(text) else [text]
        return [
            i
            for part in parts
            if part
            for i in self.tokenizer.encode(part, add_special_tokens=False).ids
        ]

    # ---- English phonetic routing ----

    def _has_resolvable_en_heteronym(self, word: str, lex: dict) -> bool:
        val = lex.get(word)
        low = word.lower()
        entry = val if val is not None else (lex.get(low) if low != word else None)
        if entry is not None:
            return isinstance(entry, dict) and is_resolvable_heteronym(entry)
        if low.endswith("'s") and len(low) > 2:
            return self._has_resolvable_en_heteronym(word[:-2], lex)
        for suf in ("'ll", "'d", "'ve"):
            if low.endswith(suf) and len(low) > len(suf):
                return self._has_resolvable_en_heteronym(word[: -len(suf)], lex)
        if "-" in word:
            parts = word.split("-")
            if all(parts):
                return any(self._has_resolvable_en_heteronym(p, lex) for p in parts)
        return False

    def _lookup_en_word(
        self,
        word: str,
        lex: dict,
        pos_tag: str | None = None,
        next_word: str | None = None,
    ) -> str | None:
        """Return Misaki IPA string for English word (with POS heteronym disambiguation), or None."""
        # 1. Check exact case first (important for NASA, NATO, Polish, AA, I've).
        val = lex.get(word)
        low = word.lower()
        entry = val if val is not None else (lex.get(low) if low != word else None)

        if isinstance(entry, str):
            return entry
        if isinstance(entry, dict):
            if pos_tag is None:
                return None
            return resolve_en_heteronym(word, entry, pos_tag, next_word)

        # 2. Possessive 's rule (e.g., colonel's, Worcestershire's).
        if low.endswith("'s") and len(low) > 2:
            stem = word[:-2]
            stem_ipa = self._lookup_en_word(stem, lex, pos_tag, None)
            if stem_ipa is not None:
                return stem_ipa + _en_plural_or_possessive_suffix(stem_ipa)
            return None

        # 3. Common contractions fallback if not directly listed.
        for suf, phone in (("'ll", "l"), ("'d", "d"), ("'ve", "v")):
            if low.endswith(suf) and len(low) > len(suf):
                stem_ipa = self._lookup_en_word(word[: -len(suf)], lex, pos_tag, None)
                if stem_ipa is not None:
                    return stem_ipa + phone
                return None

        # 5. Hyphenated compounds (e.g., twenty-five, eighty-two, well-read).
        if "-" in word:
            parts = word.split("-")
            if all(parts):
                sub_ipas = [self._lookup_en_word(p, lex, pos_tag, None) for p in parts]
                if all(s is not None for s in sub_ipas):
                    return " ".join(sub_ipas)  # type: ignore[arg-type]
        return None

    def _ipa_syms_to_ids(self, syms, valid_set: frozenset[str], prefix: str) -> list[int]:
        ids: list[int] = []
        space_ids: list[int] | None = None
        for sym in syms:
            if sym == " ":
                if space_ids is None:
                    space_ids = self._literal(" ")
                ids.extend(space_ids)
            elif sym in valid_set:
                ids.append(self.units[f"<{prefix}:{sym}>"])
        return ids

    def _parse_inline_override(
        self,
        tok: str,
        canonicalize: Callable[[str], list[str]],
        valid_set: frozenset[str],
        prefix: str,
    ) -> tuple[str, list[int] | None, bool] | None:
        m = _OVERRIDE_PARSE_RE.match(tok)
        if not m:
            return None
        syms = canonicalize(m.group(2))
        ids = self._ipa_syms_to_ids(syms, valid_set, prefix) if syms else None
        return m.group(1), ids, False

    def _encode_en_chunks(
        self,
        text: str,
        *,
        variety: str | None = None,
        allow_overrides: bool = False,
        word_drop_prob: float = 0.0,
        sent_drop_prob: float = 0.0,
        rng: random.Random | None = None,
    ) -> list[tuple[list[int], list[int], bool]]:
        """Return per-chunk `(phon_ids, raw_ids, is_droppable)` for EN text.

        Preserves every whitespace and punctuation character verbatim.
        """
        rand = rng if rng is not None else random
        lex, multi = self._get_en_dict(variety)
        norm = normalize_text(
            text,
            "en",
            en_known_words=lex,
            variety=variety,
            preserve_overrides=allow_overrides,
        )
        if not norm:
            return []
        if sent_drop_prob > 0.0 and rand.random() < sent_drop_prob:
            raw_ids = self._literal(norm)
            return [(raw_ids, raw_ids, False)]

        tokens = _EN_ITEM_RE.findall(norm)
        n = len(tokens)

        # Lazy POS tagging: ONLY run when `en_pos.bin.gz` is present AND at least one
        # word in the sentence has a POS-resolvable heteronym entry (0.00 ms otherwise).
        pos_tags: list[str] | None = None
        item_to_pos: list[int | None] = []
        tagger = self._get_en_pos()
        if tagger is not None and any(
            tok[0].isalpha() and self._has_resolvable_en_heteronym(tok, lex) for tok in tokens
        ):
            pos_tokens: list[str] = []
            item_to_pos = [None] * n
            for idx, tok in enumerate(tokens):
                if allow_overrides and tok.startswith("["):
                    m = _OVERRIDE_PARSE_RE.match(tok)
                    if m:
                        pos_tokens.append(m.group(1))
                        continue
                if tok[0].isalpha():
                    item_to_pos[idx] = len(pos_tokens)
                    pos_tokens.append(tok)
                else:
                    for ch in tok:
                        if not ch.isspace():
                            pos_tokens.append(ch)
            pos_tags = tagger.tag(pos_tokens)

        chunks: list[tuple[str, list[int] | None, bool]] = []
        # Each entry: (raw_text, phon_ids_or_None, is_droppable)
        i = 0
        while i < n:
            tok = tokens[i]
            # Inline override [word](/ipa/)
            if allow_overrides and tok.startswith("["):
                override = self._parse_inline_override(tok, _canonicalize_en_ipa, EN_IPA_SET, "en")
                if override is not None:
                    chunks.append(override)
                    i += 1
                    continue
            # Check multi-word idioms (3 words, then 2 words) when separated by single space.
            if tok[0].isalpha():
                matched_multi = False
                for k_words in (3, 2):
                    end_idx = i + 2 * k_words - 1
                    if end_idx <= n:
                        span_toks = tokens[i:end_idx]
                        if all(
                            span_toks[j] == " " for j in range(1, len(span_toks), 2)
                        ) and all(
                            span_toks[j][0].isalpha() for j in range(0, len(span_toks), 2)
                        ):
                            phrase = "".join(span_toks)
                            ipa = multi.get(phrase.lower())
                            if ipa:
                                dropped = word_drop_prob > 0.0 and rand.random() < word_drop_prob
                                chunks.append(
                                    (
                                        phrase,
                                        None if dropped else self._ipa_syms_to_ids(ipa, EN_IPA_SET, "en"),
                                        True,
                                    )
                                )
                                i = end_idx
                                matched_multi = True
                                break
                if matched_multi:
                    continue

                pos_idx = item_to_pos[i] if pos_tags is not None else None
                pos_tag = pos_tags[pos_idx] if (pos_tags is not None and pos_idx is not None) else None
                next_word = (
                    tokens[i + 2]
                    if (i + 2 < n and tokens[i + 1].isspace() and tokens[i + 2][0].isalpha())
                    else None
                )
                ipa = self._lookup_en_word(tok, lex, pos_tag, next_word)
                if ipa:
                    dropped = word_drop_prob > 0.0 and rand.random() < word_drop_prob
                    chunks.append(
                        (
                            tok,
                            None if dropped else self._ipa_syms_to_ids(ipa, EN_IPA_SET, "en"),
                            True,
                        )
                    )
                else:
                    chunks.append((tok, None, False))
            else:
                chunks.append((tok, None, False))
            i += 1

        return self._pack_chunks(chunks)

    # ---- French phonetic routing ----

    def _lookup_fr_word(self, word: str, lex: dict[str, str]) -> list[str] | None:
        """Return list of FR_IPA_SET symbols for unambiguous French word, or None."""
        # Exact-case lookup for single letters so uppercase initialisms ("S N C F") emit
        # French letter names while lowercase 'y' emits /i/ and stray lowercase letters skip.
        if len(word) == 1:
            ipa = lex.get(word)
            return _split_fr_ipa_symbols(ipa) if ipa else None

        low = word.lower()
        # Liaison triggers & homographs stay raw BPE for Prefix-LM disambiguation.
        if low in _FR_SKIP:
            return None
        # Direct lookup first.
        ipa = lex.get(low)
        if ipa:
            return _split_fr_ipa_symbols(ipa)

        # Elision splitting (l', d', j', n', s', c', t', m', qu', jusqu', etc.).
        for prefix, pref_ipa in _FR_ELISIONS:
            if low.startswith(prefix) and len(low) > len(prefix):
                stem = low[len(prefix) :]
                if stem in _FR_SKIP:
                    return None
                stem_ipa = lex.get(stem)
                if stem_ipa:
                    return _split_fr_ipa_symbols(pref_ipa) + _split_fr_ipa_symbols(stem_ipa)
                return None

        # Hyphenated French compounds (e.g., trente-sept, peut-être, a-t-il, va-t-elle).
        if "-" in low:
            parts = low.split("-")
            if all(parts) and not any(p in _FR_SKIP for p in parts):
                sub: list[list[str] | None] = []
                for idx, p in enumerate(parts):
                    # Euphonic '-t-' in inverted questions (a-t-il, va-t-elle, parle-t-on) -> /t/
                    if (
                        p == "t"
                        and 0 < idx < len(parts) - 1
                        and parts[idx + 1] in _FR_EUPHONIC_T_FOLLOWERS
                    ):
                        sub.append(["t"])
                    else:
                        sub.append(self._lookup_fr_word(p, lex))
                if all(s is not None for s in sub):
                    out: list[str] = []
                    for idx, s in enumerate(sub):
                        if idx > 0:
                            out.append(" ")
                        out.extend(s)  # type: ignore[arg-type]
                    return out
        return None

    def _encode_fr_chunks(
        self,
        text: str,
        *,
        allow_overrides: bool = False,
        word_drop_prob: float = 0.0,
        sent_drop_prob: float = 0.0,
        rng: random.Random | None = None,
    ) -> list[tuple[list[int], list[int], bool]]:
        rand = rng if rng is not None else random
        lex = self._get_fr_dict()
        norm = normalize_text(text, "fr", preserve_overrides=allow_overrides)
        if not norm:
            return []
        if sent_drop_prob > 0.0 and rand.random() < sent_drop_prob:
            raw_ids = self._literal(norm)
            return [(raw_ids, raw_ids, False)]

        tokens = _FR_ITEM_RE.findall(norm)
        chunks: list[tuple[str, list[int] | None, bool]] = []
        for tok in tokens:
            if allow_overrides and tok.startswith("["):
                override = self._parse_inline_override(tok, _canonicalize_fr_ipa, FR_IPA_SET, "fr")
                if override is not None:
                    chunks.append(override)
                    continue
            if tok[0].isalpha():
                syms = self._lookup_fr_word(tok, lex)
                if syms:
                    dropped = word_drop_prob > 0.0 and rand.random() < word_drop_prob
                    chunks.append(
                        (
                            tok,
                            None if dropped else self._ipa_syms_to_ids(syms, FR_IPA_SET, "fr"),
                            True,
                        )
                    )
                    continue
            chunks.append((tok, None, False))
        return self._pack_chunks(chunks)

    # ---- Russian lexical stress marking ----

    def apply_russian_stress(
        self,
        text: str,
        *,
        word_drop_prob: float = 0.0,
        sent_drop_prob: float = 0.0,
        rng: random.Random | None = None,
    ) -> str:
        """Insert acute stress (U+0301) on unambiguous Russian words (preserving case)."""
        rand = rng if rng is not None else random
        if sent_drop_prob > 0.0 and rand.random() < sent_drop_prob:
            return text
        stress_dict = self._get_ru_dict()
        out: list[str] = []
        for m in _RU_WORD_RE.finditer(text):
            word = m.group(1)
            if word is None:
                out.append(m.group(2))
                continue
            if "\u0301" in word or "ё" in word.lower():
                out.append(word)
                continue
            idx = stress_dict.get(word.lower())
            if idx is not None and 0 <= idx < len(word):
                if word_drop_prob > 0.0 and rand.random() < word_drop_prob:
                    out.append(word)
                else:
                    out.append(word[: idx + 1] + "\u0301" + word[idx + 1 :])
            else:
                out.append(word)
        return "".join(out)

    def _encode_ru_chunks(
        self,
        text: str,
        *,
        word_drop_prob: float = 0.0,
        sent_drop_prob: float = 0.0,
        rng: random.Random | None = None,
    ) -> list[tuple[list[int], list[int], bool]]:
        """Return per-word `(stressed_ids, unstressed_ids, is_droppable)` for RU."""
        rand = rng if rng is not None else random
        norm = normalize_text(text, "ru")
        if not norm:
            return []
        if sent_drop_prob > 0.0 and rand.random() < sent_drop_prob:
            raw_ids = self._literal(norm)
            return [(raw_ids, raw_ids, False)]
        stress_dict = self._get_ru_dict()
        # Attach leading space to each Russian word so BPE word-initial 'Ġ' merges cleanly!
        pieces = re.findall(r"(?: ?[А-Яа-яЁё]+(?:\u0301[А-Яа-яЁё]*)*)|(?:[^А-Яа-яЁё]+)", norm)
        out: list[tuple[list[int], list[int], bool]] = []
        for piece in pieces:
            lead = " " if piece.startswith(" ") else ""
            word = piece[1:] if lead else piece
            if word and word[0].isalpha() and "\u0301" not in word and "ё" not in word.lower():
                idx = stress_dict.get(word.lower())
                if idx is not None and 0 <= idx < len(word):
                    stressed = lead + word[: idx + 1] + "\u0301" + word[idx + 1 :]
                    raw_ids = self._literal(piece)
                    if word_drop_prob > 0.0 and rand.random() < word_drop_prob:
                        out.append((raw_ids, raw_ids, True))
                    else:
                        out.append((self._literal(stressed), raw_ids, True))
                    continue
            raw_ids = self._literal(piece)
            out.append((raw_ids, raw_ids, False))
        return out

    def _pack_chunks(
        self, chunks: list[tuple[str, list[int] | None, bool]]
    ) -> list[tuple[list[int], list[int], bool]]:
        """Coalesce adjacent literal pieces while preserving per-word raw/phon pairs."""
        # Attach a single preceding space to a droppable phonetic word's raw_ids so
        # swapping phon -> raw yields natural ByteLevel BPE ('Ġword') with zero space bugs!
        packed: list[tuple[list[int], list[int], bool]] = []
        lit_buf: list[str] = []

        def flush_lit() -> None:
            if lit_buf:
                ids = self._literal("".join(lit_buf))
                if ids:
                    packed.append((ids, ids, False))
                lit_buf.clear()

        for raw_txt, phon_ids, droppable in chunks:
            if phon_ids is None:
                lit_buf.append(raw_txt)
            else:
                # If lit_buf ends with a single space, attach that space to this word's chunk:
                # phon_ids = literal(" ") + phon_ids; raw_ids = literal(" " + raw_txt)
                if lit_buf and lit_buf[-1].endswith(" "):
                    if lit_buf[-1] == " ":
                        lit_buf.pop()
                    else:
                        lit_buf[-1] = lit_buf[-1][:-1]
                    flush_lit()
                    p_ids = self._literal(" ") + phon_ids
                    r_ids = self._literal(" " + raw_txt)
                else:
                    flush_lit()
                    p_ids = phon_ids
                    r_ids = self._literal(raw_txt)
                packed.append((p_ids, r_ids, droppable))
        flush_lit()
        return packed

    # ---- Mandarin lightweight phrase-segmented pypinyin + offline g2pW ----

    _ZH_SINGLE_OVERRIDES: dict[str, str] = {
        "谁": "shei2",
        "长": "chang2",
        "得": "de5",
        "脏": "zang1",
        "似": "si4",
        "切": "qie1",
        "弹": "tan2",
        "嚼": "jiao2",
    }
    _ZH_EXTRA_PHRASES: dict[str, list[str]] = {
        "没还": ["mei2", "huan2"],
        "还鞘": ["huan2", "qiao4"],
        "还我": ["huan2", "wo3"],
        "还你": ["huan2", "ni3"],
        "还他": ["huan2", "ta1"],
        "还她": ["huan2", "ta1"],
        "白切": ["bai2", "qie1"],
        "弹吉他": ["tan2", "ji2", "ta1"],
    }

    def _zh_phrase_segment(self, span: str) -> list[str]:
        """Forward Maximum Matching segmentation using bundled zh_phrases + pypinyin fallback."""
        from pypinyin import Style, lazy_pinyin
        from pypinyin.constants import PHRASES_DICT

        phrases = self._get_zh_phrases()
        max_len = self._zh_max_len
        out: list[str] = []
        i = 0
        n = len(span)
        unmatched_start = -1

        def flush_unmatched(end: int) -> None:
            nonlocal unmatched_start
            if unmatched_start >= 0:
                sub = span[unmatched_start:end]
                k = 0
                m = len(sub)
                while k < m:
                    hit = None
                    for j in range(min(m, k + 4), k + 1, -1):
                        cand = sub[k:j]
                        if cand in self._ZH_EXTRA_PHRASES:
                            hit = (j, self._ZH_EXTRA_PHRASES[cand])
                            break
                        if cand in PHRASES_DICT:
                            py_list = lazy_pinyin(
                                cand,
                                style=Style.TONE3,
                                neutral_tone_with_five=True,
                                errors=lambda s: list(s),
                            )
                            if len(py_list) == j - k:
                                hit = (j, py_list)
                                break
                    if hit is not None:
                        j, py_list = hit
                        out.extend(py_list)
                        k = j
                    else:
                        ch = sub[k]
                        ov = self._ZH_SINGLE_OVERRIDES.get(ch)
                        if ov is not None:
                            out.append(ov)
                        else:
                            out.extend(
                                lazy_pinyin(
                                    ch,
                                    style=Style.TONE3,
                                    neutral_tone_with_five=True,
                                    errors=lambda s: list(s),
                                )
                            )
                        k += 1
                unmatched_start = -1

        while i < n:
            matched = None
            upper = min(max_len, n - i)
            for length in range(upper, 1, -1):
                cand = span[i : i + length]
                py = phrases.get(cand)
                if py is not None:
                    matched = (length, py)
                    break
            if matched is not None:
                flush_unmatched(i)
                length, py = matched
                out.extend(py.split())
                i += length
            else:
                if unmatched_start < 0:
                    unmatched_start = i
                i += 1
        flush_unmatched(n)
        return out

    def _zh_rows(self, spans: list[str]) -> list[list[str | None]]:
        if self.g2p_backend == "pypinyin_phrase":
            return [self._zh_phrase_segment(s) for s in spans]
        if self.g2p_backend == "pypinyin":
            return [[None] * len(s) for s in spans]
        if self._converter is None:
            from g2pw import G2PWConverter

            kwargs: dict[str, object] = {}
            if self.model_dir:
                if not (Path(self.model_dir) / "version").is_file():
                    raise FileNotFoundError(
                        f"Incomplete g2pW model directory: {self.model_dir}"
                    )
                kwargs["model_dir"] = str(self.model_dir)
            if self.tokenizer_dir:
                kwargs["model_source"] = str(self.tokenizer_dir)
            req_device = os.getenv("POKKA_G2PW_DEVICE", "auto").lower()
            if req_device != "cpu":
                try:
                    import onnxruntime as ort
                    import torch

                    if (
                        "CUDAExecutionProvider" in ort.get_available_providers()
                        and torch.cuda.is_available()
                    ):
                        kwargs["use_cuda"] = True
                except Exception:
                    if req_device == "cuda":
                        raise
                if req_device == "cuda" and not kwargs.get("use_cuda"):
                    raise RuntimeError(
                        "POKKA_G2PW_DEVICE=cuda requested, but CUDAExecutionProvider or CUDA GPU is unavailable"
                    )
            self._converter = G2PWConverter(
                style="pinyin", enable_non_tradional_chinese=True, **kwargs
            )
            if req_device == "cuda":
                sess = getattr(self._converter, "session_g2pw", None)
                active = sess.get_providers() if sess is not None else []
                if "CUDAExecutionProvider" not in active:
                    raise RuntimeError(
                        f"POKKA_G2PW_DEVICE=cuda requested, but g2pW fell back to {active}"
                    )
            self._converter.num_workers = 0
            zh_bs = os.getenv("POKKA_G2PW_BATCH_SIZE")
            if zh_bs:
                self._converter.batch_size = int(zh_bs)
        return self._converter(spans)

    def _cjk_reading(self, lang: str, raw: str, reading: str | None) -> list[int]:
        if lang == "zh":
            m = re.fullmatch(
                r"([a-züê]+)([1-5])",
                (reading or "").replace("u:", "ü").replace("v", "ü"),
            )
            units = [f"<zh:{m[1]}>", f"<zh:t{m[2]}>"] if m else []
        elif lang == "yue":
            units = jyutping_tokens(reading)
        else:
            units = _kana_tokens(reading or "")
        return (
            [self.units[u] for u in units]
            if units and all(u in self.units for u in units)
            else self._literal(raw)
        )

    def _japanese(self, span: str) -> list[int]:
        if self.ja_backend == "fugashi":
            import fugashi

            if self._tagger is None:
                self._tagger = fugashi.Tagger()
            return [
                i
                for w in self._tagger(span)
                for i in self._cjk_reading(
                    "ja", w.surface, w.feature.pron or w.feature.kana or w.surface
                )
            ]
        if self.ja_backend == "g2p":
            import pyopenjtalk
            return self._cjk_reading("ja", span, pyopenjtalk.g2p(span, kana=True))
        tokens = openjtalk_tokens(span)
        return [self.units[u] for u in tokens] if all(u in self.units for u in tokens) else self._literal(span)

    def _word_encoder(self, language: str, variety: str | None, allow_overrides: bool):
        """Select the word-level encoder for training spans and dropout."""
        if language == "en":
            return partial(self._encode_en_chunks, variety=variety, allow_overrides=allow_overrides)
        if language == "fr":
            return partial(self._encode_fr_chunks, allow_overrides=allow_overrides)
        if language == "ru":
            return self._encode_ru_chunks
        raise ValueError(f"encode_with_word_spans only supports en/fr/ru, got {language!r}")

    # ---- Public API ----

    def encode_with_word_spans(
        self,
        language: str,
        text: str,
        *,
        variety: str | None = None,
        allow_overrides: bool = False,
    ) -> tuple[list[int], list[int], list[tuple[int, int, bool]]]:
        """Encode EN/FR/RU body (no prefix) returning `(phon_ids, raw_ids, spans)`.

        Each span is `(phon_len, raw_len, is_droppable)`, enabling O(1) exact
        word-level & sentence-level dropout during training without reloading dicts.
        """
        encode = self._word_encoder(language, variety, allow_overrides)
        phon_ids: list[int] = []
        raw_ids: list[int] = []
        spans: list[tuple[int, int, bool]] = []
        for p_ids, r_ids, droppable in encode(text):
            phon_ids.extend(p_ids)
            raw_ids.extend(r_ids)
            spans.append((len(p_ids), len(r_ids), droppable))
        return phon_ids, raw_ids, spans

    def encode_batch(
        self,
        language: str,
        texts: list[str],
        *,
        variety: str | None = None,
        allow_overrides: bool = False,
        batch_size: int = 128,
        word_drop_prob: float = 0.0,
        sent_drop_prob: float = 0.0,
        ar_strip_prob: float = 0.0,
        rng: random.Random | None = None,
    ) -> list[list[int]]:
        """Encode a batch of texts into v5 token IDs prefixed with `<|lang:*|>` (+ optional `<|var:*|>`)."""
        if language == "auto":
            return [
                self.encode(
                    "auto",
                    t,
                    variety=variety,
                    allow_overrides=allow_overrides,
                    word_drop_prob=word_drop_prob,
                    sent_drop_prob=sent_drop_prob,
                    ar_strip_prob=ar_strip_prob,
                    rng=rng,
                )
                for t in texts
            ]
        if language not in self.lang_token_ids or batch_size < 1:
            raise ValueError(f"Invalid language {language!r} or batch size {batch_size}")
        if language == "ar" and variety is None:
            variety = "ar-MSA"
        prefix = [self.lang_token_ids[language]]
        if variety is not None:
            if VARIETY_TO_LANG.get(variety) != language:
                raise ValueError(f"Invalid variety {variety!r} for {language}")
            prefix.append(self.variety_token_ids[variety])

        custom_provider = (
            (language == "ja" and self.ja_backend != "pyopenjtalk")
            or (language == "zh" and self.g2p_backend != "pypinyin_phrase")
            or (language == "ar" and self.ar_diacritizer is not None)
        )
        augment = allow_overrides or word_drop_prob or sent_drop_prob or ar_strip_prob
        if self._native_dir is not None and not custom_provider and not augment:
            self.prepare_native()
            return [self._native.encode(language, text, variety) for text in texts]

        rand = rng if rng is not None else random

        if language in {"en", "fr", "ru"}:
            encode = self._word_encoder(language, variety, allow_overrides)
            out = []
            for text in texts:
                chunks = encode(
                    text, word_drop_prob=word_drop_prob, sent_drop_prob=sent_drop_prob, rng=rand
                )
                ids = prefix.copy()
                for phonemes, _, _ in chunks:
                    ids.extend(phonemes)
                out.append(ids)
            return out

        if language == "ar":
            out = []
            for t in texts:
                norm = normalize_text(t, "ar")
                if variety == "ar-MSA":
                    if (
                        self.ar_diacritizer is not None
                        and norm
                        and not has_arabic_diacritics(norm)
                    ):
                        norm = self.ar_diacritizer(norm)
                    if ar_strip_prob > 0 and has_arabic_diacritics(norm) and rand.random() < ar_strip_prob:
                        norm = strip_arabic_diacritics(norm)
                out.append(prefix + self._literal(norm))
            return out

        if language in CJK_RUNS:
            return self._encode_cjk_batch(language, texts, prefix, allow_overrides, batch_size)

        # Custom tokenizers must keep reserved tags literal.
        return [prefix + self._literal(normalize_text(text, language)) for text in texts]

    def _encode_cjk_batch(
        self, language: str, texts: list[str], prefix: list[int], allow_overrides: bool, batch_size: int
    ) -> list[list[int]]:
        plans = [
            list(
                _cjk_segments(
                    language,
                    normalize_text(t, language, preserve_overrides=allow_overrides),
                    allow_overrides,
                )
            )
            for t in texts
        ]
        spans = [s for plan in plans for kind, s in plan if kind == "zh"]
        rows = (
            row
            for i in range(0, len(spans), batch_size)
            for row in self._zh_rows(spans[i : i + batch_size])
        )
        if language == "yue":
            from ToJyutping import get_jyutping_list

        result: list[list[int]] = []
        for plan in plans:
            ids = prefix.copy()
            for kind, span in plan:
                if kind == "literal":
                    ids.extend(self._literal(span))
                elif kind == "override":
                    ids.extend(self._cjk_reading(language, *span))
                elif kind == "zh":
                    row = next(rows)
                    if None in row:
                        fallback = self._zh_phrase_segment(span)
                        row = [r or f for r, f in zip(row, fallback, strict=True)]
                    for c, reading in zip(span, row, strict=True):
                        ids.extend(self._cjk_reading(kind, c, reading))
                elif kind == "yue":
                    for raw, reading in get_jyutping_list(span):
                        units = [jyutping_tokens(s) for s in (reading or "").split()]
                        if units and all(units):
                            ids.extend(
                                self.units[u] for syllable in units for u in syllable
                            )
                        else:
                            ids.extend(self._literal(raw))
                elif kind == "ja":
                    ids.extend(self._japanese(span))
                else:
                    for c in ud.normalize("NFKD", span):
                        if c in JAMO:
                            ids.append(self.units[f"<ko:{JAMO[c]}:{c}>"])
                        else:
                            ids.extend(self._literal(c))
            result.append(ids)
        return result

    def encode_with_spans(
        self,
        language: str,
        text: str,
        *,
        variety: str | None = None,
    ) -> tuple[list[int], list[WordSpan]]:
        """Encode ``text`` and return ``(token_ids, word_spans)``.

        Each span is ``(word, tok_start, tok_end, char_start, char_end)`` with
        ``text[char_start:char_end] == word``. Words are as written before normalization
        (``$42.50``).
        """
        if language == "auto":
            language = detect_language(text)
            if variety is not None and VARIETY_TO_LANG.get(variety) != language:
                variety = None
        if language == "ar" and variety is None:
            variety = "ar-MSA"
        if language == "ar" and variety == "ar-MSA" and self.ar_diacritizer is not None:
            vocalized = self.ar_diacritizer(text)
        else:
            vocalized = text
        self.prepare_native()
        if self._native is None:
            raise RuntimeError(
                "Word timestamp spans require the native Rust frontend (initialize via PokkaTTS.from_pretrained)"
            )
        ids, words = self._native.encode_with_spans(language, vocalized, variety)
        return ids, words if vocalized == text else _without_added_diacritics(text, vocalized, words)

    def encode(
        self,
        language: str,
        text: str,
        *,
        variety: str | None = None,
        allow_overrides: bool = False,
        word_drop_prob: float = 0.0,
        sent_drop_prob: float = 0.0,
        ar_strip_prob: float = 0.0,
        rng: random.Random | None = None,
    ) -> list[int]:
        if language == "auto":
            language = detect_language(text)
            if variety is not None and VARIETY_TO_LANG.get(variety) != language:
                variety = None
        return self.encode_batch(
            language,
            [text],
            variety=variety,
            allow_overrides=allow_overrides,
            word_drop_prob=word_drop_prob,
            sent_drop_prob=sent_drop_prob,
            ar_strip_prob=ar_strip_prob,
            rng=rng,
        )[0]


__all__ = [
    "ARABIC_OPTIONAL_DIACRITICS_RE",
    "CONTROLS",
    "EN_IPA_SET",
    "EN_IPA_SYMBOLS",
    "FR_HOMOGRAPH_SKIP",
    "FR_IPA_SET",
    "FR_IPA_SYMBOLS",
    "FR_LIAISON_SKIP",
    "INVENTORY_VERSION",
    "NORMALIZER_VERSION",
    "RU_STRESSED_VOWELS",
    "PokkaV5Frontend",
    "all_phonetic_tokens",
    "clean_text",
    "detect_language",
    "fullcontext_tokens",
    "has_arabic_diacritics",
    "jyutping_tokens",
    "normalize_text",
    "phonetic_token_inventory",
    "strip_arabic_diacritics",
    "v5_added_phonetic_tokens",
]
