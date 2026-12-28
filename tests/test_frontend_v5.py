"""Comprehensive unit tests for Pokka v5 frontend, normalizer, and 12,160-ID tokenizer."""

from __future__ import annotations

import hashlib
import json
import random
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from tokenizers import Tokenizer

from pokka import constants as C
from pokka.frontend.frontend import (
    CONTROLS,
    FR_LIAISON_SKIP,
    NORMALIZER_VERSION,
    RU_STRESSED_VOWELS,
    PokkaV5Frontend,
    all_phonetic_tokens,
    clean_text,
    detect_language,
    has_arabic_diacritics,
    phonetic_token_inventory,
    strip_arabic_diacritics,
)
from pokka.frontend.normalizer import normalize_text
from pokka.frontend.tokenizer_builder import build_v5_tokenizer


@pytest.fixture(scope="module")
def fe() -> PokkaV5Frontend:
    return PokkaV5Frontend(
        tokenizer_path=C.V5_TOKENIZER_PATH,
        pin_path=C.V5_FRONTEND_PIN_PATH,
        assets_dir=C.V5_ASSETS_DIR,
        verify_pin=True,
    )


def tok_strs(fe: PokkaV5Frontend, lang: str, text: str, **kwargs) -> list[str]:
    ids = fe.encode(lang, text, **kwargs)
    prefix_len = 2 if kwargs.get("variety") is not None else 1
    return [fe.tokenizer.id_to_token(i) for i in ids[prefix_len:]]


def test_vocab_size_and_v4_compatibility(fe: PokkaV5Frontend):
    assert fe.vocab_size == 12160
    assert fe.vocab_size % 64 == 0
    v5_vocab = fe.tokenizer.get_vocab()
    if C.V4_TOKENIZER_PATH.is_file():
        v4_vocab = Tokenizer.from_file(str(C.V4_TOKENIZER_PATH)).get_vocab()
        for token, tid in v4_vocab.items():
            assert v5_vocab[token] == tid, f"v4 token {token!r} shifted ID"
    assert sorted(v5_vocab.values()) == list(range(12160))

    inv = phonetic_token_inventory()
    assert len(inv["en"]) == 50
    assert len(inv["fr"]) == 39
    assert "<en:ˈ>" in inv["en"]
    assert "<en:ˌ>" in inv["en"]
    assert "<en:ɒ>" in inv["en"]
    # Zero cross-lingual token overlap between <en:*> and <fr:*>
    assert set(inv["en"]).isdisjoint(set(inv["fr"]))
    for v in ("en-US", "en-GB", "en-AU", "pt-BR", "pt-PT", "ar-MSA", "ar-EG", "ar-LEV", "ar-GLF", "ar-MAG"):
        assert v in fe.variety_token_ids
    for rv in RU_STRESSED_VOWELS:
        enc = fe.tokenizer.encode(rv, add_special_tokens=False)
        assert len(enc.ids) == 1
        assert fe.tokenizer.decode(enc.ids) == rv


def test_strict_pin_verification(tmp_path: Path):
    assets_copy = tmp_path / "assets"
    shutil.copytree(C.V5_ASSETS_DIR, assets_copy)
    tok_copy = tmp_path / C.V5_TOKENIZER_PATH.name
    pin_copy = tmp_path / C.V5_FRONTEND_PIN_PATH.name
    shutil.copy2(C.V5_TOKENIZER_PATH, tok_copy)
    shutil.copy2(C.V5_FRONTEND_PIN_PATH, pin_copy)

    # Valid pin passes.
    PokkaV5Frontend(tok_copy, pin_copy, assets_dir=assets_copy, verify_pin=True)

    # Bad tokenizer hash fails.
    bad_pin = json.loads(pin_copy.read_text())
    bad_pin["tokenizer_sha256"] = "0" * 64
    pin_copy.write_text(json.dumps(bad_pin))
    with pytest.raises(ValueError, match="Tokenizer SHA-256"):
        PokkaV5Frontend(tok_copy, pin_copy, assets_dir=assets_copy, verify_pin=True)

    # Bad asset hash fails.
    shutil.copy2(C.V5_FRONTEND_PIN_PATH, pin_copy)
    bad_pin = json.loads(pin_copy.read_text())
    bad_pin["asset_sha256"]["en_us"] = "f" * 64
    pin_copy.write_text(json.dumps(bad_pin))
    with pytest.raises(ValueError, match="Asset SHA-256"):
        PokkaV5Frontend(tok_copy, pin_copy, assets_dir=assets_copy, verify_pin=True)

    # Bad normalizer version fails.
    shutil.copy2(C.V5_FRONTEND_PIN_PATH, pin_copy)
    bad_pin = json.loads(pin_copy.read_text())
    bad_pin["normalizer_version"] = "0.0.0"
    pin_copy.write_text(json.dumps(bad_pin))
    with pytest.raises(ValueError, match="Normalizer version"):
        PokkaV5Frontend(tok_copy, pin_copy, assets_dir=assets_copy, verify_pin=True)

    # verify_pin=False bypasses.
    PokkaV5Frontend(tok_copy, pin_copy, assets_dir=assets_copy, verify_pin=False)


def test_hard_english_words_and_possessives(fe: PokkaV5Frontend):
    hard_words = [
        "Worcestershire",
        "quinoa",
        "hors d'oeuvres",
        "hyperbole",
        "synecdoche",
        "colonel's",
        "ophthalmologist",
        "bureaucracy",
        "don't",
        "I've",
    ]
    for w in hard_words:
        toks = tok_strs(fe, "en", w, variety="en-US")
        en_toks = [t for t in toks if t.startswith("<en:")]
        assert len(en_toks) >= 2, f"Expected <en:*> IPA tokens for {w!r}, got {toks}"
        assert not any(t.startswith("<fr:") for t in toks)

    # Verify possessive voicing: colonel's ends in /z/, cat's in /s/, church's in /ɪz/
    assert tok_strs(fe, "en", "colonel's", variety="en-US")[-1] == "<en:z>"
    assert tok_strs(fe, "en", "cat's", variety="en-US")[-1] == "<en:s>"
    assert tok_strs(fe, "en", "church's", variety="en-US")[-2:] == ["<en:ɪ>", "<en:z>"]


def test_english_heteronyms_fall_back_to_raw_bpe(fe: PokkaV5Frontend, tmp_path: Path):
    # 1. Legacy Pokka 1.0 bundles without `en_pos.bin.gz` MUST load cleanly with
    # verify_pin=True and fall back to raw BPE for every heteronym.
    legacy_assets = tmp_path / "assets"
    legacy_assets.mkdir()
    for p in C.V5_ASSETS_DIR.iterdir():
        if p.is_file() and p.name != "en_pos.bin.gz":
            shutil.copy2(p, legacy_assets / p.name)
    tok_copy = tmp_path / C.V5_TOKENIZER_PATH.name
    pin_copy = tmp_path / C.V5_FRONTEND_PIN_PATH.name
    shutil.copy2(C.V5_TOKENIZER_PATH, tok_copy)
    shutil.copy2(C.V5_FRONTEND_PIN_PATH, pin_copy)
    legacy_fe = PokkaV5Frontend(tok_copy, pin_copy, assets_dir=legacy_assets, verify_pin=True)

    for hw in ("read", "lead", "live", "wind", "tear", "bow", "bass", "present", "record"):
        for var in ("en-US", "en-GB"):
            toks = tok_strs(legacy_fe, "en", hw, variety=var)
            assert not any(t.startswith("<en:") for t in toks), (
                f"Legacy bundle without en_pos must skip IPA for {hw!r} ({var}), got {toks}"
            )
            assert legacy_fe.tokenizer.decode(legacy_fe.encode("en", hw, variety=var)[2:]) == hw

    # 2. Even with `en_pos.bin.gz` loaded, non-POS semantic/phonological/weak-strong
    # entries must still fall back to raw BPE for Prefix-LM disambiguation.
    for hw in ("the", "a", "row", "sewer", "have", "will", "this"):
        for var in ("en-US", "en-GB"):
            toks = tok_strs(fe, "en", hw, variety=var)
            assert not any(t.startswith("<en:") for t in toks), (
                f"Non-POS entry {hw!r} ({var}) must skip IPA for Prefix-LM, got {toks}"
            )
            assert fe.tokenizer.decode(fe.encode("en", hw, variety=var)[2:]) == hw


def test_english_normalizer_numbers_acronyms_abbrevs(fe: PokkaV5Frontend):
    lex, _ = fe._get_en_dict("en-US")
    assert normalize_text("$1,482.50", "en", en_known_words=lex) == (
        "one thousand four hundred eighty-two dollars and fifty cents"
    )
    assert normalize_text("37.5%", "en", en_known_words=lex) == "thirty-seven point five percent"
    assert normalize_text("19th", "en", en_known_words=lex) == "nineteenth"
    assert normalize_text("in 2026", "en", en_known_words=lex) == "in twenty twenty-six"
    assert normalize_text("Q3", "en", en_known_words=lex) == "Q three"
    assert normalize_text("FBI", "en", en_known_words=lex) == "F B I"
    assert normalize_text("API", "en", en_known_words=lex) == "A P I"
    assert normalize_text("GPU", "en", en_known_words=lex) == "G P U"
    assert normalize_text("NASA", "en", en_known_words=lex) == "NASA"
    assert normalize_text("NATO", "en", en_known_words=lex) == "NATO"
    assert normalize_text("Dr. Smith lives on Main St.", "en", en_known_words=lex) == (
        "Doctor Smith lives on Main Street."
    )
    assert normalize_text("St. Louis at 120 km/h", "en", en_known_words=lex) == (
        "Saint Louis at one hundred twenty kilometers per hour"
    )
    # Shouted ALL-CAPS utterances must NOT spell out regular words!
    assert normalize_text("STOP RIGHT NOW PLEASE", "en", en_known_words=lex) == (
        "STOP RIGHT NOW PLEASE"
    )
    # Variety-aware negative numbers, signed units/currency/percent, bare degrees, AM/PM, Roman IV, Ph.D.
    assert normalize_text("-42.5°C and -$5.20 at 45° north", "en", en_known_words=lex, variety="en-US") == (
        "negative forty-two point five degrees Celsius and negative five dollars and twenty cents at forty-five degrees north"
    )
    assert normalize_text("-42.5°C and -$5.20", "en", en_known_words=lex, variety="en-GB") == (
        "minus forty-two point five degrees Celsius and minus five dollars and twenty cents"
    )
    assert normalize_text("+3.5% at 8 AM, 5 p.m., 10 a.m., and 8:05 a.m.", "en", en_known_words=lex) == (
        "plus three point five percent at eight A M, five P M, ten A M, and eight oh five A M."
    )
    assert normalize_text("Chapter IV: Ph.D. in LA LA LAND", "en", en_known_words=lex) == (
        "Chapter IV: P H D in LA LA LAND"
    )

    # Weak/strong articles "the" and "a" fall back to raw BPE so Prefix-LM handles prevocalic reduction
    assert not any(t.startswith("<en:") for t in tok_strs(fe, "en", "the", variety="en-US"))
    assert not any(t.startswith("<en:") for t in tok_strs(fe, "en", "a", variety="en-US"))
    # Invalid inline IPA override falls back cleanly to literal word
    bad_ov = tok_strs(fe, "en", "Hello [fake](/xyz/)!", variety="en-US", allow_overrides=True)
    assert fe.tokenizer.decode([fe.tokenizer.token_to_id(t) for t in bad_ov if not t.startswith("<en:")]) == " fake!"

    # NASA stays whole and resolves to IPA (<en:n><en:ˈ><en:æ><en:s><en:ə>), whereas FBI expands!
    nasa_toks = tok_strs(fe, "en", "NASA", variety="en-US")
    assert nasa_toks == ["<en:n>", "<en:ˈ>", "<en:æ>", "<en:s>", "<en:ə>"]

    # Context-gated month/day abbreviations, ranges, and date ordinals (with false-positive guards)
    assert normalize_text("Meeting on Mon, Oct. 15, 2026 at 3:30 PM.", "en", en_known_words=lex) == (
        "Meeting on Monday, October fifteenth, twenty twenty-six at three thirty P M."
    )
    assert normalize_text("Open Mon-Fri, 9am to 5pm; Q4 is Oct–Dec.", "en", en_known_words=lex) == (
        "Open Monday through Friday, nine A M to five P M; Q four is October through December."
    )
    assert normalize_text("The Sun rose while Jan Smith checked 5.9% APR.", "en", en_known_words=lex) == (
        "The Sun rose while Jan Smith checked five point nine percent APR."
    )


def test_english_normalizer_unit_codes(fe: PokkaV5Frontend):
    lex, _ = fe._get_en_dict("en-US")
    assert normalize_text(
        "Dr. Chen scheduled the follow-up at 3:45 PM on Oct. 14, 2026 in Suite 402B.",
        "en",
        en_known_words=lex,
        variety="en-US",
    ) == (
        "Doctor Chen scheduled the follow-up at three forty-five P M on October fourteenth, "
        "twenty twenty-six in Suite four oh two B."
    )
    assert normalize_text("Apt 12A, Room 101A, Gate 14B, Gate B14, No. 402B.", "en", en_known_words=lex) == (
        "Apt twelve A, Room one oh one A, Gate fourteen B, Gate B fourteen, Number four oh two B."
    )
    assert normalize_text(
        "Unit 7B in Building 4A, Floor 5B, Terminal 2E, Section 108C, Lot 42A, Box 19B, Flight 1204B.",
        "en",
        en_known_words=lex,
    ) == (
        "Unit seven B in Building four A, Floor five B, Terminal two E, "
        "Section one oh eight C, Lot forty-two A, Box nineteen B, Flight twelve oh four B."
    )
    # Strict preservation of tech tokens, ordinals, units, parameter counts, currency/quarters
    assert normalize_text("3D 4K 8K 5G 4G MP3 1080p 720p H264", "en", en_known_words=lex) == (
        "three D four K eight K five G four G M P three 1080p 720p H264"
    )
    assert normalize_text("1st 2nd 3rd 4th 21st", "en", en_known_words=lex) == (
        "first second third fourth twenty-first"
    )
    assert normalize_text(
        "100ms 24kHz 3.5kg 50mg 10km 2GB 16MB 48GB",
        "en",
        en_known_words=lex,
    ) == (
        "one hundred milliseconds twenty-four kilohertz three point five kilograms "
        "fifty milligrams ten kilometers two gigabytes sixteen megabytes forty-eight gigabytes"
    )
    assert normalize_text("a 32B parameter model at 10am and 3pm in the 2020s", "en", en_known_words=lex) == (
        "a 32B parameter model at ten A M and three P M in the twenty twenties"
    )
    assert normalize_text("Q3 revenue was $1,482.50, up 37.5%.", "en", en_known_words=lex) == (
        "Q three revenue was one thousand four hundred eighty-two dollars and fifty cents, "
        "up thirty-seven point five percent."
    )
    assert normalize_text("Suite 402BC", "en", en_known_words=lex) == "Suite 402BC"


def test_english_us_vs_gb_and_au(fe: PokkaV5Frontend):
    for word in ("bath", "schedule", "vitamin", "tomato", "aluminium"):
        us = tok_strs(fe, "en", word, variety="en-US")
        gb = tok_strs(fe, "en", word, variety="en-GB")
        au = tok_strs(fe, "en", word, variety="en-AU")
        assert us != gb, f"Expected US vs GB pronunciation difference for {word!r}"
        assert gb == au, f"Expected en-AU to use GB lexicon for {word!r}"
    # Verify UK <en:ɒ> vowel is actively emitted in GB/AU
    hot_gb = tok_strs(fe, "en", "hot", variety="en-GB")
    assert "<en:ɒ>" in hot_gb
    # Verify bath trap-bath split (US æ vs GB ɑː)
    assert "<en:æ>" in tok_strs(fe, "en", "bath", variety="en-US")
    assert "<en:ɑ>" in tok_strs(fe, "en", "bath", variety="en-GB")
    # Verify schedule sk vs ʃ
    assert "<en:ʃ>" in tok_strs(fe, "en", "schedule", variety="en-GB")
    assert "<en:s>" in tok_strs(fe, "en", "schedule", variety="en-US")


def test_english_punctuation_and_inline_override(fe: PokkaV5Frontend):
    toks = tok_strs(fe, "en", "Hello, world!", variety="en-US")
    # Comma, space, and exclamation mark must be preserved around phonemized runs.
    non_ipa = [t for t in toks if not t.startswith("<en:")]
    decoded_punct = fe.tokenizer.decode([fe.tokenizer.token_to_id(t) for t in non_ipa])
    assert "," in decoded_punct and " " in decoded_punct and "!" in decoded_punct

    # Inline override `[read](/riːd/)` bypasses heteronym skip and emits <en:*>
    ov = tok_strs(fe, "en", "I [read](/riːd/) daily.", variety="en-US", allow_overrides=True)
    assert ["<en:ɹ>", "<en:i>", "<en:ː>", "<en:d>"] == [
        t for t in ov if t in {"<en:ɹ>", "<en:i>", "<en:ː>", "<en:d>"}
    ][:4]

    # Rust runtime (`allow_overrides=False` default path) matches Python `allow_overrides=True`
    # bit-for-bit on standard IPA, Misaki shorthand, invalid fallback, and POS heteronym context.
    for sample in (
        "[macOS](/ˌmækoʊˈɛs/)",
        "[macOS](/mˌækOˈɛs/)",
        "I [read](/riːd/) daily.",
        "She read about [macOS](/ˌmækoʊˈɛs/) yesterday.",
        "Hello [fake](/xyz/)!",
    ):
        assert fe.encode("en", sample, variety="en-US") == fe.encode_batch(
            "en", [sample], variety="en-US", allow_overrides=True
        )[0], f"Rust/Python inline IPA mismatch for {sample!r}"
    assert tok_strs(fe, "en", "[macOS](/ˌmækoʊˈɛs/)", variety="en-US") == [
        "<en:ˌ>", "<en:m>", "<en:æ>", "<en:k>", "<en:O>", "<en:ˈ>", "<en:ɛ>", "<en:s>",
    ]


def test_french_elisions_liaison_and_isolation(fe: PokkaV5Frontend):
    # Hard silent-letter French word: monsieur -> m ə s j ø
    monsieur = tok_strs(fe, "fr", "monsieur")
    assert monsieur == ["<fr:m>", "<fr:ə>", "<fr:s>", "<fr:j>", "<fr:ø>"]
    assert not any(t.startswith("<en:") for t in monsieur)

    # Elision splitting: l'averse -> <fr:l> + <fr:a><fr:v><fr:ɛ><fr:ʁ><fr:s>
    averse = tok_strs(fe, "fr", "l'averse")
    assert averse == ["<fr:l>", "<fr:a>", "<fr:v>", "<fr:ɛ>", "<fr:ʁ>", "<fr:s>"]

    # Liaison trigger skip: "les arcades" -> "les" raw BPE, "arcades" <fr:*>
    les_arc = tok_strs(fe, "fr", "les arcades")
    assert not les_arc[0].startswith("<fr:"), f"'les' must stay raw BPE, got {les_arc}"
    assert any(t.startswith("<fr:") for t in les_arc), f"'arcades' must be phonemized, got {les_arc}"
    # Verify nasal vowel atomic token in "temps" -> <fr:t><fr:ɑ̃>
    assert tok_strs(fe, "fr", "temps") == ["<fr:t>", "<fr:ɑ\u0303>"]

    # French inline override (both Python and default Rust runtime)
    ov_fr = tok_strs(fe, "fr", "[chat](/ʃa/)", allow_overrides=True)
    assert ov_fr == ["<fr:ʃ>", "<fr:a>"]
    for sample in ("[chat](/ʃa/)", "Bonjour [maison](/mɛzɔ̃/)!", "[fake](/xyz/)"):
        assert fe.encode("fr", sample) == fe.encode_batch(
            "fr", [sample], allow_overrides=True
        )[0], f"Rust/Python FR inline IPA mismatch for {sample!r}"

    # Regression checks for real-corpus French bugs:
    # 1. Pronoun 'y' ("il y a", "j'y") -> /i/, NEVER /igʁɛk/!
    assert tok_strs(fe, "fr", "y") == ["<fr:i>"]
    assert tok_strs(fe, "fr", "j'y") == ["<fr:ʒ>", "<fr:i>"]
    # 2. Euphonic '-t-' ("a-t-il", "va-t-elle") -> /t/, NEVER letter name /te/!
    atil = tok_strs(fe, "fr", "a-t-il")
    assert atil == ["<fr:a>", "Ġ", "<fr:t>", "Ġ", "<fr:i>", "<fr:l>"]
    # 3. French homographs stay raw BPE for Prefix-LM disambiguation
    for hw in ("fils", "couvent", "président", "soit", "sens", "fier"):
        assert not any(t.startswith("<fr:") for t in tok_strs(fe, "fr", hw)), f"FR homograph {hw!r} should skip IPA"
    # 4. French space-thousands, 24h times, n°, and natural currency cents
    assert normalize_text("elle vaut 30 000 euros et 1 010 €", "fr") == (
        "elle vaut trente mille euros et mille dix euros"
    )
    assert normalize_text("49,90 € à 10h15 ou 22h, n° 5", "fr") == (
        "quarante-neuf euros quatre-vingt-dix à dix heures quinze ou vingt-deux heures, numéro cinq"
    )
    # 5. Spelled-out French initialisms still use uppercase letter names
    sncf = tok_strs(fe, "fr", "SNCF")
    assert sncf == ["<fr:ɛ>", "<fr:s>", "Ġ", "<fr:ɛ>", "<fr:n>", "Ġ", "<fr:s>", "<fr:e>", "Ġ", "<fr:ɛ>", "<fr:f>"]


def test_russian_stress_and_homographs(fe: PokkaV5Frontend):
    stressed = fe.apply_russian_stress("Привет, Москва! Молоко и вода.")
    assert "Приве\u0301т" in stressed
    assert "Москва\u0301" in stressed
    assert "Молоко\u0301" in stressed
    assert "вода\u0301" in stressed

    # Homographs must stay unstressed for Prefix-LM disambiguation!
    homo = fe.apply_russian_stress("На двери висит замок, а рядом дорога и мука.")
    for hw in ("замок", "дорога", "мука"):
        assert hw in homo and (hw[0] + "\u0301") not in homo

    # Verify atomic stressed vowel token is emitted and roundtrips cleanly.
    ids = fe.encode("ru", "молоко")[1:]
    assert fe.tokenizer.decode(ids) == "молоко\u0301"
    assert fe.tokenizer.token_to_id("о\u0301") in ids


def test_arabic_msa_vs_dialects_and_dropout(fe: PokkaV5Frontend):
    gold_msa = "السَّلَامُ عَلَيْكُمْ"
    assert has_arabic_diacritics(gold_msa)
    ids_msa = fe.encode("ar", gold_msa, variety="ar-MSA")
    assert ids_msa[:2] == [fe.lang_token_ids["ar"], fe.variety_token_ids["ar-MSA"]]
    assert fe.tokenizer.decode(ids_msa[2:]) == gold_msa

    # 100% strip dropout removes optional diacritics for ar-MSA
    ids_stripped = fe.encode("ar", gold_msa, variety="ar-MSA", ar_strip_prob=1.0)
    assert fe.tokenizer.decode(ids_stripped[2:]) == strip_arabic_diacritics(gold_msa)

    # Plain lang="ar" with variety=None defaults to ar-MSA in both Python and Rust
    ids_default = fe.encode("ar", gold_msa)
    assert ids_default == ids_msa

    # Optional CATT hook runs ONLY on unvocalized ar-MSA (incl. default variety=None), NEVER on dialects!
    catt_mock = Mock(return_value="السَّلَامُ")
    fe_catt = PokkaV5Frontend(
        C.V5_TOKENIZER_PATH,
        C.V5_FRONTEND_PIN_PATH,
        assets_dir=C.V5_ASSETS_DIR,
        ar_diacritizer=catt_mock,
    )
    fe_catt.encode("ar", "السلام", variety="ar-MSA")
    catt_mock.assert_called_once_with("السلام")

    catt_mock.reset_mock()
    ids_default_catt = fe_catt.encode("ar", "السلام")
    catt_mock.assert_called_once_with("السلام")
    assert ids_default_catt[:2] == [fe.lang_token_ids["ar"], fe.variety_token_ids["ar-MSA"]]

    # User-supplied diacritics pass through untouched
    catt_mock.reset_mock()
    fe_catt.encode("ar", gold_msa)
    catt_mock.assert_not_called()

    catt_mock.reset_mock()
    for dial in ("ar-EG", "ar-LEV", "ar-GLF", "ar-MAG"):
        fe_catt.encode("ar", "ازيك عامل ايه", variety=dial)
    catt_mock.assert_not_called()


def test_mandarin_polyphones_lightweight_and_g2pw_mock(fe: PokkaV5Frontend, monkeypatch, tmp_path):
    sentence = "银行行长走过人行道，看见两行整齐的自行车。"
    toks = tok_strs(fe, "zh", sentence)
    # Extract (pinyin, tone) pairs for all Han characters in order
    pairs = []
    i = 0
    while i < len(toks):
        if toks[i].startswith("<zh:") and not toks[i].startswith("<zh:t"):
            pairs.append(toks[i][4:-1] + toks[i + 1][5:-1])
            i += 2
        else:
            i += 1
    assert pairs == [
        "yin2", "hang2", "hang2", "zhang3",  # 银行行长
        "zou3", "guo4",                        # 走过
        "ren2", "xing2", "dao4",               # 人行道
        "kan4", "jian4",                       # 看见
        "liang3", "hang2",                     # 两行
        "zheng3", "qi2", "de5",                # 整齐的
        "zi4", "xing2", "che1",                # 自行车
    ], f"Polyphone mismatch: {pairs}"

    # Audit regression: code-switched English "Taipei 101" must NOT turn into "Taipei 一百零一"
    cs_norm = normalize_text("So, it's not as tall as Taipei 101, 高度435公尺。", "zh")
    assert "Taipei 101" in cs_norm and "四百三十五公尺" in cs_norm
    # Leading-zero codes read digit-by-digit and year ranges read cleanly
    assert normalize_text("2020-2025年代码042122", "zh") == "二零二零到二零二五年代码零四二一二二"

    # Verify g2pw backend path still works for offline RC training tokenization
    model = tmp_path / "model"
    model.mkdir()
    (model / "version").touch()
    converter = Mock(return_value=[["shan4", None, "fang1"]])
    factory = Mock(return_value=converter)
    monkeypatch.setitem(sys.modules, "g2pw", SimpleNamespace(G2PWConverter=factory))
    fe_g2pw = PokkaV5Frontend(
        C.V5_TOKENIZER_PATH,
        C.V5_FRONTEND_PIN_PATH,
        assets_dir=C.V5_ASSETS_DIR,
        g2p_backend="g2pw",
        g2pw_model_dir=str(model),
        g2pw_tokenizer_dir=str(tmp_path),
    )
    out = tok_strs(fe_g2pw, "zh", "单田芳")
    assert out == ["<zh:shan>", "<zh:t4>", "<zh:tian>", "<zh:t2>", "<zh:fang>", "<zh:t1>"]


def test_zh_and_yue_frontend_upgrades_and_parity(fe: PokkaV5Frontend):
    # Mandarin spoken defaults (谁/长/得/脏/似/切/弹/嚼) + compounds + Rust/Python parity
    def zh_pairs(text: str, *, force_python: bool = False) -> list[str]:
        if force_python:
            saved_native = fe._native_dir
            fe._native_dir = None
            try:
                toks = tok_strs(fe, "zh", text)
            finally:
                fe._native_dir = saved_native
        else:
            toks = tok_strs(fe, "zh", text)
        pairs, i = [], 0
        while i < len(toks):
            if (
                toks[i].startswith("<zh:")
                and i + 1 < len(toks)
                and len(toks[i + 1]) == 7
                and toks[i + 1].startswith("<zh:t")
                and toks[i + 1][5].isdigit()
            ):
                pairs.append(toks[i][4:-1] + toks[i + 1][5:-1])
                i += 2
            else:
                i += 1
        return pairs

    for sent, expected_sub in [
        ("我的头发很长", ["hen3", "chang2"]),
        ("动作练得特别狠", ["lian4", "de5"]),
        ("这是谁白切的", ["shei2", "bai2", "qie1"]),
        ("重新还鞘", ["chong2", "xin1", "huan2", "qiao4"]),
        ("弹吉他", ["tan2", "ji2", "ta1"]),
    ]:
        rust_p = zh_pairs(sent, force_python=False)
        py_p = zh_pairs(sent, force_python=True)
        assert rust_p == py_p, f"Rust/Python mismatch on {sent!r}: {rust_p} vs {py_p}"
        for tok in expected_sub:
            assert tok in rust_p, f"Expected {tok!r} in {rust_p} for {sent!r}"

    # Expanded Mandarin normalizer
    assert normalize_text("2026/05/12 14:30，-5°C，¥1,200，占比1/3，我有2个苹果，第2个很大。", "zh") == (
        "二零二六年五月十二日 十四点三十分，零下五摄氏度，一千二百元，占比三分之一，我有两个苹果，第二个很大。"
    )
    # Cantonese normalizer + HK colloquial d->啲 + Latin guard
    assert normalize_text("展覽吸引咗300幾間參展商，包括11個國家，鼓勵員工多d搭車，睇3D電影。", "yue") == (
        "展覽吸引咗三百幾間參展商，包括十一個國家，鼓勵員工多啲搭車，睇3D電影。"
    )
    assert normalize_text("有2個選擇，第2個平d，收HK$1,500，跌-2.5%。", "yue") == (
        "有兩個選擇，第二個平啲，收一千五百港元，跌負百分之二點五。"
    )
    # Language-aware chunking cap prevents Cantonese 8s early-EOS cliff
    from pokka.inference.synthesis import default_max_tokens_per_chunk

    assert default_max_tokens_per_chunk("yue") == 110
    assert default_max_tokens_per_chunk("zh") == 280
    assert default_max_tokens_per_chunk("en") == 280


def test_training_dropout_and_word_spans(fe: PokkaV5Frontend):
    # Full-sentence dropout returns raw BPE (zero <en:*> / <fr:*>, unstressed RU)
    en_raw = tok_strs(fe, "en", "Worcestershire sauce is wonderful.", variety="en-US", sent_drop_prob=1.0)
    assert not any(t.startswith("<en:") for t in en_raw)
    fr_raw = tok_strs(fe, "fr", "Bonjour monsieur, l'averse arrive.", sent_drop_prob=1.0)
    assert not any(t.startswith("<fr:") for t in fr_raw)
    ru_raw = fe.tokenizer.decode(fe.encode("ru", "Привет, молоко!", sent_drop_prob=1.0)[1:])
    assert "\u0301" not in ru_raw

    # Word-level dropout (15%) drops a subset of words over a long sentence
    long_en = " ".join(["Worcestershire", "quinoa", "hyperbole", "synecdoche", "bureaucracy"] * 8)
    toks_drop = tok_strs(
        fe, "en", long_en, variety="en-US", word_drop_prob=0.15, rng=random.Random(42)
    )
    assert any(t.startswith("<en:") for t in toks_drop)
    assert any(not t.startswith("<en:") and t != "Ġ" for t in toks_drop)

    # encode_with_word_spans invariant: sum(phon_len) == len(phon), sum(raw_len) == len(raw)
    for lang, text, var in [
        ("en", "Dr. Smith ate quinoa and hors d'oeuvres in 2026!", "en-US"),
        ("fr", "Bonjour monsieur, les arcades sous l'averse!", None),
        ("ru", "Привет, Москва! Молоко и замок.", None),
    ]:
        phon, raw, spans = fe.encode_with_word_spans(lang, text, variety=var)
        assert sum(p for p, _, _ in spans) == len(phon)
        assert sum(r for _, r, _ in spans) == len(raw)
        assert any(d for _, _, d in spans)
        # Phonetic encoding from spans matches encode() body verbatim!
        body = fe.encode(lang, text, variety=var)[(2 if var else 1) :]
        assert phon == body


def test_transparent_languages_injection_and_auto(fe: PokkaV5Frontend):
    # Ukrainian apostrophe U+02BC and Persian ZWNJ must be preserved untouched
    assert fe.tokenizer.decode(fe.encode("uk", "м\u02bcясо")[1:]) == "м\u02bcясо"
    assert fe.tokenizer.decode(fe.encode("fa", "می\u200cروم")[1:]) == "می\u200cروم"

    # Prompt injection guard for all new <en:*> / <fr:*> / <|var:*|> tokens
    reserved = "<|lang:en|><|var:en-GB|><en:æ><fr:ʁ><zh:dan><|pad|>"
    for lang in ("en", "fr", "ru", "es", "zh"):
        ids = fe.encode(lang, reserved)[1:]
        assert fe.tokenizer.decode(ids) == reserved

    # language="auto" detection sanity
    assert detect_language("The quick brown fox jumps over the lazy dog.") == "en"
    assert detect_language("Bonjour, les amis sont dans la maison.") == "fr"
    assert detect_language("Привет, как дела в Москве?") == "ru"
    assert detect_language("Привіт, як справи в Києві?") == "uk"
    assert detect_language("银行行长走过人行道") == "zh"
    assert detect_language("廣東話係唔係好好聽") == "yue"
    assert detect_language("雨が降っています") == "ja"
    assert detect_language("안녕하세요 반갑습니다") == "ko"
    assert detect_language("مرحبا بكم في العالم") == "ar"
    auto_ids = fe.encode("auto", "Bonjour, les amis sont dans la maison.")
    assert auto_ids[0] == fe.lang_token_ids["fr"]


def test_multilingual_hard_text_and_czech_normalizer():
    # EN/FR/ES/PT/DE hard-text: dates, phones, codes, versions, URLs/filepaths, currencies, math
    assert normalize_text("Order 48213907 ships on 14/03 and arrives in 3-5 days.", "en") == (
        "Order four eight two one three nine zero seven ships on March fourteenth and arrives in three to five days."
    )
    assert normalize_text("We raised €3.5bn for version 2.4.1.", "en") == (
        "We raised three point five billion euros for version two point four point one."
    )
    assert normalize_text("Le TGV part à 14:30 et coûte 12,50 €.", "fr") == (
        "Le T G V part à quatorze heures trente et coûte douze euros cinquante."
    )
    assert normalize_text("El paquete pesa 2,4 kg y cuesta 12,50 €.", "es") == (
        "El paquete pesa dos coma cuatro kilogramos y cuesta doce euros con cincuenta."
    )
    assert normalize_text("Seu modelo custa R$ 4.999 e o 100º cliente ganha.", "pt") == (
        "Seu modelo custa quatro mil novecentos e noventa e nove reais e o centésimo cliente ganha."
    )
    assert normalize_text("Der Vertrag beginnt am 01.01.2027 bei −12 °C.", "de") == (
        "Der Vertrag beginnt am ersten Januar zweitausendsiebenundzwanzig bei minus zwölf Grad Celsius."
    )
    assert normalize_text("Wählen Sie +49 30 79460018.", "de") == (
        "Wählen Sie plus vier neun, drei null, sieben neun vier sechs null null eins acht."
    )
    # Czech (bgub/pokka#3)
    assert normalize_text("Rohlík za 5,30 Kč, cena 499,-, zisk 3 mil. $.", "cs") == (
        "Rohlík za pět korun třicet, cena čtyři sta devadesát devět korun, zisk tři miliony dolarů."
    )
    assert normalize_text("5% šance, sleva 10–15 %, růst o 1,5 %.", "cs") == (
        "pětiprocentní šance, sleva deset až patnáct procent, růst o jedna celá pět procenta."
    )
    assert normalize_text("Dne 1. 5. 2024 v 8:05, 1,5 l mléka, ½ lžičky soli.", "cs") == (
        "Dne prvního května dva tisíce dvacet čtyři v osm nula pět, jeden a půl litru mléka, půl lžičky soli."
    )
    assert normalize_text("S 5 lidmi, ke 3 domům, 2 + 3 = 5, info@firma.cz.", "cs") == (
        "S pěti lidmi, ke třem domům, dva plus tři se rovná pěti, info zavináč firma tečka cé zet."
    )
    # BEL-505 / PR #914: Unicode superscripts + IT / RU / AR / TH normalizers
    assert normalize_text("数值为1.5×10⁻¹²瓦", "zh") == "数值为一点五乘以十的负十二次方瓦"
    assert normalize_text("10⁻¹²", "en") == "ten to the negative twelve"
    assert normalize_text("Il pacco costa 12,50 € con sconto 50%.", "it") == (
        "Il pacco costa dodici euro e cinquanta con sconto cinquanta per cento."
    )
    assert normalize_text("Цена 199 ₽, скорость 120 км/ч.", "ru") == (
        "Цена сто девяносто девять рублей, скорость сто двадцать километров в час."
    )
    assert normalize_text("٥٠٪ و١٩٩ و10⁻¹²", "ar") == (
        "خمسون بالمئة ومئة وتسعة وتسعون وعشرة أس سالب اثنا عشر"
    )
    assert normalize_text("ราคา 199 บาท ลด 33.3%", "th") == (
        "ราคา หนึ่งร้อยเก้าสิบเก้าบาท ลด สามสิบสามจุดสามเปอร์เซ็นต์"
    )
    # Full 25-language coverage smoke checks (ja, ko, hi, uk, fa, nl, sv, tr, id, vi, pl, bn, ur)
    assert normalize_text("価格は199円、割引50%。", "ja") == "価格は百九十九円、割引五十パーセント。"
    assert normalize_text("가격은 19,900원이고 50% 할인입니다.", "ko") == (
        "가격은 만구천구백 원이고 오십 퍼센트 할인입니다."
    )
    assert normalize_text("३०% और ₹1,25,000", "hi") == "तीस प्रतिशत और एक लाख पच्चीस हज़ार रुपये"
    assert normalize_text("Ціна 199 грн, 50%", "uk") == "Ціна сто дев'яносто дев'ять гривень, п'ятдесят відсотків"
    assert normalize_text("۵۰٪ و ۱۹۹", "fa") == "پنجاه درصد و صد و نود و نه"
    assert normalize_text("22 en €12,50 bij 50%", "nl") == "tweeëntwintig en twaalf euro vijftig bij vijftig procent"
    assert normalize_text("Pris 199 kr, 50%", "sv") == "Pris ett hundra nittionio kronor, femtio procent"
    assert normalize_text("%50 indirim, 199 TL", "tr") == "yüzde elli indirim, yüz doksan dokuz lira"
    assert normalize_text("Harga Rp 1.199, 50%", "id") == "Harga seribu seratus sembilan puluh sembilan rupiah, lima puluh persen"
    assert normalize_text("21, 50% và 199₫", "vi") == "hai mươi mốt, năm mươi phần trăm và một trăm chín mươi chín đồng"
    assert normalize_text("21 zł i 50%", "pl") == "dwadzieścia jeden złotych i pięćdziesiąt procent"
    assert normalize_text("৩০% এবং ৳199", "bn") == "ত্রিশ শতাংশ এবং এক শত নিরানব্বই টাকা"
    assert normalize_text("۵۰٪ اور 199", "ur") == "پچاس فیصد اور ایک سو ننانوے"


def test_spanish_issue6_normalizer_edge_cases():
    # bgub/pokka#6: Spanish time, LatAm/dot numbers, ordinals, symbols, currencies, abbreviations, fractions
    assert (
        normalize_text("La conferencia comienza a las 14:00 horas.", "es")
        == "La conferencia comienza a las catorce horas."
    )
    assert (
        normalize_text("El total es $1,250.50 en efectivo.", "es")
        == "El total es mil doscientos cincuenta dólares con cincuenta en efectivo."
    )
    assert (
        normalize_text("El número pi vale aproximadamente 3.14.", "es")
        == "El número pi vale aproximadamente tres punto catorce."
    )
    assert (
        normalize_text("Vendimos 281,001 boletos esta temporada.", "es")
        == "Vendimos doscientos ochenta y un mil un boletos esta temporada."
    )
    assert (
        normalize_text("Terminó en 1.er lugar y su amigo en 3.er lugar.", "es")
        == "Terminó en primer lugar y su amigo en tercer lugar."
    )
    assert (
        normalize_text("El trayecto toma ≈ 50 minutos en metro.", "es")
        == "El trayecto toma aproximadamente cincuenta minutos en metro."
    )
    assert (
        normalize_text("La tienda A & B abre los sábados.", "es")
        == "La tienda A y B abre los sábados."
    )
    assert normalize_text("Cuesta 281 dólares.", "es") == "Cuesta doscientos ochenta y un dólares."
    assert (
        normalize_text("Cuesta 281001 dólares.", "es")
        == "Cuesta doscientos ochenta y un mil un dólares."
    )
    assert (
        normalize_text("Mi hermana cumple 31 años mañana.", "es")
        == "Mi hermana cumple treinta y un años mañana."
    )
    assert (
        normalize_text("El almuerzo cuesta Bs. 45.50 por persona.", "es")
        == "El almuerzo cuesta cuarenta y cinco bolivianos con cincuenta por persona."
    )
    assert (
        normalize_text("El vuelo despega a las 9:30 a.m. en punto.", "es")
        == "El vuelo despega a las nueve treinta de la mañana en punto."
    )
    assert (
        normalize_text("El trayecto en coche dura unas 3 h.", "es")
        == "El trayecto en coche dura unas tres horas."
    )
    assert (
        normalize_text("La oficina del Lic. Torres queda en la Av. Reforma.", "es")
        == "La oficina del Licenciado Torres queda en la Avenida Reforma."
    )
    assert (
        normalize_text("El paquete llegó ayer desde EE. UU.", "es")
        == "El paquete llegó ayer desde Estados Unidos."
    )
    assert (
        normalize_text("Usa una velocidad de 1/125 s para media Luna.", "es")
        == "Usa una velocidad de uno sobre ciento veinticinco segundos para media Luna."
    )
    assert (
        normalize_text(
            "Empieza con ISO 100, apertura f/8 y velocidad de 1/250 s para Luna llena.", "es"
        )
        == "Empieza con ISO cien, apertura efe ocho y velocidad de uno sobre doscientos cincuenta segundos para Luna llena."
    )
