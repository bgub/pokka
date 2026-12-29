"""Comprehensive English POS heteronym disambiguation & Python/Rust parity tests."""

from __future__ import annotations

import shutil
import time
from pathlib import Path

import pytest

from pokka import constants as C
from pokka._native import Frontend as NativeFrontend
from pokka.frontend import PokkaV5Frontend
from pokka.frontend.pos_tagger import (
    EnPosTagger,
    is_resolvable_heteronym,
    resolve_en_heteronym,
)


@pytest.fixture(scope="module")
def py_fe() -> PokkaV5Frontend:
    return PokkaV5Frontend(
        tokenizer_path=C.V5_TOKENIZER_PATH,
        pin_path=C.V5_FRONTEND_PIN_PATH,
        assets_dir=C.V5_ASSETS_DIR,
        verify_pin=True,
    )


@pytest.fixture(scope="module")
def rs_fe() -> NativeFrontend:
    return NativeFrontend(str(C.V5_DIR))


def _ipa_to_en_tokens(ipa: str) -> list[str]:
    return ["Ġ" if ch == " " else f"<en:{ch}>" for ch in ipa]


def _contains_subseq(seq: list[str], sub: list[str]) -> bool:
    m = len(sub)
    return any(seq[i : i + m] == sub for i in range(len(seq) - m + 1))


# 80+ English heteronym disambiguation cases covering every major Misaki POS class,
# contrast pairs, tense distinctions, case sensitivity, and special-case overrides.
# Tuple: (sentence, target_word, expected_en_us_ipa, expected_en_gb_ipa)
HETERONYM_CASES: list[tuple[str, str, str, str]] = [
    # --- read / reread ---
    (
        "The colonel read a thorough critique of the ballet troupe's debut in Edinburgh and Leicester.",
        "read",
        "ɹˈɛd",
        "ɹˈɛd",
    ),
    ("I read books every morning.", "read", "ɹˈid", "ɹˈiːd"),
    ("Will you read this?", "read", "ɹˈid", "ɹˈiːd"),
    ("She has read the entire report.", "read", "ɹˈɛd", "ɹˈɛd"),
    ("The book was read aloud.", "read", "ɹˈɛd", "ɹˈɛd"),
    ("She read the letter carefully.", "read", "ɹˈɛd", "ɹˈɛd"),
    ("He is a well-read person.", "well-read", "wˈɛl ɹˈɛd", "wˈɛl ɹˈɛd"),
    ("He was well-read.", "well-read", "wˈɛl ɹˈɛd", "wˈɛl ɹˈɛd"),
    ("Please reread the instructions carefully.", "reread", "ɹˌiɹˈid", "ɹiːɹˈiːd"),
    ("He has reread that novel twice.", "reread", "ɹiɹˈɛd", "ɹiːɹˈɛd"),
    # --- used / use ---
    ("He used a hammer.", "used", "jˈuzd", "jˈuːzd"),
    ("She used to live in Paris.", "used", "jˈust", "jˈuːst"),
    ("She used to live in Paris.", "live", "lˈɪv", "lˈɪv"),
    ("We used to walk along the river.", "used", "jˈust", "jˈuːst"),
    ("They used three gallons of paint.", "used", "jˈuzd", "jˈuːzd"),
    ("It is of no use arguing.", "use", "jˈus", "jˈuːs"),
    ("You can use it tomorrow.", "use", "jˈuz", "jˈuːz"),
    # --- live ---
    ("We attended a live concert.", "live", "lˈIv", "lˈIv"),
    ("They live nearby.", "live", "lˈɪv", "lˈɪv"),
    ("We watched the live broadcast.", "live", "lˈIv", "lˈIv"),
    # --- close ---
    ("Please close the door.", "close", "klˈOz", "klˈQz"),
    ("Stay close to the wall.", "close", "klˈOs", "klˈQs"),
    ("She is a close friend.", "close", "klˈOs", "klˈQs"),
    ("The concert drew to a close.", "close", "klˈOz", "klˈQz"),
    # --- wind ---
    ("Remember to wind the watch.", "wind", "wˈInd", "wˈInd"),
    ("A cold wind blew across the valley.", "wind", "wˈɪnd", "wˈɪnd"),
    # --- tear ---
    ("Do not tear the paper.", "tear", "tˈɛɹ", "tˈɛː"),
    ("A single tear rolled down her cheek.", "tear", "tˈɪɹ", "tˈɪə"),
    # --- wound ---
    ("She wound the bandage tightly.", "wound", "wˈWnd", "wˈWnd"),
    ("The nurse cleaned a deep wound.", "wound", "wˈund", "wˈuːnd"),
    ("He has wound the antique clock.", "wound", "wˈWnd", "wˈWnd"),
    # --- record ---
    ("She broke a world record.", "record", "ɹˈɛkəɹd", "ɹˈɛkɔːd"),
    ("They plan to record music tonight.", "record", "ɹəkˈɔɹd", "ɹɪkˈɔːd"),
    # --- present ---
    ("He wrapped a birthday present.", "present", "pɹˈɛzᵊnt", "pɹˈɛzᵊnt"),
    ("She will present the award tonight.", "present", "pɹizˈɛnt", "pɹɪzˈɛnt"),
    ("At the present time we are ready.", "present", "pɹˈɛzᵊnt", "pɹˈɛzᵊnt"),
    # --- object ---
    ("I strongly object to the plan.", "object", "əbʤˈɛkt", "əbʤˈɛkt"),
    ("She found a shiny object in the sand.", "object", "ˈɑbʤəkt", "ˈɒbʤɛkt"),
    # --- project ---
    ("They launched a new project.", "project", "pɹˈɑʤˌɛkt", "pɹˈɒʤɛkt"),
    ("The lens will project the image.", "project", "pɹəʤˈɛkt", "pɹəʤˈɛkt"),
    # --- Polish / polish ---
    ("We enjoyed traditional Polish cuisine.", "Polish", "pˈOlɪʃ", "pˈOlɪʃ"),
    ("He speaks fluent Polish.", "Polish", "pˈOlɪʃ", "pˈOlɪʃ"),
    ("Please polish the silver.", "polish", "pˈɑlɪʃ", "pˈɑlɪʃ"),
    ("She bought red nail polish.", "polish", "pˈɑlɪʃ", "pˈɑlɪʃ"),
    # --- minute ---
    ("Please wait a minute.", "minute", "mˈɪnət", "mˈɪnɪt"),
    # --- desert ---
    ("The soldiers would never desert the post.", "desert", "dəzˈɜɹt", "dɪzˈɜːt"),
    ("They crossed the Mojave desert.", "desert", "dˈɛzəɹt", "dˈɛzət"),
    # --- bow ---
    ("He carried a bow and arrow.", "bow", "bˈO", "bˈQ"),
    ("The performers bow to the crowd.", "bow", "bˈW", "bˈW"),
    # --- lead ---
    ("The plumber replaced a lead pipe.", "lead", "lˈɛd", "lˈɛd"),
    ("She will lead the way.", "lead", "lˈid", "lˈid"),
    # --- separate ---
    ("They slept in separate rooms.", "separate", "sˈɛpəɹət", "sˈɛpəɹət"),
    ("Please separate the items by size.", "separate", "sˈɛpəɹˌAt", "sˈɛpəɹAt"),
    # --- content ---
    ("Check the content of the file.", "content", "kˈɑntɛnt", "kˈɒntɛnt"),
    ("She was content with the result.", "content", "kəntˈɛnt", "kəntˈɛnt"),
    # --- contract ---
    ("They signed the contract today.", "contract", "kˈɑntɹˌækt", "kˈɒntɹakt"),
    ("Muscles contract when you lift weights.", "contract", "kəntɹˈækt", "kəntɹˈakt"),
    # --- bass / sow / dove / resume / refuse ---
    ("He caught a large bass in the river.", "bass", "bˈæs", "bˈas"),
    ("The farmer fed a large sow.", "sow", "sˈW", "sˈW"),
    ("Farmers sow the seeds in spring.", "sow", "sˈO", "sˈQ"),
    ("A white dove landed on the roof.", "dove", "dˈʌv", "dˈʌv"),
    ("He dove into the cold water.", "dove", "dˈOv", "dˈQv"),
    ("She updated her resume for the role.", "resume", "ɹˈɛzəmˌA", "ɹˈɛzəmˌA"),
    ("We will resume the trial tomorrow.", "resume", "ɹɪzˈum", "ɹɪzˈum"),
    ("They will refuse the offer.", "refuse", "ɹəfjˈuz", "ɹɪfjˈuːz"),
    ("The crew collected household refuse.", "refuse", "ɹˈɛfjˌus", "ɹˈɛfjuːs"),
    # --- -ate & additional high-frequency Misaki heteronyms ---
    ("They reported severe abuse.", "abuse", "əbjˈus", "əbjˈuːs"),
    ("Never abuse your authority.", "abuse", "əbjˈuz", "əbjˈuːz"),
    ("She is a strong advocate for reform.", "advocate", "ˈædvəkət", "ˈadvəkət"),
    ("They advocate for better schools.", "advocate", "ˈædvəkˌAt", "ˈadvəkAt"),
    ("He was absent from class.", "absent", "ˈæbsənt", "ˈabsᵊnt"),
    ("She painted an abstract landscape.", "abstract", "ˈæbstɹˌækt", "ˈabstɹakt"),
    ("She is a recent graduate.", "graduate", "ɡɹˈæʤəwət", "ɡɹˈaʤʊət"),
    ("He will graduate next spring.", "graduate", "ɡɹˈæʤʊˌAt", "ɡɹˈaʤʊAt"),
    ("Give me a rough estimate.", "estimate", "ˈɛstəmət", "ˈɛstɪmət"),
    ("We estimate the cost at ten dollars.", "estimate", "ˈɛstəmˌAt", "ˈɛstɪmAt"),
    ("Keep a duplicate copy.", "duplicate", "dˈupləkət", "djˈuːplɪkət"),
    ("Do not duplicate the entries.", "duplicate", "dˈupləkˌAt", "djˈuːplɪkAt"),
    ("Each state sent a delegate.", "delegate", "dˈɛləɡət", "dˈɛlɪɡət"),
    ("Managers should delegate routine tasks.", "delegate", "dˈɛləɡˌAt", "dˈɛlɪɡAt"),
    ("She spoke in a moderate tone.", "moderate", "mˈɑdəɹət", "mˈɒdəɹət"),
    ("He will moderate the debate.", "moderate", "mˈɑdəɹˌAt", "mˈɒdəɹAt"),
    ("Take an alternate route home.", "alternate", "ˈɔltəɹnət", "ɔːltˈɜːnɪt"),
    ("The lights alternate between red and blue.", "alternate", "ˈɔltəɹnˌAt", "ˈɔːltənAt"),
    ("Choose an appropriate gift.", "appropriate", "əpɹˈOpɹiət", "əpɹˈQpɹɪət"),
    ("Congress will appropriate the funds.", "appropriate", "əpɹˈOpɹiˌAt", "əpɹˈQpɹɪAt"),
    ("She gave an articulate speech.", "articulate", "ɑɹtˈɪkjələt", "ɑːtˈɪkjʊlət"),
    ("He tried to articulate his vision.", "articulate", "ɑɹtˈɪkjəlˌAt", "ɑːtˈɪkjʊlAt"),
    ("It was a deliberate mistake.", "deliberate", "dəlˈɪbəɹət", "dɪlˈɪbəɹət"),
    ("The jury will deliberate tomorrow.", "deliberate", "dəlˈɪbəɹˌAt", "dɪlˈɪbəɹAt"),
    ("She designed an elaborate gown.", "elaborate", "əlˈæbəɹət", "ɪlˈabəɹət"),
    ("Could you elaborate on that point?", "elaborate", "əlˈæbəɹˌAt", "ɪlˈabəɹAt"),
    ("They shared an intimate dinner.", "intimate", "ˈɪntəmət", "ˈɪntɪmət"),
    ("That is a legitimate concern.", "legitimate", "ləʤˈɪɾəmət", "lɪʤˈɪtɪmət"),
    ("His arrival may precipitate a crisis.", "precipitate", "pɹisˈɪpətˌAt", "pɹɪsˈɪpɪtAt"),
    ("Here is an approximate total.", "approximate", "əpɹˈɑksəmət", "əpɹˈɒksɪmət"),
    ("These curves approximate a circle.", "approximate", "əpɹˈɑksəmˌAt", "əpɹˈɒksɪmAt"),
]


def test_en_pos_asset_exists_and_within_size_budget():
    pos_path = C.V5_ASSETS_DIR / "en_pos.bin.gz"
    assert pos_path.is_file(), f"Missing {pos_path}"
    size = pos_path.stat().st_size
    assert 100_000 < size <= 1_500_000, f"en_pos.bin.gz size {size:,} bytes exceeds 1.5 MB budget"
    tagger = EnPosTagger.from_file(pos_path)
    assert tagger.tag(["She", "read", "the", "book", "."])[1] == "VBD"
    assert tagger.tag(["I", "read", "books", "every", "morning", "."])[1] == "VBP"


def test_misaki_resolution_rules_and_skips():
    # Non-POS semantic / phonological / weak-strong entries must NEVER resolve.
    for entry in [
        {"DEFAULT": "ə", "STRONG": "A"},
        {"CONSONANT": "ðə", "VOWEL": "ði"},
        {"ARGUE": "ɹˈW", "NOUN": "ɹˈO"},
        {"DRAIN": "sˈuəɹ", "SEW": "sˈOəɹ"},
        {"DEFAULT": "hæv", "None": "hˈæv"},
    ]:
        assert not is_resolvable_heteronym(entry)
        assert resolve_en_heteronym("word", entry, "NN") is None

    # ALL-CAPS acronyms with NOUN: None must return None when tagged as noun.
    aa = {"DEFAULT": "ˈɑˌɑ", "NOUN": None}
    assert is_resolvable_heteronym(aa)
    assert resolve_en_heteronym("AA", aa, "NNP") is None
    assert resolve_en_heteronym("AA", aa, "NN") is None
    assert resolve_en_heteronym("AA", aa, "UH") == "ˈɑˌɑ"

    # read / reread / wound: VBP MUST map to DEFAULT, NOT past tense!
    read_d = {"ADJ": "ɹˈɛd", "DEFAULT": "ɹˈid", "VBD": "ɹˈɛd", "VBN": "ɹˈɛd", "VBP": "ɹˈɛd"}
    assert resolve_en_heteronym("read", read_d, "VBD") == "ɹˈɛd"
    assert resolve_en_heteronym("read", read_d, "VBN") == "ɹˈɛd"
    assert resolve_en_heteronym("read", read_d, "JJ") == "ɹˈɛd"
    assert resolve_en_heteronym("read", read_d, "VBP") == "ɹˈid"
    assert resolve_en_heteronym("read", read_d, "VB") == "ɹˈid"

    wound_d = {"DEFAULT": "wˈund", "VBD": "wˈWnd", "VBN": "wˈWnd", "VBP": "wˈWnd"}
    assert resolve_en_heteronym("wound", wound_d, "VBD") == "wˈWnd"
    assert resolve_en_heteronym("wound", wound_d, "VBN") == "wˈWnd"
    assert resolve_en_heteronym("wound", wound_d, "VBP") == "wˈund"
    assert resolve_en_heteronym("wound", wound_d, "NN") == "wˈund"

    # used: /jˈust/ ONLY when followed by "to" (case-insensitive).
    used_d = {"DEFAULT": "jˈuzd", "VBD": "jˈust"}
    assert resolve_en_heteronym("used", used_d, "VBD", "to") == "jˈust"
    assert resolve_en_heteronym("used", used_d, "VBD", "TO") == "jˈust"
    assert resolve_en_heteronym("used", used_d, "VBD", "a") == "jˈuzd"
    assert resolve_en_heteronym("used", used_d, "VBN", None) == "jˈuzd"

    # Polish vs polish case distinction.
    pol_d = {"ADJ": "pˈOlɪʃ", "VERB": "pˈɑlɪʃ"}
    assert resolve_en_heteronym("Polish", pol_d, "JJ") == "pˈOlɪʃ"
    assert resolve_en_heteronym("Polish", pol_d, "NNP") == "pˈOlɪʃ"
    assert resolve_en_heteronym("Polish", pol_d, "VB") == "pˈɑlɪʃ"
    assert resolve_en_heteronym("polish", pol_d, "NN") == "pˈɑlɪʃ"
    assert resolve_en_heteronym("polish", pol_d, "VB") == "pˈɑlɪʃ"

    # minute as ADJ vs NOUN.
    min_d = {"ADJ": "mInˈut", "DEFAULT": "mˈɪnət"}
    assert resolve_en_heteronym("minute", min_d, "JJ") == "mInˈut"
    assert resolve_en_heteronym("minute", min_d, "NN") == "mˈɪnət"


@pytest.mark.parametrize("sentence,target,exp_us,exp_gb", HETERONYM_CASES)
def test_heteronym_disambiguation_and_py_rust_parity(
    py_fe: PokkaV5Frontend,
    rs_fe: NativeFrontend,
    sentence: str,
    target: str,
    exp_us: str,
    exp_gb: str,
):
    for var, exp_ipa in (("en-US", exp_us), ("en-GB", exp_gb)):
        # Force Python path via allow_overrides=True so we verify Python vs Rust bit-exact parity.
        py_ids = py_fe.encode_batch("en", [sentence], variety=var, allow_overrides=True)[0]
        rs_ids = rs_fe.encode("en", sentence, var)
        assert py_ids == rs_ids, f"Python/Rust parity mismatch [{var}] on {sentence!r}"

        toks = [py_fe.tokenizer.id_to_token(i) for i in rs_ids[2:]]
        expected_sub = _ipa_to_en_tokens(exp_ipa)
        assert _contains_subseq(toks, expected_sub), (
            f"[{var}] Expected {target!r} -> {exp_ipa!r} ({expected_sub}) in {sentence!r}, "
            f"got {''.join(toks)}"
        )


def test_acronyms_and_non_pos_entries_stay_raw_bpe(py_fe: PokkaV5Frontend, rs_fe: NativeFrontend):
    cases = [
        ("The AA battery failed.", "AA"),
        ("STOP RIGHT NOW AND LISTEN TO THE US NEWS ABOUT NASA.", "US"),
        ("We will have a row by the sewer.", "row"),
        ("We will have a row by the sewer.", "sewer"),
    ]
    for sent, raw_word in cases:
        py_ids = py_fe.encode_batch("en", [sent], variety="en-US", allow_overrides=True)[0]
        rs_ids = rs_fe.encode("en", sent, "en-US")
        assert py_ids == rs_ids
        decoded_non_ipa = py_fe.tokenizer.decode(
            [i for i in rs_ids[2:] if not py_fe.tokenizer.id_to_token(i).startswith("<en:")]
        )
        assert raw_word in decoded_non_ipa, (
            f"Expected {raw_word!r} to stay raw BPE in {sent!r}, got non-IPA={decoded_non_ipa!r}"
        )


def test_non_heteronym_sentences_unchanged_and_lazy_tagger(
    py_fe: PokkaV5Frontend,
    rs_fe: NativeFrontend,
    tmp_path: Path,
):
    # Build a legacy bundle copy WITHOUT en_pos.bin.gz.
    legacy_assets = tmp_path / "assets"
    legacy_assets.mkdir()
    for p in C.V5_ASSETS_DIR.iterdir():
        if p.is_file() and p.name != "en_pos.bin.gz":
            shutil.copy2(p, legacy_assets / p.name)
    shutil.copy2(C.V5_TOKENIZER_PATH, tmp_path / C.V5_TOKENIZER_PATH.name)
    shutil.copy2(C.V5_FRONTEND_PIN_PATH, tmp_path / C.V5_FRONTEND_PIN_PATH.name)

    legacy_py = PokkaV5Frontend(
        tmp_path / C.V5_TOKENIZER_PATH.name,
        tmp_path / C.V5_FRONTEND_PIN_PATH.name,
        assets_dir=legacy_assets,
        verify_pin=True,
    )
    legacy_rs = NativeFrontend(str(tmp_path))

    non_het_sentences = [
        "Good morning! Your meeting with Dr. Chen starts at nine.",
        "In Worcestershire, the ophthalmologist ordered quinoa and hors d'oeuvres.",
        "The quick brown fox jumps over the lazy dog.",
        "Total cost is $1,482.50, up 37.5% from 2024.",
        "They will be there by Tuesday if she has her coat.",
    ]
    for s in non_het_sentences:
        for var in ("en-US", "en-GB"):
            ids_new_rs = rs_fe.encode("en", s, var)
            ids_old_rs = legacy_rs.encode("en", s, var)
            ids_new_py = py_fe.encode_batch("en", [s], variety=var, allow_overrides=True)[0]
            ids_old_py = legacy_py.encode_batch("en", [s], variety=var, allow_overrides=True)[0]
            assert ids_new_rs == ids_old_rs == ids_new_py == ids_old_py, (
                f"Non-heteronym sentence changed [{var}]: {s!r}"
            )


def test_pos_tagger_latency_under_budget(rs_fe: NativeFrontend):
    sents = [c[0] for c in HETERONYM_CASES[:20]]
    # Warm up
    for s in sents:
        rs_fe.encode("en", s, "en-US")
    n_runs = 50
    t0 = time.perf_counter()
    for _ in range(n_runs):
        for s in sents:
            rs_fe.encode("en", s, "en-US")
    avg_ms = (time.perf_counter() - t0) * 1000.0 / (n_runs * len(sents))
    assert avg_ms < 0.5, f"Rust encode_en with POS tagger too slow: {avg_ms:.3f} ms/sent"
