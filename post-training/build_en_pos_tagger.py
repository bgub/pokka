#!/usr/bin/env python3
"""Build `pokka/frontend/assets/en_pos.bin.gz` — compact Averaged Perceptron English POS tagger.

Permissive commercial-safe provenance (zero GPL, zero CC-BY-SA):
  - Teacher model: `spaCy en_core_web_trf` 3.8.0 (or `en_core_web_sm` / `en_core_web_lg`,
    Explosion AI, MIT License; trained on commercially licensed OntoNotes 5).
  - Unlabeled English text corpus (100% Public Domain / CC0-1.0):
      1. Project Gutenberg public-domain English prose & science (pre-1928 US Public Domain):
         - NLTK `gutenberg` prose subset (11 works: Austen, Carroll, Chesterton, Edgeworth,
           Melville, Bryant, Burgess — excluding archaic verse/KJV)
         - Additional Project Gutenberg works: Darwin (*Origin of Species*, #1228),
           Conan Doyle (*Adventures of Sherlock Holmes*, #1661; *Hound of the Baskervilles*, #2852),
           H.G. Wells (*The Time Machine*, #35; *The War of the Worlds*, #36),
           F. Scott Fitzgerald (*The Great Gatsby*, #64317),
           Mary Shelley (*Frankenstein*, #84), Bram Stoker (*Dracula*, #345).
      2. U.S. Presidential State of the Union (1945–2006) & Inaugural Addresses
         (NLTK `state_union`, `inaugural`; U.S. Government works, Public Domain, 17 U.S.C. § 105).
      3. Modern conversational & technical English heteronym contrast sentences
         (original CC0-1.0 examples covering modern everyday/tech contexts).

Output format (`PPOS` v1, gzip level 9, mtime=0 for deterministic SHA-256):
  - Magic:      4 bytes  b"PPOS"
  - Version:    u8       1
  - Flags:      u8       0 (int8 quantized weights, exact int32 scoring)
  - N_classes:  u16 LE
  - Classes:    N_classes entries of (len: u8, utf8 bytes), sorted
  - N_tagdict:  u32 LE   (unambiguous non-heteronym fast-path words)
  - Tagdict:    N_tagdict entries of (word_len: u8, tag_idx: u8, word utf8), sorted
  - N_features: u32 LE
  - Features:   N_features entries of:
                  feat_len: u16 LE, n_weights: u8, feat utf8
                  n_weights entries of (tag_idx: u8, weight: i8), sorted by tag_idx

Run in a temporary build venv (do NOT add spacy/nltk to Pokka's runtime deps):
  uv venv /tmp/pos_build_venv --python 3.12
  uv pip install --python /tmp/pos_build_venv/bin/python nltk spacy spacy-transformers "torch<2.10" requests \\
    https://github.com/explosion/spacy-models/releases/download/en_core_web_trf-3.8.0/en_core_web_trf-3.8.0-py3-none-any.whl
  /tmp/pos_build_venv/bin/python post-training/build_en_pos_tagger.py
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import re
import struct
import time
from collections import Counter, defaultdict
from pathlib import Path

import nltk
import requests
import spacy

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = REPO_ROOT / "pokka" / "frontend" / "assets" / "en_pos.bin.gz"
EN_US_DICT = REPO_ROOT / "pokka" / "frontend" / "assets" / "en_us.json.gz"

# Matches Pokka's EN item tokenizer (words incl. contractions/hyphens, or single non-space char).
EN_POS_TOK_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]+(?:['-][A-Za-zÀ-ÖØ-öø-ÿ]+)*|[^\s]")

# Map spaCy OntoNotes-specific tags onto the standard 45-tag Penn Treebank inventory.
SPACY_TAG_MAP = {
    "-LRB-": "(",
    "-RRB-": ")",
    "HYPH": ":",
    "NFP": ":",
    "AFX": "JJ",
    "ADD": "NNP",
    "XX": "NN",
    "_SP": None,
}

# Public-domain Project Gutenberg works (pre-1928) adding science, detective, sci-fi & 1920s prose.
GUTENBERG_EXTRA = [
    ("darwin_origin_1228", "https://www.gutenberg.org/cache/epub/1228/pg1228.txt"),
    ("doyle_sherlock_1661", "https://www.gutenberg.org/cache/epub/1661/pg1661.txt"),
    ("doyle_baskervilles_2852", "https://www.gutenberg.org/cache/epub/2852/pg2852.txt"),
    ("wells_time_machine_35", "https://www.gutenberg.org/cache/epub/35/pg35.txt"),
    ("wells_war_worlds_36", "https://www.gutenberg.org/cache/epub/36/pg36.txt"),
    ("fitzgerald_gatsby_64317", "https://www.gutenberg.org/cache/epub/64317/pg64317.txt"),
    ("shelley_frankenstein_84", "https://www.gutenberg.org/cache/epub/84/pg84.txt"),
    ("stoker_dracula_345", "https://www.gutenberg.org/cache/epub/345/pg345.txt"),
]

# Modern everyday, conversational, and technical English sentences (CC0-1.0) covering
# contemporary contexts for English heteronyms absent from 19th-century prose.
MODERN_CONVERSATIONAL_SENTS: tuple[str, ...] = (
    # read / reread
    "Please read the documentation before running the script.",
    "I read the release notes every morning over coffee.",
    "I read emails and issue reports before breakfast.",
    "I read technical books and research papers every week.",
    "I read novels and essays every weekend.",
    "I read stories to my children every night.",
    "I read articles online whenever I have spare time.",
    "I read the news online every day.",
    "You read the metrics directly from the dashboard.",
    "We read telemetry metrics from the local database.",
    "We read engineering papers every Friday afternoon.",
    "They read articles and blog posts every evening.",
    "They read newspapers every morning on the train.",
    "The team read the crash logs yesterday afternoon.",
    "She read the entire pull request and left three comments.",
    "He read the final report last night.",
    "Have you read the updated API specification yet?",
    "The configuration file was read directly from disk.",
    "Always reread the error message carefully before retrying.",
    "He has reread that design doc twice this week.",
    "Make sure you are well-read on distributed consensus.",
    # live
    "Join the live stream on our developer channel.",
    "We watched the live demo from San Francisco.",
    "They live near the downtown transit station.",
    "The service went live after the final security audit.",
    "Does this live preview update automatically?",
    "Engineers live and work across four time zones.",
    "Keep the live session open while debugging the socket.",
    # close
    "Click the close button in the top right corner.",
    "Please close the browser tab when you finish.",
    "The release deadline is getting very close.",
    "Stay close to the microphone while recording audio.",
    "She is a close collaborator on the compiler team.",
    "Trading drew to a close at four in the afternoon.",
    "Close the terminal window and restart the daemon.",
    # record
    "Let me record a quick screen demo for the team.",
    "We need to record every request in the audit log.",
    "The benchmark set a new latency record today.",
    "Check the DNS record for the staging domain.",
    "Keep a written record of all schema migrations.",
    "They plan to record the podcast episode tonight.",
    # lead
    "She will lead the mobile engineering group next quarter.",
    "Check the lead time on the hardware shipment.",
    "Old plumbing fixtures sometimes still contain lead.",
    "The new model took the lead on every benchmark.",
    "Lead the onboarding session for new contributors.",
    "The technician replaced a corroded lead pipe.",
    # wind / tear / wound
    "Wind the charging cable neatly before packing it.",
    "Strong wind delayed the evening flight out of Denver.",
    "The mountain road will wind along the river.",
    "Do not tear the barcode label on the package.",
    "A single tear rolled down her cheek during the film.",
    "Normal wear and tear slowly degrades the battery.",
    "He wound the bandage tightly around his wrist.",
    "The nurse cleaned a deep wound on his arm.",
    "She has wound the vintage mechanical watch.",
    # present / project / object
    "We will present the quarterly roadmap tomorrow morning.",
    "At the present time, all integration checks are green.",
    "She ordered a birthday present online last night.",
    "Open the Rust project inside your code editor.",
    "This open-source project ships with zero C dependencies.",
    "The model can project revenue growth over five years.",
    "Serialize the JSON object before sending the payload.",
    "Reviewers may object to breaking the public interface.",
    "That shiny object on the desk is a USB dongle.",
    # content / minute / use / used
    "The content creator uploaded a high-resolution clip.",
    "Verify the content length header on every response.",
    "Most users are content with the default dark theme.",
    "Wait a minute while the container finishes starting.",
    "Inspect the minute details in the profiling trace.",
    "You can use the CLI tool to export quantized weights.",
    "It is of no use retrying after an authentication error.",
    "We used to deploy manually on Friday afternoons.",
    "She used a memory profiler to isolate the leak.",
    "They used to live near the university campus.",
    # Polish / polish / desert / bow / bass / console / refuse / resume / invalid
    "We ordered traditional Polish dumplings for lunch.",
    "He speaks fluent Polish and German.",
    "Please polish the UI spacing before the launch.",
    "She bought a bottle of clear nail polish.",
    "The crew crossed the desert in solar vehicles.",
    "Good leaders never desert their teammates under pressure.",
    "He tuned the bass guitar before the studio session.",
    "The chef grilled fresh sea bass with lemon.",
    "Open the developer console to inspect network calls.",
    "Friends tried to console him after the tough loss.",
    "Upload your updated resume as a PDF file.",
    "The worker will resume processing after the timeout.",
    "The server rejected the invalid access token.",
    "The clinic provides home care for an invalid patient.",
    "Municipal trucks collect household refuse on Tuesdays.",
    "The firewall will refuse unauthorized inbound connections.",
    "The performers bow to the cheering audience.",
    "She tied a neat bow around the gift box.",
    # noun/verb stress & -ate heteronyms
    "Farmers sell fresh organic produce at the market.",
    "The pipeline can produce deterministic builds on Linux.",
    "Every pull request is subject to automated review.",
    "Never subject production traffic to untested migrations.",
    "Both companies signed a multi-year cloud contract.",
    "Metal rails contract slightly in freezing weather.",
    "Resolve the merge conflict before rebasing the branch.",
    "Those two configuration flags conflict with each other.",
    "Apply for a parking permit through the city portal.",
    "The sandbox does not permit arbitrary network access.",
    "The startup won the annual robotics contest.",
    "Lawyers plan to contest the disputed patent claim.",
    "Subscribe to the weekly engineering digest email.",
    "Give the parser a moment to digest the large file.",
    "Track your training progress in the live dashboard.",
    "The work will progress faster once tests are green.",
    "Citizens organized a peaceful protest outside city hall.",
    "Developers may protest against sudden pricing changes.",
    "The automaker issued a safety recall for battery packs.",
    "I cannot recall the exact commit hash right now.",
    "Request a full refund if the order arrives damaged.",
    "The billing system will refund duplicate charges.",
    "We keep separate staging and production environments.",
    "Please separate unit tests from slow integration suites.",
    "The server ran at a moderate CPU load all night.",
    "Volunteers moderate discussions on the community forum.",
    "Choose an appropriate timeout for remote RPC calls.",
    "Congress will appropriate funding for the research grant.",
    "She gave a clear and articulate technical presentation.",
    "Try to articulate the trade-offs in the design doc.",
    "That breaking change was a deliberate architectural choice.",
    "The committee will deliberate on the proposal tomorrow.",
    "They built an elaborate caching layer for static assets.",
    "Could you elaborate on the memory footprint numbers?",
    "The team hosted an intimate dinner after the release.",
    "That is a legitimate security concern worth fixing.",
    "Here is an approximate estimate of the download size.",
    "Those curves approximate the measured latency distribution.",
    "Take an alternate route when highway traffic stalls.",
    "The LEDs alternate between amber and green during boot.",
    "She is a strong advocate for accessible software.",
    "Engineers advocate keeping public interfaces small.",
    "Give me a rough estimate of the build duration.",
    "We estimate the bundle takes two megabytes on disk.",
    "Every graduate receives a digital certificate.",
    "Students graduate from the program in late May.",
    "Add a custom data attribute to the button element.",
    "Analysts attribute the speedup to better cache locality.",
    "Follow the project code of conduct in all issues.",
    "Researchers conduct blind listening evaluations monthly.",
    "Check the default timeout in the configuration file.",
    "The option will default to CPU when no GPU is found.",
    "Run a quick survey of existing open-source libraries.",
    "Engineers survey the telemetry data every Monday.",
    "Inspect the transfer speed over the local network.",
    "Transfer the model weights to the external SSD.",
    "Install the latest security update before rebooting.",
    "Always update the lockfile after bumping a dependency.",
    "Schedule an automatic upgrade during the maintenance window.",
    "We plan to upgrade the Rust toolchain next sprint.",
    "Verify the file upload completed without corruption.",
    "Upload the release wheels directly to PyPI.",
    "Review the quarterly export report in the spreadsheet.",
    "Export the quantized weights to a safetensors bundle.",
    "Remove the unused import from the Python module.",
    "Import the library and call normalize directly.",
    "Monitor the sudden increase in memory usage.",
    "Batching requests will increase overall throughput.",
    "Apply a ten percent discount at checkout.",
    "Do not discount simple rule-based solutions too quickly.",
    "Inspect the compact binary format in the spec.",
    "Compact the conversation history when context fills up.",
    "Add an explicit override for ambiguous brand names.",
    "Environment variables override values in the config file.",
)


def _norm_word(w: str) -> str:
    if len(w) == 4 and w.isascii() and w.isdigit():
        return "!YEAR"
    if w and w[0].isascii() and w[0].isdigit():
        return "!DIGITS"
    return w.lower()


def _word_shape(raw: str, is_start: bool) -> str:
    if len(raw) > 1 and raw.isupper():
        return "U"
    if raw and raw[0].isupper():
        return "S" if is_start else "T"
    return "l"


def _suffix3(s: str) -> str:
    return s[-3:] if len(s) >= 3 else s


def extract_features(
    i: int,
    raw_words: list[str],
    context: list[str],
    prev: str,
    prev2: str,
) -> tuple[str, ...]:
    """Exact 18-feature Averaged Perceptron template (mirrored bit-for-bit in Rust & Python)."""
    w = context[i]
    w_m1 = context[i - 1]
    w_m2 = context[i - 2]
    w_p1 = context[i + 1]
    w_p2 = context[i + 2]
    s0 = _suffix3(w)
    sh = _word_shape(raw_words[i], i == 2)
    return (
        "b",
        "s0:" + s0,
        "p0:" + (w[0] if w else ""),
        "t1:" + prev,
        "t2:" + prev2,
        "t12:" + prev + " " + prev2,
        "w0:" + w,
        "tw:" + prev + " " + w,
        "wm1:" + w_m1,
        "sm1:" + _suffix3(w_m1),
        "wm2:" + w_m2,
        "wp1:" + w_p1,
        "sp1:" + _suffix3(w_p1),
        "wp2:" + w_p2,
        "sh:" + sh,
        "ts:" + prev + " " + s0,
        "w-10:" + w_m1 + " " + w,
        "w0+1:" + w + " " + w_p1,
    )


def _strip_gutenberg_boilerplate(text: str) -> str:
    start_m = re.search(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG.*?\*\*\*", text, re.I)
    if start_m:
        text = text[start_m.end() :]
    end_m = re.search(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG", text, re.I)
    if end_m:
        text = text[: end_m.start()]
    return text


def _clean_sentence(txt: str) -> str:
    txt = re.sub(r"\s+", " ", txt).strip()
    txt = txt.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    return txt


def load_public_domain_sentences(cache_dir: Path) -> list[str]:
    nltk_dir = cache_dir / "nltk_data"
    nltk_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    nltk_dir.chmod(0o700)
    for pkg in ("gutenberg", "state_union", "inaugural", "punkt_tab"):
        nltk.download(pkg, download_dir=str(nltk_dir), quiet=True)
    if str(nltk_dir) not in nltk.data.path:
        nltk.data.path.insert(0, str(nltk_dir))

    from nltk.corpus import gutenberg, inaugural, state_union
    from nltk.tokenize import sent_tokenize

    raw_sents: list[str] = []

    def add_tok_sents(sent_iter) -> None:
        for s in sent_iter:
            if 4 <= len(s) <= 80:
                txt = (
                    " ".join(s)
                    .replace(" ,", ",")
                    .replace(" .", ".")
                    .replace(" ?", "?")
                    .replace(" !", "!")
                    .replace(" ;", ";")
                    .replace(" :", ":")
                    .replace(" '", "'")
                )
                txt = _clean_sentence(txt)
                if txt:
                    raw_sents.append(txt)

    prose_gutenberg = [
        f
        for f in gutenberg.fileids()
        if not f.startswith(("bible-", "shakespeare-", "milton-", "blake-", "whitman-"))
    ]
    for fid in prose_gutenberg:
        add_tok_sents(gutenberg.sents(fid))
    add_tok_sents(state_union.sents())
    add_tok_sents(inaugural.sents())

    pg_cache = cache_dir / "gutenberg_extra"
    pg_cache.mkdir(parents=True, exist_ok=True)
    for name, url in GUTENBERG_EXTRA:
        fpath = pg_cache / f"{name}.txt"
        if not fpath.is_file():
            r = requests.get(url, timeout=30, headers={"User-Agent": "pokka-pos-builder/1.0"})
            r.raise_for_status()
            fpath.write_text(r.text, encoding="utf-8")
        body = _strip_gutenberg_boilerplate(fpath.read_text(encoding="utf-8"))
        # Normalize paragraph line wraps while keeping paragraph breaks
        body = re.sub(r"\r\n?", "\n", body)
        for para in re.split(r"\n\s*\n+", body):
            para = _clean_sentence(para)
            if len(para) < 20:
                continue
            for s in sent_tokenize(para):
                s = _clean_sentence(s)
                wc = len(s.split())
                if 4 <= wc <= 80:
                    raw_sents.append(s)

    return raw_sents


def align_spacy_to_pokka(nlp, texts: list[str]) -> list[tuple[list[str], list[str]]]:
    # Process length-sorted batches to minimize transformer padding waste, then restore order.
    indexed = sorted(enumerate(texts), key=lambda kv: len(kv[1]))
    sorted_texts = [t for _, t in indexed]
    aligned_by_idx: list[tuple[list[str], list[str]] | None] = [None] * len(texts)
    t_start = time.perf_counter()
    for done, ((orig_idx, _), doc) in enumerate(
        zip(indexed, nlp.pipe(sorted_texts, batch_size=64)), start=1
    ):
        text = doc.text
        sp_toks = [
            (t.idx, t.idx + len(t.text), SPACY_TAG_MAP.get(t.tag_, t.tag_)) for t in doc
        ]
        sp_i = 0
        n_sp = len(sp_toks)
        toks: list[str] = []
        tags: list[str] = []
        for m in EN_POS_TOK_RE.finditer(text):
            s, e = m.start(), m.end()
            tok = m.group(0)
            while sp_i < n_sp and sp_toks[sp_i][1] <= s:
                sp_i += 1
            ov = []
            j = sp_i
            while j < n_sp and sp_toks[j][0] < e:
                if sp_toks[j][2] is not None:
                    ov.append(sp_toks[j][2])
                j += 1
            if not ov:
                continue
            if len(ov) == 1:
                tag = ov[0]
            elif "-" in tok:
                tag = ov[-1]
            else:
                tag = ov[0]
            toks.append(tok)
            tags.append(tag)
        if len(toks) >= 2:
            aligned_by_idx[orig_idx] = (toks, tags)
        if done % 20_000 == 0:
            elapsed = time.perf_counter() - t_start
            print(f"  tagged {done:,}/{len(texts):,} sents ({done / elapsed:.0f} sents/s)", flush=True)
    return [row for row in aligned_by_idx if row is not None]


def train_averaged_perceptron(
    train_data: list[tuple[list[str], list[str]]],
    het_words: set[str],
    *,
    n_iter: int = 6,
    seed: int = 42,
) -> tuple[list[str], dict[str, str], dict[str, dict[int, float]]]:
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    class_set: set[str] = set()
    for toks, tags in train_data:
        for w, t in zip(toks, tags):
            counts[w][t] += 1
            class_set.add(t)

    # Unambiguous high-frequency word -> tag fast-path (NEVER include any Misaki heteronym!)
    tagdict: dict[str, str] = {}
    for w, c in counts.items():
        if w.lower() in het_words or len(w.encode("utf-8")) > 64:
            continue
        tag, mode = c.most_common(1)[0]
        n = sum(c.values())
        if n >= 15 and (mode / n) >= 0.985:
            tagdict[w] = tag

    classes = sorted(class_set)
    c2i = {c: i for i, c in enumerate(classes)}
    n_cls = len(classes)

    weights: dict[str, dict[int, float]] = defaultdict(lambda: defaultdict(float))
    totals: dict[tuple[str, int], float] = defaultdict(float)
    tstamps: dict[tuple[str, int], int] = defaultdict(int)
    step = 0

    for it in range(n_iter):
        correct = 0
        total = 0
        rng = random.Random(seed + it)
        order = list(range(len(train_data)))
        rng.shuffle(order)
        for idx in order:
            toks, tags = train_data[idx]
            prev, prev2 = "-START-", "-START2-"
            raw_words = ["", ""] + toks + ["", ""]
            context = ["-START-", "-START2-"] + [_norm_word(w) for w in toks] + ["-END-", "-END2-"]
            for j, (tok, truth) in enumerate(zip(toks, tags)):
                guess = tagdict.get(tok)
                if guess is None:
                    feats = extract_features(j + 2, raw_words, context, prev, prev2)
                    scores = [0.0] * n_cls
                    for f in feats:
                        wf = weights.get(f)
                        if wf:
                            for ci, v in wf.items():
                                scores[ci] += v
                    best_ci = 0
                    best_s = scores[0]
                    for ci in range(1, n_cls):
                        if scores[ci] > best_s:
                            best_s = scores[ci]
                            best_ci = ci
                    guess = classes[best_ci]
                    step += 1
                    truth_ci = c2i[truth]
                    if best_ci != truth_ci:
                        for f in feats:
                            wf = weights[f]
                            for ci, delta in ((truth_ci, 1.0), (best_ci, -1.0)):
                                key = (f, ci)
                                totals[key] += (step - tstamps[key]) * wf[ci]
                                tstamps[key] = step
                                wf[ci] += delta
                if guess == truth:
                    correct += 1
                total += 1
                prev2 = prev
                prev = guess
        print(f"  iter {it + 1}/{n_iter}: train acc = {100.0 * correct / total:.2f}%", flush=True)

    avg_weights: dict[str, dict[int, float]] = {}
    for f, wf in weights.items():
        new_wf: dict[int, float] = {}
        for ci, w in wf.items():
            key = (f, ci)
            tot = totals[key] + (step - tstamps[key]) * w
            avg = tot / step
            if abs(avg) > 1e-6:
                new_wf[ci] = avg
        if new_wf:
            avg_weights[f] = new_wf

    return classes, tagdict, avg_weights


def _is_heteronym_feature(feat: str, het_words: set[str]) -> bool:
    if feat.startswith("w0:"):
        return feat[3:] in het_words
    if feat.startswith("tw:"):
        parts = feat[3:].split(" ", 1)
        return len(parts) == 2 and parts[1] in het_words
    if feat.startswith("w-10:"):
        parts = feat[5:].split(" ", 1)
        return len(parts) == 2 and parts[1] in het_words
    if feat.startswith("w0+1:"):
        parts = feat[5:].split(" ", 1)
        return len(parts) == 2 and parts[0] in het_words
    return False


def quantize_and_serialize(
    classes: list[str],
    tagdict: dict[str, str],
    weights: dict[str, dict[int, float]],
    het_words: set[str],
    *,
    min_abs: float = 1.35,
    het_min_abs: float = 0.25,
) -> tuple[bytes, dict[str, dict[int, int]], dict[str, int]]:
    c2i = {c: i for i, c in enumerate(classes)}
    max_w = max(abs(v) for wf in weights.values() for v in wf.values())
    scale = max_w / 127.0

    q_weights: dict[str, dict[int, int]] = {}
    n_entries = 0
    for f, wf in weights.items():
        thr = het_min_abs if _is_heteronym_feature(f, het_words) else min_abs
        qwf: dict[int, int] = {}
        for ci, v in wf.items():
            if abs(v) < thr:
                continue
            qi = max(-127, min(127, int(round(v / scale))))
            if qi != 0:
                qwf[ci] = qi
        if qwf:
            q_weights[f] = qwf
            n_entries += len(qwf)

    buf = bytearray()
    buf.extend(b"PPOS")
    buf.extend(struct.pack("<BBH", 1, 0, len(classes)))
    for c in classes:
        b = c.encode("utf-8")
        buf.extend(struct.pack("<B", len(b)))
        buf.extend(b)

    buf.extend(struct.pack("<I", len(tagdict)))
    for w in sorted(tagdict):
        b = w.encode("utf-8")
        buf.extend(struct.pack("<BB", len(b), c2i[tagdict[w]]))
        buf.extend(b)

    sorted_feats = sorted(q_weights)
    buf.extend(struct.pack("<I", len(sorted_feats)))
    for f in sorted_feats:
        b = f.encode("utf-8")
        qwf = q_weights[f]
        buf.extend(struct.pack("<HB", len(b), len(qwf)))
        buf.extend(b)
        for ci in sorted(qwf):
            buf.extend(struct.pack("<Bb", ci, qwf[ci]))

    gz = gzip.compress(bytes(buf), compresslevel=9, mtime=0)
    stats = {
        "n_classes": len(classes),
        "n_tagdict": len(tagdict),
        "n_features": len(sorted_feats),
        "n_weights": n_entries,
        "raw_bytes": len(buf),
        "gz_bytes": len(gz),
    }
    return gz, q_weights, stats


def predict(
    toks: list[str],
    classes: list[str],
    tagdict: dict[str, str],
    weights: dict[str, dict[int, int]],
) -> list[str]:
    n_cls = len(classes)
    prev, prev2 = "-START-", "-START2-"
    raw_words = ["", ""] + toks + ["", ""]
    context = ["-START-", "-START2-"] + [_norm_word(w) for w in toks] + ["-END-", "-END2-"]
    out: list[str] = []
    for j, tok in enumerate(toks):
        guess = tagdict.get(tok)
        if guess is None:
            feats = extract_features(j + 2, raw_words, context, prev, prev2)
            scores = [0] * n_cls
            for f in feats:
                wf = weights.get(f)
                if wf:
                    for ci, v in wf.items():
                        scores[ci] += v
            best_ci = 0
            best_s = scores[0]
            for ci in range(1, n_cls):
                if scores[ci] > best_s:
                    best_s = scores[ci]
                    best_ci = ci
            guess = classes[best_ci]
        out.append(guess)
        prev2 = prev
        prev = guess
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--cache-dir", type=Path, default=Path("/tmp/pokka_pos_build_cache"))
    p.add_argument(
        "--teacher",
        default="en_core_web_trf",
        help="MIT-licensed spaCy English teacher model (default: en_core_web_trf; also supports en_core_web_lg / en_core_web_sm)",
    )
    p.add_argument(
        "--profile",
        choices=("full", "compact"),
        default="full",
        help="Weight pruning profile: 'full' (~1.25 MB general + heteronyms) or 'compact' (~450 KB heteronym-focused)",
    )
    p.add_argument("--n-iter", type=int, default=6)
    p.add_argument("--min-abs", type=float, default=None)
    p.add_argument("--het-min-abs", type=float, default=None)
    p.add_argument(
        "--modern-repeat",
        type=int,
        default=20,
        help="Training upsample factor for modern conversational/tech heteronym sentences (train split only)",
    )
    args = p.parse_args()

    min_abs = args.min_abs if args.min_abs is not None else (1.45 if args.profile == "full" else 3.2)
    het_min_abs = (
        args.het_min_abs if args.het_min_abs is not None else (0.25 if args.profile == "full" else 0.30)
    )

    en_us = json.load(gzip.open(EN_US_DICT, "rt", encoding="utf-8"))
    het_words = {k.lower() for k, v in en_us.items() if isinstance(v, dict)}

    t0 = time.perf_counter()
    print("Loading public-domain English sentences...", flush=True)
    raw_sents = load_public_domain_sentences(args.cache_dir)
    modern_sents = list(MODERN_CONVERSATIONAL_SENTS)
    print(
        f"Loaded {len(raw_sents):,} public-domain + {len(modern_sents):,} modern CC0 sentences in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    spacy.prefer_gpu()
    print(f"Tagging with MIT-licensed spaCy {args.teacher}...", flush=True)
    t1 = time.perf_counter()
    nlp = spacy.load(args.teacher, disable=["ner", "parser", "lemmatizer"])
    assert nlp.meta.get("license") == "MIT", f"Unexpected license: {nlp.meta.get('license')}"
    pd_cache = args.cache_dir / f"tagged_pd_{args.teacher}_{len(raw_sents)}.json.gz"
    if pd_cache.is_file():
        dataset = json.load(gzip.open(pd_cache, "rt", encoding="utf-8"))
        print(f"Loaded cached {len(dataset):,} tagged PD sentences from {pd_cache}", flush=True)
    else:
        dataset = align_spacy_to_pokka(nlp, raw_sents)
        with gzip.open(pd_cache, "wt", encoding="utf-8") as fh:
            json.dump(dataset, fh)
    modern_dataset = align_spacy_to_pokka(nlp, modern_sents)
    n_tokens = sum(len(t) for t, _ in dataset) + sum(len(t) for t, _ in modern_dataset)
    print(
        f"Aligned {len(dataset):,} PD + {len(modern_dataset):,} modern sentences ({n_tokens:,} tokens) in {time.perf_counter() - t1:.1f}s",
        flush=True,
    )

    # Deterministic 95/5 split for held-out evaluation (keep modern dev clean from train upsampling!)
    dev = dataset[::20]
    train = [x for i, x in enumerate(dataset) if i % 20 != 0]
    modern_dev = modern_dataset[::5]
    modern_train = [x for i, x in enumerate(modern_dataset) if i % 5 != 0]
    train.extend(modern_train * max(1, args.modern_repeat))
    print(
        f"Split: train={len(train):,} sents, held-out PD dev={len(dev):,} sents, held-out modern dev={len(modern_dev):,} sents",
        flush=True,
    )

    classes, tagdict, weights = train_averaged_perceptron(
        train, het_words, n_iter=args.n_iter, seed=42
    )

    gz, q_weights, stats = quantize_and_serialize(
        classes,
        tagdict,
        weights,
        het_words,
        min_abs=min_abs,
        het_min_abs=het_min_abs,
    )

    # Held-out dev evaluation (overall + specifically on Misaki heteronyms)
    def eval_split(split):
        ok = tot = h_ok = h_tot = 0
        for toks, gold in split:
            pred = predict(toks, classes, tagdict, q_weights)
            for tok, p_tag, g_tag in zip(toks, pred, gold):
                ok += p_tag == g_tag
                tot += 1
                if tok.lower() in het_words:
                    h_ok += p_tag == g_tag
                    h_tot += 1
        return ok, tot, h_ok, h_tot

    dev_ok, dev_tot, het_ok, het_tot = eval_split(dev)
    m_ok, m_tot, mh_ok, mh_tot = eval_split(modern_dev)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + ".tmp")
    tmp.write_bytes(gz)
    tmp.replace(args.out)
    sha = hashlib.sha256(gz).hexdigest()

    print(
        f"\nWrote {args.out} (teacher={args.teacher}, profile={args.profile})\n"
        f"  size:       {stats['gz_bytes']:,} bytes ({stats['gz_bytes'] / 1e6:.3f} MB gzipped, "
        f"{stats['raw_bytes'] / 1e6:.2f} MB raw)\n"
        f"  sha256:     {sha}\n"
        f"  model:      {stats['n_classes']} classes, {stats['n_tagdict']:,} tagdict, "
        f"{stats['n_features']:,} features, {stats['n_weights']:,} int8 weights\n"
        f"  PD dev:     {100.0 * dev_ok / dev_tot:.2f}% ({dev_ok:,}/{dev_tot:,}) | het: {100.0 * het_ok / het_tot:.2f}% ({het_ok:,}/{het_tot:,})\n"
        f"  modern dev: {100.0 * m_ok / m_tot:.2f}% ({m_ok:,}/{m_tot:,}) | het: {100.0 * mh_ok / mh_tot:.2f}% ({mh_ok:,}/{mh_tot:,})",
        flush=True,
    )


if __name__ == "__main__":
    main()
