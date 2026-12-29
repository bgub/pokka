"""CJK phonetic inventories, Arabic diacritic helpers, and shared frontend tokens."""

from __future__ import annotations

import random
import re

import regex

CONTROLS = ["<|startoftext|>", "<|endoftext|>", "<|pad|>", "<|sep|>"]
ARABIC_OPTIONAL_DIACRITICS_RE = re.compile(r"[\u064b-\u0652\u0670]")
HAN = r"[\p{Script=Han}々]"
RUNS = {
    "zh": regex.compile(HAN + "+"),
    "yue": regex.compile(HAN + "+"),
    "ja": regex.compile(r"[\p{sc=Han}\p{sc=Hiragana}\p{sc=Katakana}ー々]+"),
    "ko": regex.compile(r"[가-힣ᄀ-하-ᅵᆨ-ᇂㄱ-ㅣ]+"),
}


def has_arabic_diacritics(text: str) -> bool:
    return bool(ARABIC_OPTIONAL_DIACRITICS_RE.search(text))


def strip_arabic_diacritics(text: str, drop_prob: float = 1.0, rng=None) -> str:
    if not 0 <= drop_prob <= 1:
        raise ValueError("drop_prob must be between 0 and 1")
    if drop_prob == 1:
        return ARABIC_OPTIONAL_DIACRITICS_RE.sub("", text)
    rand = random if rng is None else rng
    return ARABIC_OPTIONAL_DIACRITICS_RE.sub(
        lambda m: "" if rand.random() < drop_prob else m[0], text
    )


# Frozen from pypinyin 0.55 PINYIN_DICT (all heteronyms, tones removed).
PINYIN = """a ai an ang ao ba bai ban bang bao bei ben beng bi bian biang biao bie bin bing bo bong bu ca
cai can cang cao ce cei cen ceng cha chai chan chang chao che chen cheng chi chong chou chu
chua chuai chuan chuang chui chun chuo ci cong cou cu cuan cui cun cuo da dai dan dang dao de
dei den deng di dia dian diao die din ding diu dong dou du duan dui dun duo e ei en eng er fa
fan fang fei fen feng fiao fo fou fu ga gai gan gang gao ge gei gen geng gong gou gu gua guai
guan guang gui gun guo ha hai han hang hao he hei hen heng hm hng hong hou hu hua huai huan
huang hui hun huo ji jia jian jiang jiao jie jin jing jiong jiu ju juan jue jun ka kai kan kang
kao ke kei ken keng kong kou ku kua kuai kuan kuang kui kun kuo la lai lan lang lao le lei len
leng li lia lian liang liao lie lin ling liu lo long lou lu luan lun luo lü lüe m ma mai man
mang mao me mei men meng mi mian miao mie min ming miu mo mou mu n na nai nan nang nao ne nei
nen neng ng ni nia nian niang niao nie nin ning niu nong nou nu nuan nun nuo nü nüe o ou pa pai
pan pang pao pei pen peng pi pian piao pie pin ping po pou pu qi qia qian qiang qiao qie qin
qing qiong qiu qu quan que qun ran rang rao re ren reng ri rong rou ru rua ruan rui run ruo sa
sai san sang sao se sen seng sha shai shan shang shao she shei shen sheng shi shou shu shua
shuai shuan shuang shui shun shuo si song sou su suan sui sun suo ta tai tan tang tao te tei
teng ti tian tiao tie ting tong tou tu tuan tui tun tuo wa wai wan wang wei wen weng wo wong wu
xi xia xian xiang xiao xie xin xing xiong xiu xu xuan xue xun ya yan yang yao ye yi yin ying yo
yong you yu yuan yue yun za zai zan zang zao ze zei zen zeng zha zhai zhan zhang zhao zhe zhei
zhen zheng zhi zhong zhou zhu zhua zhuai zhuan zhuang zhui zhun zhuo zi zong zou zu zuan zui
zun zuo ê""".split()  # noqa: SIM905

ONSETS = "gw kw ng b p m f d t n l g k w h z c s j".split()  # noqa: SIM905

# LSHK finals chart (including the 2018 additions), plus syllabic nasals.
RIMES = """aa aai aau aam aan aang aap aat aak
a ai au am an ang ap at ak
e ei eu em en eng ep et ek i iu im in ing ip it ik
o oi ou on ong ot ok oe oeng oet oek eoi eon eot
u ui um un ung up ut uk yu yun yut m ng""".split()  # noqa: SIM905

JAMO = {
    chr(n): pos
    for pos, start, size in (("L", 0x1100, 19), ("V", 0x1161, 21), ("T", 0x11A8, 27))
    for n in range(start, start + size)
}


def phonetic_token_inventory() -> dict[str, list[str]]:
    return {
        "zh": [f"<zh:{s}>" for s in PINYIN] + [f"<zh:t{i}>" for i in range(1, 6)],
        "yue": [f"<yue:o:{s}>" for s in ["none", *ONSETS]]
        + [f"<yue:r:{s}>" for s in RIMES]
        + [f"<yue:t{i}>" for i in range(1, 7)],
        "ja": [
            f"<ja:{chr(n)}>" for n in [*range(0x30A1, 0x30FB), 0x30FC, 0x30FD, 0x30FE]
        ]
        + ["<ja:↓>", "<ja:/>"],
        "ko": [f"<ko:{pos}:{ch}>" for ch, pos in JAMO.items()],
    }


def jyutping_tokens(reading: str) -> list[str]:
    if not reading or not re.fullmatch(r"[a-z]+[1-6]", reading):
        return []
    body, tone = reading[:-1], reading[-1]
    onset = next(
        (s for s in ONSETS if body.startswith(s) and body[len(s) :] in RIMES), ""
    )
    rime = body[len(onset) :]
    if rime not in RIMES:
        return []
    return [f"<yue:o:{onset or 'none'}>", f"<yue:r:{rime}>", f"<yue:t{tone}>"]


_MORA_ROWS = {
    "": "ア イ ウ エ オ",
    "k": "カ キ ク ケ コ",
    "g": "ガ ギ グ ゲ ゴ",
    "s": "サ スィ ス セ ソ",
    "z": "ザ ズィ ズ ゼ ゾ",
    "t": "タ ティ トゥ テ ト",
    "d": "ダ ディ ドゥ デ ド",
    "n": "ナ ニ ヌ ネ ノ",
    "h": "ハ ヒ フ ヘ ホ",
    "b": "バ ビ ブ ベ ボ",
    "p": "パ ピ プ ペ ポ",
    "m": "マ ミ ム メ モ",
    "r": "ラ リ ル レ ロ",
    "y": "ヤ イ ユ イェ ヨ",
    "w": "ワ ウィ ウ ウェ ウォ",
    "f": "ファ フィ フ フェ フォ",
    "v": "ヴァ ヴィ ヴ ヴェ ヴォ",
    "ts": "ツァ ツィ ツ ツェ ツォ",
    "sh": "シャ シ シュ シェ ショ",
    "ch": "チャ チ チュ チェ チョ",
    "j": "ジャ ジ ジュ ジェ ジョ",
    "kw": "クヮ クィ ク クェ クォ",
    "gw": "グヮ グィ グ グェ グォ",
}
_MORA = {
    c + v: kana
    for c, row in _MORA_ROWS.items()
    for v, kana in zip("aiueo", row.split(), strict=True)
}
for consonant, base in zip("kgtdnhbpmrfv", "キギテデニヒビピミリフヴ", strict=True):
    _MORA[consonant + "yi"] = base
    for vowel, small in zip("aueo", "ャュェョ", strict=True):
        _MORA[consonant + "y" + vowel] = base + small
_MORA.update(N="ン", cl="ッ")
_VOWELS = {"a", "i", "u", "e", "o"}


def _mora_tokens(labels) -> list[list[str]]:
    out = []
    consonant = ""
    for label in labels:
        m_phone = re.search(r"-([^+]+)\+", label)
        if not m_phone:
            continue
        phone = m_phone[1]
        if phone in {"sil", "pau"}:
            consonant = ""
            continue
        if phone.lower() not in _VOWELS and phone not in {"N", "cl"}:
            consonant = phone
            continue
        key = consonant + (phone if phone == "N" else phone.lower())
        consonant = ""
        mora = _MORA.get(key)
        if mora is None:
            raise KeyError(f"Unmapped Open JTalk mora: {key!r}")
        tokens = [f"<ja:{c}>" for c in mora]
        a = re.search(r"/A:-?\d+\+(\d+)\+(\d+)", label)
        f = re.search(r"/F:\d+_(\d+)#", label)
        if a and f:
            nucleus = int(f[1])
            if int(a[2]) == 1:
                tokens.append("<ja:/>")
            elif int(a[1]) == nucleus:
                tokens.append("<ja:↓>")
        out.append(tokens)
    return out


def fullcontext_tokens(labels) -> list[str]:
    return [token for mora in _mora_tokens(labels) for token in mora]


def _kana_tokens(reading: str) -> list[str]:
    return [f"<ja:{chr(ord(c) + 96) if 'ぁ' <= c <= 'ゖ' else c}>" for c in reading]


def _continues_word(word: dict, previous: dict) -> bool:
    """Whether a morpheme belongs with the one before: particles and endings do ("行き" + "ます")."""
    pos, group = word["pos"], word["pos_group1"]
    return (
        pos in {"助詞", "助動詞"}
        or group == "接尾"
        or (group == "非自立" and pos != "名詞")
        or previous["pos"] == "接頭詞"
    )


def openjtalk_words(span: str) -> list[tuple[str, list[str]]]:
    """Resolve contextual Japanese readings: each word of ``span`` and the tokens that say it."""
    try:
        import pyopenjtalk
    except ModuleNotFoundError as exc:
        raise ImportError("Japanese synthesis requires pokka-tts[cjk] or pyopenjtalk-plus") from exc
    try:
        features = pyopenjtalk.run_frontend(span)
        morae = _mora_tokens(pyopenjtalk.make_label(features))
    except KeyError:
        morae = []
    if not morae:
        return [(span, _kana_tokens(pyopenjtalk.g2p(span, kana=True)))]
    if (
        "".join(f["string"] for f in features) != span
        or sum(f["mora_size"] for f in features) != len(morae)
    ):
        return [(span, [token for mora in morae for token in mora])]

    words: list[tuple[str, list[str]]] = []
    start = 0
    for i, feature in enumerate(features):
        end = start + feature["mora_size"]
        tokens = [token for mora in morae[start:end] for token in mora]
        start = end
        if i and _continues_word(feature, features[i - 1]):
            surface, reading = words[-1]
            words[-1] = (surface + feature["string"], reading + tokens)
        else:
            words.append((feature["string"], tokens))
    return words


def openjtalk_tokens(span: str) -> list[str]:
    return [token for _, tokens in openjtalk_words(span) for token in tokens]
