//! Italian (it) text normalizer.

use super::common::{
    collapse_ws, digits_to_words, is_latin_alnum_or_slash, next_char, normalize_codes_and_phones,
    normalize_fractions_and_math, normalize_numeric_dates, normalize_numeric_ranges,
    normalize_short_model_codes, normalize_superscript_powers, normalize_unicode_minus,
    normalize_web_files_versions, normalize_zero_padded_hyphen_codes, prev_char, replace_bounded,
    split_euro_num, strip_dot_space_seps, HardTextLang, MathFracWords,
};
use regex::{Captures, Regex};
use std::collections::HashMap;
use std::sync::OnceLock;

const IT_ONES: &[&str] = &[
    "zero",
    "uno",
    "due",
    "tre",
    "quattro",
    "cinque",
    "sei",
    "sette",
    "otto",
    "nove",
    "dieci",
    "undici",
    "dodici",
    "tredici",
    "quattordici",
    "quindici",
    "sedici",
    "diciassette",
    "diciotto",
    "diciannove",
];
const IT_TENS: &[&str] = &[
    "",
    "dieci",
    "venti",
    "trenta",
    "quaranta",
    "cinquanta",
    "sessanta",
    "settanta",
    "ottanta",
    "novanta",
];
const IT_MONTHS: &[&str] = &[
    "",
    "gennaio",
    "febbraio",
    "marzo",
    "aprile",
    "maggio",
    "giugno",
    "luglio",
    "agosto",
    "settembre",
    "ottobre",
    "novembre",
    "dicembre",
];
const IT_LETTERS: [&str; 26] = [
    "a",
    "bi",
    "ci",
    "di",
    "e",
    "effe",
    "gi",
    "acca",
    "i",
    "i lunga",
    "cappa",
    "elle",
    "emme",
    "enne",
    "o",
    "pi",
    "cu",
    "erre",
    "esse",
    "ti",
    "u",
    "vu",
    "doppia vu",
    "ics",
    "ipsilon",
    "zeta",
];

fn it_under_1000(n: i128) -> String {
    if n < 20 {
        return IT_ONES[n as usize].to_string();
    }
    if n < 100 {
        let (q, r) = (n / 10, n % 10);
        let ten = IT_TENS[q as usize];
        return match r {
            0 => ten.to_string(),
            1 | 8 => {
                let stem = &ten[..ten.len() - 1];
                format!("{stem}{}", IT_ONES[r as usize])
            }
            3 => format!("{ten}tré"),
            _ => format!("{ten}{}", IT_ONES[r as usize]),
        };
    }
    let (q, r) = (n / 100, n % 100);
    let hund = if q == 1 {
        "cento".to_string()
    } else {
        format!("{}cento", IT_ONES[q as usize])
    };
    if r == 0 {
        return hund;
    }
    let tail = it_under_1000(r);
    if (80..90).contains(&r) {
        let stem = &hund[..hund.len() - 1];
        format!("{stem}{tail}")
    } else {
        format!("{hund}{tail}")
    }
}

pub fn it_int_to_words(n: i128) -> String {
    if n == i128::MIN {
        return n.to_string();
    }
    if n < 0 {
        return format!("meno {}", it_int_to_words(-n));
    }
    if n < 1000 {
        return it_under_1000(n);
    }
    if n < 1_000_000 {
        let (q, r) = (n / 1000, n % 1000);
        let head = if q == 1 {
            "mille".to_string()
        } else {
            format!("{}mila", it_under_1000(q))
        };
        return if r == 0 {
            head
        } else {
            format!("{head} {}", it_under_1000(r))
        };
    }
    if n < 1_000_000_000 {
        let (q, r) = (n / 1_000_000, n % 1_000_000);
        let head = if q == 1 {
            "un milione".to_string()
        } else {
            format!("{} milioni", it_int_to_words(q))
        };
        return if r == 0 {
            head
        } else {
            format!("{head} {}", it_int_to_words(r))
        };
    }
    if n < 1_000_000_000_000 {
        let (q, r) = (n / 1_000_000_000, n % 1_000_000_000);
        let head = if q == 1 {
            "un miliardo".to_string()
        } else {
            format!("{} miliardi", it_int_to_words(q))
        };
        return if r == 0 {
            head
        } else {
            format!("{head} {}", it_int_to_words(r))
        };
    }
    it_digits_to_words(&n.to_string())
}

fn it_digits_to_words(s: &str) -> String {
    digits_to_words(s, IT_ONES, " ")
}

fn it_ordinal(n: i128, fem: bool) -> String {
    let end = if fem { "a" } else { "o" };
    match n {
        1 => format!("prim{end}"),
        2 => format!("second{end}"),
        3 => format!("terz{end}"),
        4 => format!("quart{end}"),
        5 => format!("quint{end}"),
        6 => format!("sest{end}"),
        7 => format!("settim{end}"),
        8 => format!("ottav{end}"),
        9 => format!("non{end}"),
        10 => format!("decim{end}"),
        11..=1000 => {
            let base = it_int_to_words(n);
            let stem = if base.ends_with("tré") || base.ends_with("sei") {
                base.as_str()
            } else {
                base.trim_end_matches(['a', 'e', 'i', 'o'])
            };
            format!("{stem}esim{end}")
        }
        _ => it_int_to_words(n),
    }
}

pub fn it_decimal_to_words(num_s: &str) -> String {
    let (neg, ip, fp_opt) = split_euro_num(num_s);
    let head = if ip.is_empty() {
        "zero".to_string()
    } else {
        it_int_to_words(ip.parse().unwrap_or(0))
    };
    let val = if let Some(fp) = fp_opt {
        let tail = if fp.len() <= 2 && !fp.starts_with('0') {
            it_int_to_words(fp.parse().unwrap_or(0))
        } else {
            it_digits_to_words(&fp)
        };
        format!("{head} virgola {tail}")
    } else {
        head
    };
    if neg {
        format!("meno {val}")
    } else {
        val
    }
}

fn it_format_date(day: u32, month: u32, year: Option<i128>, prefix: &str) -> String {
    let m = IT_MONTHS.get(month as usize).copied().unwrap_or("");
    let d_w = if day == 1 {
        "primo".to_string()
    } else {
        it_int_to_words(day as i128)
    };
    let body = match year {
        Some(y) => format!("{d_w} {m} {}", it_int_to_words(y)),
        None => format!("{d_w} {m}"),
    };
    if prefix.is_empty() {
        body
    } else {
        format!("{prefix} {body}")
    }
}

fn it_hard_cfg() -> &'static HardTextLang {
    static CFG: OnceLock<HardTextLang> = OnceLock::new();
    CFG.get_or_init(|| HardTextLang {
        dot: "punto",
        version_dot: "punto",
        slash: "barra",
        at: "chiocciola",
        dash: "trattino",
        underscore: "trattino basso",
        colon: "due punti",
        plus: "più",
        number_word: "numero",
        digits: [
            "zero", "uno", "due", "tre", "quattro", "cinque", "sei", "sette", "otto", "nove",
        ],
        letters: Some(IT_LETTERS),
        date_preps: &["il", "dal", "al", "entro", "del", "fino"],
        phone_preps: &["chiama", "chiami", "tel", "telefono", "numero", "cellulare"],
        int_to_words: it_int_to_words,
        format_date: it_format_date,
    })
}

struct ItTables {
    units: HashMap<&'static str, (&'static str, &'static str)>,
    re_duration_hm: Regex,
    re_time_range: Regex,
    re_time: Regex,
    re_currency_post: Regex,
    re_currency_pre: Regex,
    re_percent_range: Regex,
    re_percent: Regex,
    re_unit: Regex,
    re_ordinal: Regex,
    re_num: Regex,
    re_kmh_bare: Regex,
}

fn it_tables() -> &'static ItTables {
    static T: OnceLock<ItTables> = OnceLock::new();
    T.get_or_init(|| {
        let units: HashMap<&'static str, (&'static str, &'static str)> = [
            ("km/h", ("chilometro all'ora", "chilometri all'ora")),
            ("m/s²", ("metro al secondo quadrato", "metri al secondo quadrato")),
            ("m/s", ("metro al secondo", "metri al secondo")),
            ("°C", ("grado Celsius", "gradi Celsius")),
            ("℃", ("grado Celsius", "gradi Celsius")),
            ("°F", ("grado Fahrenheit", "gradi Fahrenheit")),
            ("°", ("grado", "gradi")),
            ("m²", ("metro quadrato", "metri quadrati")),
            ("m³", ("metro cubo", "metri cubi")),
            ("km²", ("chilometro quadrato", "chilometri quadrati")),
            ("kWh", ("chilowattora", "chilowattora")),
            ("kHz", ("chilohertz", "chilohertz")),
            ("MHz", ("megahertz", "megahertz")),
            ("GHz", ("gigahertz", "gigahertz")),
            ("Hz", ("hertz", "hertz")),
            ("KB", ("chilobyte", "chilobyte")),
            ("MB", ("megabyte", "megabyte")),
            ("GB", ("gigabyte", "gigabyte")),
            ("TB", ("terabyte", "terabyte")),
            ("kW", ("chilowatt", "chilowatt")),
            ("MW", ("megawatt", "megawatt")),
            ("dB", ("decibel", "decibel")),
            ("km", ("chilometro", "chilometri")),
            ("cm", ("centimetro", "centimetri")),
            ("mm", ("millimetro", "millimetri")),
            ("kg", ("chilogrammo", "chilogrammi")),
            ("mg", ("milligrammo", "milligrammi")),
            ("ml", ("millilitro", "millilitri")),
            ("ms", ("millisecondo", "millisecondi")),
            ("m", ("metro", "metri")),
            ("g", ("grammo", "grammi")),
            ("l", ("litro", "litri")),
        ]
        .into_iter()
        .collect();

        let ip = r"(?:\d{1,3}(?:[.\u{00A0}\u{202F}]\d{3})+|\d+)";
        ItTables {
            units,
            re_duration_hm: Regex::new(r"\b(\d{1,2})h(\d{2})\b").unwrap(),
            re_time_range: Regex::new(r"\b(\d{1,2})[:.](\d{2})\s*[-–—]\s*(\d{1,2})[:.](\d{2})\b")
                .unwrap(),
            re_time: Regex::new(r"\b(\d{1,2}):(\d{2})\b").unwrap(),
            re_currency_post: Regex::new(&format!(
                r"(-?{ip})(?:,(\d{{1,2}}))?\s*(€|\$|£|CHF|EUR|USD)\b?"
            ))
            .unwrap(),
            re_currency_pre: Regex::new(&format!(
                r"(€|\$|£)\s*(-?{ip})(?:[,.](\d{{1,2}}))?"
            ))
            .unwrap(),
            re_percent_range: Regex::new(
                r"\b(\d+(?:[,.]\d+)?)\s*[-–—]\s*(\d+(?:[,.]\d+)?)\s*%",
            )
            .unwrap(),
            re_percent: Regex::new(&format!(r"(-?{ip}(?:[,.]\d+)?)\s*%")).unwrap(),
            re_unit: Regex::new(&format!(
                r"(-?{ip}(?:[,.]\d+)?)(?:\s*(km/h|m/s²|m/s|°C|℃|°F|°|km²|m²|m³|kWh|kHz|MHz|GHz|Hz|KB|MB|GB|TB|kW|MW|dB|km|cm|mm|kg|mg|ml|ms)|\s+(m|g|l)\b)"
            ))
            .unwrap(),
            re_ordinal: Regex::new(r"\b(\d+)(º|ª)\b?").unwrap(),
            re_num: Regex::new(&format!(r"(-?{ip}(?:[,.]\d+)?)")).unwrap(),
            re_kmh_bare: Regex::new(r"(?i)\bkm/h\b").unwrap(),
        }
    })
}

fn it_currency_words(sym: &str, neg: bool, int_raw: &str, frac_opt: Option<&str>) -> String {
    let n_int: i128 = strip_dot_space_seps(int_raw).parse().unwrap_or(0);
    let (sing, plur, sub_s, sub_p) = match sym {
        "€" | "EUR" => ("euro", "euro", "centesimo", "centesimi"),
        "$" | "USD" => ("dollaro", "dollari", "centesimo", "centesimi"),
        "£" => ("sterlina", "sterline", "penny", "pence"),
        _ => ("franco", "franchi", "centesimo", "centesimi"),
    };
    let pref = if neg { "meno " } else { "" };
    let unit = if n_int == 1 { sing } else { plur };
    if let Some(fp) = frac_opt {
        let cents: i128 = if fp.len() == 1 {
            fp.parse::<i128>().unwrap_or(0) * 10
        } else {
            fp.parse().unwrap_or(0)
        };
        if cents == 0 {
            return format!("{pref}{} {unit}", it_int_to_words(n_int));
        }
        if n_int == 0 {
            let cu = if cents == 1 { sub_s } else { sub_p };
            return format!("{pref}{} {cu}", it_int_to_words(cents));
        }
        return format!(
            "{pref}{} {unit} e {}",
            it_int_to_words(n_int),
            it_int_to_words(cents)
        );
    }
    format!("{pref}{} {unit}", it_int_to_words(n_int))
}

pub fn normalize_it(text: &str) -> String {
    let t = it_tables();
    let cfg = it_hard_cfg();

    let s = normalize_unicode_minus(text);
    let s = normalize_web_files_versions(&s, cfg);
    let s = normalize_numeric_dates(&s, cfg, false);
    let s = normalize_codes_and_phones(&s, cfg);
    let s = normalize_zero_padded_hyphen_codes(&s, cfg);

    // Superscript powers (e.g. 10⁻¹², 10⁶, 2², 2³)
    let s = normalize_superscript_powers(&s, |base, neg, exp| {
        let b = it_decimal_to_words(base);
        if neg {
            format!("{b} alla meno {}", it_int_to_words(exp))
        } else if exp == 2 {
            format!("{b} al quadrato")
        } else if exp == 3 {
            format!("{b} al cubo")
        } else {
            format!("{b} alla {}", it_int_to_words(exp))
        }
    });

    // Durations & times
    let s = t
        .re_duration_hm
        .replace_all(&s, |c: &Captures| {
            let h: i128 = c[1].parse().unwrap_or(0);
            let m: i128 = c[2].parse().unwrap_or(0);
            let hu = if h == 1 { "ora" } else { "ore" };
            let hw = if h == 1 {
                "un'".to_string()
            } else {
                format!("{} ", it_int_to_words(h))
            };
            if m == 0 {
                format!("{hw}{hu}")
            } else {
                format!("{hw}{hu} e {}", it_int_to_words(m))
            }
        })
        .into_owned();
    let s = t
        .re_time_range
        .replace_all(&s, |c: &Captures| {
            format!("{}:{} alle {}:{}", &c[1], &c[2], &c[3], &c[4])
        })
        .into_owned();
    let s = replace_bounded(
        &t.re_time,
        &s,
        |src, start, end| {
            !prev_char(src, start).is_some_and(|c| c.is_alphanumeric() || c == ':')
                && !next_char(src, end).is_some_and(|c| c.is_alphanumeric() || c == ':')
        },
        |c| {
            let hh: i128 = c[1].parse().unwrap_or(99);
            let mm: i128 = c[2].parse().unwrap_or(99);
            if (0..=23).contains(&hh) && (0..=59).contains(&mm) {
                if mm == 0 {
                    it_int_to_words(hh)
                } else {
                    format!("{} e {}", it_int_to_words(hh), it_int_to_words(mm))
                }
            } else {
                c[0].to_string()
            }
        },
    );

    // Numeric ranges & math
    let s = normalize_numeric_ranges(&s, "a", false, it_decimal_to_words);
    const IT_MATH: MathFracWords = MathFracWords {
        and_half: "e mezzo",
        half: "un mezzo",
        quarter: "un quarto",
        three_quarters: "tre quarti",
        third: "un terzo",
        two_thirds: "due terzi",
        plus: "più",
        minus: "meno",
        times: "per",
        by: "per",
        equals: "uguale",
        plus_minus: "più o meno",
        gte: "maggiore o uguale a",
        lte: "minore o uguale a",
    };
    let s = normalize_fractions_and_math(&s, &IT_MATH, false);

    // Currencies
    let s = replace_bounded(
        &t.re_currency_post,
        &s,
        |src, start, end| {
            !prev_char(src, start).is_some_and(is_latin_alnum_or_slash)
                && !next_char(src, end).is_some_and(|c| c.is_alphabetic())
        },
        |c| {
            let raw = &c[1];
            let neg = raw.starts_with('-');
            let body = raw.trim_start_matches('-');
            it_currency_words(&c[3], neg, body, c.get(2).map(|m| m.as_str()))
        },
    );
    let s = replace_bounded(
        &t.re_currency_pre,
        &s,
        |src, start, end| {
            !prev_char(src, start).is_some_and(is_latin_alnum_or_slash)
                && !next_char(src, end).is_some_and(|c| c.is_alphanumeric())
        },
        |c| {
            let raw = &c[2];
            let neg = raw.starts_with('-');
            let body = raw.trim_start_matches('-');
            it_currency_words(&c[1], neg, body, c.get(3).map(|m| m.as_str()))
        },
    );

    // Percentages
    let s = t
        .re_percent_range
        .replace_all(&s, |c: &Captures| {
            format!(
                "{} a {} per cento",
                it_decimal_to_words(&c[1]),
                it_decimal_to_words(&c[2])
            )
        })
        .into_owned();
    let s = t
        .re_percent
        .replace_all(&s, |c: &Captures| {
            format!("{} per cento", it_decimal_to_words(&c[1]))
        })
        .into_owned();

    // Units & temperatures
    let s = replace_bounded(
        &t.re_unit,
        &s,
        |src, start, end| {
            !prev_char(src, start).is_some_and(is_latin_alnum_or_slash)
                && !next_char(src, end).is_some_and(|c| c.is_alphabetic())
        },
        |c| {
            let raw = &c[1];
            let unit_k = c
                .get(2)
                .or_else(|| c.get(3))
                .map(|m| m.as_str())
                .unwrap_or("");
            let is_one = matches!(raw.trim_start_matches('-'), "1");
            let u = t
                .units
                .get(unit_k)
                .map(|&(sg, pl)| if is_one { sg } else { pl })
                .unwrap_or(unit_k);
            format!("{} {u}", it_decimal_to_words(raw))
        },
    );
    let s = t
        .re_kmh_bare
        .replace_all(&s, "chilometri all'ora")
        .into_owned();

    // Ordinals
    let s = t
        .re_ordinal
        .replace_all(&s, |c: &Captures| {
            let n: i128 = c[1].parse().unwrap_or(0);
            it_ordinal(n, &c[2] == "ª")
        })
        .into_owned();

    // Short model codes
    let s = normalize_short_model_codes(&s, cfg);

    // Remaining standalone numbers
    let s = replace_bounded(
        &t.re_num,
        &s,
        |src, start, end| {
            !prev_char(src, start).is_some_and(is_latin_alnum_or_slash)
                && !next_char(src, end).is_some_and(is_latin_alnum_or_slash)
        },
        |c| it_decimal_to_words(&c[1]),
    );

    collapse_ws(&s)
}
