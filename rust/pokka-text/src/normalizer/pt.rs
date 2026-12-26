//! Portuguese (pt-BR / pt-PT) text normalizer.

use super::common::{
    collapse_ws, digits_to_words, is_latin_alnum_or_slash, next_char, normalize_codes_and_phones,
    normalize_fractions_and_math, normalize_numeric_dates, normalize_numeric_ranges,
    normalize_short_model_codes, normalize_superscript_powers, normalize_unicode_minus,
    normalize_web_files_versions, normalize_zero_padded_hyphen_codes, prev_char, replace_bounded,
    split_euro_num, HardTextLang, MathFracWords,
};
use regex::{Captures, Regex};
use std::collections::HashMap;
use std::sync::OnceLock;

const PT_ONES: &[&str] = &[
    "zero",
    "um",
    "dois",
    "três",
    "quatro",
    "cinco",
    "seis",
    "sete",
    "oito",
    "nove",
    "dez",
    "onze",
    "doze",
    "treze",
    "quatorze",
    "quinze",
    "dezesseis",
    "dezessete",
    "dezoito",
    "dezenove",
];
const PT_TENS: &[&str] = &[
    "",
    "dez",
    "vinte",
    "trinta",
    "quarenta",
    "cinquenta",
    "sessenta",
    "setenta",
    "oitenta",
    "noventa",
];
const PT_HUNDREDS: &[&str] = &[
    "",
    "cento",
    "duzentos",
    "trezentos",
    "quatrocentos",
    "quinhentos",
    "seiscentos",
    "setecentos",
    "oitocentos",
    "novecentos",
];
const PT_MONTHS: &[&str] = &[
    "",
    "janeiro",
    "fevereiro",
    "março",
    "abril",
    "maio",
    "junho",
    "julho",
    "agosto",
    "setembro",
    "outubro",
    "novembro",
    "dezembro",
];
const PT_LETTERS: [&str; 26] = [
    "á", "bê", "cê", "dê", "é", "efe", "gê", "agá", "i", "jota", "cá", "ele", "eme", "ene", "ó",
    "pê", "quê", "erre", "esse", "tê", "u", "vê", "dáblio", "xis", "ípsilon", "zê",
];

pub fn pt_int_to_words(n: i128) -> String {
    if n == i128::MIN {
        return n.to_string();
    }
    if n < 0 {
        return format!("menos {}", pt_int_to_words(-n));
    }
    if n < 20 {
        return PT_ONES[n as usize].to_string();
    }
    if n < 100 {
        let (q, r) = (n / 10, n % 10);
        return if r == 0 {
            PT_TENS[q as usize].to_string()
        } else {
            format!("{} e {}", PT_TENS[q as usize], PT_ONES[r as usize])
        };
    }
    if n == 100 {
        return "cem".to_string();
    }
    if n < 1000 {
        let (q, r) = (n / 100, n % 100);
        return if r == 0 {
            PT_HUNDREDS[q as usize].to_string()
        } else {
            format!("{} e {}", PT_HUNDREDS[q as usize], pt_int_to_words(r))
        };
    }
    if n < 1_000_000 {
        let (q, r) = (n / 1000, n % 1000);
        let head = if q == 1 {
            "mil".to_string()
        } else {
            format!("{} mil", pt_int_to_words(q))
        };
        return if r == 0 {
            head
        } else if r < 100 || r % 100 == 0 {
            format!("{head} e {}", pt_int_to_words(r))
        } else {
            format!("{head} {}", pt_int_to_words(r))
        };
    }
    if n < 1_000_000_000 {
        let (q, r) = (n / 1_000_000, n % 1_000_000);
        let head = if q == 1 {
            "um milhão".to_string()
        } else {
            format!("{} milhões", pt_int_to_words(q))
        };
        return if r == 0 {
            head
        } else {
            format!("{head} {}", pt_int_to_words(r))
        };
    }
    if n < 1_000_000_000_000 {
        let (q, r) = (n / 1_000_000_000, n % 1_000_000_000);
        let head = if q == 1 {
            "um bilhão".to_string()
        } else {
            format!("{} bilhões", pt_int_to_words(q))
        };
        return if r == 0 {
            head
        } else {
            format!("{head} {}", pt_int_to_words(r))
        };
    }
    pt_digits_to_words(&n.to_string())
}

fn pt_digits_to_words(s: &str) -> String {
    digits_to_words(s, PT_ONES, " ")
}

pub fn pt_decimal_to_words(num_s: &str) -> String {
    let (neg, ip, fp_opt) = split_euro_num(num_s);
    let head = if ip.is_empty() {
        "zero".to_string()
    } else {
        pt_int_to_words(ip.parse().unwrap_or(0))
    };
    let val = if let Some(fp) = fp_opt {
        let tail = if fp.len() <= 2 && !fp.starts_with('0') {
            pt_int_to_words(fp.parse().unwrap_or(0))
        } else {
            pt_digits_to_words(&fp)
        };
        format!("{head} vírgula {tail}")
    } else {
        head
    };
    if neg {
        format!("menos {val}")
    } else {
        val
    }
}

fn pt_currency_to_words(num_s: &str, sing: &str, plur: &str, sub_s: &str, sub_p: &str) -> String {
    let (neg, ip, fp_opt) = split_euro_num(num_s);
    let pref = if neg { "menos " } else { "" };
    let n_int: i128 = ip.parse().unwrap_or(0);
    if let Some(fp) = fp_opt {
        if fp.len() == 2 {
            let cents: i128 = fp.parse().unwrap_or(0);
            let unit = if n_int == 1 { sing } else { plur };
            if cents == 0 {
                return format!("{pref}{} {unit}", pt_int_to_words(n_int));
            }
            let c_unit = if cents == 1 { sub_s } else { sub_p };
            if n_int == 0 {
                return format!("{pref}{} {c_unit}", pt_int_to_words(cents));
            }
            return format!(
                "{pref}{} {unit} e {} {c_unit}",
                pt_int_to_words(n_int),
                pt_int_to_words(cents)
            );
        }
        return format!("{pref}{} {plur}", pt_decimal_to_words(num_s));
    }
    let unit = if n_int == 1 { sing } else { plur };
    format!("{pref}{} {unit}", pt_int_to_words(n_int))
}

fn pt_ordinal_to_words(n: u32, fem: bool) -> Option<String> {
    let base = match n {
        1 => "primeir",
        2 => "segund",
        3 => "terceir",
        4 => "quart",
        5 => "quint",
        6 => "sext",
        7 => "sétim",
        8 => "oitav",
        9 => "non",
        10 => "décim",
        20 => "vigésim",
        30 => "trigésim",
        50 => "quinquagésim",
        100 => "centésim",
        _ => return None,
    };
    Some(format!("{base}{}", if fem { "a" } else { "o" }))
}

fn pt_format_date(day: u32, month: u32, year: Option<i128>, _prefix: &str) -> String {
    let d_w = pt_int_to_words(day as i128);
    let m_w = PT_MONTHS.get(month as usize).copied().unwrap_or("");
    if let Some(y) = year {
        format!("{d_w} de {m_w} de {}", pt_int_to_words(y))
    } else {
        format!("{d_w} de {m_w}")
    }
}

fn pt_hard_cfg() -> &'static HardTextLang {
    static CFG: OnceLock<HardTextLang> = OnceLock::new();
    CFG.get_or_init(|| HardTextLang {
        dot: "ponto",
        version_dot: "ponto",
        slash: "barra",
        at: "arroba",
        dash: "hífen",
        underscore: "sublinhado",
        colon: "dois pontos",
        plus: "mais",
        number_word: "número",
        digits: [
            "zero", "um", "dois", "três", "quatro", "cinco", "seis", "sete", "oito", "nove",
        ],
        letters: Some(PT_LETTERS),
        date_preps: &["em", "dia", "no", "até", "desde", "antes", "depois", "de"],
        phone_preps: &[
            "ligue", "ligar", "telefone", "tel", "número", "para", "pelo",
        ],
        int_to_words: pt_int_to_words,
        format_date: pt_format_date,
    })
}

struct PtTables {
    units_sp: HashMap<&'static str, (&'static str, &'static str)>,
    re_numero: Regex,
    re_h_range: Regex,
    re_dur_hm: Regex,
    re_bare_h: Regex,
    re_colon_range: Regex,
    re_colon_time: Regex,
    re_brl_range: Regex,
    re_brl: Regex,
    re_euro: Regex,
    re_dollar: Regex,
    re_pound: Regex,
    re_percent: Regex,
    re_ordinal: Regex,
    re_num_unit: Regex,
    re_unit_standalone: Regex,
    re_gate_code: Regex,
    re_24_7: Regex,
    re_abbrevs: Vec<(Regex, &'static str)>,
    re_num: Regex,
}

fn pt_tables() -> &'static PtTables {
    static T: OnceLock<PtTables> = OnceLock::new();
    T.get_or_init(|| {
        let ip = r"(?:\d{1,3}(?:[.\s\u{00a0}]\d{3})+|\d+)";
        let units_sp: HashMap<&'static str, (&'static str, &'static str)> = [
            ("°C", ("grau Celsius", "graus Celsius")),
            ("℃", ("grau Celsius", "graus Celsius")),
            ("°F", ("grau Fahrenheit", "graus Fahrenheit")),
            ("°", ("grau", "graus")),
            ("km/h", ("quilômetro por hora", "quilômetros por hora")),
            ("m/s²", ("metro por segundo ao quadrado", "metros por segundo ao quadrado")),
            ("m/s", ("metro por segundo", "metros por segundo")),
            ("m²", ("metro quadrado", "metros quadrados")),
            ("m³", ("metro cúbico", "metros cúbicos")),
            ("kWh", ("quilowatt-hora", "quilowatts-hora")),
            ("km", ("quilômetro", "quilômetros")),
            ("cm", ("centímetro", "centímetros")),
            ("mm", ("milímetro", "milímetros")),
            ("kg", ("quilograma", "quilogramas")),
            ("mg", ("miligrama", "miligramas")),
            ("ml", ("mililitro", "mililitros")),
            ("ms", ("milissegundo", "milissegundos")),
            ("Hz", ("hertz", "hertz")),
            ("kHz", ("quilohertz", "quilohertz")),
            ("MHz", ("megahertz", "megahertz")),
            ("GHz", ("gigahertz", "gigahertz")),
            ("KB", ("quilobyte", "quilobytes")),
            ("MB", ("megabyte", "megabytes")),
            ("GB", ("gigabyte", "gigabytes")),
            ("TB", ("terabyte", "terabytes")),
            ("kW", ("quilowatt", "quilowatts")),
            ("MW", ("megawatt", "megawatts")),
            ("dB", ("decibel", "decibéis")),
            ("m", ("metro", "metros")),
        ]
        .into_iter()
        .collect();

        PtTables {
            units_sp,
            re_numero: Regex::new(r"(?i)\bn\.?º\s*([A-Z0-9]+(?:-[A-Z0-9]+)*)\b").unwrap(),
            re_h_range: Regex::new(r"(?i)\b([01]?\d|2[0-3])\s*[-–—]\s*([01]?\d|2[0-3])\s*h\b")
                .unwrap(),
            re_dur_hm: Regex::new(r"(?i)\b(\d{1,2})\s*h\s*([0-5]\d)\b").unwrap(),
            re_bare_h: Regex::new(r"(?i)\b([01]?\d|2[0-3])h\b").unwrap(),
            re_colon_range: Regex::new(
                r"\b([01]?\d|2[0-3]):([0-5]\d)\s*[-–—]\s*([01]?\d|2[0-3]):([0-5]\d)\b"
            )
            .unwrap(),
            re_colon_time: Regex::new(r"\b([01]?\d|2[0-3]):([0-5]\d)\b").unwrap(),
            re_brl_range: Regex::new(&format!(
                r"R\$\s*({ip}(?:,\d+)?)\s*[-–—]\s*({ip}(?:,\d+)?)"
            ))
            .unwrap(),
            re_brl: Regex::new(&format!(r"(-?)R\$\s*({ip}(?:,\d+)?)")).unwrap(),
            re_euro: Regex::new(&format!(
                r"(-?{ip}(?:,\d+)?)\s*€|(-?)€\s*({ip}(?:,\d+)?)"
            ))
            .unwrap(),
            re_dollar: Regex::new(&format!(
                r"(-?)(?:US)?\$\s*({ip}(?:[,.]\d+)?)|(-?{ip}(?:[,.]\d+)?)\s*(?:US)?\$"
            ))
            .unwrap(),
            re_pound: Regex::new(&format!(
                r"(-?)£\s*({ip}(?:[,.]\d+)?)|(-?{ip}(?:[,.]\d+)?)\s*£"
            ))
            .unwrap(),
            re_percent: Regex::new(&format!(r"(-?{ip}(?:[,.]\d+)?)\s*%")).unwrap(),
            re_ordinal: Regex::new(r"\b(\d{1,3})\.?([ºª])").unwrap(),
            re_num_unit: Regex::new(&format!(
                r"(-?{ip}(?:[,.]\d+)?)(?:\s*(km/h|m/s²|m/s|°C|℃|°F|°|m²|m³|kWh|kHz|MHz|GHz|Hz|KB|MB|GB|TB|kW|MW|dB|km|cm|mm|kg|mg|ml|ms)|\s+(m))"
            ))
            .unwrap(),
            re_unit_standalone: Regex::new(r"(?i)\b(km/h|m/s)\b").unwrap(),
            re_gate_code: Regex::new(
                r"\b((?i:portão|plataforma|sala|voo|terminal|bloco|mesa|quarto|andar|assento|apartamento))\s+(?:([A-Z])(\d{1,4})|(\d{1,4})([A-Z]))\b"
            )
            .unwrap(),
            re_24_7: Regex::new(r"\b24/7\b").unwrap(),
            re_abbrevs: vec![
                (Regex::new(r"\bUS\$").unwrap(), "dólares americanos"),
                (Regex::new(r"\bSr\.").unwrap(), "Senhor"),
                (Regex::new(r"\bSra\.").unwrap(), "Senhora"),
                (Regex::new(r"\bDr\.").unwrap(), "Doutor"),
                (Regex::new(r"\bDra\.").unwrap(), "Doutora"),
                (Regex::new(r"(?i)\betc\.").unwrap(), "etcétera"),
            ],
            re_num: Regex::new(&format!(r"(-?{ip})(?:,(\d+))?")).unwrap(),
        }
    })
}

fn pt_speak_time(hh: i128, mm: i128) -> String {
    let hw = match hh {
        1 => "uma".to_string(),
        2 => "duas".to_string(),
        _ => pt_int_to_words(hh),
    };
    if mm == 0 {
        if hh == 1 {
            "uma hora".to_string()
        } else {
            format!("{hw} horas")
        }
    } else {
        format!("{hw} e {}", pt_int_to_words(mm))
    }
}

pub fn normalize_pt(text: &str) -> String {
    let t = pt_tables();
    let cfg = pt_hard_cfg();

    let s = normalize_unicode_minus(text);
    let s = normalize_web_files_versions(&s, cfg);
    let s = normalize_numeric_dates(&s, cfg, false);

    // `nº 7`, `nº 773102`, `nº 3B` before long-ID pass
    let s = cfg.replace_numbered_refs(&t.re_numero, &s);

    let s = normalize_codes_and_phones(&s, cfg);
    let s = normalize_zero_padded_hyphen_codes(&s, cfg);
    let s = normalize_superscript_powers(&s, |base, neg, exp| {
        let b = pt_decimal_to_words(base);
        if neg {
            format!("{b} elevado a menos {}", pt_int_to_words(exp))
        } else if exp == 2 {
            format!("{b} ao quadrado")
        } else if exp == 3 {
            format!("{b} ao cubo")
        } else {
            format!("{b} elevado a {}", pt_int_to_words(exp))
        }
    });

    // Time ranges, durations, colon times
    let s = t
        .re_h_range
        .replace_all(&s, |c: &Captures| {
            format!(
                "{} a {} horas",
                pt_int_to_words(c[1].parse().unwrap_or(0)),
                pt_int_to_words(c[2].parse().unwrap_or(0))
            )
        })
        .into_owned();
    let s = t
        .re_dur_hm
        .replace_all(&s, |c: &Captures| {
            let h: i128 = c[1].parse().unwrap_or(0);
            let m: i128 = c[2].parse().unwrap_or(0);
            let hw = match h {
                1 => "uma hora".to_string(),
                2 => "duas horas".to_string(),
                _ => format!("{} horas", pt_int_to_words(h)),
            };
            if m == 0 {
                hw
            } else {
                format!("{hw} e {}", pt_int_to_words(m))
            }
        })
        .into_owned();
    let s = t
        .re_bare_h
        .replace_all(&s, |c: &Captures| {
            let h: i128 = c[1].parse().unwrap_or(0);
            match h {
                1 => "uma hora".to_string(),
                2 => "duas horas".to_string(),
                _ => format!("{} horas", pt_int_to_words(h)),
            }
        })
        .into_owned();
    let s = t
        .re_colon_range
        .replace_all(&s, |c: &Captures| {
            format!(
                "{} às {}",
                pt_speak_time(c[1].parse().unwrap_or(0), c[2].parse().unwrap_or(0)),
                pt_speak_time(c[3].parse().unwrap_or(0), c[4].parse().unwrap_or(0))
            )
        })
        .into_owned();
    let s = replace_bounded(
        &t.re_colon_time,
        &s,
        |src, start, end| {
            !prev_char(src, start).is_some_and(|c| c.is_alphanumeric() || c == ':')
                && !next_char(src, end).is_some_and(|c| c.is_alphanumeric() || c == ':')
        },
        |c| pt_speak_time(c[1].parse().unwrap_or(0), c[2].parse().unwrap_or(0)),
    );

    // BRL currency range (`R$ 40-60`) BEFORE numeric ranges so `R$` isn't orphaned
    let s = t
        .re_brl_range
        .replace_all(&s, |c: &Captures| {
            format!(
                "{} a {} reais",
                pt_decimal_to_words(&c[1]),
                pt_decimal_to_words(&c[2])
            )
        })
        .into_owned();

    // Numeric ranges & fractions/math
    let s = normalize_numeric_ranges(&s, "a", false, pt_decimal_to_words);
    const PT_MATH: MathFracWords = MathFracWords {
        and_half: "e meio",
        half: "meio",
        quarter: "um quarto",
        three_quarters: "três quartos",
        third: "um terço",
        two_thirds: "dois terços",
        plus: "mais",
        minus: "menos",
        times: "vezes",
        by: "por",
        equals: "igual a",
        plus_minus: "mais ou menos",
        gte: "maior ou igual a",
        lte: "menor ou igual a",
    };
    let s = normalize_fractions_and_math(&s, &PT_MATH, true);

    // Currencies (R$ before $!)
    let s = replace_bounded(
        &t.re_brl,
        &s,
        |src, start, _| !prev_char(src, start).is_some_and(is_latin_alnum_or_slash),
        |c| {
            let num = format!("{}{}", &c[1], &c[2]);
            pt_currency_to_words(&num, "real", "reais", "centavo", "centavos")
        },
    );
    let s = replace_bounded(
        &t.re_euro,
        &s,
        |src, start, _| !prev_char(src, start).is_some_and(is_latin_alnum_or_slash),
        |c| {
            let num = if let Some(m1) = c.get(1) {
                m1.as_str().to_string()
            } else {
                format!("{}{}", &c[2], &c[3])
            };
            pt_currency_to_words(&num, "euro", "euros", "cêntimo", "cêntimos")
        },
    );
    let s = replace_bounded(
        &t.re_dollar,
        &s,
        |src, start, _| !prev_char(src, start).is_some_and(is_latin_alnum_or_slash),
        |c| {
            let num = if let Some(m2) = c.get(2) {
                format!("{}{}", &c[1], m2.as_str())
            } else {
                c[3].to_string()
            };
            pt_currency_to_words(&num, "dólar", "dólares", "centavo", "centavos")
        },
    );
    let s = replace_bounded(
        &t.re_pound,
        &s,
        |src, start, _| !prev_char(src, start).is_some_and(is_latin_alnum_or_slash),
        |c| {
            let num = if let Some(m2) = c.get(2) {
                format!("{}{}", &c[1], m2.as_str())
            } else {
                c[3].to_string()
            };
            pt_currency_to_words(&num, "libra", "libras", "penny", "pence")
        },
    );

    // Percentages & ordinals
    let s = replace_bounded(
        &t.re_percent,
        &s,
        |src, start, _| !prev_char(src, start).is_some_and(is_latin_alnum_or_slash),
        |c| format!("{} por cento", pt_decimal_to_words(&c[1])),
    );
    let s = t
        .re_ordinal
        .replace_all(&s, |c: &Captures| {
            let n: u32 = c[1].parse().unwrap_or(0);
            let fem = &c[2] == "ª";
            pt_ordinal_to_words(n, fem).unwrap_or_else(|| pt_int_to_words(n as i128))
        })
        .into_owned();

    // Units
    let s = replace_bounded(
        &t.re_num_unit,
        &s,
        |src, start, end| {
            !prev_char(src, start).is_some_and(is_latin_alnum_or_slash)
                && !next_char(src, end).is_some_and(|c| c.is_alphanumeric())
        },
        |c| {
            let num_s = &c[1];
            let unit = c.get(2).or_else(|| c.get(3)).unwrap().as_str();
            let &(sing, plur) = t.units_sp.get(unit).unwrap();
            let (_, ip, fp) = split_euro_num(num_s);
            let is_one = fp.is_none() && ip == "1";
            format!(
                "{} {}",
                pt_decimal_to_words(num_s),
                if is_one { sing } else { plur }
            )
        },
    );
    let s = t
        .re_unit_standalone
        .replace_all(&s, |c: &Captures| {
            if c[1].eq_ignore_ascii_case("km/h") {
                "quilômetros por hora".to_string()
            } else {
                "metros por segundo".to_string()
            }
        })
        .into_owned();

    // Gate/seat codes, model codes, 24/7 & abbreviations
    let s = cfg.replace_gate_codes(&t.re_gate_code, &s);
    let s = normalize_short_model_codes(&s, cfg);
    let s = t
        .re_24_7
        .replace_all(&s, "vinte e quatro por sete")
        .into_owned();
    let mut s = s;
    for (re, repl) in &t.re_abbrevs {
        s = re.replace_all(&s, *repl).into_owned();
    }

    // Remaining numbers
    let s = replace_bounded(
        &t.re_num,
        &s,
        |src, start, end| {
            !prev_char(src, start).is_some_and(is_latin_alnum_or_slash)
                && !next_char(src, end).is_some_and(is_latin_alnum_or_slash)
        },
        |c| {
            if let Some(fp) = c.get(2) {
                pt_decimal_to_words(&format!("{},{}", &c[1], fp.as_str()))
            } else {
                pt_decimal_to_words(&c[1])
            }
        },
    );

    collapse_ws(&s)
}
