//! Russian (ru) text normalizer.
//! Produces unstressed Russian words so downstream lexical stress assignment runs cleanly.

use super::common::{
    collapse_ws, digits_to_words, next_char, normalize_superscript_powers, normalize_unicode_minus,
    prev_char, replace_bounded, split_euro_num, strip_space_seps,
};
use regex::{Captures, Regex};
use std::collections::HashMap;
use std::sync::OnceLock;

#[derive(Clone, Copy, PartialEq, Eq)]
enum RuGender {
    Masc,
    Fem,
}

const RU_ONES_M: &[&str] = &[
    "ноль",
    "один",
    "два",
    "три",
    "четыре",
    "пять",
    "шесть",
    "семь",
    "восемь",
    "девять",
    "десять",
    "одиннадцать",
    "двенадцать",
    "тринадцать",
    "четырнадцать",
    "пятнадцать",
    "шестнадцать",
    "семнадцать",
    "восемнадцать",
    "девятнадцать",
];
const RU_TENS: &[&str] = &[
    "",
    "десять",
    "двадцать",
    "тридцать",
    "сорок",
    "пятьдесят",
    "шестьдесят",
    "семьдесят",
    "восемьдесят",
    "девяносто",
];
const RU_HUNDREDS: &[&str] = &[
    "",
    "сто",
    "двести",
    "триста",
    "четыреста",
    "пятьсот",
    "шестьсот",
    "семьсот",
    "восемьсот",
    "девятьсот",
];

fn ru_plural<'a>(n: i128, one: &'a str, few: &'a str, many: &'a str) -> &'a str {
    let a = n.abs() % 100;
    if (11..=14).contains(&a) {
        return many;
    }
    match a % 10 {
        1 => one,
        2..=4 => few,
        _ => many,
    }
}

fn ru_under_1000(n: i128, gender: RuGender) -> String {
    let mut parts: Vec<&str> = Vec::new();
    let h = (n / 100) as usize;
    let rem = n % 100;
    if h > 0 {
        parts.push(RU_HUNDREDS[h]);
    }
    if rem > 0 || parts.is_empty() {
        if rem < 20 {
            let w = match (rem, gender) {
                (1, RuGender::Fem) => "одна",
                (2, RuGender::Fem) => "две",
                _ => RU_ONES_M[rem as usize],
            };
            parts.push(w);
        } else {
            let t = (rem / 10) as usize;
            let u = rem % 10;
            parts.push(RU_TENS[t]);
            if u > 0 {
                let w = match (u, gender) {
                    (1, RuGender::Fem) => "одна",
                    (2, RuGender::Fem) => "две",
                    _ => RU_ONES_M[u as usize],
                };
                parts.push(w);
            }
        }
    }
    parts.join(" ")
}

fn ru_int_gender(n: i128, gender: RuGender) -> String {
    if n == i128::MIN {
        return n.to_string();
    }
    if n < 0 {
        return format!("минус {}", ru_int_gender(-n, gender));
    }
    if n == 0 {
        return "ноль".to_string();
    }
    if n >= 1_000_000_000_000 {
        return ru_digits_to_words(&n.to_string());
    }
    let mut parts: Vec<String> = Vec::new();
    let mut rem = n;
    let scales: &[(i128, RuGender, &str, &str, &str)] = &[
        (
            1_000_000_000,
            RuGender::Masc,
            "миллиард",
            "миллиарда",
            "миллиардов",
        ),
        (
            1_000_000,
            RuGender::Masc,
            "миллион",
            "миллиона",
            "миллионов",
        ),
        (1_000, RuGender::Fem, "тысяча", "тысячи", "тысяч"),
    ];
    for &(div, g, one, few, many) in scales {
        if rem >= div {
            let q = rem / div;
            rem %= div;
            parts.push(format!(
                "{} {}",
                ru_under_1000(q, g),
                ru_plural(q, one, few, many)
            ));
        }
    }
    if rem > 0 {
        parts.push(ru_under_1000(rem, gender));
    }
    parts.join(" ")
}

pub fn ru_int_to_words(n: i128) -> String {
    ru_int_gender(n, RuGender::Masc)
}

fn ru_digits_to_words(s: &str) -> String {
    digits_to_words(s, RU_ONES_M, " ")
}

pub fn ru_decimal_to_words(num_s: &str) -> String {
    let (neg, ip, fp_opt) = split_euro_num(num_s);
    let n_int: i128 = ip.parse().unwrap_or(0);
    let val = if let Some(fp) = fp_opt {
        let int_w = ru_int_gender(n_int, RuGender::Fem);
        let cel = ru_plural(n_int, "целая", "целых", "целых");
        let fp_clean = fp.trim_end_matches('0');
        let fp_use = if fp_clean.is_empty() {
            fp.as_str()
        } else {
            fp_clean
        };
        if fp_use.len() <= 3 {
            let fval: i128 = fp_use.parse().unwrap_or(0);
            let fw = ru_int_gender(fval, RuGender::Fem);
            let denom = match fp_use.len() {
                1 => ru_plural(fval, "десятая", "десятых", "десятых"),
                2 => ru_plural(fval, "сотая", "сотых", "сотых"),
                _ => ru_plural(fval, "тысячная", "тысячных", "тысячных"),
            };
            format!("{int_w} {cel} {fw} {denom}")
        } else {
            format!(
                "{} запятая {}",
                ru_int_to_words(n_int),
                ru_digits_to_words(&fp)
            )
        }
    } else {
        ru_int_to_words(n_int)
    };
    if neg {
        format!("минус {val}")
    } else {
        val
    }
}

struct RuUnit {
    gender: RuGender,
    one: &'static str,
    few: &'static str,
    many: &'static str,
    gen_sg: &'static str,
}

struct RuTables {
    units: HashMap<&'static str, RuUnit>,
    re_time: Regex,
    re_currency_post: Regex,
    re_currency_pre: Regex,
    re_percent: Regex,
    re_unit: Regex,
    re_frac: Regex,
    re_num: Regex,
    re_kmh_bare: Regex,
}

fn ru_tables() -> &'static RuTables {
    static T: OnceLock<RuTables> = OnceLock::new();
    T.get_or_init(|| {
        let u = |gender, one, few, many, gen_sg| RuUnit {
            gender,
            one,
            few,
            many,
            gen_sg,
        };
        let units: HashMap<&'static str, RuUnit> = [
            ("км/ч", u(RuGender::Masc, "километр в час", "километра в час", "километров в час", "километра в час")),
            ("km/h", u(RuGender::Masc, "километр в час", "километра в час", "километров в час", "километра в час")),
            ("м/с²", u(RuGender::Masc, "метр в секунду в квадрате", "метра в секунду в квадрате", "метров в секунду в квадрате", "метра в секунду в квадрате")),
            ("m/s²", u(RuGender::Masc, "метр в секунду в квадрате", "метра в секунду в квадрате", "метров в секунду в квадрате", "метра в секунду в квадрате")),
            ("м/с", u(RuGender::Masc, "метр в секунду", "метра в секунду", "метров в секунду", "метра в секунду")),
            ("°C", u(RuGender::Masc, "градус Цельсия", "градуса Цельсия", "градусов Цельсия", "градуса Цельсия")),
            ("℃", u(RuGender::Masc, "градус Цельсия", "градуса Цельсия", "градусов Цельсия", "градуса Цельсия")),
            ("°F", u(RuGender::Masc, "градус Фаренгейта", "градуса Фаренгейта", "градусов Фаренгейта", "градуса Фаренгейта")),
            ("°", u(RuGender::Masc, "градус", "градуса", "градусов", "градуса")),
            ("м²", u(RuGender::Masc, "квадратный метр", "квадратных метра", "квадратных метров", "квадратного метра")),
            ("m²", u(RuGender::Masc, "квадратный метр", "квадратных метра", "квадратных метров", "квадратного метра")),
            ("м³", u(RuGender::Masc, "кубический метр", "кубических метра", "кубических метров", "кубического метра")),
            ("m³", u(RuGender::Masc, "кубический метр", "кубических метра", "кубических метров", "кубического метра")),
            ("км", u(RuGender::Masc, "километр", "километра", "километров", "километра")),
            ("km", u(RuGender::Masc, "километр", "километра", "километров", "километра")),
            ("см", u(RuGender::Masc, "сантиметр", "сантиметра", "сантиметров", "сантиметра")),
            ("cm", u(RuGender::Masc, "сантиметр", "сантиметра", "сантиметров", "сантиметра")),
            ("мм", u(RuGender::Masc, "миллиметр", "миллиметра", "миллиметров", "миллиметра")),
            ("mm", u(RuGender::Masc, "миллиметр", "миллиметра", "миллиметров", "миллиметра")),
            ("кг", u(RuGender::Masc, "килограмм", "килограмма", "килограммов", "килограмма")),
            ("kg", u(RuGender::Masc, "килограмм", "килограмма", "килограммов", "килограмма")),
            ("мг", u(RuGender::Masc, "миллиграмм", "миллиграмма", "миллиграммов", "миллиграмма")),
            ("mg", u(RuGender::Masc, "миллиграмм", "миллиграмма", "миллиграммов", "миллиграмма")),
            ("мл", u(RuGender::Masc, "миллилитр", "миллилитра", "миллилитров", "миллилитра")),
            ("ml", u(RuGender::Masc, "миллилитр", "миллилитра", "миллилитров", "миллилитра")),
            ("ГБ", u(RuGender::Masc, "гигабайт", "гигабайта", "гигабайт", "гигабайта")),
            ("GB", u(RuGender::Masc, "гигабайт", "гигабайта", "гигабайт", "гигабайта")),
            ("МБ", u(RuGender::Masc, "мегабайт", "мегабайта", "мегабайт", "мегабайта")),
            ("MB", u(RuGender::Masc, "мегабайт", "мегабайта", "мегабайт", "мегабайта")),
            ("кГц", u(RuGender::Masc, "килогерц", "килогерца", "килогерц", "килогерца")),
            ("kHz", u(RuGender::Masc, "килогерц", "килогерца", "килогерц", "килогерца")),
            ("МГц", u(RuGender::Masc, "мегагерц", "мегагерца", "мегагерц", "мегагерца")),
            ("MHz", u(RuGender::Masc, "мегагерц", "мегагерца", "мегагерц", "мегагерца")),
            ("ГГц", u(RuGender::Masc, "гигагерц", "гигагерца", "гигагерц", "гигагерца")),
            ("GHz", u(RuGender::Masc, "гигагерц", "гигагерца", "гигагерц", "гигагерца")),
            ("мс", u(RuGender::Fem, "миллисекунда", "миллисекунды", "миллисекунд", "миллисекунды")),
            ("ms", u(RuGender::Fem, "миллисекунда", "миллисекунды", "миллисекунд", "миллисекунды")),
            ("м", u(RuGender::Masc, "метр", "метра", "метров", "метра")),
            ("г", u(RuGender::Masc, "грамм", "грамма", "граммов", "грамма")),
            ("л", u(RuGender::Masc, "литр", "литра", "литров", "литра")),
        ]
        .into_iter()
        .collect();

        let ip = r"(?:\d{1,3}(?:[\u{00A0}\u{202F} ]\d{3})+|\d+)";
        RuTables {
            units,
            re_time: Regex::new(r"\b(\d{1,2}):(\d{2})\b").unwrap(),
            re_currency_post: Regex::new(&format!(
                r"(-?{ip})(?:[,.](\d{{1,2}}))?\s*(₽|руб\.?|€|\$|£)"
            ))
            .unwrap(),
            re_currency_pre: Regex::new(&format!(r"(\$|€|£|₽)\s*(-?{ip})(?:[,.](\d{{1,2}}))?"))
                .unwrap(),
            re_percent: Regex::new(&format!(r"(-?{ip}(?:[,.]\d+)?)\s*%")).unwrap(),
            re_unit: Regex::new(&format!(
                r"(-?{ip}(?:[,.]\d+)?)(?:\s*(км/ч|km/h|м/с²|m/s²|м/с|°C|℃|°F|°|м²|m²|м³|m³|км|km|см|cm|мм|mm|кг|kg|мг|mg|мл|ml|ГБ|GB|МБ|MB|кГц|kHz|МГц|MHz|ГГц|GHz|мс|ms)|\s+(м|г|л)\b)"
            ))
            .unwrap(),
            re_frac: Regex::new(r"(\d+)/(\d+)").unwrap(),
            re_num: Regex::new(&format!(r"(-?{ip}(?:[,.]\d+)?)")).unwrap(),
            re_kmh_bare: Regex::new(r"(?i)\b(?:km/h|км/ч)\b").unwrap(),
        }
    })
}

fn ru_currency_words(sym: &str, neg: bool, int_raw: &str, frac_opt: Option<&str>) -> String {
    let n_int: i128 = strip_space_seps(int_raw)
        .replace('.', "")
        .parse()
        .unwrap_or(0);
    let pref = if neg { "минус " } else { "" };
    let (main_w, sub) = match sym {
        "₽" | "руб." | "руб" => (
            ru_plural(n_int, "рубль", "рубля", "рублей"),
            Some((RuGender::Fem, "копейка", "копейки", "копеек")),
        ),
        "$" => (
            ru_plural(n_int, "доллар", "доллара", "долларов"),
            Some((RuGender::Masc, "цент", "цента", "центов")),
        ),
        "€" => ("евро", Some((RuGender::Masc, "цент", "цента", "центов"))),
        _ => (
            ru_plural(n_int, "фунт", "фунта", "фунтов"),
            Some((RuGender::Masc, "пенни", "пенса", "пенсов")),
        ),
    };
    if let Some(fp) = frac_opt {
        let cents: i128 = if fp.len() == 1 {
            fp.parse::<i128>().unwrap_or(0) * 10
        } else {
            fp.parse().unwrap_or(0)
        };
        if cents > 0 {
            if let Some((sg, s1, s2, s5)) = sub {
                let sw = ru_plural(cents, s1, s2, s5);
                if n_int == 0 {
                    return format!("{pref}{} {sw}", ru_int_gender(cents, sg));
                }
                return format!(
                    "{pref}{} {main_w} {} {sw}",
                    ru_int_to_words(n_int),
                    ru_int_gender(cents, sg)
                );
            }
        }
    }
    format!("{pref}{} {main_w}", ru_int_to_words(n_int))
}

pub fn normalize_ru(text: &str) -> String {
    let t = ru_tables();
    let s = normalize_unicode_minus(text);

    // Superscript powers (e.g. 10⁻¹², 10⁶, 2², 2³)
    let s = normalize_superscript_powers(&s, |base, neg, exp| {
        let b = ru_decimal_to_words(base);
        if neg {
            format!("{b} в степени минус {}", ru_int_to_words(exp))
        } else if exp == 2 {
            format!("{b} в квадрате")
        } else if exp == 3 {
            format!("{b} в кубе")
        } else {
            format!("{b} в степени {}", ru_int_to_words(exp))
        }
    });

    // Common Unicode fractions & math symbols
    let s = s
        .replace('½', "одна вторая")
        .replace('¼', "одна четверть")
        .replace('¾', "три четверти")
        .replace('⅓', "одна третья")
        .replace('⅔', "две трети")
        .replace('±', "плюс минус ");

    // Clock times (HH:MM)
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
                let hw = ru_int_to_words(hh);
                let hu = ru_plural(hh, "час", "часа", "часов");
                if mm == 0 {
                    format!("{hw} {hu}")
                } else {
                    let mw = ru_int_gender(mm, RuGender::Fem);
                    let mu = ru_plural(mm, "минута", "минуты", "минут");
                    format!("{hw} {hu} {mw} {mu}")
                }
            } else {
                c[0].to_string()
            }
        },
    );

    // Currencies
    let s = replace_bounded(
        &t.re_currency_post,
        &s,
        |src, start, end| {
            !prev_char(src, start).is_some_and(|c| c.is_alphanumeric() || c == '/')
                && !next_char(src, end).is_some_and(|c| c.is_alphabetic())
        },
        |c| {
            let raw = &c[1];
            let neg = raw.starts_with('-');
            let body = raw.trim_start_matches('-');
            ru_currency_words(&c[3], neg, body, c.get(2).map(|m| m.as_str()))
        },
    );
    let s = replace_bounded(
        &t.re_currency_pre,
        &s,
        |src, start, end| {
            !prev_char(src, start).is_some_and(|c| c.is_alphanumeric() || c == '/')
                && !next_char(src, end).is_some_and(|c| c.is_alphanumeric())
        },
        |c| {
            let raw = &c[2];
            let neg = raw.starts_with('-');
            let body = raw.trim_start_matches('-');
            ru_currency_words(&c[1], neg, body, c.get(3).map(|m| m.as_str()))
        },
    );

    // Percentages
    let s = t
        .re_percent
        .replace_all(&s, |c: &Captures| {
            let raw = &c[1];
            let (_, ip, fp) = split_euro_num(raw);
            if fp.is_some() {
                format!("{} процента", ru_decimal_to_words(raw))
            } else {
                let n: i128 = ip.parse().unwrap_or(0);
                format!(
                    "{} {}",
                    ru_decimal_to_words(raw),
                    ru_plural(n, "процент", "процента", "процентов")
                )
            }
        })
        .into_owned();

    // Units & temperatures
    let s = replace_bounded(
        &t.re_unit,
        &s,
        |src, start, end| {
            !prev_char(src, start).is_some_and(|c| c.is_alphanumeric() || c == '/')
                && !next_char(src, end).is_some_and(|c| c.is_alphabetic())
        },
        |c| {
            let raw = &c[1];
            let uk = c
                .get(2)
                .or_else(|| c.get(3))
                .map(|m| m.as_str())
                .unwrap_or("");
            let Some(u) = t.units.get(uk) else {
                return format!("{} {uk}", ru_decimal_to_words(raw));
            };
            let (neg, ip, fp) = split_euro_num(raw);
            if fp.is_some() {
                format!("{} {}", ru_decimal_to_words(raw), u.gen_sg)
            } else {
                let n: i128 = ip.parse().unwrap_or(0);
                let num_w = ru_int_gender(if neg { -n } else { n }, u.gender);
                format!("{num_w} {}", ru_plural(n, u.one, u.few, u.many))
            }
        },
    );
    let s = t
        .re_kmh_bare
        .replace_all(&s, "километров в час")
        .into_owned();

    // Simple ASCII fractions (1/2, 1/3, 3/4)
    let s = replace_bounded(
        &t.re_frac,
        &s,
        |src, start, end| {
            !prev_char(src, start).is_some_and(|c| c.is_alphanumeric() || c == '/' || c == '.')
                && !next_char(src, end).is_some_and(|c| c.is_alphanumeric() || c == '/' || c == '.')
        },
        |c| match (&c[1], &c[2]) {
            ("1", "2") => "одна вторая".to_string(),
            ("1", "3") => "одна третья".to_string(),
            ("2", "3") => "две трети".to_string(),
            ("1", "4") => "одна четверть".to_string(),
            ("3", "4") => "три четверти".to_string(),
            _ => c[0].to_string(),
        },
    );

    // Remaining standalone numbers (protecting Latin/Cyrillic attached codes like T-34 or H264)
    let s = replace_bounded(
        &t.re_num,
        &s,
        |src, start, end| {
            !prev_char(src, start).is_some_and(|c| c.is_alphanumeric() || c == '/')
                && !next_char(src, end).is_some_and(|c| c.is_alphanumeric() || c == '/')
        },
        |c| ru_decimal_to_words(&c[1]),
    );

    collapse_ws(&s)
}
