//! Ukrainian (uk) text normalizer.

use super::common::{
    collapse_ws, digits_to_words, next_char, normalize_superscript_powers, normalize_unicode_minus,
    prev_char, replace_bounded, split_euro_num, strip_space_seps,
};
use regex::{Captures, Regex};
use std::collections::HashMap;
use std::sync::OnceLock;

#[derive(Clone, Copy, PartialEq, Eq)]
enum UkGender {
    Masc,
    Fem,
}

const UK_ONES_M: &[&str] = &[
    "нуль",
    "один",
    "два",
    "три",
    "чотири",
    "п'ять",
    "шість",
    "сім",
    "вісім",
    "дев'ять",
    "десять",
    "одинадцять",
    "дванадцять",
    "тринадцять",
    "чотирнадцять",
    "п'ятнадцять",
    "шістнадцять",
    "сімнадцять",
    "вісімнадцять",
    "дев'ятнадцять",
];
const UK_TENS: &[&str] = &[
    "",
    "десять",
    "двадцять",
    "тридцять",
    "сорок",
    "п'ятдесят",
    "шістдесят",
    "сімдесят",
    "вісімдесят",
    "дев'яносто",
];
const UK_HUNDREDS: &[&str] = &[
    "",
    "сто",
    "двісті",
    "триста",
    "чотириста",
    "п'ятсот",
    "шістсот",
    "сімсот",
    "вісімсот",
    "дев'ятсот",
];

fn uk_plural<'a>(n: i128, one: &'a str, few: &'a str, many: &'a str) -> &'a str {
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

fn uk_under_1000(n: i128, gender: UkGender) -> String {
    let mut parts: Vec<&str> = Vec::new();
    let h = (n / 100) as usize;
    let rem = n % 100;
    if h > 0 {
        parts.push(UK_HUNDREDS[h]);
    }
    if rem > 0 || parts.is_empty() {
        if rem < 20 {
            let w = match (rem, gender) {
                (1, UkGender::Fem) => "одна",
                (2, UkGender::Fem) => "дві",
                _ => UK_ONES_M[rem as usize],
            };
            parts.push(w);
        } else {
            parts.push(UK_TENS[(rem / 10) as usize]);
            let u = rem % 10;
            if u > 0 {
                let w = match (u, gender) {
                    (1, UkGender::Fem) => "одна",
                    (2, UkGender::Fem) => "дві",
                    _ => UK_ONES_M[u as usize],
                };
                parts.push(w);
            }
        }
    }
    parts.join(" ")
}

fn uk_int_gender(n: i128, gender: UkGender) -> String {
    if n == i128::MIN {
        return n.to_string();
    }
    if n < 0 {
        return format!("мінус {}", uk_int_gender(-n, gender));
    }
    if n == 0 {
        return "нуль".to_string();
    }
    if n >= 1_000_000_000_000 {
        return digits_to_words(&n.to_string(), UK_ONES_M, " ");
    }
    let scales: &[(i128, UkGender, &str, &str, &str)] = &[
        (
            1_000_000_000,
            UkGender::Masc,
            "мільярд",
            "мільярди",
            "мільярдів",
        ),
        (
            1_000_000,
            UkGender::Masc,
            "мільйон",
            "мільйони",
            "мільйонів",
        ),
        (1_000, UkGender::Fem, "тисяча", "тисячі", "тисяч"),
    ];
    let mut parts: Vec<String> = Vec::new();
    let mut rem = n;
    for &(div, g, one, few, many) in scales {
        if rem >= div {
            let q = rem / div;
            rem %= div;
            parts.push(format!(
                "{} {}",
                uk_under_1000(q, g),
                uk_plural(q, one, few, many)
            ));
        }
    }
    if rem > 0 {
        parts.push(uk_under_1000(rem, gender));
    }
    parts.join(" ")
}

pub fn uk_int_to_words(n: i128) -> String {
    uk_int_gender(n, UkGender::Masc)
}

pub fn uk_decimal_to_words(num_s: &str) -> String {
    let (neg, ip, fp_opt) = split_euro_num(num_s);
    let n_int: i128 = ip.parse().unwrap_or(0);
    let val = if let Some(fp) = fp_opt {
        let int_w = uk_int_gender(n_int, UkGender::Fem);
        let cel = uk_plural(n_int, "ціла", "цілих", "цілих");
        let fp_clean = fp.trim_end_matches('0');
        let fp_use = if fp_clean.is_empty() {
            fp.as_str()
        } else {
            fp_clean
        };
        if fp_use.len() <= 3 {
            let fval: i128 = fp_use.parse().unwrap_or(0);
            let fw = uk_int_gender(fval, UkGender::Fem);
            let denom = match fp_use.len() {
                1 => uk_plural(fval, "десята", "десятих", "десятих"),
                2 => uk_plural(fval, "сота", "сотих", "сотих"),
                _ => uk_plural(fval, "тисячна", "тисячних", "тисячних"),
            };
            format!("{int_w} {cel} {fw} {denom}")
        } else {
            format!(
                "{} кома {}",
                uk_int_to_words(n_int),
                digits_to_words(&fp, UK_ONES_M, " ")
            )
        }
    } else {
        uk_int_to_words(n_int)
    };
    if neg {
        format!("мінус {val}")
    } else {
        val
    }
}

struct UkUnit {
    gender: UkGender,
    one: &'static str,
    few: &'static str,
    many: &'static str,
    gen_sg: &'static str,
}

struct UkTables {
    units: HashMap<&'static str, UkUnit>,
    re_time: Regex,
    re_currency_post: Regex,
    re_currency_pre: Regex,
    re_percent: Regex,
    re_unit: Regex,
    re_num: Regex,
}

fn uk_tables() -> &'static UkTables {
    static T: OnceLock<UkTables> = OnceLock::new();
    T.get_or_init(|| {
        let u = |gender, one, few, many, gen_sg| UkUnit {
            gender,
            one,
            few,
            many,
            gen_sg,
        };
        let units: HashMap<&'static str, UkUnit> = [
            ("км/год", u(UkGender::Masc, "кілометр на годину", "кілометри на годину", "кілометрів на годину", "кілометра на годину")),
            ("km/h", u(UkGender::Masc, "кілометр на годину", "кілометри на годину", "кілометрів на годину", "кілометра на годину")),
            ("°C", u(UkGender::Masc, "градус Цельсія", "градуси Цельсія", "градусів Цельсія", "градуса Цельсія")),
            ("℃", u(UkGender::Masc, "градус Цельсія", "градуси Цельсія", "градусів Цельсія", "градуса Цельсія")),
            ("°F", u(UkGender::Masc, "градус Фаренгейта", "градуси Фаренгейта", "градусів Фаренгейта", "градуса Фаренгейта")),
            ("м²", u(UkGender::Masc, "квадратний метр", "квадратних метри", "квадратних метрів", "квадратного метра")),
            ("m²", u(UkGender::Masc, "квадратний метр", "квадратних метри", "квадратних метрів", "квадратного метра")),
            ("м³", u(UkGender::Masc, "кубічний метр", "кубічних метри", "кубічних метрів", "кубічного метра")),
            ("m³", u(UkGender::Masc, "кубічний метр", "кубічних метри", "кубічних метрів", "кубічного метра")),
            ("км", u(UkGender::Masc, "кілометр", "кілометри", "кілометрів", "кілометра")),
            ("km", u(UkGender::Masc, "кілометр", "кілометри", "кілометрів", "кілометра")),
            ("кг", u(UkGender::Masc, "кілограм", "кілограми", "кілограмів", "кілограма")),
            ("kg", u(UkGender::Masc, "кілограм", "кілограми", "кілограмів", "кілограма")),
            ("см", u(UkGender::Masc, "сантиметр", "сантиметри", "сантиметрів", "сантиметра")),
            ("мм", u(UkGender::Masc, "міліметр", "міліметри", "міліметрів", "міліметра")),
            ("ГБ", u(UkGender::Masc, "гігабайт", "гігабайти", "гігабайтів", "гігабайта")),
            ("GB", u(UkGender::Masc, "гігабайт", "гігабайти", "гігабайтів", "гігабайта")),
            ("МБ", u(UkGender::Masc, "мегабайт", "мегабайти", "мегабайтів", "мегабайта")),
            ("MB", u(UkGender::Masc, "мегабайт", "мегабайти", "мегабайтів", "мегабайта")),
        ]
        .into_iter()
        .collect();
        let ip = r"(?:\d{1,3}(?:[\u{00A0}\u{202F} ]\d{3})+|\d+)";
        UkTables {
            units,
            re_time: Regex::new(r"\b(\d{1,2}):(\d{2})\b").unwrap(),
            re_currency_post: Regex::new(&format!(
                r"(-?{ip})(?:[,.](\d{{1,2}}))?\s*(₴|грн\.?|€|\$|£)"
            ))
            .unwrap(),
            re_currency_pre: Regex::new(&format!(r"(₴|\$|€|£)\s*(-?{ip})(?:[,.](\d{{1,2}}))?"))
                .unwrap(),
            re_percent: Regex::new(&format!(r"(-?{ip}(?:[,.]\d+)?)\s*%")).unwrap(),
            re_unit: Regex::new(&format!(
                r"(-?{ip}(?:[,.]\d+)?)\s*(км/год|km/h|°C|℃|°F|м²|m²|м³|m³|км|km|кг|kg|см|мм|ГБ|GB|МБ|MB)"
            ))
            .unwrap(),
            re_num: Regex::new(&format!(r"(-?{ip}(?:[,.]\d+)?)")).unwrap(),
        }
    })
}

fn uk_currency_words(sym: &str, neg: bool, int_raw: &str, frac_opt: Option<&str>) -> String {
    let n_int: i128 = strip_space_seps(int_raw)
        .replace('.', "")
        .parse()
        .unwrap_or(0);
    let pref = if neg { "мінус " } else { "" };
    let (g, main_w, sub) = match sym {
        "₴" | "грн." | "грн" => (
            UkGender::Fem,
            uk_plural(n_int, "гривня", "гривні", "гривень"),
            Some((UkGender::Fem, "копійка", "копійки", "копійок")),
        ),
        "$" => (
            UkGender::Masc,
            uk_plural(n_int, "долар", "долари", "доларів"),
            Some((UkGender::Masc, "цент", "центи", "центів")),
        ),
        "€" => (
            UkGender::Masc,
            "євро",
            Some((UkGender::Masc, "цент", "центи", "центів")),
        ),
        _ => (
            UkGender::Masc,
            uk_plural(n_int, "фунт", "фунти", "фунтів"),
            None,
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
                let sw = uk_plural(cents, s1, s2, s5);
                if n_int == 0 {
                    return format!("{pref}{} {sw}", uk_int_gender(cents, sg));
                }
                return format!(
                    "{pref}{} {main_w} {} {sw}",
                    uk_int_gender(n_int, g),
                    uk_int_gender(cents, sg)
                );
            }
        }
    }
    format!("{pref}{} {main_w}", uk_int_gender(n_int, g))
}

pub fn normalize_uk(text: &str) -> String {
    let t = uk_tables();
    let s = normalize_unicode_minus(text);

    // Superscripts (10⁻¹² -> десять у степені мінус дванадцять)
    let s = normalize_superscript_powers(&s, |base, neg, exp| {
        let b = uk_decimal_to_words(base);
        if neg {
            format!("{b} у степені мінус {}", uk_int_to_words(exp))
        } else if exp == 2 {
            format!("{b} у квадраті")
        } else if exp == 3 {
            format!("{b} у кубі")
        } else {
            format!("{b} у степені {}", uk_int_to_words(exp))
        }
    });

    // Times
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
                let hw = uk_int_gender(hh, UkGender::Fem);
                let hu = uk_plural(hh, "година", "години", "годин");
                if mm == 0 {
                    format!("{hw} {hu}")
                } else {
                    let mw = uk_int_gender(mm, UkGender::Fem);
                    let mu = uk_plural(mm, "хвилина", "хвилини", "хвилин");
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
            uk_currency_words(
                &c[3],
                raw.starts_with('-'),
                raw.trim_start_matches('-'),
                c.get(2).map(|m| m.as_str()),
            )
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
            uk_currency_words(
                &c[1],
                raw.starts_with('-'),
                raw.trim_start_matches('-'),
                c.get(3).map(|m| m.as_str()),
            )
        },
    );

    // Percentages
    let s = t
        .re_percent
        .replace_all(&s, |c: &Captures| {
            let raw = &c[1];
            let (_, ip, fp) = split_euro_num(raw);
            if fp.is_some() {
                format!("{} відсотка", uk_decimal_to_words(raw))
            } else {
                let n: i128 = ip.parse().unwrap_or(0);
                format!(
                    "{} {}",
                    uk_decimal_to_words(raw),
                    uk_plural(n, "відсоток", "відсотки", "відсотків")
                )
            }
        })
        .into_owned();

    // Units
    let s = replace_bounded(
        &t.re_unit,
        &s,
        |src, start, end| {
            !prev_char(src, start).is_some_and(|c| c.is_alphanumeric() || c == '/')
                && !next_char(src, end).is_some_and(|c| c.is_alphabetic())
        },
        |c| {
            let raw = &c[1];
            let Some(u) = t.units.get(&c[2]) else {
                return format!("{} {}", uk_decimal_to_words(raw), &c[2]);
            };
            let (neg, ip, fp) = split_euro_num(raw);
            if fp.is_some() {
                format!("{} {}", uk_decimal_to_words(raw), u.gen_sg)
            } else {
                let n: i128 = ip.parse().unwrap_or(0);
                let nw = uk_int_gender(if neg { -n } else { n }, u.gender);
                format!("{nw} {}", uk_plural(n, u.one, u.few, u.many))
            }
        },
    );

    // Standalone numbers
    let s = replace_bounded(
        &t.re_num,
        &s,
        |src, start, end| {
            !prev_char(src, start).is_some_and(|c| c.is_alphanumeric() || c == '/')
                && !next_char(src, end).is_some_and(|c| c.is_alphanumeric() || c == '/')
        },
        |c| uk_decimal_to_words(&c[1]),
    );

    collapse_ws(&s)
}
