//! Polish (pl) text normalizer.

use super::common::{
    collapse_ws, digits_to_words, is_latin_alnum_or_slash, next_char, normalize_superscript_powers,
    normalize_unicode_minus, prev_char, replace_bounded, split_euro_num, strip_space_seps,
};
use regex::{Captures, Regex};
use std::collections::HashMap;
use std::sync::OnceLock;

const PL_ONES: [&str; 20] = [
    "zero",
    "jeden",
    "dwa",
    "trzy",
    "cztery",
    "pięć",
    "sześć",
    "siedem",
    "osiem",
    "dziewięć",
    "dziesięć",
    "jedenaście",
    "dwanaście",
    "trzynaście",
    "czternaście",
    "piętnaście",
    "szesnaście",
    "siedemnaście",
    "osiemnaście",
    "dziewiętnaście",
];
const PL_TENS: [&str; 10] = [
    "",
    "dziesięć",
    "dwadzieścia",
    "trzydzieści",
    "czterdzieści",
    "pięćdziesiąt",
    "sześćdziesiąt",
    "siedemdziesiąt",
    "osiemdziesiąt",
    "dziewięćdziesiąt",
];
const PL_HUNDREDS: [&str; 10] = [
    "",
    "sto",
    "dwieście",
    "trzysta",
    "czterysta",
    "pięćset",
    "sześćset",
    "siedemset",
    "osiemset",
    "dziewięćset",
];

fn pl_plural<'a>(n: i128, one: &'a str, few: &'a str, many: &'a str) -> &'a str {
    let a = n.abs();
    if a == 1 {
        return one;
    }
    let m100 = a % 100;
    if (12..=14).contains(&m100) {
        return many;
    }
    match a % 10 {
        2..=4 => few,
        _ => many,
    }
}

fn pl_under_1000(n: i128) -> String {
    let mut parts: Vec<&str> = Vec::new();
    let h = (n / 100) as usize;
    let rem = n % 100;
    if h > 0 {
        parts.push(PL_HUNDREDS[h]);
    }
    if rem > 0 || parts.is_empty() {
        if rem < 20 {
            parts.push(PL_ONES[rem as usize]);
        } else {
            parts.push(PL_TENS[(rem / 10) as usize]);
            let u = (rem % 10) as usize;
            if u > 0 {
                parts.push(PL_ONES[u]);
            }
        }
    }
    parts.join(" ")
}

pub fn pl_int_to_words(n: i128) -> String {
    if n == i128::MIN {
        return n.to_string();
    }
    if n < 0 {
        return format!("minus {}", pl_int_to_words(-n));
    }
    if n < 1000 {
        return pl_under_1000(n);
    }
    if n >= 1_000_000_000_000 {
        return digits_to_words(&n.to_string(), &PL_ONES[..10], " ");
    }
    let scales: &[(i128, &str, &str, &str)] = &[
        (1_000_000_000, "miliard", "miliardy", "miliardów"),
        (1_000_000, "milion", "miliony", "milionów"),
        (1_000, "tysiąc", "tysiące", "tysięcy"),
    ];
    let mut parts: Vec<String> = Vec::new();
    let mut rem = n;
    for &(div, one, few, many) in scales {
        if rem >= div {
            let q = rem / div;
            rem %= div;
            if q == 1 {
                parts.push(one.to_string());
            } else {
                parts.push(format!(
                    "{} {}",
                    pl_under_1000(q),
                    pl_plural(q, one, few, many)
                ));
            }
        }
    }
    if rem > 0 {
        parts.push(pl_under_1000(rem));
    }
    parts.join(" ")
}

pub fn pl_decimal_to_words(num_s: &str) -> String {
    let (neg, ip, fp_opt) = split_euro_num(num_s);
    let head = if ip.is_empty() {
        "zero".to_string()
    } else {
        pl_int_to_words(ip.parse().unwrap_or(0))
    };
    let val = if let Some(fp) = fp_opt {
        let tail = if fp.len() <= 2 && !fp.starts_with('0') {
            pl_int_to_words(fp.parse().unwrap_or(0))
        } else {
            digits_to_words(&fp, &PL_ONES[..10], " ")
        };
        format!("{head} przecinek {tail}")
    } else {
        head
    };
    if neg {
        format!("minus {val}")
    } else {
        val
    }
}

struct PlTables {
    units: HashMap<&'static str, (&'static str, &'static str, &'static str, &'static str)>,
    re_time: Regex,
    re_currency_post: Regex,
    re_currency_pre: Regex,
    re_pct: Regex,
    re_unit: Regex,
    re_num: Regex,
}

fn pl_tables() -> &'static PlTables {
    static T: OnceLock<PlTables> = OnceLock::new();
    T.get_or_init(|| {
        let units: HashMap<&'static str, (&'static str, &'static str, &'static str, &'static str)> =
            [
                (
                    "km/h",
                    (
                        "kilometr na godzinę",
                        "kilometry na godzinę",
                        "kilometrów na godzinę",
                        "kilometra na godzinę",
                    ),
                ),
                (
                    "°C",
                    (
                        "stopień Celsjusza",
                        "stopnie Celsjusza",
                        "stopni Celsjusza",
                        "stopnia Celsjusza",
                    ),
                ),
                (
                    "℃",
                    (
                        "stopień Celsjusza",
                        "stopnie Celsjusza",
                        "stopni Celsjusza",
                        "stopnia Celsjusza",
                    ),
                ),
                (
                    "°F",
                    (
                        "stopień Fahrenheita",
                        "stopnie Fahrenheita",
                        "stopni Fahrenheita",
                        "stopnia Fahrenheita",
                    ),
                ),
                ("°", ("stopień", "stopnie", "stopni", "stopnia")),
                (
                    "m²",
                    (
                        "metr kwadratowy",
                        "metry kwadratowe",
                        "metrów kwadratowych",
                        "metra kwadratowego",
                    ),
                ),
                (
                    "m³",
                    (
                        "metr sześcienny",
                        "metry sześcienne",
                        "metrów sześciennych",
                        "metra sześciennego",
                    ),
                ),
                ("km", ("kilometr", "kilometry", "kilometrów", "kilometra")),
                ("kg", ("kilogram", "kilogramy", "kilogramów", "kilograma")),
                ("mg", ("miligram", "miligramy", "miligramów", "miligrama")),
                ("ml", ("mililitr", "mililitry", "mililitrów", "mililitra")),
                (
                    "cm",
                    ("centymetr", "centymetry", "centymetrów", "centymetra"),
                ),
                ("mm", ("milimetr", "milimetry", "milimetrów", "milimetra")),
                ("GB", ("gigabajt", "gigabajty", "gigabajtów", "gigabajta")),
                ("MB", ("megabajt", "megabajty", "megabajtów", "megabajta")),
            ]
            .into_iter()
            .collect();
        let ip = r"(?:\d{1,3}(?:[\u{00A0}\u{202F} ]\d{3})+|\d+)";
        PlTables {
            units,
            re_time: Regex::new(r"\b(\d{1,2}):(\d{2})\b").unwrap(),
            re_currency_post: Regex::new(&format!(r"(-?{ip})(?:,(\d{{1,2}}))?\s*(zł|PLN|€|\$|£)"))
                .unwrap(),
            re_currency_pre: Regex::new(&format!(r"(€|\$|£)\s*(-?{ip})(?:[,.](\d{{1,2}}))?"))
                .unwrap(),
            re_pct: Regex::new(&format!(r"(-?{ip}(?:[,.]\d+)?)\s*%")).unwrap(),
            re_unit: Regex::new(&format!(
                r"(-?{ip}(?:[,.]\d+)?)\s*(km/h|°C|℃|°F|°|m²|m³|km|kg|mg|ml|cm|mm|GB|MB)"
            ))
            .unwrap(),
            re_num: Regex::new(&format!(r"(-?{ip}(?:[,.]\d+)?)")).unwrap(),
        }
    })
}

fn pl_currency(sym: &str, neg: bool, int_raw: &str, frac_opt: Option<&str>) -> String {
    let n: i128 = strip_space_seps(int_raw)
        .replace('.', "")
        .parse()
        .unwrap_or(0);
    let pref = if neg { "minus " } else { "" };
    let (main_w, sub) = match sym {
        "zł" | "PLN" => (
            pl_plural(n, "złoty", "złote", "złotych"),
            Some(("grosz", "grosze", "groszy")),
        ),
        "€" => ("euro", Some(("cent", "centy", "centów"))),
        "$" => (
            pl_plural(n, "dolar", "dolary", "dolarów"),
            Some(("cent", "centy", "centów")),
        ),
        _ => (pl_plural(n, "funt", "funty", "funtów"), None),
    };
    if let Some(fp) = frac_opt {
        let cents: i128 = if fp.len() == 1 {
            fp.parse::<i128>().unwrap_or(0) * 10
        } else {
            fp.parse().unwrap_or(0)
        };
        if cents > 0 {
            if let Some((s1, s2, s5)) = sub {
                let sw = pl_plural(cents, s1, s2, s5);
                if n == 0 {
                    return format!("{pref}{} {sw}", pl_int_to_words(cents));
                }
                return format!(
                    "{pref}{} {main_w} {} {sw}",
                    pl_int_to_words(n),
                    pl_int_to_words(cents)
                );
            }
        }
    }
    format!("{pref}{} {main_w}", pl_int_to_words(n))
}

pub fn normalize_pl(text: &str) -> String {
    let t = pl_tables();
    let s = normalize_unicode_minus(text);

    let s = normalize_superscript_powers(&s, |base, neg, exp| {
        let b = pl_decimal_to_words(base);
        if neg {
            format!("{b} do potęgi minus {}", pl_int_to_words(exp))
        } else if exp == 2 {
            format!("{b} do kwadratu")
        } else if exp == 3 {
            format!("{b} do sześcianu")
        } else {
            format!("{b} do potęgi {}", pl_int_to_words(exp))
        }
    });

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
                    pl_int_to_words(hh)
                } else {
                    format!("{} {}", pl_int_to_words(hh), pl_int_to_words(mm))
                }
            } else {
                c[0].to_string()
            }
        },
    );

    let s = replace_bounded(
        &t.re_currency_post,
        &s,
        |src, start, end| {
            !prev_char(src, start).is_some_and(is_latin_alnum_or_slash)
                && !next_char(src, end).is_some_and(|c| c.is_alphabetic())
        },
        |c| {
            let raw = &c[1];
            pl_currency(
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
            !prev_char(src, start).is_some_and(is_latin_alnum_or_slash)
                && !next_char(src, end).is_some_and(|c| c.is_alphanumeric())
        },
        |c| {
            let raw = &c[2];
            pl_currency(
                &c[1],
                raw.starts_with('-'),
                raw.trim_start_matches('-'),
                c.get(3).map(|m| m.as_str()),
            )
        },
    );

    let s = t
        .re_pct
        .replace_all(&s, |c: &Captures| {
            format!("{} procent", pl_decimal_to_words(&c[1]))
        })
        .into_owned();

    let s = replace_bounded(
        &t.re_unit,
        &s,
        |src, start, end| {
            !prev_char(src, start).is_some_and(is_latin_alnum_or_slash)
                && !next_char(src, end).is_some_and(|c| c.is_alphabetic())
        },
        |c| {
            let raw = &c[1];
            let Some(&(one, few, many, gen_sg)) = t.units.get(&c[2]) else {
                return format!("{} {}", pl_decimal_to_words(raw), &c[2]);
            };
            let (_, ip, fp) = split_euro_num(raw);
            let u = if fp.is_some() {
                gen_sg
            } else {
                pl_plural(ip.parse().unwrap_or(0), one, few, many)
            };
            format!("{} {u}", pl_decimal_to_words(raw))
        },
    );

    let s = replace_bounded(
        &t.re_num,
        &s,
        |src, start, end| {
            !prev_char(src, start).is_some_and(is_latin_alnum_or_slash)
                && !next_char(src, end).is_some_and(is_latin_alnum_or_slash)
        },
        |c| pl_decimal_to_words(&c[1]),
    );

    collapse_ws(&s)
}
