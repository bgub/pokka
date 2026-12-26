//! Indonesian (id) text normalizer.

use super::common::{
    collapse_ws, digits_to_words, is_latin_alnum_or_slash, next_char, normalize_superscript_powers,
    normalize_unicode_minus, prev_char, replace_bounded, split_euro_num,
};
use regex::{Captures, Regex};
use std::sync::OnceLock;

const ID_ONES: [&str; 12] = [
    "nol", "satu", "dua", "tiga", "empat", "lima", "enam", "tujuh", "delapan", "sembilan",
    "sepuluh", "sebelas",
];

fn id_under_1000(n: i128) -> String {
    if n < 12 {
        return ID_ONES[n as usize].to_string();
    }
    if n < 20 {
        return format!("{} belas", ID_ONES[(n - 10) as usize]);
    }
    if n < 100 {
        let (q, r) = ((n / 10) as usize, (n % 10) as usize);
        return if r == 0 {
            format!("{} puluh", ID_ONES[q])
        } else {
            format!("{} puluh {}", ID_ONES[q], ID_ONES[r])
        };
    }
    let (h, rem) = ((n / 100) as usize, n % 100);
    let head = if h == 1 {
        "seratus".to_string()
    } else {
        format!("{} ratus", ID_ONES[h])
    };
    if rem == 0 {
        head
    } else {
        format!("{head} {}", id_under_1000(rem))
    }
}

pub fn id_int_to_words(n: i128) -> String {
    if n == i128::MIN {
        return n.to_string();
    }
    if n < 0 {
        return format!("minus {}", id_int_to_words(-n));
    }
    if n < 1000 {
        return id_under_1000(n);
    }
    if n >= 1_000_000_000_000_000 {
        return digits_to_words(&n.to_string(), &ID_ONES[..10], " ");
    }
    let scales: &[(i128, &str, bool)] = &[
        (1_000_000_000_000, "triliun", true),
        (1_000_000_000, "miliar", true),
        (1_000_000, "juta", true),
        (1_000, "ribu", false),
    ];
    let mut parts: Vec<String> = Vec::new();
    let mut rem = n;
    for &(div, label, keep_one) in scales {
        if rem >= div {
            let q = rem / div;
            rem %= div;
            if q == 1 && !keep_one && parts.is_empty() {
                parts.push("seribu".to_string());
            } else {
                parts.push(format!("{} {label}", id_under_1000(q)));
            }
        }
    }
    if rem > 0 {
        parts.push(id_under_1000(rem));
    }
    parts.join(" ")
}

pub fn id_decimal_to_words(num_s: &str) -> String {
    let (neg, ip, fp_opt) = split_euro_num(num_s);
    let head = if ip.is_empty() {
        "nol".to_string()
    } else {
        id_int_to_words(ip.parse().unwrap_or(0))
    };
    let val = if let Some(fp) = fp_opt {
        format!("{head} koma {}", digits_to_words(&fp, &ID_ONES[..10], " "))
    } else {
        head
    };
    if neg {
        format!("minus {val}")
    } else {
        val
    }
}

struct IdRes {
    re_time: Regex,
    re_rp: Regex,
    re_currency_pre: Regex,
    re_pct: Regex,
    re_unit: Regex,
    re_num: Regex,
}

fn id_res() -> &'static IdRes {
    static R: OnceLock<IdRes> = OnceLock::new();
    R.get_or_init(|| {
        let ip = r"(?:\d{1,3}(?:\.\d{3})+|\d+)";
        IdRes {
            re_time: Regex::new(r"\b(\d{1,2}):(\d{2})\b").unwrap(),
            re_rp: Regex::new(&format!(r"\bRp\.?\s*(-?{ip}(?:,\d+)?)")).unwrap(),
            re_currency_pre: Regex::new(&format!(r"(\$|€|£)\s*(-?{ip}(?:[,.]\d+)?)")).unwrap(),
            re_pct: Regex::new(&format!(r"(-?{ip}(?:[,.]\d+)?)\s*%")).unwrap(),
            re_unit: Regex::new(&format!(
                r"(-?{ip}(?:[,.]\d+)?)\s*(km/h|km/jam|°C|℃|°F|°|m²|m³|km|kg|mg|ml|cm|mm|GB|MB)"
            ))
            .unwrap(),
            re_num: Regex::new(&format!(r"(-?{ip}(?:[,.]\d+)?)")).unwrap(),
        }
    })
}

pub fn normalize_id(text: &str) -> String {
    let r = id_res();
    let s = normalize_unicode_minus(text);

    let s = normalize_superscript_powers(&s, |base, neg, exp| {
        let b = id_decimal_to_words(base);
        if neg {
            format!("{b} pangkat minus {}", id_int_to_words(exp))
        } else {
            format!("{b} pangkat {}", id_int_to_words(exp))
        }
    });

    let s = replace_bounded(
        &r.re_time,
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
                    id_int_to_words(hh)
                } else {
                    format!("{} {}", id_int_to_words(hh), id_int_to_words(mm))
                }
            } else {
                c[0].to_string()
            }
        },
    );

    let s = r
        .re_rp
        .replace_all(&s, |c: &Captures| {
            format!("{} rupiah", id_decimal_to_words(&c[1]))
        })
        .into_owned();
    let s = replace_bounded(
        &r.re_currency_pre,
        &s,
        |src, start, end| {
            !prev_char(src, start).is_some_and(is_latin_alnum_or_slash)
                && !next_char(src, end).is_some_and(|c| c.is_alphanumeric())
        },
        |c| {
            let u = match &c[1] {
                "$" => "dolar",
                "€" => "euro",
                _ => "pound",
            };
            format!("{} {u}", id_decimal_to_words(&c[2]))
        },
    );

    let s = r
        .re_pct
        .replace_all(&s, |c: &Captures| {
            format!("{} persen", id_decimal_to_words(&c[1]))
        })
        .into_owned();

    let s = replace_bounded(
        &r.re_unit,
        &s,
        |src, start, end| {
            !prev_char(src, start).is_some_and(is_latin_alnum_or_slash)
                && !next_char(src, end).is_some_and(|c| c.is_alphabetic())
        },
        |c| {
            let u = match &c[2] {
                "km/h" | "km/jam" => "kilometer per jam",
                "°C" | "℃" => "derajat Celsius",
                "°F" => "derajat Fahrenheit",
                "°" => "derajat",
                "m²" => "meter persegi",
                "m³" => "meter kubik",
                "km" => "kilometer",
                "kg" => "kilogram",
                "mg" => "miligram",
                "ml" => "mililiter",
                "cm" => "sentimeter",
                "mm" => "milimeter",
                "GB" => "gigabita",
                "MB" => "megabita",
                other => other,
            };
            format!("{} {u}", id_decimal_to_words(&c[1]))
        },
    );

    let s = replace_bounded(
        &r.re_num,
        &s,
        |src, start, end| {
            !prev_char(src, start).is_some_and(is_latin_alnum_or_slash)
                && !next_char(src, end).is_some_and(is_latin_alnum_or_slash)
        },
        |c| id_decimal_to_words(&c[1]),
    );

    collapse_ws(&s)
}
