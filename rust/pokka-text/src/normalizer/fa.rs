//! Persian / Farsi (fa) text normalizer.
//! Expects Persian (`۰-۹`) and Arabic-Indic (`٠-٩`) digits to have been mapped to ASCII by `mod.rs`.

use super::common::{
    collapse_ws, digits_to_words, next_char, normalize_superscript_powers, normalize_unicode_minus,
    prev_char, replace_bounded,
};
use regex::{Captures, Regex};
use std::sync::OnceLock;

const FA_ONES: [&str; 20] = [
    "صفر",
    "یک",
    "دو",
    "سه",
    "چهار",
    "پنج",
    "شش",
    "هفت",
    "هشت",
    "نه",
    "ده",
    "یازده",
    "دوازده",
    "سیزده",
    "چهارده",
    "پانزده",
    "شانزده",
    "هفده",
    "هجده",
    "نوزده",
];
const FA_TENS: [&str; 10] = [
    "",
    "ده",
    "بیست",
    "سی",
    "چهل",
    "پنجاه",
    "شصت",
    "هفتاد",
    "هشتاد",
    "نود",
];
const FA_HUNDREDS: [&str; 10] = [
    "",
    "صد",
    "دویست",
    "سیصد",
    "چهارصد",
    "پانصد",
    "ششصد",
    "هفتصد",
    "هشتصد",
    "نهصد",
];

fn fa_under_1000(n: i128) -> String {
    let mut parts: Vec<&str> = Vec::new();
    let h = (n / 100) as usize;
    let rem = n % 100;
    if h > 0 {
        parts.push(FA_HUNDREDS[h]);
    }
    if rem > 0 || parts.is_empty() {
        if rem < 20 {
            parts.push(FA_ONES[rem as usize]);
        } else {
            parts.push(FA_TENS[(rem / 10) as usize]);
            let u = (rem % 10) as usize;
            if u > 0 {
                parts.push(FA_ONES[u]);
            }
        }
    }
    parts.join(" و ")
}

pub fn fa_int_to_words(n: i128) -> String {
    if n == i128::MIN {
        return n.to_string();
    }
    if n < 0 {
        return format!("منفی {}", fa_int_to_words(-n));
    }
    if n == 0 {
        return "صفر".to_string();
    }
    if n >= 1_000_000_000_000 {
        return digits_to_words(&n.to_string(), &FA_ONES[..10], " ");
    }
    let scales: &[(i128, &str)] = &[
        (1_000_000_000, "میلیارد"),
        (1_000_000, "میلیون"),
        (1_000, "هزار"),
    ];
    let mut parts: Vec<String> = Vec::new();
    let mut rem = n;
    for &(div, label) in scales {
        if rem >= div {
            let q = rem / div;
            rem %= div;
            if div == 1_000 && q == 1 && parts.is_empty() {
                parts.push(label.to_string());
            } else {
                parts.push(format!("{} {label}", fa_under_1000(q)));
            }
        }
    }
    if rem > 0 {
        parts.push(fa_under_1000(rem));
    }
    parts.join(" و ")
}

pub fn fa_decimal_to_words(raw: &str) -> String {
    let clean = raw.replace(',', "");
    let neg = clean.starts_with('-');
    let body = clean.trim_start_matches(['+', '-']);
    let out = if let Some((ip, fp)) = body.split_once('.') {
        let head = fa_int_to_words(ip.parse().unwrap_or(0));
        let tail = if fp.len() <= 2 && !fp.starts_with('0') {
            fa_int_to_words(fp.parse().unwrap_or(0))
        } else {
            digits_to_words(fp, &FA_ONES[..10], " ")
        };
        format!("{head} ممیز {tail}")
    } else {
        fa_int_to_words(body.parse().unwrap_or(0))
    };
    if neg {
        format!("منفی {out}")
    } else {
        out
    }
}

struct FaRes {
    re_time: Regex,
    re_temp: Regex,
    re_currency_pre: Regex,
    re_pct: Regex,
    re_unit: Regex,
    re_num: Regex,
}

fn fa_res() -> &'static FaRes {
    static R: OnceLock<FaRes> = OnceLock::new();
    R.get_or_init(|| {
        let num = r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?";
        FaRes {
            re_time: Regex::new(r"\b(\d{1,2}):(\d{2})\b").unwrap(),
            re_temp: Regex::new(&format!(r"({num})\s*(°C|℃|°F|℉)")).unwrap(),
            re_currency_pre: Regex::new(&format!(r"(\$|€|£)\s*({num})")).unwrap(),
            re_pct: Regex::new(&format!(r"({num})\s*%")).unwrap(),
            re_unit: Regex::new(&format!(r"({num})\s*(km/h|m²|m³|km|kg|mg|ml|cm|mm)")).unwrap(),
            re_num: Regex::new(&format!(r"({num})")).unwrap(),
        }
    })
}

pub fn normalize_fa(text: &str) -> String {
    let r = fa_res();
    let s = normalize_unicode_minus(text)
        .replace('\u{066B}', ".")
        .replace('\u{066C}', ",")
        .replace('\u{066A}', "%");

    // Superscripts (10⁻¹² -> ده به توان منفی دوازده)
    let s = normalize_superscript_powers(&s, |base, neg, exp| {
        let b = fa_decimal_to_words(base);
        if neg {
            format!("{b} به توان منفی {}", fa_int_to_words(exp))
        } else {
            format!("{b} به توان {}", fa_int_to_words(exp))
        }
    });

    // Times
    let s = replace_bounded(
        &r.re_time,
        &s,
        |src, start, end| {
            !prev_char(src, start).is_some_and(|c| c.is_ascii_alphanumeric() || c == ':')
                && !next_char(src, end).is_some_and(|c| c.is_ascii_alphanumeric() || c == ':')
        },
        |c| {
            let hh: i128 = c[1].parse().unwrap_or(99);
            let mm: i128 = c[2].parse().unwrap_or(99);
            if (0..=23).contains(&hh) && (0..=59).contains(&mm) {
                if mm == 0 {
                    fa_int_to_words(hh)
                } else {
                    format!("{} و {} دقیقه", fa_int_to_words(hh), fa_int_to_words(mm))
                }
            } else {
                c[0].to_string()
            }
        },
    );

    // Temperatures
    let s = r
        .re_temp
        .replace_all(&s, |c: &Captures| {
            let u = match &c[2] {
                "°C" | "℃" => "درجه سانتی‌گراد",
                _ => "درجه فارنهایت",
            };
            format!("{} {u}", fa_decimal_to_words(&c[1]))
        })
        .into_owned();

    // Currencies
    let s = replace_bounded(
        &r.re_currency_pre,
        &s,
        |src, start, end| {
            !prev_char(src, start).is_some_and(|c| c.is_ascii_alphanumeric())
                && !next_char(src, end).is_some_and(|c| c.is_ascii_alphanumeric())
        },
        |c| {
            let u = match &c[1] {
                "$" => "دلار",
                "€" => "یورو",
                _ => "پوند",
            };
            format!("{} {u}", fa_decimal_to_words(&c[2]))
        },
    );

    // Percentages
    let s = r
        .re_pct
        .replace_all(&s, |c: &Captures| {
            format!("{} درصد", fa_decimal_to_words(&c[1]))
        })
        .into_owned();

    // Units
    let s = replace_bounded(
        &r.re_unit,
        &s,
        |src, start, end| {
            !prev_char(src, start).is_some_and(|c| c.is_ascii_alphanumeric() || c == '.')
                && !next_char(src, end).is_some_and(|c| c.is_ascii_alphanumeric())
        },
        |c| {
            let u = match &c[2] {
                "km/h" => "کیلومتر بر ساعت",
                "m²" => "متر مربع",
                "m³" => "متر مکعب",
                "km" => "کیلومتر",
                "kg" => "کیلوگرم",
                "mg" => "میلی‌گرم",
                "ml" => "میلی‌لیتر",
                "cm" => "سانتی‌متر",
                "mm" => "میلی‌متر",
                other => other,
            };
            format!("{} {u}", fa_decimal_to_words(&c[1]))
        },
    );

    // Standalone numbers
    let s = replace_bounded(
        &r.re_num,
        &s,
        |src, start, end| {
            !prev_char(src, start).is_some_and(|c| c.is_ascii_alphanumeric() || c == '/')
                && !next_char(src, end).is_some_and(|c| c.is_ascii_alphanumeric() || c == '/')
        },
        |c| fa_decimal_to_words(&c[1]),
    );

    collapse_ws(&s)
}
