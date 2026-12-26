//! Urdu (ur) text normalizer.
//! Covers full 0–99 Urdu number words, South Asian scales (سو/ہزار/لاکھ/کروڑ/ارب),
//! Urdu/Persian (`۰-۹`) and ASCII digits, percentages, currencies, units, and superscripts.

use super::common::{
    collapse_ws, digits_to_words, next_char, normalize_superscript_powers, normalize_unicode_minus,
    prev_char, replace_bounded,
};
use regex::{Captures, Regex};
use std::sync::OnceLock;

const UR_0_99: [&str; 100] = [
    "صفر",
    "ایک",
    "دو",
    "تین",
    "چار",
    "پانچ",
    "چھ",
    "سات",
    "آٹھ",
    "نو",
    "دس",
    "گیارہ",
    "بارہ",
    "تیرہ",
    "چودہ",
    "پندرہ",
    "سولہ",
    "سترہ",
    "اٹھارہ",
    "انیس",
    "بیس",
    "اکیس",
    "بائیس",
    "تئیس",
    "چوبیس",
    "پچیس",
    "چھبیس",
    "ستائیس",
    "اٹھائیس",
    "انتیس",
    "تیس",
    "اکتیس",
    "بتیس",
    "تینتیس",
    "چونتیس",
    "پینتیس",
    "چھتیس",
    "سینتیس",
    "اڑتیس",
    "انتالیس",
    "چالیس",
    "اکتالیس",
    "بیالیس",
    "تینتالیس",
    "چوالیس",
    "پینتالیس",
    "چھیالیس",
    "سینتالیس",
    "اڑتالیس",
    "انچاس",
    "پچاس",
    "اکاون",
    "باون",
    "ترپن",
    "چون",
    "پچپن",
    "چھپن",
    "ستاون",
    "اٹھاون",
    "انسٹھ",
    "ساٹھ",
    "اکسٹھ",
    "باسٹھ",
    "ترسٹھ",
    "چونسٹھ",
    "پینسٹھ",
    "چھیاسٹھ",
    "سڑسٹھ",
    "اڑسٹھ",
    "انہتر",
    "ستر",
    "اکہتر",
    "بہتر",
    "تہتر",
    "چوہتر",
    "پچہتر",
    "چھہتر",
    "ستتر",
    "اٹھتر",
    "اناسی",
    "اسی",
    "اکیاسی",
    "بیاسی",
    "تراسی",
    "چوراسی",
    "پچاسی",
    "چھیاسی",
    "ستاسی",
    "اٹھاسی",
    "نواسی",
    "نوے",
    "اکانوے",
    "بانوے",
    "ترانوے",
    "چورانوے",
    "پچانوے",
    "چھیانوے",
    "ستانوے",
    "اٹھانوے",
    "ننانوے",
];

pub fn ur_int_to_words(n: i128) -> String {
    if n == i128::MIN {
        return n.to_string();
    }
    if n < 0 {
        return format!("منفی {}", ur_int_to_words(-n));
    }
    if n < 100 {
        return UR_0_99[n as usize].to_string();
    }
    if n >= 100_000_000_000 {
        return digits_to_words(&n.to_string(), &UR_0_99[..10], " ");
    }
    let scales: &[(i128, &str)] = &[
        (1_000_000_000, "ارب"),
        (10_000_000, "کروڑ"),
        (100_000, "لاکھ"),
        (1_000, "ہزار"),
        (100, "سو"),
    ];
    let mut parts: Vec<String> = Vec::new();
    let mut rem = n;
    for &(div, label) in scales {
        if rem >= div {
            let q = rem / div;
            rem %= div;
            parts.push(format!("{} {label}", ur_int_to_words(q)));
        }
    }
    if rem > 0 {
        parts.push(UR_0_99[rem as usize].to_string());
    }
    parts.join(" ")
}

pub fn ur_decimal_to_words(raw: &str) -> String {
    let clean = raw.replace(',', "");
    let neg = clean.starts_with('-');
    let body = clean.trim_start_matches(['+', '-']);
    let out = if let Some((ip, fp)) = body.split_once('.') {
        format!(
            "{} اعشاریہ {}",
            ur_int_to_words(ip.parse().unwrap_or(0)),
            digits_to_words(fp, &UR_0_99[..10], " ")
        )
    } else {
        ur_int_to_words(body.parse().unwrap_or(0))
    };
    if neg {
        format!("منفی {out}")
    } else {
        out
    }
}

struct UrRes {
    re_time: Regex,
    re_temp: Regex,
    re_currency_pre: Regex,
    re_pct: Regex,
    re_unit: Regex,
    re_num: Regex,
}

fn ur_res() -> &'static UrRes {
    static R: OnceLock<UrRes> = OnceLock::new();
    R.get_or_init(|| {
        let ip = r"(?:\d{1,3}(?:,\d{2,3})+|\d+)";
        let num = format!(r"-?{ip}(?:\.\d+)?");
        UrRes {
            re_time: Regex::new(r"\b(\d{1,2}):(\d{2})\b").unwrap(),
            re_temp: Regex::new(&format!(r"({num})\s*(°C|℃|°F|℉)")).unwrap(),
            re_currency_pre: Regex::new(&format!(r"(Rs\.?|PKR|\$|€|£)\s*({num})")).unwrap(),
            re_pct: Regex::new(&format!(r"({num})\s*%")).unwrap(),
            re_unit: Regex::new(&format!(r"({num})\s*(km/h|m²|m³|km|kg|mg|ml|cm|mm)")).unwrap(),
            re_num: Regex::new(&format!(r"({num})")).unwrap(),
        }
    })
}

pub fn normalize_ur(text: &str) -> String {
    let r = ur_res();
    let s = normalize_unicode_minus(text)
        .replace('\u{066B}', ".")
        .replace('\u{066C}', ",")
        .replace('\u{066A}', "%");

    let s = normalize_superscript_powers(&s, |base, neg, exp| {
        let b = ur_decimal_to_words(base);
        if neg {
            format!("{b} کی طاقت منفی {}", ur_int_to_words(exp))
        } else {
            format!("{b} کی طاقت {}", ur_int_to_words(exp))
        }
    });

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
                    format!("{} بجے", ur_int_to_words(hh))
                } else {
                    format!("{} بج کر {} منٹ", ur_int_to_words(hh), ur_int_to_words(mm))
                }
            } else {
                c[0].to_string()
            }
        },
    );

    let s = r
        .re_temp
        .replace_all(&s, |c: &Captures| {
            let u = match &c[2] {
                "°C" | "℃" => "ڈگری سیلسیس",
                _ => "ڈگری فارن ہائیٹ",
            };
            format!("{} {u}", ur_decimal_to_words(&c[1]))
        })
        .into_owned();

    let s = replace_bounded(
        &r.re_currency_pre,
        &s,
        |src, start, end| {
            !prev_char(src, start).is_some_and(|c| c.is_ascii_alphanumeric())
                && !next_char(src, end).is_some_and(|c| c.is_ascii_alphanumeric())
        },
        |c| {
            let u = match &c[1] {
                "$" => "ڈالر",
                "€" => "یورو",
                "£" => "پاؤنڈ",
                _ => "روپے",
            };
            format!("{} {u}", ur_decimal_to_words(&c[2]))
        },
    );

    let s = r
        .re_pct
        .replace_all(&s, |c: &Captures| {
            format!("{} فیصد", ur_decimal_to_words(&c[1]))
        })
        .into_owned();

    let s = replace_bounded(
        &r.re_unit,
        &s,
        |src, start, end| {
            !prev_char(src, start).is_some_and(|c| c.is_ascii_alphanumeric() || c == '.')
                && !next_char(src, end).is_some_and(|c| c.is_ascii_alphanumeric())
        },
        |c| {
            let u = match &c[2] {
                "km/h" => "کلومیٹر فی گھنٹہ",
                "m²" => "مربع میٹر",
                "m³" => "مکعب میٹر",
                "km" => "کلومیٹر",
                "kg" => "کلوگرام",
                "mg" => "ملی گرام",
                "ml" => "ملی لیٹر",
                "cm" => "سینٹی میٹر",
                "mm" => "ملی میٹر",
                other => other,
            };
            format!("{} {u}", ur_decimal_to_words(&c[1]))
        },
    );

    let s = replace_bounded(
        &r.re_num,
        &s,
        |src, start, end| {
            !prev_char(src, start).is_some_and(|c| c.is_ascii_alphanumeric() || c == '/')
                && !next_char(src, end).is_some_and(|c| c.is_ascii_alphanumeric() || c == '/')
        },
        |c| ur_decimal_to_words(&c[1]),
    );

    collapse_ws(&s)
}
