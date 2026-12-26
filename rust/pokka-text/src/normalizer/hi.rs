//! Hindi (hi) text normalizer.
//! Covers full 0–99 irregular Hindi number words, Indian numbering scales (हज़ार/लाख/करोड़/अरब),
//! Devanagari (`०-९`) and ASCII digits, currencies, percentages, times, units, and superscripts.

use super::common::{
    collapse_ws, digits_to_words, next_char, normalize_superscript_powers, normalize_unicode_minus,
    prev_char, replace_bounded,
};
use regex::{Captures, Regex};
use std::sync::OnceLock;

const HI_0_99: [&str; 100] = [
    "शून्य",
    "एक",
    "दो",
    "तीन",
    "चार",
    "पाँच",
    "छह",
    "सात",
    "आठ",
    "नौ",
    "दस",
    "ग्यारह",
    "बारह",
    "तेरह",
    "चौदह",
    "पंद्रह",
    "सोलह",
    "सत्रह",
    "अठारह",
    "उन्नीस",
    "बीस",
    "इक्कीस",
    "बाईस",
    "तेईस",
    "चौबीस",
    "पच्चीस",
    "छब्बीस",
    "सत्ताईस",
    "अट्ठाईस",
    "उनतीस",
    "तीस",
    "इकतीस",
    "बत्तीस",
    "तैंतीस",
    "चौंतीस",
    "पैंतीस",
    "छत्तीस",
    "सैंतीस",
    "अड़तीस",
    "उनतालीस",
    "चालीस",
    "इकतालीस",
    "बयालीस",
    "तैंतालीस",
    "चौवालीस",
    "पैंतालीस",
    "छियालीस",
    "सैंतालीस",
    "अड़तालीस",
    "उनचास",
    "पचास",
    "इक्यावन",
    "बावन",
    "तिरपन",
    "चौवन",
    "पचपन",
    "छप्पन",
    "सत्तावन",
    "अट्ठावन",
    "उनसठ",
    "साठ",
    "इकसठ",
    "बासठ",
    "तिरसठ",
    "चौंसठ",
    "पैंसठ",
    "छियासठ",
    "सड़सठ",
    "अड़सठ",
    "उनहत्तर",
    "सत्तर",
    "इकहत्तर",
    "बहत्तर",
    "तिहत्तर",
    "चौहत्तर",
    "पचहत्तर",
    "छिहत्तर",
    "सतहत्तर",
    "अठहत्तर",
    "उनासी",
    "अस्सी",
    "इक्यासी",
    "बयासी",
    "तिरासी",
    "चौरासी",
    "पचासी",
    "छियासी",
    "सत्तासी",
    "अट्ठासी",
    "नवासी",
    "नब्बे",
    "इक्यानवे",
    "बानवे",
    "तिरानवे",
    "चौरानवे",
    "पचानवे",
    "छियानवे",
    "सत्तानवे",
    "अट्ठानवे",
    "निन्यानवे",
];

pub fn hi_int_to_words(n: i128) -> String {
    if n == i128::MIN {
        return n.to_string();
    }
    if n < 0 {
        return format!("ऋण {}", hi_int_to_words(-n));
    }
    if n < 100 {
        return HI_0_99[n as usize].to_string();
    }
    if n >= 100_000_000_000 {
        return digits_to_words(&n.to_string(), &HI_0_99[..10], " ");
    }
    let scales: &[(i128, &str)] = &[
        (1_000_000_000, "अरब"),
        (10_000_000, "करोड़"),
        (100_000, "लाख"),
        (1_000, "हज़ार"),
        (100, "सौ"),
    ];
    let mut parts: Vec<String> = Vec::new();
    let mut rem = n;
    for &(div, label) in scales {
        if rem >= div {
            let q = rem / div;
            rem %= div;
            parts.push(format!("{} {label}", hi_int_to_words(q)));
        }
    }
    if rem > 0 {
        parts.push(HI_0_99[rem as usize].to_string());
    }
    parts.join(" ")
}

pub fn hi_decimal_to_words(raw: &str) -> String {
    let clean = raw.replace(',', "");
    let neg = clean.starts_with('-');
    let body = clean.trim_start_matches(['+', '-']);
    let out = if let Some((ip, fp)) = body.split_once('.') {
        format!(
            "{} दशमलव {}",
            hi_int_to_words(ip.parse().unwrap_or(0)),
            digits_to_words(fp, &HI_0_99[..10], " ")
        )
    } else {
        hi_int_to_words(body.parse().unwrap_or(0))
    };
    if neg {
        format!("ऋण {out}")
    } else {
        out
    }
}

struct HiRes {
    re_time: Regex,
    re_temp: Regex,
    re_currency_pre: Regex,
    re_pct: Regex,
    re_unit: Regex,
    re_num: Regex,
}

fn hi_res() -> &'static HiRes {
    static R: OnceLock<HiRes> = OnceLock::new();
    R.get_or_init(|| {
        // Supports both Indian (`1,23,456`) and Western (`123,456`) comma grouping.
        let ip = r"(?:\d{1,3}(?:,\d{2,3})+|\d+)";
        let num = format!(r"-?{ip}(?:\.\d+)?");
        HiRes {
            re_time: Regex::new(r"\b(\d{1,2}):(\d{2})\b").unwrap(),
            re_temp: Regex::new(&format!(r"({num})\s*(°C|℃|°F|℉)")).unwrap(),
            re_currency_pre: Regex::new(&format!(r"(₹|Rs\.?|\$|€|£)\s*({num})")).unwrap(),
            re_pct: Regex::new(&format!(r"({num})\s*%")).unwrap(),
            re_unit: Regex::new(&format!(r"({num})\s*(km/h|m²|m³|km|kg|mg|ml|cm|mm)")).unwrap(),
            re_num: Regex::new(&format!(r"({num})")).unwrap(),
        }
    })
}

pub fn normalize_hi(text: &str) -> String {
    let r = hi_res();
    let s = normalize_unicode_minus(text);

    // Superscripts (10⁻¹² -> दस की घात ऋण बारह)
    let s = normalize_superscript_powers(&s, |base, neg, exp| {
        let b = hi_decimal_to_words(base);
        if neg {
            format!("{b} की घात ऋण {}", hi_int_to_words(exp))
        } else {
            format!("{b} की घात {}", hi_int_to_words(exp))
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
                    format!("{} बजे", hi_int_to_words(hh))
                } else {
                    format!("{} बजकर {} मिनट", hi_int_to_words(hh), hi_int_to_words(mm))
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
                "°C" | "℃" => "डिग्री सेल्सियस",
                _ => "डिग्री फ़ारेनहाइट",
            };
            format!("{} {u}", hi_decimal_to_words(&c[1]))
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
                "$" => "डॉलर",
                "€" => "यूरो",
                "£" => "पाउंड",
                _ => "रुपये",
            };
            format!("{} {u}", hi_decimal_to_words(&c[2]))
        },
    );

    // Percentages
    let s = r
        .re_pct
        .replace_all(&s, |c: &Captures| {
            format!("{} प्रतिशत", hi_decimal_to_words(&c[1]))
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
                "km/h" => "किलोमीटर प्रति घंटा",
                "m²" => "वर्ग मीटर",
                "m³" => "घन मीटर",
                "km" => "किलोमीटर",
                "kg" => "किलोग्राम",
                "mg" => "मिलीग्राम",
                "ml" => "मिलीलीटर",
                "cm" => "सेंटीमीटर",
                "mm" => "मिलीमीटर",
                other => other,
            };
            format!("{} {u}", hi_decimal_to_words(&c[1]))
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
        |c| hi_decimal_to_words(&c[1]),
    );

    collapse_ws(&s)
}
