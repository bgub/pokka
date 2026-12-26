//! Bengali (bn) text normalizer.
//! Covers full 0–99 Bengali number words, Indian numbering scales (শত/হাজার/লক্ষ/কোটি),
//! Bengali (`০-৯`) and ASCII digits, Taka (৳), percentages, units, and superscripts.

use super::common::{
    collapse_ws, digits_to_words, next_char, normalize_superscript_powers, normalize_unicode_minus,
    prev_char, replace_bounded,
};
use regex::{Captures, Regex};
use std::sync::OnceLock;

const BN_0_99: [&str; 100] = [
    "শূন্য",
    "এক",
    "দুই",
    "তিন",
    "চার",
    "পাঁচ",
    "ছয়",
    "সাত",
    "আট",
    "নয়",
    "দশ",
    "এগারো",
    "বারো",
    "তেরো",
    "চৌদ্দ",
    "পনেরো",
    "ষোল",
    "সতেরো",
    "আঠারো",
    "উনিশ",
    "বিশ",
    "একুশ",
    "বাইশ",
    "তেইশ",
    "চব্বিশ",
    "পঁচিশ",
    "ছাব্বিশ",
    "সাতাশ",
    "আটাশ",
    "উনত্রিশ",
    "ত্রিশ",
    "একত্রিশ",
    "বত্রিশ",
    "তেত্রিশ",
    "চৌত্রিশ",
    "পঁয়ত্রিশ",
    "ছত্রিশ",
    "সাঁইত্রিশ",
    "আটত্রিশ",
    "উনচল্লিশ",
    "চল্লিশ",
    "একচল্লিশ",
    "বিয়াল্লিশ",
    "তেতাল্লিশ",
    "চুয়াল্লিশ",
    "পঁয়তাল্লিশ",
    "ছেচল্লিশ",
    "সাতচল্লিশ",
    "আটচল্লিশ",
    "উনপঞ্চাশ",
    "পঞ্চাশ",
    "একান্ন",
    "বাহান্ন",
    "তিপ্পান্ন",
    "চুয়ান্ন",
    "পঞ্চান্ন",
    "ছাপ্পান্ন",
    "সাতান্ন",
    "আটান্ন",
    "উনষাট",
    "ষাট",
    "একষট্টি",
    "বাষট্টি",
    "তেষট্টি",
    "চৌষট্টি",
    "পঁয়ষট্টি",
    "ছেষট্টি",
    "সাতষট্টি",
    "আটষট্টি",
    "উনসত্তর",
    "সত্তর",
    "একাত্তর",
    "বাহাত্তর",
    "তিয়াত্তর",
    "চুয়াত্তর",
    "পঁচাত্তর",
    "ছিয়াত্তর",
    "সাতাত্তর",
    "আটাত্তর",
    "উনআশি",
    "আশি",
    "একাশি",
    "বিরাশি",
    "তিরাশি",
    "চুরাশি",
    "পঁচাশি",
    "ছিয়াশি",
    "সাতাশি",
    "আটাশি",
    "উননব্বই",
    "নব্বই",
    "একানব্বই",
    "বিরানব্বই",
    "তিরানব্বই",
    "চুরানব্বই",
    "পঁচানব্বই",
    "ছিয়ানব্বই",
    "সাতানব্বই",
    "আটানব্বই",
    "নিরানব্বই",
];

pub fn bn_int_to_words(n: i128) -> String {
    if n == i128::MIN {
        return n.to_string();
    }
    if n < 0 {
        return format!("মাইনাস {}", bn_int_to_words(-n));
    }
    if n < 100 {
        return BN_0_99[n as usize].to_string();
    }
    if n >= 100_000_000_000 {
        return digits_to_words(&n.to_string(), &BN_0_99[..10], " ");
    }
    let scales: &[(i128, &str)] = &[
        (10_000_000, "কোটি"),
        (100_000, "লক্ষ"),
        (1_000, "হাজার"),
        (100, "শত"),
    ];
    let mut parts: Vec<String> = Vec::new();
    let mut rem = n;
    for &(div, label) in scales {
        if rem >= div {
            let q = rem / div;
            rem %= div;
            parts.push(format!("{} {label}", bn_int_to_words(q)));
        }
    }
    if rem > 0 {
        parts.push(BN_0_99[rem as usize].to_string());
    }
    parts.join(" ")
}

pub fn bn_decimal_to_words(raw: &str) -> String {
    let clean = raw.replace(',', "");
    let neg = clean.starts_with('-');
    let body = clean.trim_start_matches(['+', '-']);
    let out = if let Some((ip, fp)) = body.split_once('.') {
        format!(
            "{} দশমিক {}",
            bn_int_to_words(ip.parse().unwrap_or(0)),
            digits_to_words(fp, &BN_0_99[..10], " ")
        )
    } else {
        bn_int_to_words(body.parse().unwrap_or(0))
    };
    if neg {
        format!("মাইনাস {out}")
    } else {
        out
    }
}

struct BnRes {
    re_time: Regex,
    re_temp: Regex,
    re_currency_pre: Regex,
    re_pct: Regex,
    re_unit: Regex,
    re_num: Regex,
}

fn bn_res() -> &'static BnRes {
    static R: OnceLock<BnRes> = OnceLock::new();
    R.get_or_init(|| {
        let ip = r"(?:\d{1,3}(?:,\d{2,3})+|\d+)";
        let num = format!(r"-?{ip}(?:\.\d+)?");
        BnRes {
            re_time: Regex::new(r"\b(\d{1,2}):(\d{2})\b").unwrap(),
            re_temp: Regex::new(&format!(r"({num})\s*(°C|℃|°F|℉)")).unwrap(),
            re_currency_pre: Regex::new(&format!(r"(৳|₹|\$|€|£)\s*({num})")).unwrap(),
            re_pct: Regex::new(&format!(r"({num})\s*%")).unwrap(),
            re_unit: Regex::new(&format!(r"({num})\s*(km/h|m²|m³|km|kg|mg|ml|cm|mm)")).unwrap(),
            re_num: Regex::new(&format!(r"({num})")).unwrap(),
        }
    })
}

pub fn normalize_bn(text: &str) -> String {
    let r = bn_res();
    let s = normalize_unicode_minus(text);

    let s = normalize_superscript_powers(&s, |base, neg, exp| {
        let b = bn_decimal_to_words(base);
        if neg {
            format!("{b} এর ঘাত মাইনাস {}", bn_int_to_words(exp))
        } else {
            format!("{b} এর ঘাত {}", bn_int_to_words(exp))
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
                    format!("{} টা", bn_int_to_words(hh))
                } else {
                    format!("{} টা {} মিনিট", bn_int_to_words(hh), bn_int_to_words(mm))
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
                "°C" | "℃" => "ডিগ্রি সেলসিয়াস",
                _ => "ডিগ্রি ফারেনহাইট",
            };
            format!("{} {u}", bn_decimal_to_words(&c[1]))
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
                "৳" => "টাকা",
                "₹" => "রুপি",
                "$" => "ডলার",
                "€" => "ইউরো",
                _ => "পাউন্ড",
            };
            format!("{} {u}", bn_decimal_to_words(&c[2]))
        },
    );

    let s = r
        .re_pct
        .replace_all(&s, |c: &Captures| {
            format!("{} শতাংশ", bn_decimal_to_words(&c[1]))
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
                "km/h" => "কিলোমিটার প্রতি ঘণ্টা",
                "m²" => "বর্গমিটার",
                "m³" => "ঘনমিটার",
                "km" => "কিলোমিটার",
                "kg" => "কিলোগ্রাম",
                "mg" => "মিলিগ্রাম",
                "ml" => "মিলিলিটার",
                "cm" => "সেন্টিমিটার",
                "mm" => "মিলিমিটার",
                other => other,
            };
            format!("{} {u}", bn_decimal_to_words(&c[1]))
        },
    );

    let s = replace_bounded(
        &r.re_num,
        &s,
        |src, start, end| {
            !prev_char(src, start).is_some_and(|c| c.is_ascii_alphanumeric() || c == '/')
                && !next_char(src, end).is_some_and(|c| c.is_ascii_alphanumeric() || c == '/')
        },
        |c| bn_decimal_to_words(&c[1]),
    );

    collapse_ws(&s)
}
