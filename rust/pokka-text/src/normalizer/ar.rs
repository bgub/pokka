//! Arabic (ar) text normalizer (Modern Standard Arabic cardinal/decimal/unit expansion).
//! Expects Eastern Arabic-Indic digits (`٠-٩`) to have been mapped to ASCII by `mod.rs`.

use super::common::{
    collapse_ws, digits_to_words, next_char, normalize_superscript_powers, normalize_unicode_minus,
    prev_char, replace_bounded,
};
use regex::{Captures, Regex};
use std::sync::OnceLock;

const AR_ONES: &[&str] = &[
    "صفر",
    "واحد",
    "اثنان",
    "ثلاثة",
    "أربعة",
    "خمسة",
    "ستة",
    "سبعة",
    "ثمانية",
    "تسعة",
    "عشرة",
    "أحد عشر",
    "اثنا عشر",
    "ثلاثة عشر",
    "أربعة عشر",
    "خمسة عشر",
    "ستة عشر",
    "سبعة عشر",
    "ثمانية عشر",
    "تسعة عشر",
];
const AR_TENS: &[&str] = &[
    "",
    "عشرة",
    "عشرون",
    "ثلاثون",
    "أربعون",
    "خمسون",
    "ستون",
    "سبعون",
    "ثمانون",
    "تسعون",
];
const AR_HUNDREDS: &[&str] = &[
    "",
    "مئة",
    "مئتان",
    "ثلاثمئة",
    "أربعمئة",
    "خمسمئة",
    "ستمئة",
    "سبعمئة",
    "ثمانمئة",
    "تسعمئة",
];

fn ar_under_1000(n: i128) -> String {
    if n < 20 {
        return AR_ONES[n as usize].to_string();
    }
    if n < 100 {
        let (q, r) = (n / 10, n % 10);
        return if r == 0 {
            AR_TENS[q as usize].to_string()
        } else {
            format!("{} و{}", AR_ONES[r as usize], AR_TENS[q as usize])
        };
    }
    let (q, r) = (n / 100, n % 100);
    if r == 0 {
        AR_HUNDREDS[q as usize].to_string()
    } else {
        format!("{} و{}", AR_HUNDREDS[q as usize], ar_under_1000(r))
    }
}

pub fn ar_int_to_words(n: i128) -> String {
    if n == i128::MIN {
        return n.to_string();
    }
    if n < 0 {
        return format!("سالب {}", ar_int_to_words(-n));
    }
    if n < 1000 {
        return ar_under_1000(n);
    }
    if n < 1_000_000 {
        let (q, r) = (n / 1000, n % 1000);
        let head = match q {
            1 => "ألف".to_string(),
            2 => "ألفان".to_string(),
            3..=10 => format!("{} آلاف", AR_ONES[q as usize]),
            _ => format!("{} ألف", ar_under_1000(q)),
        };
        return if r == 0 {
            head
        } else {
            format!("{head} و{}", ar_under_1000(r))
        };
    }
    if n < 1_000_000_000 {
        let (q, r) = (n / 1_000_000, n % 1_000_000);
        let head = match q {
            1 => "مليون".to_string(),
            2 => "مليونان".to_string(),
            3..=10 => format!("{} ملايين", AR_ONES[q as usize]),
            _ => format!("{} مليون", ar_int_to_words(q)),
        };
        return if r == 0 {
            head
        } else {
            format!("{head} و{}", ar_int_to_words(r))
        };
    }
    if n < 1_000_000_000_000 {
        let (q, r) = (n / 1_000_000_000, n % 1_000_000_000);
        let head = match q {
            1 => "مليار".to_string(),
            2 => "ملياران".to_string(),
            3..=10 => format!("{} مليارات", AR_ONES[q as usize]),
            _ => format!("{} مليار", ar_int_to_words(q)),
        };
        return if r == 0 {
            head
        } else {
            format!("{head} و{}", ar_int_to_words(r))
        };
    }
    ar_digits_to_words(&n.to_string())
}

fn ar_digits_to_words(s: &str) -> String {
    digits_to_words(s, AR_ONES, " ")
}

pub fn ar_decimal_to_words(raw: &str) -> String {
    let clean = raw.replace(',', "");
    let neg = clean.starts_with('-');
    let body = clean.trim_start_matches(['+', '-']);
    let val = if let Some((ip, fp)) = body.split_once('.') {
        let head = ar_int_to_words(ip.parse().unwrap_or(0));
        let tail = if fp.len() <= 2 && !fp.starts_with('0') {
            ar_int_to_words(fp.parse().unwrap_or(0))
        } else {
            ar_digits_to_words(fp)
        };
        format!("{head} فاصلة {tail}")
    } else {
        ar_int_to_words(body.parse().unwrap_or(0))
    };
    if neg {
        format!("سالب {val}")
    } else {
        val
    }
}

struct ArRes {
    re_time: Regex,
    re_temp: Regex,
    re_currency_pre: Regex,
    re_currency_post: Regex,
    re_pct: Regex,
    re_unit: Regex,
    re_num: Regex,
}

fn ar_res() -> &'static ArRes {
    static R: OnceLock<ArRes> = OnceLock::new();
    R.get_or_init(|| {
        let num = r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?";
        ArRes {
            re_time: Regex::new(r"\b(\d{1,2}):(\d{2})\b").unwrap(),
            re_temp: Regex::new(&format!(r"({num})\s*(°C|℃|°F|℉)")).unwrap(),
            re_currency_pre: Regex::new(&format!(r"(\$|€|£)\s*({num})")).unwrap(),
            re_currency_post: Regex::new(&format!(r"({num})\s*(\$|€|£|ر\.س|د\.إ|ج\.م)")).unwrap(),
            re_pct: Regex::new(&format!(r"({num})\s*%")).unwrap(),
            re_unit: Regex::new(&format!(
                r"({num})\s*(km/h|كم/س|m²|م²|m³|م³|km|كم|kg|كغ|cm|سم|mm|مم|mg|ml)"
            ))
            .unwrap(),
            re_num: Regex::new(&format!(r"({num})")).unwrap(),
        }
    })
}

pub fn normalize_ar(text: &str) -> String {
    let r = ar_res();
    // Normalize Arabic punctuation/separators and Unicode minus before numeric passes
    let s = normalize_unicode_minus(text)
        .replace('\u{066B}', ".") // Arabic decimal separator ٫
        .replace('\u{066C}', ",") // Arabic thousands separator ٬
        .replace('\u{066A}', "%"); // Arabic percent sign ٪

    // Superscript powers (10⁻¹², 10⁶, 2², 2³)
    let s = normalize_superscript_powers(&s, |base, neg, exp| {
        let b = ar_decimal_to_words(base);
        if neg {
            format!("{b} أس سالب {}", ar_int_to_words(exp))
        } else {
            format!("{b} أس {}", ar_int_to_words(exp))
        }
    });

    // Times (HH:MM)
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
                    ar_int_to_words(hh)
                } else {
                    format!("{} و{} دقيقة", ar_int_to_words(hh), ar_int_to_words(mm))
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
            let unit = match &c[2] {
                "°C" | "℃" => "درجة مئوية",
                _ => "درجة فهرنهايت",
            };
            format!("{} {unit}", ar_decimal_to_words(&c[1]))
        })
        .into_owned();

    // Currencies
    fn cur_name(sym: &str) -> &str {
        match sym {
            "$" => "دولار",
            "€" => "يورو",
            "£" => "جنيه إسترليني",
            "ر.س" => "ريال سعودي",
            "د.إ" => "درهم إماراتي",
            "ج.م" => "جنيه مصري",
            other => other,
        }
    }
    let s = replace_bounded(
        &r.re_currency_pre,
        &s,
        |src, start, end| {
            !prev_char(src, start).is_some_and(|c| c.is_ascii_alphanumeric())
                && !next_char(src, end).is_some_and(|c| c.is_ascii_alphanumeric())
        },
        |c| format!("{} {}", ar_decimal_to_words(&c[2]), cur_name(&c[1])),
    );
    let s = replace_bounded(
        &r.re_currency_post,
        &s,
        |src, start, end| {
            !prev_char(src, start).is_some_and(|c| c.is_ascii_alphanumeric())
                && !next_char(src, end).is_some_and(|c| c.is_ascii_alphanumeric())
        },
        |c| format!("{} {}", ar_decimal_to_words(&c[1]), cur_name(&c[2])),
    );

    // Percentages
    let s = r
        .re_pct
        .replace_all(&s, |c: &Captures| {
            format!("{} بالمئة", ar_decimal_to_words(&c[1]))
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
                "km/h" | "كم/س" => "كيلومتر في الساعة",
                "m²" | "م²" => "متر مربع",
                "m³" | "م³" => "متر مكعب",
                "km" | "كم" => "كيلومتر",
                "kg" | "كغ" => "كيلوغرام",
                "cm" | "سم" => "سنتيمتر",
                "mm" | "مم" => "مليمتر",
                "mg" => "مليغرام",
                "ml" => "مليلتر",
                other => other,
            };
            format!("{} {u}", ar_decimal_to_words(&c[1]))
        },
    );

    // Remaining standalone numbers (preserving Latin-attached tech tokens like 3D / GPT-4)
    let s = replace_bounded(
        &r.re_num,
        &s,
        |src, start, end| {
            !prev_char(src, start).is_some_and(|c| c.is_ascii_alphanumeric() || c == '/')
                && !next_char(src, end).is_some_and(|c| c.is_ascii_alphanumeric() || c == '/')
        },
        |c| ar_decimal_to_words(&c[1]),
    );

    collapse_ws(&s)
}
