//! Japanese (ja) text normalizer.
//! Expands Arabic numerals, dates, times, currencies, percentages, units, and
//! Unicode superscript powers into standard Japanese kanji/kana spoken forms.

use super::common::{
    collapse_ws, next_char, normalize_superscript_powers, normalize_unicode_minus, prev_char,
    replace_bounded,
};
use regex::{Captures, Regex};
use std::sync::OnceLock;

const JA_DIGITS: [char; 10] = ['〇', '一', '二', '三', '四', '五', '六', '七', '八', '九'];

fn ja_under_10000(n: i128) -> String {
    let mut out = String::new();
    let places: &[(i128, char)] = &[(1000, '千'), (100, '百'), (10, '十')];
    let mut rem = n;
    for &(div, unit) in places {
        let d = rem / div;
        rem %= div;
        if d > 0 {
            if d > 1 {
                out.push(JA_DIGITS[d as usize]);
            }
            out.push(unit);
        }
    }
    if rem > 0 {
        out.push(JA_DIGITS[rem as usize]);
    }
    out
}

pub fn ja_int_to_words(n: i128) -> String {
    if n == i128::MIN {
        return n.to_string();
    }
    if n < 0 {
        return format!("マイナス{}", ja_int_to_words(-n));
    }
    if n == 0 {
        return "ゼロ".to_string();
    }
    if n >= 10_000_000_000_000_000 {
        return ja_digit_chars(&n.to_string());
    }
    let scales: &[(i128, &str)] = &[
        (1_000_000_000_000, "兆"),
        (100_000_000, "億"),
        (10_000, "万"),
    ];
    let mut out = String::new();
    let mut rem = n;
    for &(div, unit) in scales {
        if rem >= div {
            let q = rem / div;
            rem %= div;
            out.push_str(&ja_under_10000(q));
            out.push_str(unit);
        }
    }
    if rem > 0 {
        out.push_str(&ja_under_10000(rem));
    }
    out
}

fn ja_digit_chars(s: &str) -> String {
    s.bytes()
        .filter(u8::is_ascii_digit)
        .map(|b| JA_DIGITS[(b - b'0') as usize])
        .collect()
}

pub fn ja_decimal_to_words(raw: &str) -> String {
    let clean = raw.replace(',', "");
    let neg = clean.starts_with('-');
    let body = clean.trim_start_matches(['+', '-']);
    let out = if let Some((ip, fp)) = body.split_once('.') {
        format!(
            "{}点{}",
            ja_int_to_words(ip.parse().unwrap_or(0)),
            ja_digit_chars(fp)
        )
    } else {
        ja_int_to_words(body.parse().unwrap_or(0))
    };
    if neg {
        format!("マイナス{out}")
    } else {
        out
    }
}

fn ja_num_boundary_ok(src: &str, start: usize, end: usize) -> bool {
    !prev_char(src, start).is_some_and(|c| c.is_ascii_alphanumeric() || c == '/')
        && !next_char(src, end).is_some_and(|c| c.is_ascii_alphanumeric() || c == '/')
}

struct JaRes {
    re_times: Regex,
    re_iso_date: Regex,
    re_time: Regex,
    re_temp: Regex,
    re_currency_pre: Regex,
    re_currency_post: Regex,
    re_pct: Regex,
    re_unit: Regex,
    re_range: Regex,
    re_num: Regex,
}

fn ja_res() -> &'static JaRes {
    static R: OnceLock<JaRes> = OnceLock::new();
    R.get_or_init(|| {
        let ip = r"(?:\d{1,3}(?:,\d{3})+|\d+)";
        let num = format!(r"-?{ip}(?:\.\d+)?");
        JaRes {
            re_times: Regex::new(r"(-?\d+(?:\.\d+)?)\s*×\s*").unwrap(),
            re_iso_date: Regex::new(r"(\d{4})[/-](\d{1,2})[/-](\d{1,2})").unwrap(),
            re_time: Regex::new(r"(\d{1,2}):(\d{2})").unwrap(),
            re_temp: Regex::new(&format!(r"({num})\s*(°C|℃|°F|℉)")).unwrap(),
            re_currency_pre: Regex::new(&format!(r"(¥|￥|\$|€|£)\s*({num})")).unwrap(),
            re_currency_post: Regex::new(&format!(r"({num})\s*円")).unwrap(),
            re_pct: Regex::new(&format!(r"({num})\s*%")).unwrap(),
            re_unit: Regex::new(&format!(
                r"({num})\s*(km/h|km²|cm²|cm³|m²|m³|km|kg|mg|ml|cm|mm)"
            ))
            .unwrap(),
            re_range: Regex::new(&format!(r"({ip}(?:\.\d+)?)\s*[-–—~〜]\s*({ip}(?:\.\d+)?)"))
                .unwrap(),
            re_num: Regex::new(&format!(r"({num})")).unwrap(),
        }
    })
}

pub fn normalize_ja(text: &str) -> String {
    let r = ja_res();
    let s = normalize_unicode_minus(text);

    // Superscripts (10⁻¹² -> 十のマイナス十二乗) & multiplication sign
    let s = normalize_superscript_powers(&s, |base, neg, exp| {
        let b = ja_decimal_to_words(base);
        if neg {
            format!("{b}のマイナス{}乗", ja_int_to_words(exp))
        } else {
            format!("{b}の{}乗", ja_int_to_words(exp))
        }
    });
    let s = r
        .re_times
        .replace_all(&s, |c: &Captures| {
            format!("{}掛ける", ja_decimal_to_words(&c[1]))
        })
        .into_owned();

    // ISO dates (2026/05/12 -> 二〇二六年五月十二日)
    let s = replace_bounded(
        &r.re_iso_date,
        &s,
        |src, start, end| {
            !prev_char(src, start)
                .is_some_and(|c| c.is_ascii_alphanumeric() || c == '/' || c == '-')
                && !next_char(src, end)
                    .is_some_and(|c| c.is_ascii_alphanumeric() || c == '/' || c == '-')
        },
        |c| {
            let mo: u32 = c[2].parse().unwrap_or(0);
            let dy: u32 = c[3].parse().unwrap_or(0);
            if (1..=12).contains(&mo) && (1..=31).contains(&dy) {
                format!(
                    "{}年{}月{}日",
                    ja_int_to_words(c[1].parse().unwrap_or(0)),
                    ja_int_to_words(mo as i128),
                    ja_int_to_words(dy as i128)
                )
            } else {
                c[0].to_string()
            }
        },
    );

    // Clock times (14:30 -> 十四時三十分)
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
                    format!("{}時", ja_int_to_words(hh))
                } else {
                    format!("{}時{}分", ja_int_to_words(hh), ja_int_to_words(mm))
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
                "°F" | "℉" => "華氏度",
                _ => "度",
            };
            format!("{}{u}", ja_decimal_to_words(&c[1]))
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
                "¥" | "￥" => "円",
                "$" => "ドル",
                "€" => "ユーロ",
                _ => "ポンド",
            };
            format!("{}{u}", ja_decimal_to_words(&c[2]))
        },
    );
    let s = replace_bounded(
        &r.re_currency_post,
        &s,
        |src, start, _| {
            !prev_char(src, start).is_some_and(|c| c.is_ascii_alphanumeric() || c == '.')
        },
        |c| format!("{}円", ja_decimal_to_words(&c[1])),
    );

    // Percentages
    let s = r
        .re_pct
        .replace_all(&s, |c: &Captures| {
            format!("{}パーセント", ja_decimal_to_words(&c[1]))
        })
        .into_owned();

    // Metric units
    let s = replace_bounded(
        &r.re_unit,
        &s,
        |src, start, end| {
            !prev_char(src, start).is_some_and(|c| c.is_ascii_alphanumeric() || c == '.')
                && !next_char(src, end).is_some_and(|c| c.is_ascii_alphanumeric())
        },
        |c| {
            let u = match &c[2] {
                "km/h" => "キロメートル毎時",
                "km²" => "平方キロメートル",
                "cm²" => "平方センチメートル",
                "cm³" => "立方センチメートル",
                "m²" => "平方メートル",
                "m³" => "立方メートル",
                "km" => "キロメートル",
                "kg" => "キログラム",
                "mg" => "ミリグラム",
                "ml" => "ミリリットル",
                "cm" => "センチメートル",
                "mm" => "ミリメートル",
                other => other,
            };
            format!("{}{u}", ja_decimal_to_words(&c[1]))
        },
    );

    // Numeric ranges
    let s = replace_bounded(
        &r.re_range,
        &s,
        |src, start, end| {
            ja_num_boundary_ok(src, start, end)
                && !prev_char(src, start).is_some_and(|c| c == '-' || c == '/')
                && !next_char(src, end).is_some_and(|c| c == '-' || c == '/')
        },
        |c| {
            format!(
                "{}から{}",
                ja_decimal_to_words(&c[1]),
                ja_decimal_to_words(&c[2])
            )
        },
    );

    // Remaining standalone numbers
    let s = replace_bounded(&r.re_num, &s, ja_num_boundary_ok, |c| {
        ja_decimal_to_words(&c[1])
    });

    collapse_ws(&s)
}
