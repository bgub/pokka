//! Vietnamese (vi) text normalizer.
//! Implements authentic spoken Vietnamese number rules (`mười`/`mươi`, `mốt`, `lăm`, `linh`, `không trăm`).

use super::common::{
    collapse_ws, digits_to_words, is_latin_alnum_or_slash, next_char, normalize_superscript_powers,
    normalize_unicode_minus, prev_char, replace_bounded, split_euro_num,
};
use regex::{Captures, Regex};
use std::sync::OnceLock;

const VI_DIGITS: [&str; 10] = [
    "không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín",
];

fn vi_under_1000(n: i128, full_hundreds: bool) -> String {
    let h = (n / 100) as usize;
    let t = ((n % 100) / 10) as usize;
    let u = (n % 10) as usize;
    let mut parts: Vec<&str> = Vec::new();
    if h > 0 || full_hundreds {
        parts.push(VI_DIGITS[h]);
        parts.push("trăm");
    }
    if t == 0 {
        if u > 0 {
            if !parts.is_empty() {
                parts.push("linh");
            }
            parts.push(VI_DIGITS[u]);
        } else if parts.is_empty() {
            parts.push("không");
        }
    } else if t == 1 {
        parts.push("mười");
        match u {
            0 => {}
            5 => parts.push("lăm"),
            _ => parts.push(VI_DIGITS[u]),
        }
    } else {
        parts.push(VI_DIGITS[t]);
        parts.push("mươi");
        match u {
            0 => {}
            1 => parts.push("mốt"),
            5 => parts.push("lăm"),
            _ => parts.push(VI_DIGITS[u]),
        }
    }
    parts.join(" ")
}

pub fn vi_int_to_words(n: i128) -> String {
    if n == i128::MIN {
        return n.to_string();
    }
    if n < 0 {
        return format!("âm {}", vi_int_to_words(-n));
    }
    if n < 1000 {
        return vi_under_1000(n, false);
    }
    if n >= 1_000_000_000_000 {
        return digits_to_words(&n.to_string(), &VI_DIGITS, " ");
    }
    let scales: &[(i128, &str)] = &[
        (1_000_000_000, "tỷ"),
        (1_000_000, "triệu"),
        (1_000, "nghìn"),
    ];
    let mut parts: Vec<String> = Vec::new();
    let mut rem = n;
    for &(div, label) in scales {
        if rem >= div {
            let q = rem / div;
            rem %= div;
            let full = !parts.is_empty();
            parts.push(format!("{} {label}", vi_under_1000(q, full)));
        }
    }
    if rem > 0 {
        parts.push(vi_under_1000(rem, !parts.is_empty()));
    }
    parts.join(" ")
}

pub fn vi_decimal_to_words(num_s: &str) -> String {
    let (neg, ip, fp_opt) = split_euro_num(num_s);
    let head = if ip.is_empty() {
        "không".to_string()
    } else {
        vi_int_to_words(ip.parse().unwrap_or(0))
    };
    let val = if let Some(fp) = fp_opt {
        let tail = if fp.len() <= 2 && !fp.starts_with('0') {
            vi_int_to_words(fp.parse().unwrap_or(0))
        } else {
            digits_to_words(&fp, &VI_DIGITS, " ")
        };
        format!("{head} phẩy {tail}")
    } else {
        head
    };
    if neg {
        format!("âm {val}")
    } else {
        val
    }
}

struct ViRes {
    re_time: Regex,
    re_currency_post: Regex,
    re_currency_pre: Regex,
    re_pct: Regex,
    re_unit: Regex,
    re_num: Regex,
}

fn vi_res() -> &'static ViRes {
    static R: OnceLock<ViRes> = OnceLock::new();
    R.get_or_init(|| {
        let ip = r"(?:\d{1,3}(?:\.\d{3})+|\d+)";
        ViRes {
            re_time: Regex::new(r"\b(\d{1,2}):(\d{2})\b").unwrap(),
            re_currency_post: Regex::new(&format!(r"(-?{ip}(?:,\d+)?)\s*(₫|đ\b|VND\b)")).unwrap(),
            re_currency_pre: Regex::new(&format!(r"(\$|€|£)\s*(-?{ip}(?:[,.]\d+)?)")).unwrap(),
            re_pct: Regex::new(&format!(r"(-?{ip}(?:[,.]\d+)?)\s*%")).unwrap(),
            re_unit: Regex::new(&format!(
                r"(-?{ip}(?:[,.]\d+)?)\s*(km/h|°C|℃|°F|°|m²|m³|km|kg|mg|ml|cm|mm|GB|MB)"
            ))
            .unwrap(),
            re_num: Regex::new(&format!(r"(-?{ip}(?:[,.]\d+)?)")).unwrap(),
        }
    })
}

pub fn normalize_vi(text: &str) -> String {
    let r = vi_res();
    let s = normalize_unicode_minus(text);

    let s = normalize_superscript_powers(&s, |base, neg, exp| {
        let b = vi_decimal_to_words(base);
        if neg {
            format!("{b} mũ âm {}", vi_int_to_words(exp))
        } else {
            format!("{b} mũ {}", vi_int_to_words(exp))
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
                    format!("{} giờ", vi_int_to_words(hh))
                } else {
                    format!("{} giờ {} phút", vi_int_to_words(hh), vi_int_to_words(mm))
                }
            } else {
                c[0].to_string()
            }
        },
    );

    let s = replace_bounded(
        &r.re_currency_post,
        &s,
        |src, start, _| !prev_char(src, start).is_some_and(is_latin_alnum_or_slash),
        |c| format!("{} đồng", vi_decimal_to_words(&c[1])),
    );
    let s = replace_bounded(
        &r.re_currency_pre,
        &s,
        |src, start, end| {
            !prev_char(src, start).is_some_and(is_latin_alnum_or_slash)
                && !next_char(src, end).is_some_and(|c| c.is_alphanumeric())
        },
        |c| {
            let u = match &c[1] {
                "$" => "đô la",
                "€" => "euro",
                _ => "bảng Anh",
            };
            format!("{} {u}", vi_decimal_to_words(&c[2]))
        },
    );

    let s = r
        .re_pct
        .replace_all(&s, |c: &Captures| {
            format!("{} phần trăm", vi_decimal_to_words(&c[1]))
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
                "km/h" => "kilômét trên giờ",
                "°C" | "℃" => "độ C",
                "°F" => "độ F",
                "°" => "độ",
                "m²" => "mét vuông",
                "m³" => "mét khối",
                "km" => "kilômét",
                "kg" => "kilôgam",
                "mg" => "miligam",
                "ml" => "mililít",
                "cm" => "xentimét",
                "mm" => "milimét",
                "GB" => "gigabyte",
                "MB" => "megabyte",
                other => other,
            };
            format!("{} {u}", vi_decimal_to_words(&c[1]))
        },
    );

    let s = replace_bounded(
        &r.re_num,
        &s,
        |src, start, end| {
            !prev_char(src, start).is_some_and(is_latin_alnum_or_slash)
                && !next_char(src, end).is_some_and(is_latin_alnum_or_slash)
        },
        |c| vi_decimal_to_words(&c[1]),
    );

    collapse_ws(&s)
}
